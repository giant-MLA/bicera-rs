//! Memory inspector — view a swarm's `MemoryGraph`.
//!
//! The view shows two panels:
//!
//! 1. The latest `MemoryFingerprint` (cheap to send, updates
//!    per round).
//! 2. A force-directed graph render of the full graph. The
//!    full snapshot is fetched on demand from
//!    `GET /api/swarm/:id/graph`; for a swarm with a known
//!    `job_id` (kept in a `UseStateHandle` for the lifetime
//!    of this view), the "Refresh graph" button triggers a
//!    fetch and a re-layout.

use crate::api::{fetch_graph, GraphSnapshot};
use crate::helpers::location_host;
use crate::wire::{MemoryFingerprint, ServerEvent};
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

const W: f64 = 480.0;
const H: f64 = 480.0;
const K_ITER: usize = 200;
const RADIUS: f64 = 200.0;
const STEP: f64 = 5.0;

#[function_component(MemoryInspector)]
pub fn memory_inspector() -> Html {
    let last = use_state(|| None::<MemoryFingerprint>);
    let status = use_state(|| "idle".to_string());
    let job_id = use_state(|| None::<String>);
    let graph = use_state(|| None::<GraphSnapshot>);
    let graph_status = use_state(|| "no graph yet — start a swarm".to_string());

    {
        let last = last.clone();
        let status = status.clone();
        let job_id = job_id.clone();
        use_effect_with((), move |_| {
            status.set("connecting...".into());
            let url = format!("ws://{}/ws", location_host());
            if let Ok(ws) = web_sys::WebSocket::new(&url) {
                let cb_last = last.clone();
                let cb_job_id = job_id.clone();
                let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                    if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                        let s: String = text.into();
                        if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                            match ev {
                                ServerEvent::MemoryFingerprint { job_id: j, graph_fp, influence_fp, nodes, edges } => {
                                    cb_last.set(Some(MemoryFingerprint { graph_fp, influence_fp, nodes, edges }));
                                    // Remember the most recent
                                    // job id so the user can
                                    // fetch its full graph.
                                    cb_job_id.set(Some(j));
                                }
                                _ => {}
                            }
                        }
                    }
                }) as Box<dyn FnMut(_)>);
                let cb_status = status.clone();
                let onopen = Closure::wrap(Box::new(move |_: web_sys::MessageEvent| {
                    cb_status.set("listening".into());
                }) as Box<dyn FnMut(_)>);
                ws.set_onmessage(Some(onmessage.as_ref().unchecked_ref()));
                ws.set_onopen(Some(onopen.as_ref().unchecked_ref()));
                onmessage.forget();
                onopen.forget();
            } else {
                status.set("ws open failed".into());
            }
            || ()
        });
    }

    let on_refresh = {
        let job_id = job_id.clone();
        let graph = graph.clone();
        let graph_status = graph_status.clone();
        Callback::from(move |_: MouseEvent| {
            if let Some(j) = (*job_id).clone() {
                let graph = graph.clone();
                let graph_status = graph_status.clone();
                graph_status.set("fetching...".into());
                wasm_bindgen_futures::spawn_local(async move {
                    match fetch_graph(&j).await {
                        Ok(g) => {
                            graph_status.set(format!(
                                "{} nodes, {} edges",
                                g.nodes.len(),
                                g.edges.len()
                            ));
                            graph.set(Some(g));
                        }
                        Err(e) => graph_status.set(format!("err: {e}")),
                    }
                });
            } else {
                graph_status.set("no job id yet — wait for a swarm event".into());
            }
        })
    };

    html! {
        <div>
            <div class="panel">
                <h2>{ "Memory graph — fingerprint" }</h2>
                <p style="color: #888; font-size: 12px;">{ "Cheap per-round update. Full graph render below." }</p>
                <div class="status">
                    <span class="badge">{ (*status).clone() }</span>
                </div>
                { if let Some(fp) = &*last {
                    html!{
                        <table>
                            <tbody>
                                <tr><th>{"graph fingerprint"}</th><td><code>{ format!("0x{:016x}", fp.graph_fp) }</code></td></tr>
                                <tr><th>{"influence fingerprint"}</th><td><code>{ format!("0x{:016x}", fp.influence_fp) }</code></td></tr>
                                <tr><th>{"nodes"}</th><td>{ fp.nodes }</td></tr>
                                <tr><th>{"edges"}</th><td>{ fp.edges }</td></tr>
                            </tbody>
                        </table>
                    }
                } else {
                    html!{ <p style="color: #888;">{ "no events yet — start a swarm run" }</p> }
                } }
            </div>
            <div class="panel">
                <h2>{ "Memory graph — force-directed render" }</h2>
                <p style="color: #888; font-size: 12px;">{ "Fetches /api/swarm/:id/graph (Barycentre relaxation, 200 iterations)." }</p>
                <div style="display: flex; gap: 12px; align-items: center;">
                    <button onclick={on_refresh}>{ "Refresh graph" }</button>
                    <span class="badge">{ (*graph_status).clone() }</span>
                    { if let Some(j) = (*job_id).clone() {
                        html!{ <span style="color:#888; font-size:12px;">{ format!("job: {j}") }</span> }
                    } else { html!{} } }
                </div>
                { if let Some(snap) = (*graph).clone() {
                    if snap.nodes.is_empty() {
                        html!{ <p style="color:#888;">{ "graph is empty" }</p> }
                    } else {
                        html!{ <ForceDirectedGraph snapshot={snap} /> }
                    }
                } else {
                    html!{ <p style="color:#888;">{ "click Refresh to load the full graph" }</p> }
                } }
            </div>
        </div>
    }
}

#[derive(Properties, Clone, PartialEq)]
pub struct GraphProps {
    /// The graph to lay out and render.
    pub snapshot: GraphSnapshot,
}

/// Fruchterman-Reingold simplified layout for a directed
/// graph. Places nodes on a circle, then for `K_ITER`
/// iterations pulls each node toward the barycentre of its
/// neighbours and pushes it away from every other node
/// (1/dist² repulsion). Clamps to a `W × H` box. Renders as
/// SVG: nodes coloured by `kind`, edges coloured by `kind`.
#[function_component(ForceDirectedGraph)]
pub fn force_directed_graph(props: &GraphProps) -> Html {
    let GraphProps { snapshot } = props;
    // Build the adjacency list (undirected — repulsion &
    // attraction ignore direction).
    let n = snapshot.nodes.len();
    let mut pos: Vec<(f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let theta = (i as f64) * 2.0 * std::f64::consts::PI / (n as f64).max(1.0);
        pos.push((W / 2.0 + RADIUS * theta.cos(), H / 2.0 + RADIUS * theta.sin()));
    }
    // Map serial id -> index in `pos` for fast edge lookups.
    let mut id_to_idx: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for (i, node) in snapshot.nodes.iter().enumerate() {
        id_to_idx.insert(node.id, i);
    }
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &snapshot.edges {
        if let (Some(&a), Some(&b)) = (id_to_idx.get(&e.from), id_to_idx.get(&e.to)) {
            if !neighbours[a].contains(&b) {
                neighbours[a].push(b);
            }
            if !neighbours[b].contains(&a) {
                neighbours[b].push(a);
            }
        }
    }
    // 200 iterations of barycentre attraction + 1/dist²
    // repulsion.
    for _ in 0..K_ITER {
        let mut delta: Vec<(f64, f64)> = vec![(0.0, 0.0); n];
        // Attraction toward mean of neighbours.
        for u in 0..n {
            if neighbours[u].is_empty() {
                continue;
            }
            let mut sx = 0.0;
            let mut sy = 0.0;
            for &v in &neighbours[u] {
                sx += pos[v].0;
                sy += pos[v].1;
            }
            let cx = sx / neighbours[u].len() as f64;
            let cy = sy / neighbours[u].len() as f64;
            delta[u].0 += (cx - pos[u].0) * 0.1;
            delta[u].1 += (cy - pos[u].1) * 0.1;
        }
        // Repulsion between every pair.
        for u in 0..n {
            for v in 0..n {
                if u == v {
                    continue;
                }
                let dx = pos[u].0 - pos[v].0;
                let dy = pos[u].1 - pos[v].1;
                let d2 = (dx * dx + dy * dy).max(1.0);
                delta[u].0 += dx / d2 * 50.0;
                delta[u].1 += dy / d2 * 50.0;
            }
        }
        for u in 0..n {
            let (dx, dy) = delta[u];
            let mag = (dx * dx + dy * dy).sqrt().max(1e-6);
            let step = STEP.min(mag);
            pos[u].0 = (pos[u].0 + dx / mag * step).clamp(20.0, W - 20.0);
            pos[u].1 = (pos[u].1 + dy / mag * step).clamp(20.0, H - 20.0);
        }
    }
    // Render.
    let node_circles = snapshot.nodes.iter().enumerate().map(|(i, node)| {
        let (x, y) = pos[i];
        let colour = match node.kind.as_str() {
            "tool" => "#a3be8c",
            "pathogen" => "#bf616a",
            _ => "#88c0d0",
        };
        let r = if node.quarantined { 9.0 } else { 6.0 };
        html!{
            <g>
                <circle cx={x.to_string()} cy={y.to_string()} r={r.to_string()} fill={colour} stroke="#2a2f3a" stroke-width="1" />
                <text x={(x + 10.0).to_string()} y={y.to_string()} fill="#e6e6e6" font-size="9">{ node.label.clone() }</text>
            </g>
        }
    });
    let edge_lines = snapshot.edges.iter().filter_map(|e| {
        let a = id_to_idx.get(&e.from)?;
        let b = id_to_idx.get(&e.to)?;
        let (x1, y1) = pos[*a];
        let (x2, y2) = pos[*b];
        let colour = match e.kind.as_str() {
            "ancestor" => "#5e81ac",
            "similar" => "#b48ead",
            "repurposed" => "#a3be8c",
            "influences" => "#ebcb8b",
            _ => "#4c566a",
        };
        Some(html!{
            <line x1={x1.to_string()} y1={y1.to_string()} x2={x2.to_string()} y2={y2.to_string()} stroke={colour} stroke-width="1.5" opacity="0.7" />
        })
    });
    html!{
        <svg viewBox={format!("0 0 {W} {H}")} width={W.to_string()} height={H.to_string()} style="background:#11141a; border-radius:4px;">
            { for edge_lines }
            { for node_circles }
        </svg>
    }
}
