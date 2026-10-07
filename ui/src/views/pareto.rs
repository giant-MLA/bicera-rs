//! Pareto view — top-K pathogens by NSGA-II Pareto rank in
//! (mean_fitness, mean_novelty) space.
//!
//! Reads `job_id` from a `MemoryFingerprint` event (so the
//! user just has to start a swarm and wait) and offers a
//! button to fetch
//! `GET /api/swarm/:id/pareto?k=N`. The scatter is a tiny
//! inline SVG (one circle per pathogen, axes labelled).

use crate::api::{fetch_pareto, ParetoEntry};
use crate::helpers::location_host;
use crate::wire::ServerEvent;
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

const W: f64 = 480.0;
const H: f64 = 360.0;
const PAD: f64 = 40.0;

#[function_component(ParetoView)]
pub fn pareto_view() -> Html {
    let job_id = use_state(|| None::<String>);
    let k = use_state(|| 10usize);
    let entries: UseStateHandle<Vec<ParetoEntry>> = use_state(Vec::new);
    let status = use_state(|| "no job id yet — start a swarm".to_string());
    let ws_status = use_state(|| "connecting...".to_string());

    {
        let job_id = job_id.clone();
        let ws_status = ws_status.clone();
        use_effect_with((), move |_| {
            let url = format!("ws://{}/ws", location_host());
            if let Ok(ws) = web_sys::WebSocket::new(&url) {
                let cb_job = job_id.clone();
                let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                    if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                        let s: String = text.into();
                        if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                            if let ServerEvent::MemoryFingerprint { job_id: j, .. } = ev {
                                cb_job.set(Some(j));
                            }
                        }
                    }
                }) as Box<dyn FnMut(_)>);
                let cb_status = ws_status.clone();
                let onopen = Closure::wrap(Box::new(move |_: web_sys::MessageEvent| {
                    cb_status.set("listening".into());
                }) as Box<dyn FnMut(_)>);
                ws.set_onmessage(Some(onmessage.as_ref().unchecked_ref()));
                ws.set_onopen(Some(onopen.as_ref().unchecked_ref()));
                onmessage.forget();
                onopen.forget();
            } else {
                ws_status.set("ws open failed".into());
            }
            || ()
        });
    }

    let on_k_change = {
        let k = k.clone();
        Callback::from(move |e: Event| {
            if let Ok(n) = e
                .target_unchecked_into::<web_sys::HtmlInputElement>()
                .value()
                .parse::<usize>()
            {
                if n >= 1 && n <= 1000 {
                    k.set(n);
                }
            }
        })
    };

    let on_refresh = {
        let job_id = job_id.clone();
        let k = k.clone();
        let entries = entries.clone();
        let status = status.clone();
        Callback::from(move |_: MouseEvent| {
            if let Some(j) = (*job_id).clone() {
                let kk = *k;
                let entries = entries.clone();
                let status = status.clone();
                status.set("fetching...".into());
                wasm_bindgen_futures::spawn_local(async move {
                    match fetch_pareto(&j, kk).await {
                        Ok(s) => {
                            status.set(format!("{} pathogens on the front", s.entries.len()));
                            entries.set(s.entries);
                        }
                        Err(e) => status.set(format!("err: {e}")),
                    }
                });
            } else {
                status.set("no job id yet — wait for a swarm event".into());
            }
        })
    };

    let pts: Vec<ParetoEntry> = (*entries).clone();
    let n = pts.len();

    // Compute axis bounds. We allow fitness/novelty to be
    // negative; clamp to a min box so a single-point front
    // still draws.
    let (xmin, xmax) = pts
        .iter()
        .map(|p| p.mean_fitness)
        .fold((0.0_f64, 0.0_f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let (ymin, ymax) = pts
        .iter()
        .map(|p| p.mean_novelty)
        .fold((0.0_f64, 0.0_f64), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let (xmin, xmax) = if (xmax - xmin).abs() < 1e-6 {
        (xmin - 0.5, xmax + 0.5)
    } else {
        (xmin, xmax)
    };
    let (ymin, ymax) = if (ymax - ymin).abs() < 1e-6 {
        (ymin - 0.5, ymax + 0.5)
    } else {
        (ymin, ymax)
    };
    let xspan = (xmax - xmin).max(1e-6);
    let yspan = (ymax - ymin).max(1e-6);
    let to_x = |v: f64| PAD + (v - xmin) / xspan * (W - 2.0 * PAD);
    let to_y = |v: f64| H - PAD - (v - ymin) / yspan * (H - 2.0 * PAD);

    let dots = pts.iter().enumerate().map(|(i, p)| {
        let x = to_x(p.mean_fitness);
        let y = to_y(p.mean_novelty);
        let colour = match i % 3 {
            0 => "#a3be8c",
            1 => "#ebcb8b",
            _ => "#88c0d0",
        };
        html!{
            <g>
                <circle cx={x.to_string()} cy={y.to_string()} r="5" fill={colour} stroke="#2a2f3a" stroke-width="1" />
                <text x={(x + 8.0).to_string()} y={y.to_string()} fill="#e6e6e6" font-size="10">
                    { format!("#{} (f={:.2}, n={:.2})", p.agent_id, p.mean_fitness, p.mean_novelty) }
                </text>
            </g>
        }
    });

    html! {
        <div>
            <div class="panel">
                <h2>{ "Pareto front" }</h2>
                <p style="color: #888; font-size: 12px;">
                    { "Top-K pathogens by NSGA-II rank in (mean fitness, mean novelty) space." }
                </p>
                <div class="status">
                    <span class="badge">{ (*ws_status).clone() }</span>
                    { if let Some(j) = (*job_id).clone() {
                        html!{ <span style="color:#888; font-size:12px;">{ format!("job: {j}") }</span> }
                    } else { html!{} } }
                </div>
                <div style="display: flex; gap: 12px; align-items: end; margin-top: 8px;">
                    <label>
                        <div>{"k"}</div>
                        <input type="number" min="1" max="1000" value={k.to_string()} onchange={on_k_change} />
                    </label>
                    <button onclick={on_refresh}>{ "Refresh" }</button>
                    <span class="badge">{ (*status).clone() }</span>
                </div>
            </div>
            <div class="panel">
                <h2>{ "Scatter" }</h2>
                { if n == 0 {
                    html!{ <p style="color:#888;">{ "no Pareto data yet — start a swarm run, then Refresh." }</p> }
                } else {
                    html!{
                        <svg viewBox={format!("0 0 {W} {H}")} width={W.to_string()} height={H.to_string()} style="background:#11141a; border-radius:4px;">
                            <line x1={PAD.to_string()} y1={(H - PAD).to_string()}
                                  x2={(W - PAD).to_string()} y2={(H - PAD).to_string()}
                                  stroke="#4c566a" stroke-width="1" />
                            <line x1={PAD.to_string()} y1={PAD.to_string()}
                                  x2={PAD.to_string()} y2={(H - PAD).to_string()}
                                  stroke="#4c566a" stroke-width="1" />
                            <text x={(W / 2.0).to_string()} y={(H - 8.0).to_string()}
                                  fill="#88c0d0" font-size="11" text-anchor="middle">
                                { format!("mean fitness  [{:.2}..{:.2}]", xmin, xmax) }
                            </text>
                            <text x={(PAD - 4.0).to_string()} y={(H / 2.0).to_string()}
                                  fill="#88c0d0" font-size="11" text-anchor="end"
                                  transform={format!("rotate(-90 {} {})", PAD - 4.0, H / 2.0)}>
                                { format!("mean novelty  [{:.2}..{:.2}]", ymin, ymax) }
                            </text>
                            { for dots }
                        </svg>
                    }
                } }
            </div>
        </div>
    }
}
