//! Leaderboard view — sortable table of per-agent stats from
//! the running swarm job.
//!
//! Subscribes to the WebSocket hub and accumulates
//! `LeaderboardUpdate` events. The latest event wins, so
//! re-running a swarm replaces the table. Click a column
//! header to sort (ascending ↔ descending).

use crate::helpers::location_host;
use crate::wire::{LeaderboardEntry, ServerEvent};
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SortKey {
    Id,
    Role,
    Rounds,
    Evasions,
    Quarantines,
    ToolsMinted,
    MeanFitness,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dir {
    Asc,
    Desc,
}

#[function_component(Leaderboard)]
pub fn leaderboard() -> Html {
    let entries = use_state(Vec::<LeaderboardEntry>::new);
    let status = use_state(|| "connecting...".to_string());
    let sort_key = use_state(|| SortKey::MeanFitness);
    let sort_dir = use_state(|| Dir::Desc);

    {
        let entries = entries.clone();
        let status = status.clone();
        use_effect_with((), move |_| {
            let url = format!("ws://{}/ws", location_host());
            if let Ok(ws) = web_sys::WebSocket::new(&url) {
                let cb_entries = entries.clone();
                let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                    if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                        let s: String = text.into();
                        if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                            if let ServerEvent::LeaderboardUpdate { entries: e, .. } = ev {
                                cb_entries.set(e);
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

    let on_sort = |k: SortKey| {
        let sort_key = sort_key.clone();
        let sort_dir = sort_dir.clone();
        Callback::from(move |_: MouseEvent| {
            if *sort_key == k {
                sort_dir.set(match *sort_dir {
                    Dir::Asc => Dir::Desc,
                    Dir::Desc => Dir::Asc,
                });
            } else {
                sort_key.set(k);
                sort_dir.set(Dir::Desc);
            }
        })
    };

    let mut sorted: Vec<LeaderboardEntry> = (*entries).clone();
    sorted.sort_by(|a, b| {
        let ord = match *sort_key {
            SortKey::Id => a.id.cmp(&b.id),
            SortKey::Role => a.role.cmp(&b.role),
            SortKey::Rounds => a.rounds_played.cmp(&b.rounds_played),
            SortKey::Evasions => a.evasions.cmp(&b.evasions),
            SortKey::Quarantines => a.quarantines.cmp(&b.quarantines),
            SortKey::ToolsMinted => a.tools_minted.cmp(&b.tools_minted),
            SortKey::MeanFitness => a.mean_fitness.partial_cmp(&b.mean_fitness).unwrap_or(std::cmp::Ordering::Equal),
        };
        match *sort_dir {
            Dir::Asc => ord,
            Dir::Desc => ord.reverse(),
        }
    });

    let indicator = |k: SortKey| -> &str {
        if *sort_key == k {
            match *sort_dir {
                Dir::Asc => " ↑",
                Dir::Desc => " ↓",
            }
        } else {
            ""
        }
    };

    html! {
        <div class="panel">
            <h2>{ "Leaderboard" }</h2>
            <p style="color: #888; font-size: 12px;">{ "Live per-agent stats from the running swarm. Click a column to sort." }</p>
            <div class="status">
                <span class="badge">{ (*status).clone() }</span>
            </div>
            { if sorted.is_empty() {
                html!{ <p style="color:#888;">{ "no leaderboard events yet — start a swarm run" }</p> }
            } else {
                html!{
                    <table>
                        <thead>
                            <tr>
                                <th onclick={on_sort(SortKey::Id)} style="cursor: pointer;">{ format!("id{}", indicator(SortKey::Id)) }</th>
                                <th onclick={on_sort(SortKey::Role)} style="cursor: pointer;">{ format!("role{}", indicator(SortKey::Role)) }</th>
                                <th onclick={on_sort(SortKey::Rounds)} style="cursor: pointer;">{ format!("rounds{}", indicator(SortKey::Rounds)) }</th>
                                <th onclick={on_sort(SortKey::Evasions)} style="cursor: pointer;">{ format!("evasions{}", indicator(SortKey::Evasions)) }</th>
                                <th onclick={on_sort(SortKey::Quarantines)} style="cursor: pointer;">{ format!("quarantines{}", indicator(SortKey::Quarantines)) }</th>
                                <th onclick={on_sort(SortKey::ToolsMinted)} style="cursor: pointer;">{ format!("tools{}", indicator(SortKey::ToolsMinted)) }</th>
                                <th onclick={on_sort(SortKey::MeanFitness)} style="cursor: pointer;">{ format!("mean fitness{}", indicator(SortKey::MeanFitness)) }</th>
                            </tr>
                        </thead>
                        <tbody>
                            { for sorted.iter().map(|e| html!{
                                <tr>
                                    <td>{ e.id }</td>
                                    <td>{ e.role.clone() }</td>
                                    <td>{ e.rounds_played }</td>
                                    <td>{ e.evasions }</td>
                                    <td>{ e.quarantines }</td>
                                    <td>{ e.tools_minted }</td>
                                    <td>{ format!("{:.3}", e.mean_fitness) }</td>
                                </tr>
                            }) }
                        </tbody>
                    </table>
                }
            } }
        </div>
    }
}
