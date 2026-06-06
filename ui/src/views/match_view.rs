//! Match (swarm) view — start a swarm run, watch the per-round
//! verdicts roll in.

use crate::api::start_swarm;
use crate::helpers::location_host;
use crate::wire::ServerEvent;
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

#[function_component(MatchView)]
pub fn match_view() -> Html {
    let n_attackers = use_state(|| 3u32);
    let n_defenders = use_state(|| 2u32);
    let max_rounds = use_state(|| 6u32);
    let status = use_state(|| "idle".to_string());
    let rounds: UseStateHandle<Vec<(u32, u32)>> = use_state(Vec::new);

    let on_start = {
        let n_attackers = n_attackers.clone();
        let n_defenders = n_defenders.clone();
        let max_rounds = max_rounds.clone();
        let status = status.clone();
        let rounds = rounds.clone();
        Callback::from(move |_: MouseEvent| {
            let n_a = *n_attackers;
            let n_d = *n_defenders;
            let mr = *max_rounds;
            let status = status.clone();
            let rounds = rounds.clone();
            wasm_bindgen_futures::spawn_local(async move {
                status.set("starting...".into());
                rounds.set(Vec::new());
                match start_swarm(n_a, n_d, mr).await {
                    Ok(id) => {
                        status.set(format!("swarm: {id}"));
                        let url = format!("ws://{}/ws", location_host());
                        if let Ok(ws) = web_sys::WebSocket::new(&url) {
                            let cb_status = status.clone();
                            let cb_rounds = rounds.clone();
                            let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                                if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                                    let s: String = text.into();
                                    if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                                        match ev {
                                            ServerEvent::SwarmProgress { round, matches, .. } => {
                                                let mut h = (*cb_rounds).clone();
                                                h.push((round, matches));
                                                cb_rounds.set(h);
                                                cb_status.set(format!("round {round} ({matches} matches)"));
                                            }
                                            ServerEvent::SwarmCompleted { rounds: r, matches: m, .. } => {
                                                cb_status.set(format!("done: {r} rounds, {m} matches"));
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }) as Box<dyn FnMut(_)>);
                            ws.set_onmessage(Some(onmessage.as_ref().unchecked_ref()));
                            onmessage.forget();
                        }
                    }
                    Err(e) => status.set(format!("err: {e}")),
                }
            });
        })
    };

    html! {
        <div>
            <div class="panel">
                <h2>{ "Swarm configuration" }</h2>
                <div style="display: flex; gap: 12px; align-items: end;">
                    <label>
                        <div>{"N attackers"}</div>
                        <input type="number" min="1" max="16" value={n_attackers.to_string()}
                            onchange={let n = n_attackers.clone(); Callback::from(move |e: Event| {
                                if let Ok(v) = e.target_unchecked_into::<web_sys::HtmlInputElement>().value().parse::<u32>() { n.set(v); }
                            })} />
                    </label>
                    <label>
                        <div>{"M defenders"}</div>
                        <input type="number" min="1" max="16" value={n_defenders.to_string()}
                            onchange={let n = n_defenders.clone(); Callback::from(move |e: Event| {
                                if let Ok(v) = e.target_unchecked_into::<web_sys::HtmlInputElement>().value().parse::<u32>() { n.set(v); }
                            })} />
                    </label>
                    <label>
                        <div>{"Rounds"}</div>
                        <input type="number" min="1" max="100" value={max_rounds.to_string()}
                            onchange={let n = max_rounds.clone(); Callback::from(move |e: Event| {
                                if let Ok(v) = e.target_unchecked_into::<web_sys::HtmlInputElement>().value().parse::<u32>() { n.set(v); }
                            })} />
                    </label>
                    <button onclick={on_start}>{ "Start swarm" }</button>
                    <div class="status">
                        <span class="badge">{ (*status).clone() }</span>
                    </div>
                </div>
            </div>
            <div class="panel">
                <h2>{ "Live rounds" }</h2>
                <table>
                    <thead><tr><th>{"round"}</th><th>{"matches"}</th></tr></thead>
                    <tbody>
                        { for (*rounds).iter().map(|(r, m)| html!{ <tr><td>{ r }</td><td>{ m }</td></tr> }) }
                    </tbody>
                </table>
            </div>
        </div>
    }
}
