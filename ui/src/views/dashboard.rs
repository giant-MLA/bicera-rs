//! Dashboard view — start a training job, watch the live
//! loss / return curve.
//!
//! The WebSocket subscription boilerplate is inlined for
//! clarity (and to match the rest of the views). All three
//! views duplicate this pattern; a future refactor could
//! extract it into a `use_ws_job` hook.

use crate::api::start_train;
use crate::helpers::location_host;
use crate::wire::ServerEvent;
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

#[function_component(Dashboard)]
pub fn dashboard() -> Html {
    let role = use_state(|| "attacker".to_string());
    let episodes = use_state(|| 5usize);
    let job_id = use_state(|| None::<String>);
    let status = use_state(|| "idle".to_string());
    let history: UseStateHandle<Vec<(f64, f64)>> = use_state(Vec::new);

    let on_role_change = {
        let role = role.clone();
        Callback::from(move |e: Event| {
            let v = e.target_unchecked_into::<web_sys::HtmlInputElement>().value();
            role.set(v);
        })
    };
    let on_episodes_change = {
        let episodes = episodes.clone();
        Callback::from(move |e: Event| {
            let v = e.target_unchecked_into::<web_sys::HtmlInputElement>().value();
            if let Ok(n) = v.parse::<usize>() {
                episodes.set(n);
            }
        })
    };
    let on_start = {
        let role = role.clone();
        let episodes = episodes.clone();
        let job_id = job_id.clone();
        let status = status.clone();
        let history = history.clone();
        Callback::from(move |_: MouseEvent| {
            let role = (*role).clone();
            let episodes = *episodes;
            let job_id = job_id.clone();
            let status = status.clone();
            let history = history.clone();
            wasm_bindgen_futures::spawn_local(async move {
                status.set("starting...".into());
                history.set(Vec::new());
                match start_train(&role, episodes).await {
                    Ok(id) => {
                        job_id.set(Some(id.clone()));
                        status.set(format!("training: {id}"));
                        let url = format!("ws://{}/ws", location_host());
                        match web_sys::WebSocket::new(&url) {
                            Ok(ws) => {
                                let cb_job = job_id.clone();
                                let cb_status = status.clone();
                                let cb_history = history.clone();
                                let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                                    if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                                        let s: String = text.into();
                                        if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                                            match ev {
                                                ServerEvent::TrainingProgress { job_id: j, episode, mean_return, mean_policy_loss, mean_value_loss, .. } => {
                                                    if Some(&j) == cb_job.as_ref() {
                                                        let mut h = (*cb_history).clone();
                                                        h.push((mean_return, mean_policy_loss + mean_value_loss));
                                                        cb_history.set(h);
                                                        cb_status.set(format!("episode {episode}: r={mean_return:.3}"));
                                                    }
                                                }
                                                ServerEvent::TrainingCompleted { job_id: j, checkpoint_path, rollouts } => {
                                                    if Some(&j) == cb_job.as_ref() {
                                                        cb_status.set(format!("done ({rollouts} rollouts) → {checkpoint_path}"));
                                                    }
                                                }
                                                ServerEvent::TrainingFailed { job_id: j, error } => {
                                                    if Some(&j) == cb_job.as_ref() {
                                                        cb_status.set(format!("FAILED: {error}"));
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }) as Box<dyn FnMut(_)>);
                                ws.set_onmessage(Some(onmessage.as_ref().unchecked_ref()));
                                onmessage.forget();
                            }
                            Err(e) => {
                                status.set(format!("ws open failed: {:?}", e));
                            }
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
                <h2>{ "Training" }</h2>
                <div style="display: flex; gap: 12px; align-items: end;">
                    <label>
                        <div>{"Role"}</div>
                        <select onchange={on_role_change} value={(*role).clone()}>
                            <option value="attacker">{"attacker"}</option>
                            <option value="defender">{"defender"}</option>
                        </select>
                    </label>
                    <label>
                        <div>{"Episodes"}</div>
                        <input type="number" min="1" max="1000" value={(*episodes).to_string()} onchange={on_episodes_change} />
                    </label>
                    <button onclick={on_start}>{ "Start training" }</button>
                    <div class="status">
                        <span class="badge">{ (*status).clone() }</span>
                    </div>
                </div>
            </div>
            <div class="panel">
                <h2>{ "Live curve" }</h2>
                <p style="color: #888; font-size: 12px;">{ "x: episode, y: mean return (blue) / mean loss (orange)" }</p>
                <crate::charts::LineChart series={(*history).clone()} />
            </div>
        </div>
    }
}
