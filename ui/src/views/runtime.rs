//! Runtime view — `GET /api/runtime/status`.
//!
//! Shows the operator which backend the auto-detector picked
//! (one of `gvisor` / `firecracker` / `containerd`, or the
//! `NoopBackend` of that kind), the active network / storage /
//! audit-log policy, and whether the config satisfies the
//! safety floor in `SAFETY.md`. The "Refresh" button re-fetches
//! the endpoint on demand.
//!
//! **v0.2**: also surfaces the per-job runtime-pool state
//! from `GET /api/swarm/:id/runtime-plan` — the pool's
//! concurrency cap, the derived `ResourceBudget`, the
//! most recent `PoolStats`, and the cumulative counts.
//! The panel auto-fetches once a `MemoryFingerprint`
//! event lands (which means a swarm is running) and
//! re-fetches on every `SwarmProgress` event so the
//! counters stay live.

use crate::api::{fetch_host_status, fetch_runtime_plan, fetch_runtime_status, HostStatusResponse, RuntimePlanResponse};
use crate::helpers::location_host;
use crate::wire::ServerEvent;
use wasm_bindgen::{closure::Closure, JsCast};
use yew::prelude::*;

#[function_component(RuntimeView)]
pub fn runtime_view() -> Html {
    let status = use_state(|| RuntimeViewStatus::Loading);
    let job_id = use_state(|| None::<String>);
    let pool = use_state(|| PoolViewStatus::Idle);
    let host = use_state(|| HostViewStatus::Loading);

    // Re-fetch on mount; the Runtime view is the
    // canonical "is the host set up?" check, so we
    // don't want a stale value lingering from a
    // previous visit.
    {
        let status = status.clone();
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                match fetch_runtime_status().await {
                    Ok(s) => status.set(RuntimeViewStatus::Loaded(s)),
                    Err(e) => status.set(RuntimeViewStatus::Error(e)),
                }
            });
            || ()
        });
    }

    // v0.2.1: fetch the host-detection payload
    // (`/api/host/status`) once on mount. The
    // host info is computed at server startup and
    // doesn't change during the server's
    // lifetime, so a single fetch is enough.
    {
        let host = host.clone();
        use_effect_with((), move |_| {
            wasm_bindgen_futures::spawn_local(async move {
                match fetch_host_status().await {
                    Ok(h) => host.set(HostViewStatus::Loaded(h)),
                    Err(e) => host.set(HostViewStatus::Error(e)),
                }
            });
            || ()
        });
    }

    // Keep the most recent job id in scope (for cross-
    // linking with the swarm view) and re-fetch the
    // pool state on every `SwarmProgress` event so the
    // counters stay live as the swarm runs.
    {
        let job_id = job_id.clone();
        let pool = pool.clone();
        use_effect_with((), move |_| {
            let url = format!("ws://{}/ws", location_host());
            if let Ok(ws) = web_sys::WebSocket::new(&url) {
                let cb_job = job_id.clone();
                let cb_pool = pool.clone();
                let onmessage = Closure::wrap(Box::new(move |e: web_sys::MessageEvent| {
                    if let Ok(text) = e.data().dyn_into::<js_sys::JsString>() {
                        let s: String = text.into();
                        if let Ok(ev) = serde_json::from_str::<ServerEvent>(&s) {
                            match ev {
                                ServerEvent::MemoryFingerprint { job_id: j, .. } => {
                                    cb_job.set(Some(j.clone()));
                                    // First-time fetch:
                                    // spawn a fresh
                                    // async task for the
                                    // pool endpoint.
                                    let cb_pool = cb_pool.clone();
                                    let j2 = j.clone();
                                    wasm_bindgen_futures::spawn_local(async move {
                                        cb_pool.set(PoolViewStatus::Loading);
                                        match fetch_runtime_plan(&j2).await {
                                            Ok(p) => cb_pool.set(PoolViewStatus::Loaded(p)),
                                            Err(e) => cb_pool.set(PoolViewStatus::Error(e)),
                                        }
                                    });
                                }
                                ServerEvent::SwarmProgress { job_id: j, .. } => {
                                    // Re-fetch on every
                                    // progress event so
                                    // the pool counters
                                    // tick. The server
                                    // refreshes them
                                    // after every round.
                                    let cb_pool = cb_pool.clone();
                                    let j2 = j.clone();
                                    wasm_bindgen_futures::spawn_local(async move {
                                        match fetch_runtime_plan(&j2).await {
                                            Ok(p) => cb_pool.set(PoolViewStatus::Loaded(p)),
                                            Err(e) => cb_pool.set(PoolViewStatus::Error(e)),
                                        }
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                }) as Box<dyn FnMut(_)>);
                ws.set_onmessage(Some(onmessage.as_ref().unchecked_ref()));
                onmessage.forget();
            }
            || ()
        });
    }

    let on_refresh = {
        let status = status.clone();
        Callback::from(move |_: MouseEvent| {
            let status = status.clone();
            status.set(RuntimeViewStatus::Loading);
            wasm_bindgen_futures::spawn_local(async move {
                match fetch_runtime_status().await {
                    Ok(s) => status.set(RuntimeViewStatus::Loaded(s)),
                    Err(e) => status.set(RuntimeViewStatus::Error(e)),
                }
            });
        })
    };

    html! {
        <div>
            <div class="panel">
                <h2>{ "Runtime sandbox" }</h2>
                <p style="color: #888; font-size: 12px;">
                    { "Active policy + auto-detected backend. Hit the server's " }
                    <code>{ "GET /api/runtime/status" }</code>
                    { "." }
                </p>
                <div style="display: flex; gap: 12px; align-items: center;">
                    <button onclick={on_refresh}>{ "Refresh" }</button>
                    { if let Some(j) = (*job_id).clone() {
                        html!{ <span style="color:#888; font-size:12px;">{ format!("last job: {j}") }</span> }
                    } else { html!{} } }
                </div>
            </div>
            <div class="panel">
                <h2>{ "Status" }</h2>
                { match &*status {
                    RuntimeViewStatus::Loading => html!{
                        <p style="color:#888;">{ "loading..." }</p>
                    },
                    RuntimeViewStatus::Error(e) => html!{
                        <p style="color:#bf616a;">{ format!("err: {e}") }</p>
                    },
                    RuntimeViewStatus::Loaded(s) => html!{
                        <table>
                            <tbody>
                                <tr>
                                    <th>{ "detected backend" }</th>
                                    <td>
                                        <code>{ s.detected_backend.clone() }</code>
                                        { " (" }
                                        <code>{ s.detected_backend_kind.clone() }</code>
                                        { ")" }
                                    </td>
                                </tr>
                                <tr>
                                    <th>{ "network policy" }</th>
                                    <td><code>{ s.network.clone() }</code></td>
                                </tr>
                                <tr>
                                    <th>{ "storage policy" }</th>
                                    <td><code>{ s.storage.clone() }</code></td>
                                </tr>
                                <tr>
                                    <th>{ "audit log" }</th>
                                    <td>
                                        { if s.audit_log {
                                            html!{ <span class="badge ok">{ "mandatory" }</span> }
                                        } else {
                                            html!{ <span class="badge err">{ "off" }</span> }
                                        } }
                                    </td>
                                </tr>
                                <tr>
                                    <th>{ "meets safety floor" }</th>
                                    <td>
                                        { if s.meets_safety_floor {
                                            html!{ <span class="badge ok">{ "yes" }</span> }
                                        } else {
                                            html!{ <span class="badge err">{ "no" }</span> }
                                        } }
                                    </td>
                                </tr>
                                <tr>
                                    <th>{ "audit log dir" }</th>
                                    <td><code>{ s.audit_log_dir.clone() }</code></td>
                                </tr>
                                <tr>
                                    <th>{ "cpu cap" }</th>
                                    <td><code>{ format!("{} millicores", s.cpu_millicores) }</code></td>
                                </tr>
                                <tr>
                                    <th>{ "mem cap" }</th>
                                    <td><code>{ format!("{} MB", s.memory_mb) }</code></td>
                                </tr>
                                <tr>
                                    <th>{ "wall cap" }</th>
                                    <td><code>{ format!("{} s", s.wall_clock_seconds) }</code></td>
                                </tr>
                            </tbody>
                        </table>
                    },
                } }
            </div>
            <div class="panel">
                <h2>{ "Runtime pool (v0.2)" }</h2>
                <p style="color: #888; font-size: 12px;">
                    { "v0.2: per-job concurrency cap, resource budget, and pool stats. Reads " }
                    <code>{ "GET /api/swarm/:id/runtime-plan" }</code>
                    { " on every SwarmProgress event." }
                </p>
                { render_pool_panel(&pool, &job_id) }
            </div>
            <div class="panel">
                <h2>{ "Host (v0.2.1)" }</h2>
                <p style="color: #888; font-size: 12px;">
                    { "Where the runtime is, what it can use, and the path the swarm would take. Reads " }
                    <code>{ "GET /api/host/status" }</code>
                    { " once at mount." }
                </p>
                { render_host_panel(&host) }
            </div>
        </div>
    }
}

fn render_pool_panel(
    pool: &PoolViewStatus,
    job_id: &UseStateHandle<Option<String>>,
) -> Html {
    if job_id.is_none() {
        return html!{
            <p style="color:#888;">{ "no swarm job yet — start one to see the pool state" }</p>
        };
    }
    match pool {
        PoolViewStatus::Idle => html!{
            <p style="color:#888;">{ "waiting for the first MemoryFingerprint event..." }</p>
        },
        PoolViewStatus::Loading => html!{
            <p style="color:#888;">{ "loading..." }</p>
        },
        PoolViewStatus::Error(e) => html!{
            <p style="color:#bf616a;">{ format!("err: {e}") }</p>
        },
        PoolViewStatus::Loaded(p) => render_pool_loaded(p),
    }
}

fn render_pool_loaded(p: &RuntimePlanResponse) -> Html {
    let enabled_badge = if p.runtime_enabled {
        html!{ <span class="badge ok">{ "enabled" }</span> }
    } else {
        html!{ <span class="badge err">{ "disabled" }</span> }
    };
    let cfg_rows = if let Some(cfg) = &p.runtime_config {
        html!{
            <>
                <tr>
                    <th>{ "max concurrent" }</th>
                    <td><code>{ cfg.max_concurrent }</code></td>
                </tr>
                <tr>
                    <th>{ "network" }</th>
                    <td><code>{ cfg.network.clone() }</code></td>
                </tr>
                <tr>
                    <th>{ "storage" }</th>
                    <td><code>{ cfg.storage.clone() }</code></td>
                </tr>
                <tr>
                    <th>{ "per-plan cpu cap" }</th>
                    <td><code>{ format!("{} millicores", cfg.cpu_millicores) }</code></td>
                </tr>
                <tr>
                    <th>{ "per-plan mem cap" }</th>
                    <td><code>{ format!("{} MB", cfg.memory_mb) }</code></td>
                </tr>
                <tr>
                    <th>{ "per-plan wall cap" }</th>
                    <td><code>{ format!("{} s", cfg.wall_clock_seconds) }</code></td>
                </tr>
            </>
        }
    } else {
        html!{ <tr><td colspan="2" style="color:#888;">{ "no runtime config (job pre-dates v0.2 state)" }</td></tr> }
    };
    let budget_rows = if let Some(b) = &p.budget {
        html!{
            <>
                <tr>
                    <th>{ "aggregate cpu" }</th>
                    <td><code>{ format!("{} millicores", b.cpu_millicores_total) }</code></td>
                </tr>
                <tr>
                    <th>{ "aggregate mem" }</th>
                    <td><code>{ format!("{} MB", b.memory_mb_total) }</code></td>
                </tr>
            </>
        }
    } else {
        html!{ <tr><td colspan="2" style="color:#888;">{ "—" }</td></tr> }
    };
    let last_row = match &p.last_pool_stats {
        Some(s) => html!{
            <tr>
                <td>
                    { s.plans_total } { " total / " }
                    { s.plans_ok } { " ok / " }
                    { s.plans_err } { " err · peak " }
                    { s.peak_concurrency }
                </td>
            </tr>
        },
        None => html!{
            <tr><td style="color:#888;">{ "no rounds completed yet" }</td></tr>
        },
    };
    let cum = &p.cumulative_pool_stats;
    html!{
        <table>
            <tbody>
                <tr>
                    <th>{ "runtime" }</th>
                    <td>{ enabled_badge }</td>
                </tr>
                <tr>
                    <th>{ "current round" }</th>
                    <td><code>{ p.current_round }</code></td>
                </tr>
                { cfg_rows }
                <tr><td colspan="2"><strong>{ "Resource budget" }</strong></td></tr>
                { budget_rows }
                <tr><td colspan="2"><strong>{ "Last round" }</strong></td></tr>
                { last_row }
                <tr>
                    <th>{ "cumulative" }</th>
                    <td>
                        { cum.plans_total } { " total / " }
                        { cum.plans_ok } { " ok / " }
                        { cum.plans_err } { " err · peak " }
                        { cum.peak_concurrency }
                    </td>
                </tr>
            </tbody>
        </table>
    }
}

enum RuntimeViewStatus {
    Loading,
    Error(String),
    Loaded(crate::api::RuntimeStatus),
}

enum PoolViewStatus {
    /// No swarm job yet — we haven't seen a
    /// `MemoryFingerprint` event.
    Idle,
    Loading,
    Error(String),
    Loaded(RuntimePlanResponse),
}

enum HostViewStatus {
    Loading,
    Error(String),
    Loaded(HostStatusResponse),
}

fn render_host_panel(host: &HostViewStatus) -> Html {
    match host {
        HostViewStatus::Loading => html!{
            <p style="color:#888;">{ "loading..." }</p>
        },
        HostViewStatus::Error(e) => html!{
            <p style="color:#bf616a;">{ format!("err: {e}") }</p>
        },
        HostViewStatus::Loaded(h) => {
            let kind_badge = match h.host.kind.as_str() {
                "native_linux" => html!{ <span class="badge ok">{ "native Linux" }</span> },
                "wsl2" => html!{ <span class="badge ok">{ "WSL2" }</span> },
                "no_virt_windows" => {
                    if h.concurrent_wsl_bridge {
                        html!{ <span class="badge ok">{ "Windows + wsl.exe bridge" }</span> }
                    } else {
                        html!{ <span class="badge err">{ "Windows (no Linux runtime)" }</span> }
                    }
                }
                _ => html!{ <code>{ h.host.kind.clone() }</code> },
            };
            let kvm_cell = match h.host.kvm.as_deref() {
                Some("available") => html!{ <span class="badge ok">{ "available" }</span> },
                Some("missing") => html!{ <span class="badge err">{ "missing" }</span> },
                Some(other) => html!{ <code>{ other }</code> },
                None => html!{ <span style="color:#888;">{ "n/a (Windows)" }</span> },
            };
            let wsl_cell = if h.host.wsl_available {
                html!{
                    <>
                        { "installed" }
                        { if let Some(d) = &h.host.wsl_default_distro {
                            html!{ <> { " · " } <code>{ d }</code> </> }
                        } else { html!{} } }
                    </>
                }
            } else {
                html!{ <span style="color:#888;">{ "not installed" }</span> }
            };
            let in_container = if h.host.in_container {
                html!{ <span class="badge err">{ "yes" }</span> }
            } else {
                html!{ <span style="color:#888;">{ "no" }</span> }
            };
            html!{
                <table>
                    <tbody>
                        <tr>
                            <th>{ "host kind" }</th>
                            <td>{ kind_badge }</td>
                        </tr>
                        <tr>
                            <th>{ "online CPUs" }</th>
                            <td><code>{ h.host.ncpu }</code></td>
                        </tr>
                        <tr>
                            <th>{ "total RAM" }</th>
                            <td><code>{ format!("{} MiB", h.host.mem_mib) }</code></td>
                        </tr>
                        <tr>
                            <th>{ "KVM" }</th>
                            <td>{ kvm_cell }</td>
                        </tr>
                        <tr>
                            <th>{ "wsl.exe" }</th>
                            <td>{ wsl_cell }</td>
                        </tr>
                        <tr>
                            <th>{ "in container" }</th>
                            <td>{ in_container }</td>
                        </tr>
                        <tr>
                            <th>{ "auto-detected backend" }</th>
                            <td>
                                <code>{ h.detected_backend_name.clone() }</code>
                                { " (" }
                                <code>{ h.detected_backend_kind.clone() }</code>
                                { ")" }
                            </td>
                        </tr>
                        <tr>
                            <th>{ "suggested backend" }</th>
                            <td>
                                <code>{ h.host.suggested_backend.clone() }</code>
                                { " · " }
                                <span style="color:#888; font-size: 12px;">{ h.host.suggested_reason.clone() }</span>
                            </td>
                        </tr>
                        { if h.concurrent_wsl_bridge {
                            html!{
                                <>
                                    <tr>
                                        <th>{ "v0.2.1 bridge" }</th>
                                        <td>
                                            <span class="badge ok">{ "concurrent run_plan via wsl.exe" }</span>
                                        </td>
                                    </tr>
                                    <tr>
                                        <th>{ "wsl max concurrent" }</th>
                                        <td>
                                            { match h.wsl_max_concurrent {
                                                Some(n) => html!{ <code>{ n }</code> },
                                                None => html!{ <span style="color:#888;">{ "default (4)" }</span> },
                                            } }
                                            { " " }
                                            <span style="color:#888; font-size: 11px;">{ "concurrent wsl.exe processes per run_plan" }</span>
                                        </td>
                                    </tr>
                                </>
                            }
                        } else { html!{} } }
                        { if let Some(pv) = &h.host.proc_version {
                            html!{
                                <tr>
                                    <th>{ "/proc/version" }</th>
                                    <td><code style="font-size: 11px;">{ pv }</code></td>
                                </tr>
                            }
                        } else { html!{} } }
                    </tbody>
                </table>
            }
        }
    }
}
