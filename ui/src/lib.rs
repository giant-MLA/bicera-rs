//! BICERA web UI — Yew SPA.
//!
//! Six views:
//!
//! * **Dashboard** — start a training job, watch the live loss
//!   / return curve.
//! * **Swarm / Match** — start a swarm run, watch the
//!   per-round verdicts.
//! * **Leaderboard** — sortable table of per-agent stats,
//!   live-updated from the running swarm (same rows the
//!   server writes to Postgres on every round).
//! * **Pareto** — scatter of (mean fitness, mean novelty)
//!   for the top-K pathogens by NSGA-II rank, fetched from
//!   `GET /api/swarm/:id/pareto?k=N`.
//! * **Memory** — read the latest `MemoryFingerprint` from the
//!   server and render the full `MemoryGraph` as a
//!   force-directed SVG.
//! * **Models** — list saved checkpoints.
//! * **Runtime** — `GET /api/runtime/status`: active network /
//!   storage / audit-log policy, auto-detected backend
//!   (`gvisor` / `firecracker` / `containerd`), CPU / mem /
//!   wall-clock caps.
//!
//! Build with `trunk build` (outputs to `ui/dist/`). The
//! Axum server in `bicera-server` serves the bundle from
//! there.

pub mod api;
pub mod app;
pub mod charts;
pub mod helpers;
pub mod views;
pub mod wire;

use app::App;
use yew::Renderer;

#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn run_app() {
    console_error_panic_hook::set_once();
    Renderer::<App>::new().render();
}
