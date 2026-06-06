//! BICERA web UI — Yew SPA.
//!
//! Five views:
//!
//! * **Dashboard** — start a training job, watch the live loss
//!   / return curve.
//! * **Swarm / Match** — start a swarm run, watch the
//!   per-round verdicts.
//! * **Memory** — read the latest `MemoryFingerprint` from the
//!   server and render the full `MemoryGraph` as a
//!   force-directed SVG.
//! * **Leaderboard** — sortable table of per-agent stats,
//!   live-updated from the running swarm.
//! * **Models** — list saved checkpoints.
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
