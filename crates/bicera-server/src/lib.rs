//! Axum-based backend for the BICERA web UI.
//!
//! Single binary (`bicera-server`) that:
//!
//! * serves the Yew SPA from `ui/dist/` if present,
//! * exposes a small REST API to start training / match / swarm jobs,
//! * pushes live events over a WebSocket so the UI can render
//!   loss / fitness curves and per-round verdicts.
//!
//! ## What this crate is *not*
//!
//! It is **not** an authenticated, rate-limited, persistent-storage
//! production backend. It is a *vertical slice* — see the project's
//! `docs/web-ui.md` and the plan file for the deployment-grade
//! checklist.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod api;
pub mod events;
pub mod state;

use axum::Router;
use std::net::SocketAddr;
use std::path::PathBuf;

/// Build the full Axum router. Pulled out so tests can mount the
/// router in-process.
pub fn router(state: state::AppState) -> Router {
    use axum::routing::{get, post};
    Router::new()
        .route("/api/health", get(api::health))
        .route("/api/models", get(api::models::list))
        .route("/api/models/:role", get(api::models::download).post(api::models::upload))
        .route("/api/train", post(api::train::start))
        .route("/api/train/:job_id", get(api::train::status).delete(api::train::cancel))
        .route("/api/swarm", post(api::swarm::start))
        .route("/api/swarm/:job_id", get(api::swarm::status).delete(api::swarm::cancel))
        .route("/api/swarm/:job_id/leaderboard", get(api::leaderboard::get))
        .route("/api/swarm/:job_id/pareto", get(api::pareto::get))
        .route("/api/swarm/:job_id/graph", get(api::graph::get))
        .route("/api/runtime/status", get(api::runtime::status))
        .route("/api/jobs", get(api::jobs::list))
        .route("/ws", get(api::ws::ws_handler))
        .with_state(state)
}

/// Server entry point. Blocks on the tokio runtime until the
/// listener is shut down.
pub async fn run(
    bind: SocketAddr,
    model_dir: PathBuf,
    ui_dir: Option<PathBuf>,
    storage: Option<std::sync::Arc<bicera_storage::Storage>>,
) -> anyhow::Result<()> {
    let state = state::AppState::with_runtime_and_storage(
        model_dir,
        ui_dir,
        bicera_runtime::RuntimeConfig::default(),
        storage,
    );
    let app = router(state);
    tracing::info!(%bind, "bicera-server listening");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

/// Server entry point with an explicit runtime config. v0
/// only plumbs the config into `AppState`; the CLI/server
/// flag surface for per-flag overrides is Phase 3.5+.
pub async fn run_with_runtime(
    bind: SocketAddr,
    model_dir: PathBuf,
    ui_dir: Option<PathBuf>,
    runtime_config: bicera_runtime::RuntimeConfig,
) -> anyhow::Result<()> {
    let state = state::AppState::with_runtime(model_dir, ui_dir, runtime_config);
    let app = router(state);
    tracing::info!(%bind, "bicera-server listening");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
