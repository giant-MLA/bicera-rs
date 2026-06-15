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
use tower_http::services::ServeDir;
use tower_http::services::fs::ServeFile;

/// Build the full Axum router. Pulled out so tests can mount the
/// router in-process. If `state.ui_dir` is `Some`, the Yew SPA
/// bundle is served as a static-file fallback so any
/// `GET /<path>` that isn't an API route resolves to
/// `ui_dir/<path>` (and `index.html` for unknown paths so the
/// SPA's client-side router works).
pub fn router(state: state::AppState) -> Router {
    use axum::routing::{get, post};
    let api = Router::new()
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
        .route("/api/swarm/:job_id/runtime-plan", get(api::runtime_plan::get))
        .route("/api/host/status", get(api::host::get))
        .route("/api/runtime/status", get(api::runtime::status))
        .route("/api/jobs", get(api::jobs::list))
        .route("/ws", get(api::ws::ws_handler))
        .with_state(state.clone());
    let mut app = Router::new().merge(api);
    if let Some(ui_dir) = state.ui_dir.clone() {
        // `ServeDir` serves any file in the bundle directory.
        // For unknown paths, fall back to `index.html` so the
        // SPA's client-side router (yew-router / hash routing)
        // can take over without the server needing to know
        // every route. The `GET /` case resolves to
        // `ui_dir/index.html` directly.
        let index = ui_dir.join("index.html");
        let serve = ServeDir::new(&ui_dir)
            .fallback(ServeFile::new(&index));
        app = app.fallback_service(serve);
    }
    app
}

/// Server entry point. Blocks on the tokio runtime until the
/// listener is shut down.
pub async fn run(
    bind: SocketAddr,
    model_dir: PathBuf,
    ui_dir: Option<PathBuf>,
    storage: Option<std::sync::Arc<bicera_storage::Storage>>,
    wsl_project_path: Option<std::path::PathBuf>,
    wsl_max_concurrent: Option<usize>,
    worker_pool_size: Option<usize>,
) -> anyhow::Result<()> {
    // v0.2.1: when the operator supplied a WSL
    // project path, set the env var on this
    // process before constructing `AppState`. The
    // `WslBridge` reads `BICERA_WSL_PROJECT_PATH`
    // at priority 2 in its `project_path()`
    // resolution (after an explicit pin, before
    // `wslpath -a`). Process-global is fine here
    // — the server is single-tenant and the
    // bridge is only constructed when the swarm
    // coordinator runs `detect_backend()` later
    // in the lifetime of the same process.
    if let Some(p) = wsl_project_path.as_ref() {
        std::env::set_var("BICERA_WSL_PROJECT_PATH", p);
    }
    if let Some(n) = wsl_max_concurrent {
        // Same rationale as the project path:
        // process-global env var that the WslBridge
        // reads at construction time (after an
        // explicit `with_max_concurrent(n)` pin, if
        // any caller added one).
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", n.to_string());
    }
    if let Some(n) = worker_pool_size {
        // v0.3: process-global env var
        // that the swarm coordinator
        // reads when constructing the
        // pool. `None` is the v0.2
        // oneshot default; `Some(n)`
        // activates the long-lived
        // `WorkerPool`.
        std::env::set_var("BICERA_WORKER_POOL_SIZE", n.to_string());
    }
    let state = state::AppState::with_runtime_and_storage(
        model_dir,
        ui_dir,
        bicera_runtime::RuntimeConfig::default(),
        storage,
        wsl_max_concurrent,
        worker_pool_size,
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
///
/// v0.2.1: `wsl_project_path` and `wsl_max_concurrent`
/// are still honoured (same semantics as [`run`]).
///
/// v0.3: `worker_pool_size` activates the long-lived
/// `WorkerPool` when `Some`; `None` keeps the v0.2
/// oneshot path.
pub async fn run_with_runtime(
    bind: SocketAddr,
    model_dir: PathBuf,
    ui_dir: Option<PathBuf>,
    runtime_config: bicera_runtime::RuntimeConfig,
    wsl_project_path: Option<std::path::PathBuf>,
    wsl_max_concurrent: Option<usize>,
    worker_pool_size: Option<usize>,
) -> anyhow::Result<()> {
    if let Some(p) = wsl_project_path.as_ref() {
        std::env::set_var("BICERA_WSL_PROJECT_PATH", p);
    }
    if let Some(n) = wsl_max_concurrent {
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", n.to_string());
    }
    if let Some(n) = worker_pool_size {
        std::env::set_var("BICERA_WORKER_POOL_SIZE", n.to_string());
    }
    let state = state::AppState::with_runtime_and_storage(
        model_dir,
        ui_dir,
        runtime_config,
        None,
        wsl_max_concurrent,
        worker_pool_size,
    );
    let app = router(state);
    tracing::info!(%bind, "bicera-server listening");
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
