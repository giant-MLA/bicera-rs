//! `bicera-server` — Axum backend binary.

use anyhow::Context;
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser, Debug)]
#[command(name = "bicera-server", version, about = "BICERA web UI backend")]
struct Cli {
    /// Address to bind on.
    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: SocketAddr,
    /// Directory to read/write model checkpoints.
    #[arg(long, default_value = "./models")]
    model_dir: PathBuf,
    /// Directory containing the Yew SPA bundle (ui/dist/).
    /// If absent, the static-file routes are skipped and the
    /// server is API-only.
    #[arg(long)]
    ui_dir: Option<PathBuf>,
    /// Optional Postgres URL for the persistence
    /// backend. When set, the server writes per-agent
    /// leaderboard rows after every round and
    /// `GET /api/swarm/:id/pareto` is live. Also
    /// honoured via the `BICERA_STORAGE_URL` env var.
    #[arg(long)]
    storage_url: Option<String>,
    /// v0.3: number of long-lived
    /// `ReusableBackend` workers the
    /// swarm's pool should hold.
    /// `None` (the default) means "use
    /// the v0.2 oneshot path" — every
    /// `run_plans_concurrent` call boots
    /// a fresh VM per plan. `Some(n)`
    /// activates the v0.3 worker pool
    /// with `n` workers prepared once
    /// and reused across many calls.
    /// The safety floor rejects `0` at
    /// startup.
    #[arg(long, env = "BICERA_WORKER_POOL_SIZE")]
    worker_pool_size: Option<usize>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_tracing();
    let cli = Cli::parse();
    let model_dir = cli.model_dir.canonicalize().unwrap_or_else(|_| cli.model_dir.clone());
    std::fs::create_dir_all(&model_dir).with_context(|| format!("create {}", model_dir.display()))?;
    let ui_dir = cli.ui_dir.as_ref().map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()));
    // Resolve the storage URL: --storage-url
    // flag > BICERA_STORAGE_URL env var.
    let storage = match cli.storage_url.clone().or_else(|| std::env::var("BICERA_STORAGE_URL").ok()) {
        Some(url) => {
            tracing::info!("connecting to Postgres: {}", redact_url(&url));
            match bicera_storage::Storage::connect(&url).await {
                Ok(s) => {
                    s.init_schema().await.with_context(|| "init schema")?;
                    Some(Arc::new(s))
                }
                Err(e) => {
                    tracing::warn!(
                        "storage: connect failed ({e}); running without Postgres"
                    );
                    None
                }
            }
        }
        None => None,
    };
    bicera_server::run(cli.bind, model_dir, ui_dir, storage, cli.worker_pool_size).await
}

/// Strip the password from a Postgres URL
/// for display.
fn redact_url(url: &str) -> String {
    if let Some(scheme_end) = url.find("://") {
        let after_scheme = &url[scheme_end + 3..];
        if let Some(at) = after_scheme.find('@') {
            let user_pass = &after_scheme[..at];
            if let Some(colon) = user_pass.find(':') {
                let user = &user_pass[..colon];
                return format!(
                    "{}://{}:***@{}",
                    &url[..scheme_end],
                    user,
                    &after_scheme[at + 1..]
                );
            }
        }
    }
    url.to_string()
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let _ = fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with_target(false)
        .try_init();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn cli_parses_worker_pool_size_flag() {
        let cli = Cli::try_parse_from([
            "bicera-server",
            "--worker-pool-size", "8",
        ])
        .expect("parse");
        assert_eq!(cli.worker_pool_size, Some(8));
    }

    #[test]
    fn cli_worker_pool_size_has_env_fallback() {
        let _g = ENV_LOCK.lock().unwrap();
        std::env::remove_var("BICERA_WORKER_POOL_SIZE");
        let cli = Cli::try_parse_from(["bicera-server"]).expect("parse");
        assert_eq!(cli.worker_pool_size, None);
        std::env::set_var("BICERA_WORKER_POOL_SIZE", "4");
        let cli = Cli::try_parse_from(["bicera-server"]).expect("parse");
        std::env::remove_var("BICERA_WORKER_POOL_SIZE");
        assert_eq!(cli.worker_pool_size, Some(4));
    }
}
