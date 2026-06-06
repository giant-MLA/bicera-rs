//! `bicera-server` — Axum backend binary.

use anyhow::Context;
use clap::Parser;
use std::net::SocketAddr;
use std::path::PathBuf;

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
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_tracing();
    let cli = Cli::parse();
    let model_dir = cli.model_dir.canonicalize().unwrap_or_else(|_| cli.model_dir.clone());
    std::fs::create_dir_all(&model_dir).with_context(|| format!("create {}", model_dir.display()))?;
    let ui_dir = cli.ui_dir.as_ref().map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()));
    bicera_server::run(cli.bind, model_dir, ui_dir).await
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let _ = fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with_target(false)
        .try_init();
}
