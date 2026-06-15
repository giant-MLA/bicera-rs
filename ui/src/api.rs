//! Thin REST + WebSocket helpers shared by all views.
//!
//! Three small async fns cover the only calls the UI makes:
//! `start_train`, `start_swarm`, `list_models`. WebSocket
//! subscription is left to each view (the boilerplate is small
//! and inlined for clarity).

use crate::wire::{StartResponse, StartSwarmRequest, StartTrainRequest};
use serde::{Deserialize, Serialize};

/// `POST` a JSON body and decode the JSON response.
pub async fn post_json<T: Serialize, R: for<'de> Deserialize<'de>>(
    path: &str,
    body: &T,
) -> Result<R, String> {
    let body_json = serde_json::to_string(body).map_err(|e| e.to_string())?;
    let resp = gloo_net::http::Request::post(path)
        .header("Content-Type", "application/json")
        .body(body_json)
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    if !(200..300).contains(&status) {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {}: {text}", status));
    }
    resp.json::<R>().await.map_err(|e| e.to_string())
}

/// `GET` a path and return the body as plain text.
pub async fn get_text(path: &str) -> Result<String, String> {
    let resp = gloo_net::http::Request::get(path)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {}", status));
    }
    resp.text().await.map_err(|e| e.to_string())
}

/// Start a training job. Returns the new job id.
pub async fn start_train(role: &str, episodes: usize) -> Result<String, String> {
    let req = StartTrainRequest { role: role.into(), episodes };
    let r: StartResponse = post_json("/api/train", &req).await?;
    Ok(r.job_id)
}

/// Start a swarm run. Returns the new job id.
pub async fn start_swarm(
    n_attackers: u32,
    n_defenders: u32,
    max_rounds: u32,
) -> Result<String, String> {
    let req = StartSwarmRequest { n_attackers, n_defenders, max_rounds };
    let r: StartResponse = post_json("/api/swarm", &req).await?;
    Ok(r.job_id)
}

/// List the saved checkpoint filenames. Convenience wrapper
/// around `GET /api/models`.
pub async fn list_models() -> Result<Vec<String>, String> {
    let text = get_text("/api/models").await?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

/// Read a full `MemoryGraph` snapshot for a swarm job. The
/// `GraphSnapshot` shape lives on the server; we decode it
/// into a permissive struct here.
pub async fn fetch_graph(job_id: &str) -> Result<GraphSnapshot, String> {
    let path = format!("/api/swarm/{job_id}/graph");
    get_text(&path)
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// Minimal wire shape for `GET /api/swarm/:id/graph` — the
/// server returns the same `GraphSnapshot` it uses internally.
/// We only need `nodes` and `edges` for the force-directed
/// renderer; the rest is ignored.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphSnapshot {
    /// All nodes in the graph.
    pub nodes: Vec<GraphNode>,
    /// All directed edges.
    pub edges: Vec<GraphEdge>,
}

/// One node in a `GraphSnapshot`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphNode {
    /// Stable serial id (1-indexed).
    pub id: u64,
    /// The original `GenomeId` this node wraps.
    pub genome_id: u64,
    /// Role classification: `tool`, `pathogen`, or `other`.
    pub kind: String,
    /// Human-readable label for the UI.
    pub label: String,
    /// How many times this genome has been observed.
    pub visits: u32,
    /// Whether the last observation was quarantined.
    pub quarantined: bool,
}

/// One edge in a `GraphSnapshot`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphEdge {
    /// Source node id (matches a `GraphNode::id`).
    pub from: u64,
    /// Target node id.
    pub to: u64,
    /// Edge kind as a string.
    pub kind: String,
    /// Edge weight.
    pub weight: f64,
}

/// Read the NSGA-II Pareto-front snapshot for a swarm job.
/// The `ParetoSnapshot` shape lives on the server; we decode
/// it into a permissive struct here.
pub async fn fetch_pareto(job_id: &str, k: usize) -> Result<ParetoSnapshot, String> {
    let path = format!("/api/swarm/{job_id}/pareto?k={k}");
    get_text(&path)
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// Minimal wire shape for
/// `GET /api/swarm/:id/pareto?k=N` — the server returns the
/// same `ParetoResponse` it uses internally. We only need
/// `entries` for the scatter; the rest is ignored.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ParetoSnapshot {
    /// Top-K pathogens by NSGA-II rank in
    /// (mean_fitness, mean_novelty) space.
    pub entries: Vec<ParetoEntry>,
}

/// One entry in a `ParetoSnapshot`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ParetoEntry {
    /// Agent id.
    pub agent_id: u32,
    /// Mean pathogen fitness over rounds played.
    pub mean_fitness: f64,
    /// Mean novelty score over rounds played.
    pub mean_novelty: f64,
    /// Rounds this agent has played.
    pub rounds_played: u32,
    /// Evasions for this agent.
    pub evasions: u32,
}

/// Read the active runtime status from
/// `GET /api/runtime/status`. Used by the Runtime view to
/// show the operator which backend the auto-detector picked
/// and which policies are in force.
pub async fn fetch_runtime_status() -> Result<RuntimeStatus, String> {
    get_text("/api/runtime/status")
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// Wire shape for `GET /api/runtime/status` — matches the
/// server's `bicera_server::api::runtime::StatusResponse`.
/// Field order is the wire order; values are pre-formatted
/// (lowercase, snake_case) so the UI doesn't need to
/// re-format.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RuntimeStatus {
    /// `disabled` | `loopback` | `allow_list`.
    pub network: String,
    /// `ephemeral` | `bind_mount` | `persistent`.
    pub storage: String,
    /// Whether the audit log is mandatory.
    pub audit_log: bool,
    /// Whether the config satisfies the safety floor in
    /// `SAFETY.md`.
    pub meets_safety_floor: bool,
    /// The first backend whose `check_available` succeeds;
    /// the wire value is the human-readable
    /// `BackendKind::name()`.
    pub detected_backend: String,
    /// `BackendKind` serialised to its snake_case tag
    /// (one of `gvisor`, `firecracker`, `containerd`).
    /// Distinguishes `NoopBackend` (which has `Containerd`
    /// kind) from a real `ContainerdBackend`.
    pub detected_backend_kind: String,
    /// Configured audit log directory.
    pub audit_log_dir: String,
    /// The CPU cap, in millicores.
    pub cpu_millicores: u32,
    /// The memory cap, in MB.
    pub memory_mb: u32,
    /// The wall-clock cap, in seconds.
    pub wall_clock_seconds: u32,
}

/// v0.2.1: read the host-detection payload from
/// `GET /api/host/status`. Surfaces the build
/// target (Linux / WSL2 / Windows), KVM state,
/// auto-detected backend, and the runtime path
/// the swarm would take.
pub async fn fetch_host_status() -> Result<HostStatusResponse, String> {
    get_text("/api/host/status")
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// v0.2.1 wire shape. Mirrors the server's
/// `bicera_server::api::host::Response`. The
/// `host` field is opaque to the UI; the
/// runtime view renders the bits it cares
/// about.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HostStatusResponse {
    /// Full `HostInfo` from `host::detect()`.
    pub host: HostInfoSummary,
    /// The runtime's auto-detected backend
    /// kind, in snake_case.
    pub detected_backend_kind: String,
    /// `BackendKind::name()` (human-readable).
    pub detected_backend_name: String,
    /// `true` iff the v0.2.1 WslBridge's
    /// concurrent `run_plan` override is
    /// active (Windows + WSL installed).
    pub concurrent_wsl_bridge: bool,
    /// v0.2.1: the per-WslBridge inner
    /// concurrency cap the operator set
    /// (via `--wsl-max-concurrent` /
    /// `BICERA_WSL_MAX_CONCURRENT`). `None`
    /// when no override was supplied; the
    /// runtime view falls back to the
    /// bridge's own default (`4`).
    pub wsl_max_concurrent: Option<usize>,
}

/// v0.2.1 sub-shape: the bits of `HostInfo` the
/// UI renders. The struct is *intentionally*
/// partial — the server returns the full
/// `HostInfo` but the UI only needs the
/// displayable subset.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct HostInfoSummary {
    /// `native_linux` | `wsl2` | `no_virt_windows`.
    pub kind: String,
    /// `available` | `missing` | `not_openable` —
    /// KVM state. `null` on Windows.
    pub kvm: Option<String>,
    /// Online CPU count.
    pub ncpu: usize,
    /// Total RAM in MiB.
    pub mem_mib: u64,
    /// `HostBackend` the runtime suggests.
    pub suggested_backend: String,
    /// Why the suggested backend was chosen.
    pub suggested_reason: String,
    /// `true` iff `wsl.exe` is installed.
    pub wsl_available: bool,
    /// WSL default distro GUID. `null` if
    /// WSL isn't installed.
    pub wsl_default_distro: Option<String>,
    /// `/proc/version` (Linux / WSL2 only).
    pub proc_version: Option<String>,
    /// `true` iff running inside a container.
    pub in_container: bool,
}

/// v0.2: read the per-job runtime-pool state from
/// `GET /api/swarm/:id/runtime-plan`. The server
/// returns the per-job `RuntimeConfig`, the
/// derived `ResourceBudget`, the most recent
/// `PoolStats`, and the cumulative pool stats
/// since the swarm was started.
pub async fn fetch_runtime_plan(
    job_id: &str,
) -> Result<RuntimePlanResponse, String> {
    let path = format!("/api/swarm/{job_id}/runtime-plan");
    get_text(&path)
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// Wire shape for `GET /api/swarm/:id/runtime-plan`.
/// All sub-fields except `job_id`, `current_round`,
/// and `runtime_enabled` are `Option<_>` because
/// the server can return `null` for a job that
/// pre-dates the v0.2 state field.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RuntimePlanResponse {
    /// Job id.
    pub job_id: String,
    /// Current round.
    pub current_round: u32,
    /// v0.2: the per-job runtime config.
    pub runtime_config: Option<RuntimeConfigSummary>,
    /// v0.2: the resource budget derived from
    /// `runtime_config`.
    pub budget: Option<ResourceBudgetSummary>,
    /// v0.2: pool stats from the most recently
    /// completed round. `None` until the first
    /// round completes.
    pub last_pool_stats: Option<PoolStatsSummary>,
    /// v0.2: cumulative pool stats since the
    /// swarm was started.
    pub cumulative_pool_stats: PoolStatsSummary,
    /// v0.2: whether the runtime is currently
    /// *enabled* (safety floor met + a backend
    /// was auto-detected).
    pub runtime_enabled: bool,
}

/// v0.2 sub-shape: the bits of `RuntimeConfig` the
/// UI cares about for the pool view.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct RuntimeConfigSummary {
    /// Pool concurrency cap.
    pub max_concurrent: usize,
    /// Network policy.
    pub network: String,
    /// Storage policy.
    pub storage: String,
    /// Per-plan CPU cap (millicores).
    pub cpu_millicores: u32,
    /// Per-plan memory cap (MB).
    pub memory_mb: u32,
    /// Per-plan wall-clock cap (seconds).
    pub wall_clock_seconds: u32,
}

/// v0.2 sub-shape: the resource budget derived
/// from `RuntimeConfig`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ResourceBudgetSummary {
    /// `max_concurrent` echoed back.
    pub max_concurrent: usize,
    /// Aggregate CPU the pool would commit to
    /// at full saturation.
    pub cpu_millicores_total: u64,
    /// Aggregate RAM the pool would commit to
    /// at full saturation.
    pub memory_mb_total: u64,
    /// Per-plan wall-clock cap, copied through.
    pub wall_clock_seconds: u32,
}

/// v0.2 sub-shape: pool stats. All fields default
/// to 0 on the server side; the field *presence*
/// (vs. `null`) is the v0.2 wire-format signal
/// that the server understood the request.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct PoolStatsSummary {
    /// Number of plans dispatched.
    pub plans_total: usize,
    /// Number of plans that returned `Ok`.
    pub plans_ok: usize,
    /// Number of plans that returned `Err`.
    pub plans_err: usize,
    /// Peak observed concurrency.
    pub peak_concurrency: usize,
}
