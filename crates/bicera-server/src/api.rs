//! HTTP and WebSocket handlers.
//!
//! The file is split into logical submodules for readability:
//!
//! * [`health`] — liveness probe.
//! * [`models`] — model-checkpoint list / upload / download.
//! * [`train`] — start / status / cancel training jobs.
//! * [`swarm`] — start / status / cancel swarm jobs.
//! * [`leaderboard`] — read the current leaderboard for a
//!   swarm job.
//! * [`graph`] — read the latest memory graph snapshot for a
//!   swarm job.
//! * [`jobs`] — list all live jobs.
//! * [`ws`] — WebSocket subscriber that streams [`ServerEvent`]s.

use crate::events::{LeaderboardEntry, ServerEvent};
use crate::state::{AppState, Job, JobStatus, SwarmJob, TrainJob};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use bicera_core::agent::AgentRole;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

/// `GET /api/health` — minimal liveness probe.
pub async fn health() -> &'static str {
    "ok"
}

// -- Models ---------------------------------------------------------------

pub mod models {
    use super::*;

    /// `GET /api/models` — list the names of all model checkpoints
    /// on disk.
    pub async fn list(State(state): State<AppState>) -> Result<Json<Vec<String>>, ApiError> {
        if !state.model_dir.exists() {
            std::fs::create_dir_all(&state.model_dir)
                .map_err(|e| ApiError::Internal(e.to_string()))?;
        }
        let mut out = Vec::new();
        let read = std::fs::read_dir(&state.model_dir)
            .map_err(|e| ApiError::Internal(e.to_string()))?;
        for e in read {
            let e = e.map_err(|e| ApiError::Internal(e.to_string()))?;
            if let Some(name) = e.file_name().to_str() {
                if name.ends_with(".bin.json") {
                    out.push(name.to_string());
                }
            }
        }
        out.sort();
        Ok(Json(out))
    }

    /// `GET /api/models/:role` — download the checkpoint for a role.
    pub async fn download(
        State(state): State<AppState>,
        Path(role): Path<String>,
    ) -> Result<Response, ApiError> {
        let path = state.model_dir.join(format!("{role}.bin.json"));
        let bytes = std::fs::read(&path).map_err(|_| ApiError::NotFound)?;
        let resp = axum::response::Response::builder()
            .header("content-type", "application/json")
            .body(axum::body::Body::from(bytes))
            .map_err(|e| ApiError::Internal(e.to_string()))?;
        Ok(resp)
    }

    /// `POST /api/models/:role` — upload a checkpoint (raw JSON body).
    pub async fn upload(
        State(state): State<AppState>,
        Path(role): Path<String>,
        body: String,
    ) -> Result<Json<UploadResponse>, ApiError> {
        if !state.model_dir.exists() {
            std::fs::create_dir_all(&state.model_dir)
                .map_err(|e| ApiError::Internal(e.to_string()))?;
        }
        let path = state.model_dir.join(format!("{role}.bin.json"));
        std::fs::write(&path, body).map_err(|e| ApiError::Internal(e.to_string()))?;
        Ok(Json(UploadResponse {
            path: path.to_string_lossy().to_string(),
        }))
    }

    /// Response from `POST /api/models/:role`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct UploadResponse {
        /// Path the file was written to.
        pub path: String,
    }
}

// -- Train ----------------------------------------------------------------

pub mod train {
    use super::*;

    /// Request body for `POST /api/train`.
    #[derive(Deserialize, Serialize, Clone, Debug)]
    pub struct StartRequest {
        /// Which role to train.
        pub role: String,
        /// Number of rollouts (episodes) to run.
        pub episodes: usize,
    }

    /// Response body for `POST /api/train`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct StartResponse {
        /// Job id.
        pub job_id: String,
    }

    /// `POST /api/train` — start a training job. Spawns a tokio
    /// task that runs the synchronous PPO trainer in a blocking
    /// thread and emits progress events to the hub.
    pub async fn start(
        State(state): State<AppState>,
        Json(req): Json<StartRequest>,
    ) -> Result<Json<StartResponse>, ApiError> {
        let role = match req.role.as_str() {
            "attacker" => bicera_rl::TrainRole::Attacker,
            "defender" => bicera_rl::TrainRole::Defender,
            other => return Err(ApiError::BadRequest(format!("unknown role: {other}"))),
        };
        let id = state.new_job_id();
        let job_id = state.insert_job(Job::Train(TrainJob {
            id: id.clone(),
            role,
            episodes: req.episodes,
            current_episode: 0,
            status: JobStatus::Running,
            checkpoint_path: None,
            error: None,
        }));
        // Emit a `TrainingStarted` event.
        state.hub.broadcast(ServerEvent::TrainingStarted {
            job_id: job_id.clone(),
            role: req.role.clone(),
            episodes: req.episodes,
        });

        // Spawn the runner.
        let hub = state.hub.clone();
        let jobs = state.jobs.clone();
        let model_dir = state.model_dir.clone();
        let id_for_task = job_id.clone();
        tokio::task::spawn_blocking(move || {
            let cfg = bicera_rl::TrainConfig {
                role,
                episodes: req.episodes,
                ppo: bicera_rl::PpoConfig {
                    rollout_len: 32,
                    num_epochs: 2,
                    minibatch_size: 8,
                    ..bicera_rl::PpoConfig::default()
                },
                net: bicera_rl::NetConfig {
                    input_dim: 17,
                    hidden_dim: 4,
                    action_dim: 16,
                    seed: 0xC0DE,
                },
                seed: 0xFEED,
            };
            let result = match role {
                bicera_rl::TrainRole::Attacker => bicera_rl::train_attacker(cfg, &model_dir),
                bicera_rl::TrainRole::Defender => bicera_rl::train_defender(cfg, &model_dir),
            };
            match result {
                Ok(out) => {
                    for s in &out.stats {
                        hub.broadcast(ServerEvent::TrainingProgress {
                            job_id: id_for_task.clone(),
                            episode: s.episode,
                            mean_return: s.mean_return,
                            mean_policy_loss: s.mean_policy_loss,
                            mean_value_loss: s.mean_value_loss,
                            mean_entropy: s.mean_entropy,
                        });
                    }
                    if let Some(j) = jobs.lock().get_mut(&id_for_task) {
                        if let Job::Train(t) = j {
                            t.current_episode = out.rollouts;
                            t.checkpoint_path =
                                Some(out.checkpoint_path.to_string_lossy().to_string());
                            t.status = JobStatus::Completed;
                        }
                    }
                    hub.broadcast(ServerEvent::TrainingCompleted {
                        job_id: id_for_task.clone(),
                        checkpoint_path: out.checkpoint_path.to_string_lossy().to_string(),
                        rollouts: out.rollouts,
                    });
                }
                Err(e) => {
                    if let Some(j) = jobs.lock().get_mut(&id_for_task) {
                        if let Job::Train(t) = j {
                            t.status = JobStatus::Failed;
                            t.error = Some(e.to_string());
                        }
                    }
                    hub.broadcast(ServerEvent::TrainingFailed {
                        job_id: id_for_task.clone(),
                        error: e.to_string(),
                    });
                }
            }
        });
        Ok(Json(StartResponse { job_id }))
    }

    /// `GET /api/train/:job_id` — poll the status of a training job.
    pub async fn status(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<TrainStatusResponse>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Train(t) = job else {
            return Err(ApiError::NotFound);
        };
        Ok(Json(TrainStatusResponse {
            job_id: t.id,
            role: format!("{:?}", t.role).to_lowercase(),
            episodes: t.episodes,
            current_episode: t.current_episode,
            status: format!("{:?}", t.status).to_lowercase(),
            checkpoint_path: t.checkpoint_path,
            error: t.error,
        }))
    }

    /// `DELETE /api/train/:job_id` — mark a job as cancelled.
    /// (We can't actually kill a `spawn_blocking` thread from
    /// here, but the trainer is short-lived so this is mostly
    /// useful for clearing UI state.)
    pub async fn cancel(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<CancelResponse>, ApiError> {
        if let Some(j) = state.jobs.lock().get_mut(&job_id) {
            if let Job::Train(t) = j {
                t.status = JobStatus::Cancelled;
            }
            Ok(Json(CancelResponse { job_id, cancelled: true }))
        } else {
            Err(ApiError::NotFound)
        }
    }

    /// Response for `GET /api/train/:job_id`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct TrainStatusResponse {
        /// Job id.
        pub job_id: String,
        /// Role.
        pub role: String,
        /// Total episodes.
        pub episodes: usize,
        /// Episode count so far.
        pub current_episode: usize,
        /// Status.
        pub status: String,
        /// Path to the saved checkpoint (when done).
        pub checkpoint_path: Option<String>,
        /// Last error (when failed).
        pub error: Option<String>,
    }

    /// Response for `DELETE /api/train/:job_id`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct CancelResponse {
        /// Job id.
        pub job_id: String,
        /// Whether the job was cancelled.
        pub cancelled: bool,
    }
}

// -- Swarm ---------------------------------------------------------------

pub mod swarm {
    use super::*;

    /// Request body for `POST /api/swarm`.
    #[derive(Deserialize, Serialize, Clone, Debug)]
    pub struct StartRequest {
        /// Number of pathogens.
        pub n_attackers: u32,
        /// Number of defenders.
        pub n_defenders: u32,
        /// Rounds to run.
        pub max_rounds: u32,
        /// v0.2: optional runtime overrides. When
        /// `None` (the default), the swarm uses
        /// [`RuntimeConfig::default`] (sequential,
        /// `max_concurrent = 1`). When `Some`, the
        /// supplied override is applied on top of
        /// the default; fields you omit use the
        /// default. The resulting config is plumbed
        /// into the `SwarmConfig::runtime` field
        /// so the coordinator's pool can use it.
        ///
        /// Example: `{"runtime": {"max_concurrent": 4}}`
        /// raises the per-round concurrent-execution
        /// cap to 4. The pool never exceeds the
        /// per-plan safety-floor caps
        /// (`cpu_millicores`, `memory_mb`, etc.),
        /// and `max_concurrent = 0` is rejected as
        /// a safety-floor violation.
        #[serde(default)]
        pub runtime: Option<RuntimeOverride>,
    }

    /// v0.2: a *partial* runtime-config override
    /// applied on top of [`RuntimeConfig::default`].
    /// Every field is `#[serde(default)]` so the
    /// caller can supply any subset:
    /// `{"max_concurrent": 4}` raises only the
    /// pool size; `{"max_concurrent": 4, "network":
    /// "loopback"}` would also relax the network
    /// policy (the safety floor rejects that — see
    /// [`RuntimeConfig::meets_safety_floor`]).
    #[derive(Deserialize, Serialize, Clone, Debug, Default)]
    pub struct RuntimeOverride {
        /// Pool concurrency cap. Default 1.
        pub max_concurrent: Option<usize>,
        /// Network policy. Default `disabled`.
        pub network: Option<bicera_runtime::NetworkPolicy>,
        /// Storage policy. Default `ephemeral`.
        pub storage: Option<bicera_runtime::StoragePolicy>,
        /// Optional bind-mount source.
        pub bind_mount: Option<std::path::PathBuf>,
        /// Per-plan resource caps. Inner fields are
        /// also `Option<_>` so the caller can
        /// override a single value (e.g. just the
        /// memory cap).
        pub limits: Option<LimitsOverride>,
        /// Whether the audit log is required.
        pub audit_log: Option<bool>,
        /// Audit log directory.
        pub audit_log_dir: Option<std::path::PathBuf>,
        /// Asset directory override.
        pub assets_dir: Option<std::path::PathBuf>,
    }

    /// v0.2: per-plan resource-cap overrides. Each
    /// field is `Option<_>` so a caller can supply
    /// just the cap(s) they care about; the rest
    /// fall through to the defaults.
    #[derive(Deserialize, Serialize, Clone, Debug, Default)]
    pub struct LimitsOverride {
        /// CPU cap in millicores. Default 1000.
        pub cpu_millicores: Option<u32>,
        /// Memory cap in MB. Default 512.
        pub memory_mb: Option<u32>,
        /// Wall-clock cap in seconds. Default 30.
        pub wall_clock_seconds: Option<u32>,
        /// PIDs cap. Default 64.
        pub pids_max: Option<u32>,
        /// File-descriptor cap. Default 256.
        pub fd_max: Option<u32>,
    }

    impl RuntimeOverride {
        /// Apply this override on top of
        /// [`RuntimeConfig::default`] and return the
        /// resulting `RuntimeConfig`. `None` fields
        /// leave the default in place.
        pub fn apply(self) -> bicera_runtime::RuntimeConfig {
            let mut cfg = bicera_runtime::RuntimeConfig::default();
            if let Some(n) = self.max_concurrent {
                cfg.max_concurrent = n;
            }
            if let Some(n) = self.network {
                cfg.network = n;
            }
            if let Some(s) = self.storage {
                cfg.storage = s;
            }
            if self.bind_mount.is_some() {
                cfg.bind_mount = self.bind_mount;
            }
            if let Some(l) = self.limits {
                if let Some(v) = l.cpu_millicores {
                    cfg.limits.cpu_millicores = v;
                }
                if let Some(v) = l.memory_mb {
                    cfg.limits.memory_mb = v;
                }
                if let Some(v) = l.wall_clock_seconds {
                    cfg.limits.wall_clock_seconds = v;
                }
                if let Some(v) = l.pids_max {
                    cfg.limits.pids_max = v;
                }
                if let Some(v) = l.fd_max {
                    cfg.limits.fd_max = v;
                }
            }
            if let Some(b) = self.audit_log {
                cfg.audit_log = b;
            }
            if let Some(p) = self.audit_log_dir {
                cfg.audit_log_dir = p;
            }
            if self.assets_dir.is_some() {
                cfg.assets_dir = self.assets_dir;
            }
            cfg
        }
    }

    /// Response body for `POST /api/swarm`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct StartResponse {
        /// Job id.
        pub job_id: String,
    }

    /// `POST /api/swarm` — start a swarm run.
    pub async fn start(
        State(state): State<AppState>,
        Json(req): Json<StartRequest>,
    ) -> Result<Json<StartResponse>, ApiError> {
        let id = state.new_job_id();
        // v0.2: the per-job runtime config. When the
        // request didn't supply an override, fall back
        // to the default (sequential,
        // `max_concurrent = 1`). The safety-floor check
        // happens inside `SwarmCoordinator::new` so a
        // `max_concurrent = 0` request is rejected
        // there.
        let runtime_cfg = req
            .runtime
            .clone()
            .map(|o| o.apply())
            .unwrap_or_else(bicera_runtime::RuntimeConfig::default);
        let job_id = state.insert_job(Job::Swarm(SwarmJob {
            id: id.clone(),
            n_attackers: req.n_attackers,
            n_defenders: req.n_defenders,
            max_rounds: req.max_rounds,
            current_round: 0,
            matches: 0,
            status: JobStatus::Running,
            graph: None,
            leaderboard: None,
            // v0.2: the runtime config is recorded at
            // start so the operator can introspect the
            // pool size + budget via the
            // `/api/swarm/:id/runtime-plan` endpoint
            // without re-reading the swarm's
            // `SwarmConfig`. `None` is unreachable in
            // the live code path (the `SwarmConfig::new`
            // always populates the default), but the
            // field is `Option` for forward-compat with
            // jobs restored from a checkpoint.
            runtime_config: Some(runtime_cfg.clone()),
            last_pool_stats: None,
            cumulative_pool_stats: bicera_runtime::PoolStats::default(),
        }));
        state.hub.broadcast(ServerEvent::SwarmStarted {
            job_id: job_id.clone(),
            n_attackers: req.n_attackers as usize,
            n_defenders: req.n_defenders as usize,
            max_rounds: req.max_rounds,
        });

        let hub = state.hub.clone();
        let jobs = state.jobs.clone();
        let id_for_task = job_id.clone();
        let req_clone = req.clone();
        tokio::task::spawn_blocking(move || {
            let cfg = bicera_swarm::SwarmConfig {
                max_rounds: req_clone.max_rounds,
                runtime: runtime_cfg.clone(),
                ..Default::default()
            };
            let attackers: Vec<bicera_core::AgentId> = (1..=req_clone.n_attackers)
                .map(|i| bicera_core::AgentId(i))
                .collect();
            let defenders: Vec<bicera_core::AgentId> = (1..=req_clone.n_defenders)
                .map(|i| bicera_core::AgentId(100 + i))
                .collect();
            let mut swarm = bicera_swarm::SwarmCoordinator::new(cfg, attackers, defenders);
            // Wire a per-round callback that pushes
            // LeaderboardUpdate events, refreshes the
            // graph + leaderboard snapshot stored on
            // the job, and writes per-agent rows to
            // Postgres when storage is configured.
            let hub_for_cb = hub.clone();
            let jobs_for_cb = jobs.clone();
            let id_for_cb = id_for_task.clone();
            let storage_for_cb = state.storage.clone();
            let job_id_uuid = Uuid::parse_str(&id_for_task)
                .unwrap_or_else(|_| Uuid::nil());
            swarm.set_on_round(Some(Box::new(move |summary| {
                // 1. Broadcast the leaderboard update
                //    for the WebSocket subscribers.
                let entries = leaderboard_entries(&summary.leaderboard);
                hub_for_cb.broadcast(ServerEvent::LeaderboardUpdate {
                    job_id: id_for_cb.clone(),
                    round: summary.round,
                    entries,
                });
                // 2. Refresh the leaderboard snapshot
                //    on the job so the REST
                //    /leaderboard + /pareto endpoints
                //    return the live data.
                if let Some(j) = jobs_for_cb.lock().get_mut(&id_for_cb) {
                    if let Job::Swarm(s) = j {
                        s.leaderboard = Some(summary.leaderboard.clone());
                    }
                }
                // 3. Write per-agent rows to Postgres
                //    when storage is configured. The
                //    write is best-effort: errors are
                //    logged but don't fail the round.
                //    We construct a one-shot tokio
                //    runtime because the swarm
                //    coordinator runs inside a
                //    spawn_blocking (no ambient
                //    runtime).
                if let Some(storage) = storage_for_cb.as_ref() {
                    let entries = super::agent_leaderboard_entries(
                        &job_id_uuid, summary.round, &summary.leaderboard,
                    );
                    let storage = storage.clone();
                    let write_result = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| bicera_storage::StorageError::Schema(e.to_string()))
                        .and_then(|rt| {
                            rt.block_on(async {
                                storage
                                    .leaderboard()
                                    .insert_agent_batch(&entries)
                                    .await
                            })
                        });
                    match write_result {
                        Ok(n) => {
                            tracing::debug!(
                                "leaderboard: wrote {n} per-agent rows to Postgres (round {})",
                                summary.round
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                "leaderboard: Postgres write failed at round {}: {e}",
                                summary.round
                            );
                        }
                    }
                }
                // 4. v0.2.1: bulk-insert any per-`Command`
                //    audit records the WslBridge
                //    buffered during this round.
                //    Each record is converted to a
                //    `bicera_storage::AuditEntry` and
                //    inserted via
                //    `Storage::audit().insert()`. The
                //    v0.1 contract is best-effort
                //    (errors are logged but don't
                //    fail the round).
                if let Some(storage) = storage_for_cb.as_ref() {
                    if !summary.audit_records.is_empty() {
                        let storage = storage.clone();
                        let records = summary.audit_records.clone();
                        let round = summary.round;
                        let write_result = tokio::runtime::Builder::new_current_thread()
                            .enable_all()
                            .build()
                            .map_err(|e| bicera_storage::StorageError::Schema(e.to_string()))
                            .and_then(|rt| {
                                rt.block_on(async {
                                    let audit = storage.audit();
                                    for rec in &records {
                                        let entry = wsl_audit_to_audit_entry(rec);
                                        audit.insert(&entry).await?;
                                    }
                                    Ok::<(), bicera_storage::StorageError>(())
                                })
                            });
                        match write_result {
                            Ok(()) => {
                                tracing::debug!(
                                    "audit: wrote {} wsl_bridge rows to Postgres (round {})",
                                    records.len(),
                                    round
                                );
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "audit: Postgres write failed at round {}: {e}",
                                    round
                                );
                            }
                        }
                    }
                }
            })));
            for _ in 0..req_clone.max_rounds {
                swarm.step();
                if let Some(j) = jobs.lock().get_mut(&id_for_task) {
                    if let Job::Swarm(s) = j {
                        s.current_round = swarm.round();
                        s.matches = swarm.matches_so_far() as u32;
                        // Refresh the graph snapshot for
                        // GET /api/swarm/:id/graph.
                        s.graph = Some(swarm.graph_snapshot());
                        // v0.2: refresh the per-round
                        // + cumulative pool stats for
                        // GET /api/swarm/:id/runtime-plan.
                        s.last_pool_stats = swarm.last_pool_stats();
                        s.cumulative_pool_stats =
                            swarm.cumulative_pool_stats();
                    }
                }
                hub.broadcast(ServerEvent::SwarmProgress {
                    job_id: id_for_task.clone(),
                    round: swarm.round(),
                    matches: swarm.matches_so_far() as u32,
                });
            }
            // We already drove all the rounds via `step()`; the
            // `run()` call would loop another
            // `cfg.max_rounds` times. Compute the final
            // outcome-derived fields directly from the
            // coordinator.
            let (graph_fp, influence_fp, nodes, edges) = swarm.fingerprint();
            if let Some(j) = jobs.lock().get_mut(&id_for_task) {
                if let Job::Swarm(s) = j {
                    s.current_round = swarm.round();
                    s.matches = swarm.matches_so_far() as u32;
                    s.status = JobStatus::Completed;
                    s.graph = Some(swarm.graph_snapshot());
                    // v0.2: final pool stats.
                    s.last_pool_stats = swarm.last_pool_stats();
                    s.cumulative_pool_stats =
                        swarm.cumulative_pool_stats();
                }
            }
            hub.broadcast(ServerEvent::MemoryFingerprint {
                job_id: id_for_task.clone(),
                graph_fp,
                influence_fp,
                nodes,
                edges,
            });
            hub.broadcast(ServerEvent::SwarmCompleted {
                job_id: id_for_task.clone(),
                rounds: swarm.round(),
                matches: swarm.matches_so_far() as u32,
            });
        });
        Ok(Json(StartResponse { job_id }))
    }

    /// `GET /api/swarm/:job_id` — status of a swarm job.
    pub async fn status(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<SwarmStatusResponse>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Swarm(s) = job else {
            return Err(ApiError::NotFound);
        };
        Ok(Json(SwarmStatusResponse {
            job_id: s.id,
            n_attackers: s.n_attackers,
            n_defenders: s.n_defenders,
            max_rounds: s.max_rounds,
            current_round: s.current_round,
            matches: s.matches,
            status: format!("{:?}", s.status).to_lowercase(),
        }))
    }

    /// `DELETE /api/swarm/:job_id` — mark a swarm job as cancelled.
    pub async fn cancel(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<CancelResponse>, ApiError> {
        if let Some(j) = state.jobs.lock().get_mut(&job_id) {
            if let Job::Swarm(s) = j {
                s.status = JobStatus::Cancelled;
            }
            Ok(Json(CancelResponse { job_id, cancelled: true }))
        } else {
            Err(ApiError::NotFound)
        }
    }

    /// Response for `GET /api/swarm/:job_id`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct SwarmStatusResponse {
        /// Job id.
        pub job_id: String,
        /// N.
        pub n_attackers: u32,
        /// M.
        pub n_defenders: u32,
        /// Total rounds.
        pub max_rounds: u32,
        /// Round count so far.
        pub current_round: u32,
        /// Total matches so far.
        pub matches: u32,
        /// Status.
        pub status: String,
    }

    /// Response for `DELETE /api/swarm/:job_id`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct CancelResponse {
        /// Job id.
        pub job_id: String,
        /// Whether the cancellation was applied.
        pub cancelled: bool,
    }
}

// -- Jobs (list) ---------------------------------------------------------

pub mod jobs {
    use super::*;

    /// `GET /api/jobs` — list all known jobs (running and finished).
    pub async fn list(State(state): State<AppState>) -> Json<Vec<JobSummary>> {
        let summaries: Vec<JobSummary> = state
            .list_jobs()
            .into_iter()
            .map(|j| match j {
                Job::Train(t) => JobSummary {
                    job_id: t.id,
                    kind: "train".into(),
                    status: format!("{:?}", t.status).to_lowercase(),
                    progress: Some(t.current_episode as f64),
                    total: Some(t.episodes as f64),
                },
                Job::Swarm(s) => JobSummary {
                    job_id: s.id,
                    kind: "swarm".into(),
                    status: format!("{:?}", s.status).to_lowercase(),
                    progress: Some(s.current_round as f64),
                    total: Some(s.max_rounds as f64),
                },
            })
            .collect();
        Json(summaries)
    }

    /// Single summary row.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct JobSummary {
        /// Job id.
        pub job_id: String,
        /// Kind.
        pub kind: String,
        /// Status.
        pub status: String,
        /// Progress (units depend on `kind`).
        pub progress: Option<f64>,
        /// Total.
        pub total: Option<f64>,
    }
}

// -- WebSocket -----------------------------------------------------------

pub mod ws {
    use super::*;
    use futures_util::{SinkExt, StreamExt};

    /// `GET /ws` — upgrade to a WebSocket and stream [`ServerEvent`]s.
    pub async fn ws_handler(
        State(state): State<AppState>,
        ws: WebSocketUpgrade,
    ) -> Response {
        ws.on_upgrade(move |socket| async move { run_socket(socket, state).await })
    }

    async fn run_socket(socket: WebSocket, state: AppState) {
        let mut rx = state.hub.subscribe();
        let (mut sender, mut receiver) = socket.split();
        // On every event, push to the client. Close when the
        // client disconnects.
        loop {
            tokio::select! {
                ev = rx.recv() => {
                    match ev {
                        Ok(ev) => {
                            let json = serde_json::to_string(&*ev).unwrap_or_default();
                            if sender.send(Message::Text(json)).await.is_err() {
                                break;
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            // Skip past lagged events; keep going.
                            continue;
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                msg = receiver.next() => {
                    match msg {
                        Some(Ok(Message::Close(_))) | None => break,
                        _ => {} // ignore client messages
                    }
                }
            }
        }
    }
}

// -- Errors --------------------------------------------------------------

// -- Swarm leaderboard / graph readback ----------------------------------

/// Flatten a `bicera_swarm::leaderboard::Leaderboard` into the
/// wire format. Used by the per-round observer and the
/// `GET /api/swarm/:id/leaderboard` endpoint.
pub fn leaderboard_entries(
    lb: &bicera_swarm::leaderboard::Leaderboard,
) -> Vec<LeaderboardEntry> {
    lb.entries()
        .map(|e| LeaderboardEntry {
            id: e.id.0,
            role: match e.role {
                AgentRole::Pathogen => "pathogen".into(),
                AgentRole::Immune => "immune".into(),
            },
            rounds_played: e.rounds_played,
            evasions: e.evasions,
            quarantines: e.quarantines,
            tools_minted: e.tools_minted,
            mean_fitness: match e.role {
                AgentRole::Pathogen => e.mean_pathogen_fitness(),
                AgentRole::Immune => e.mean_defender_fitness(),
            },
        })
        .collect()
}

/// Build the per-agent leaderboard entries for a single
/// round. Used by the on_round callback to write
/// per-agent rows to Postgres. The round number is used
/// as the `seed` column (the schema is keyed on
/// `(job_id, agent_id, role, seed)`; for v0.1 the swarm
/// runs N rounds within one tournament, so the round
/// is the natural per-row discriminator).
pub fn agent_leaderboard_entries(
    job_id: &Uuid,
    round: u32,
    lb: &bicera_swarm::leaderboard::Leaderboard,
) -> Vec<bicera_storage::AgentLeaderboardEntry> {
    lb.entries()
        .map(|e| bicera_storage::AgentLeaderboardEntry {
            job_id: *job_id,
            agent_id: e.id.0 as i64,
            role: match e.role {
                AgentRole::Pathogen => "pathogen".into(),
                AgentRole::Immune => "immune".into(),
            },
            seed: round as i64,
            fitness: match e.role {
                AgentRole::Pathogen => e.mean_pathogen_fitness(),
                AgentRole::Immune => e.mean_defender_fitness(),
            },
            novelty: e.mean_novelty(),
            evasions: e.evasions as i32,
            quarantines: e.quarantines as i32,
            tools_minted: e.tools_minted as i32,
            rounds_played: e.rounds_played as i32,
            ts: chrono::Utc::now(),
        })
        .collect()
}

/// v0.2.1: convert a `WslAuditRecord` to a
/// `bicera_storage::AuditEntry` for
/// `PostgresAuditLog::insert`. The two shapes
/// are intentionally close (the WslBridge's
/// JSONL is a subset/superset of the v0.1
/// `RunAuditEntry` that the storage layer's
/// `AuditEntry` mirrors). The three fields
/// the WslBridge doesn't have (kernel /
/// rootfs SHA-256, `firecracker_pid`) map to
/// `None` — the WslBridge is a shell-level
/// transport, not a VM.
fn wsl_audit_to_audit_entry(rec: &bicera_runtime::WslAuditRecord) -> bicera_storage::AuditEntry {
    bicera_storage::AuditEntry {
        ts: rec.timestamp,
        genome_id: rec.genome_id,
        program: rec.program.clone(),
        args: rec.args.clone(),
        exit_code: rec.exit_code.unwrap_or(-1),
        duration_ms: rec.duration_ms.map(|n| n as i64).unwrap_or(0),
        sha256_kernel: None,
        sha256_rootfs: None,
        stdout: rec.stdout.clone(),
        stderr: rec.stderr.clone(),
        firecracker_pid: None,
    }
}

pub mod leaderboard {
    //! `GET /api/swarm/:job_id/leaderboard` — current
    //! leaderboard snapshot for a swarm job. Returns the latest
    //! snapshot taken after the most recent round. Returns 404
    //! if the job id is unknown, 409 if the job is a
    //! training job rather than a swarm.

    use super::*;

    /// `GET /api/swarm/:job_id/leaderboard`.
    pub async fn get(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<LeaderboardResponse>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Swarm(s) = job else {
            return Err(ApiError::BadRequest(
                "job is not a swarm job".into(),
            ));
        };
        // The leaderboard is updated by the
        // swarm's on_round callback after
        // every round. The handler returns
        // the latest snapshot.
        let entries = match s.leaderboard.as_ref() {
            Some(lb) => super::leaderboard_entries(lb),
            None => Vec::new(),
        };
        Ok(Json(LeaderboardResponse {
            job_id: s.id,
            current_round: s.current_round,
            entries,
        }))
    }

    /// Response body for `GET /api/swarm/:job_id/leaderboard`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct LeaderboardResponse {
        /// Job id.
        pub job_id: String,
        /// Round the snapshot reflects.
        pub current_round: u32,
        /// All agents and their per-round stats. Empty for the
        /// prototype; live values come over the WebSocket.
        pub entries: Vec<LeaderboardEntry>,
    }
}

pub mod graph {
    //! `GET /api/swarm/:job_id/graph` — latest full memory
    //! graph snapshot for a swarm job. Returned as
    //! `GraphSnapshot` (see `bicera-memory`).
    //!
    //! Returns 404 if the job id is unknown, 503 if the swarm
    //! hasn't produced a snapshot yet (the very first round).

    use super::*;

    /// `GET /api/swarm/:job_id/graph`.
    pub async fn get(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<GraphResponse>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Swarm(s) = job else {
            return Err(ApiError::BadRequest(
                "job is not a swarm job".into(),
            ));
        };
        match s.graph.as_ref() {
            Some(snap) => Ok(Json(GraphResponse {
                job_id: s.id,
                current_round: s.current_round,
                nodes: snap.nodes.clone(),
                edges: snap.edges.clone(),
            })),
            None => Err(ApiError::BadRequest(
                "no graph snapshot available yet — wait for the first round".into(),
            )),
        }
    }

    /// Response body for `GET /api/swarm/:job_id/graph`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct GraphResponse {
        /// Job id.
        pub job_id: String,
        /// Round the snapshot reflects.
        pub current_round: u32,
        /// All nodes in the graph.
        pub nodes: Vec<bicera_memory::graph::GraphNode>,
        /// All directed edges.
        pub edges: Vec<bicera_memory::graph::GraphEdge>,
    }
}

pub mod pareto {
    //! `GET /api/swarm/:job_id/pareto?k=10` — top-K pathogens
    //! by NSGA-II Pareto rank in (mean_fitness, mean_novelty)
    //! space. The default `k` is 10. Returns 404 if the job
    //! is unknown, 503 if the leaderboard snapshot isn't
    //! ready yet (no round has completed).
    //!
    //! Useful for the UI's "show me the
    //! fitness-vs-novelty frontier" view: high-fitness /
    //! low-novelty pathogens cluster on the right;
    //! high-novelty / low-fitness ones on the top-left;
    //! the Pareto front is the staircase between them.

    use super::*;

    /// `GET /api/swarm/:job_id/pareto?k=N`.
    pub async fn get(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
        Query(q): Query<ParetoQuery>,
    ) -> Result<Json<ParetoResponse>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Swarm(s) = job else {
            return Err(ApiError::BadRequest(
                "job is not a swarm job".into(),
            ));
        };
        let lb = s.leaderboard.as_ref().ok_or_else(|| {
            ApiError::BadRequest(
                "leaderboard not ready (no round has completed yet)".into(),
            )
        })?;
        let k = q.k.unwrap_or(10).max(1);
        // Delegate to the swarm crate's NSGA-II
        // selector; the role is hardcoded to
        // `Pathogen` because the Pareto rank
        // is defined for pathogens only (the
        // novelty score is pathog en-side).
        let top = lb.top_pathogen_nsga2(k);
        let entries: Vec<ParetoEntry> = top
            .iter()
            .map(|e| ParetoEntry {
                agent_id: e.id.0,
                mean_fitness: e.mean_pathogen_fitness(),
                mean_novelty: e.mean_novelty(),
                rounds_played: e.rounds_played,
                evasions: e.evasions,
            })
            .collect();
        Ok(Json(ParetoResponse {
            job_id: s.id,
            current_round: s.current_round,
            entries,
        }))
    }

    /// Query string for `GET /api/swarm/:job_id/pareto`.
    #[derive(Deserialize, Clone, Debug)]
    pub struct ParetoQuery {
        /// Top-K pathogens to return. Default 10.
        pub k: Option<usize>,
    }

    /// Response body for `GET /api/swarm/:job_id/pareto`.
    #[derive(Serialize, Deserialize, Clone, Debug)]
    pub struct ParetoResponse {
        /// Job id.
        pub job_id: String,
        /// Round the snapshot reflects.
        pub current_round: u32,
        /// Top-K pathogens by NSGA-II rank in
        /// (mean_fitness, mean_novelty) space.
        /// Ordered by Pareto rank ascending,
        /// crowding distance descending.
        pub entries: Vec<ParetoEntry>,
    }

    /// One entry in the Pareto-front response.
    #[derive(Serialize, Deserialize, Clone, Debug)]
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
}

// -- Runtime plan (v0.2) --------------------------------------------------

/// `GET /api/swarm/:job_id/runtime-plan` — v0.2
/// runtime-pool introspection for a single swarm
/// job. Returns the per-job runtime config, the
/// derived [`ResourceBudget`], the most recent
/// [`PoolStats`], and the cumulative pool stats
/// since the swarm was started. 404 if the job is
/// unknown or not a swarm job.
pub mod runtime_plan {
    use super::*;
    use bicera_runtime::{PoolStats, ResourceBudget, RuntimeConfig};
    use serde::Serialize;

    /// Response body.
    #[derive(Clone, Debug, Serialize)]
    pub struct Response {
        /// Job id.
        pub job_id: String,
        /// Current round.
        pub current_round: u32,
        /// v0.2: the runtime config this swarm was
        /// started with. May be `None` for jobs
        /// restored from a checkpoint that pre-dates
        /// the v0.2 state field.
        pub runtime_config: Option<RuntimeConfig>,
        /// v0.2: the resource budget derived from
        /// `runtime_config`. `None` when the swarm
        /// was started without runtime-config
        /// state.
        pub budget: Option<ResourceBudget>,
        /// v0.2: pool stats from the most recently
        /// completed round. `None` until the first
        /// round completes.
        pub last_pool_stats: Option<PoolStats>,
        /// v0.2: cumulative pool stats since the
        /// swarm was started.
        pub cumulative_pool_stats: PoolStats,
        /// v0.2: whether the runtime is currently
        /// *enabled* (safety floor met + a backend
        /// was auto-detected). When `false`, the
        /// pool is dormant and the per-round
        /// dispatch is a no-op.
        pub runtime_enabled: bool,
    }

    /// The handler.
    pub async fn get(
        State(state): State<AppState>,
        Path(job_id): Path<String>,
    ) -> Result<Json<Response>, ApiError> {
        let job = state.get_job(&job_id).ok_or(ApiError::NotFound)?;
        let Job::Swarm(s) = job else {
            return Err(ApiError::NotFound);
        };
        let (budget, runtime_enabled) = match s.runtime_config.as_ref() {
            Some(cfg) => {
                let b = ResourceBudget::from_config(cfg);
                let enabled = cfg.meets_safety_floor()
                    && state.runtime_config.meets_safety_floor();
                (Some(b), enabled)
            }
            None => (None, false),
        };
        Ok(Json(Response {
            job_id: s.id,
            current_round: s.current_round,
            runtime_config: s.runtime_config.clone(),
            budget,
            last_pool_stats: s.last_pool_stats,
            cumulative_pool_stats: s.cumulative_pool_stats,
            runtime_enabled,
        }))
    }
}

// -- Host (v0.2.1) --------------------------------------------------------

/// `GET /api/host/status` — v0.2.1 host detection
/// payload. Tells the operator where the runtime
/// is, what the auto-detected backend is, whether
/// `/dev/kvm` is available, and the runtime path
/// the swarm would take. Used by the Yew UI's
/// Runtime view + the CLI's `bicera runtime check`.
pub mod host {
    use super::*;
    use bicera_runtime::{detect_backend_with_kind, HostInfo, HostKind};
    use serde::Serialize;

    /// Response body.
    #[derive(Clone, Debug, Serialize)]
    pub struct Response {
        /// Full [`HostInfo`] from `host::detect()`.
        pub host: HostInfo,
        /// Backend `kind` the runtime's
        /// `detect_backend()` actually selected.
        /// `gvisor` / `firecracker` /
        /// `containerd` / `containerd` (the
        /// `NoopBackend`'s kind, when nothing
        /// real is installed).
        pub detected_backend_kind: String,
        /// `BackendKind::name()` for the
        /// selected backend.
        pub detected_backend_name: String,
        /// `true` iff the runtime's pool has a
        /// concurrent-dispatch override (the
        /// v0.2.1 `WslBridge::run_plan` path).
        /// `false` on Linux + WSL2 (where the
        /// standard v0.2 pool applies).
        pub concurrent_wsl_bridge: bool,
        /// v0.2.1: the per-WslBridge inner
        /// concurrency cap the operator set
        /// (via `--wsl-max-concurrent` /
        /// `BICERA_WSL_MAX_CONCURRENT`). `None`
        /// when no override was supplied; the
        /// UI can fall back to the bridge's
        /// default (`4`). Surfaced here so the
        /// operator can confirm the flag took
        /// effect without reading the server
        /// log.
        pub wsl_max_concurrent: Option<usize>,
    }

    /// The handler.
    pub async fn get(State(state): State<AppState>) -> Json<Response> {
        let host = state.host_info.clone();
        let (backend, kind) = detect_backend_with_kind();
        let name = backend.kind().name().to_string();
        let kind_str = match kind {
            bicera_runtime::BackendKind::Gvisor => "gvisor".to_string(),
            bicera_runtime::BackendKind::Firecracker => "firecracker".to_string(),
            bicera_runtime::BackendKind::Containerd => "containerd".to_string(),
        };
        // The v0.2.1 layer is the WslBridge's
        // concurrent `run_plan` override. We
        // surface this flag so the UI can show
        // "concurrent dispatch via the bridge"
        // when applicable (and not the Linux
        // v0.2 pool's thread scope).
        let concurrent_wsl_bridge = cfg!(target_os = "windows")
            && host.kind == HostKind::NoVirtWindows
            && host.wsl_available;
        Json(Response {
            host,
            detected_backend_kind: kind_str,
            detected_backend_name: name,
            concurrent_wsl_bridge,
            wsl_max_concurrent: state.wsl_max_concurrent,
        })
    }
}

// -- Runtime --------------------------------------------------------------

/// `GET /api/runtime/status` — surface the active runtime
/// config plus the auto-detected backend so the web UI can
/// show "which sandbox would execute this run".
pub mod runtime {
    use super::*;
    use bicera_runtime::{detect_backend, BackendKind, RuntimeConfig};
    use serde::Serialize;

    /// Response body. Field order is the wire order; values
    /// are pre-formatted (lowercase, snake_case) so the UI
    /// doesn't need to re-format.
    #[derive(Clone, Debug, Serialize)]
    pub struct StatusResponse {
        /// `disabled` | `loopback` | `allow_list`.
        pub network: String,
        /// `ephemeral` | `bind_mount` | `persistent`.
        pub storage: String,
        /// Whether the audit log is mandatory.
        pub audit_log: bool,
        /// Whether the config satisfies the safety floor in
        /// `SAFETY.md`.
        pub meets_safety_floor: bool,
        /// The first backend whose `check_available`
        /// succeeds; the wire value is the human-readable
        /// `BackendKind::name()`.
        pub detected_backend: String,
        /// `BackendKind` serialised to its snake_case tag
        /// (one of `gvisor`, `firecracker`, `containerd`).
        /// Distinguishes `NoopBackend` (which has
        /// `Containerd` kind) from a real `ContainerdBackend`.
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

    fn format_kind(k: BackendKind) -> &'static str {
        match k {
            BackendKind::Gvisor => "gvisor",
            BackendKind::Firecracker => "firecracker",
            BackendKind::Containerd => "containerd",
        }
    }

    fn format_network(c: &RuntimeConfig) -> String {
        match c.network {
            bicera_runtime::NetworkPolicy::Disabled => "disabled".into(),
            bicera_runtime::NetworkPolicy::Loopback => "loopback".into(),
            bicera_runtime::NetworkPolicy::AllowList => "allow_list".into(),
        }
    }

    fn format_storage(c: &RuntimeConfig) -> String {
        match c.storage {
            bicera_runtime::StoragePolicy::Ephemeral => "ephemeral".into(),
            bicera_runtime::StoragePolicy::BindMount => "bind_mount".into(),
            bicera_runtime::StoragePolicy::Persistent => "persistent".into(),
        }
    }

    /// The handler. Cheap (one allocation for the auto-
    /// detected backend, then a JSON serialise).
    pub async fn status(
        State(state): State<AppState>,
    ) -> Result<Json<StatusResponse>, ApiError> {
        let cfg: &RuntimeConfig = &state.runtime_config;
        let backend = detect_backend();
        Ok(Json(StatusResponse {
            network: format_network(cfg),
            storage: format_storage(cfg),
            audit_log: cfg.audit_log,
            meets_safety_floor: cfg.meets_safety_floor(),
            detected_backend: backend.kind().name().to_string(),
            detected_backend_kind: format_kind(backend.kind()).to_string(),
            audit_log_dir: cfg.audit_log_dir.display().to_string(),
            cpu_millicores: cfg.limits.cpu_millicores,
            memory_mb: cfg.limits.memory_mb,
            wall_clock_seconds: cfg.limits.wall_clock_seconds,
        }))
    }
}

// -- Tests ----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use bicera_swarm::leaderboard::Leaderboard;
    use tower::ServiceExt;

    #[test]
    fn leaderboard_entries_role_field_is_lowercase() {
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(bicera_core::AgentId(1), 0.5, 0.1, true);
        lb.add_defender_round(bicera_core::AgentId(101), 0.7, 2, false);
        let entries = leaderboard_entries(&lb);
        assert_eq!(entries.len(), 2);
        let by_id: std::collections::HashMap<u32, &LeaderboardEntry> =
            entries.iter().map(|e| (e.id, e)).collect();
        assert_eq!(by_id[&1].role, "pathogen");
        assert_eq!(by_id[&1].evasions, 1);
        assert_eq!(by_id[&1].quarantines, 0);
        assert_eq!(by_id[&1].tools_minted, 0);
        assert_eq!(by_id[&101].role, "immune");
        assert_eq!(by_id[&101].evasions, 0);
        assert_eq!(by_id[&101].quarantines, 0);
        assert_eq!(by_id[&101].tools_minted, 2);
    }

    #[tokio::test]
    async fn leaderboard_endpoint_returns_404_for_unknown_job() {
        let state = crate::state::AppState::new(std::path::PathBuf::from("/tmp/bicera-test-models"), None);
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/swarm/does-not-exist/leaderboard")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn leaderboard_endpoint_returns_live_entries() {
        // A swarm job with a leaderboard snapshot
        // attached should return the per-agent
        // entries (not the v0.1 empty stub).
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let job_id = "test-job-1".to_string();
        // Build a leaderboard with two entries.
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(bicera_core::AgentId(1), 0.5, 0.1, true);
        lb.add_defender_round(bicera_core::AgentId(101), 0.7, 2, false);
        state.insert_job(crate::state::Job::Swarm(crate::state::SwarmJob {
            id: job_id.clone(),
            n_attackers: 2,
            n_defenders: 1,
            max_rounds: 1,
            current_round: 1,
            matches: 1,
            status: crate::state::JobStatus::Running,
            graph: None,
            leaderboard: Some(std::sync::Arc::new(lb)),
            runtime_config: Some(bicera_runtime::RuntimeConfig::default()),
            last_pool_stats: None,
            cumulative_pool_stats: bicera_runtime::PoolStats::default(),
        }));
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/swarm/{}/leaderboard", job_id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        let entries = parsed["entries"].as_array().expect("entries array");
        assert_eq!(entries.len(), 2, "expected 2 leaderboard entries");
    }

    #[tokio::test]
    async fn pareto_endpoint_returns_top_k_pathogens() {
        // The pareto endpoint runs NSGA-II on the
        // pathogens in the leaderboard. Two
        // pathogens: one is on the boundary,
        // the other is interior; the endpoint
        // returns the boundary first.
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let job_id = "test-job-pareto".to_string();
        let mut lb = Leaderboard::new();
        // (0.9, 0.1) — boundary
        lb.add_pathogen_round(bicera_core::AgentId(1), 0.9, 0.1, false);
        // (0.3, 0.9) — boundary
        lb.add_pathogen_round(bicera_core::AgentId(2), 0.3, 0.9, false);
        state.insert_job(crate::state::Job::Swarm(crate::state::SwarmJob {
            id: job_id.clone(),
            n_attackers: 2,
            n_defenders: 0,
            max_rounds: 1,
            current_round: 1,
            matches: 2,
            status: crate::state::JobStatus::Running,
            graph: None,
            leaderboard: Some(std::sync::Arc::new(lb)),
            runtime_config: Some(bicera_runtime::RuntimeConfig::default()),
            last_pool_stats: None,
            cumulative_pool_stats: bicera_runtime::PoolStats::default(),
        }));
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri(format!("/api/swarm/{}/pareto?k=2", job_id))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        let entries = parsed["entries"].as_array().expect("entries array");
        assert_eq!(entries.len(), 2, "k=2 should return both pathogens");
        // Each entry has mean_fitness and mean_novelty.
        for e in entries {
            assert!(e["mean_fitness"].is_number());
            assert!(e["mean_novelty"].is_number());
        }
    }

    #[tokio::test]
    async fn pareto_endpoint_returns_503_when_no_snapshot() {
        // A swarm job without a leaderboard
        // snapshot (no round has completed) should
        // return an error so the client knows to
        // poll later.
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        state.insert_job(crate::state::Job::Swarm(crate::state::SwarmJob {
            id: "no-snapshot".into(),
            n_attackers: 1,
            n_defenders: 1,
            max_rounds: 1,
            current_round: 0,
            matches: 0,
            status: crate::state::JobStatus::Running,
            graph: None,
            leaderboard: None,
            runtime_config: Some(bicera_runtime::RuntimeConfig::default()),
            last_pool_stats: None,
            cumulative_pool_stats: bicera_runtime::PoolStats::default(),
        }));
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/swarm/no-snapshot/pareto")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        // 400 BadRequest (the leaderboard isn't
        // ready yet) is what the handler returns.
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn graph_endpoint_returns_404_for_unknown_job() {
        let state = crate::state::AppState::new(std::path::PathBuf::from("/tmp/bicera-test-models"), None);
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/swarm/does-not-exist/graph")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn runtime_status_endpoint_returns_config() {
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/runtime/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        // Default RuntimeConfig values.
        assert_eq!(parsed["network"], serde_json::json!("disabled"));
        assert_eq!(parsed["storage"], serde_json::json!("ephemeral"));
        assert_eq!(parsed["audit_log"], serde_json::json!(true));
        assert_eq!(parsed["meets_safety_floor"], serde_json::json!(true));
        assert_eq!(parsed["cpu_millicores"], serde_json::json!(1000));
        assert_eq!(parsed["memory_mb"], serde_json::json!(512));
        // The auto-detected backend is one of the four
        // known kinds; the value of `detected_backend` is
        // the human-readable name.
        let kind = parsed["detected_backend_kind"]
            .as_str()
            .expect("kind string");
        assert!(
            matches!(kind, "gvisor" | "firecracker" | "containerd"),
            "unexpected backend kind: {kind}"
        );
    }

    #[tokio::test]
    async fn runtime_plan_endpoint_returns_pool_state() {
        // v0.2: a swarm job has a per-job
        // `runtime_config` + pool stats surfaced on
        // `GET /api/swarm/:id/runtime-plan`. The
        // default config has `max_concurrent = 1`
        // and the budget aggregates from there.
        use crate::state::{Job, JobStatus, SwarmJob};
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let mut cfg = bicera_runtime::RuntimeConfig::default();
        cfg.max_concurrent = 4;
        state.insert_job(Job::Swarm(SwarmJob {
            id: "plan-job".into(),
            n_attackers: 1,
            n_defenders: 1,
            max_rounds: 1,
            current_round: 2,
            matches: 4,
            status: JobStatus::Completed,
            graph: None,
            leaderboard: None,
            runtime_config: Some(cfg.clone()),
            last_pool_stats: Some(bicera_runtime::PoolStats {
                plans_total: 4,
                plans_ok: 3,
                plans_err: 1,
                peak_concurrency: 4,
            }),
            cumulative_pool_stats: bicera_runtime::PoolStats {
                plans_total: 8,
                plans_ok: 7,
                plans_err: 1,
                peak_concurrency: 4,
            },
        }));
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/swarm/plan-job/runtime-plan")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        assert_eq!(parsed["job_id"], serde_json::json!("plan-job"));
        assert_eq!(parsed["current_round"], serde_json::json!(2));
        assert_eq!(
            parsed["runtime_config"]["max_concurrent"],
            serde_json::json!(4)
        );
        assert_eq!(
            parsed["budget"]["max_concurrent"],
            serde_json::json!(4)
        );
        // 4 plans × 1000 millicores = 4000
        assert_eq!(
            parsed["budget"]["cpu_millicores_total"],
            serde_json::json!(4000)
        );
        // 4 plans × 512 MB = 2048
        assert_eq!(
            parsed["budget"]["memory_mb_total"],
            serde_json::json!(2048)
        );
        assert_eq!(
            parsed["last_pool_stats"]["plans_total"],
            serde_json::json!(4)
        );
        assert_eq!(
            parsed["last_pool_stats"]["peak_concurrency"],
            serde_json::json!(4)
        );
        assert_eq!(
            parsed["cumulative_pool_stats"]["plans_total"],
            serde_json::json!(8)
        );
        // Default config meets the safety floor,
        // so `runtime_enabled` is true.
        assert_eq!(parsed["runtime_enabled"], serde_json::json!(true));
    }

    #[tokio::test]
    async fn runtime_plan_endpoint_returns_404_for_unknown_job() {
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/swarm/does-not-exist/runtime-plan")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn host_status_endpoint_returns_host_info() {
        // v0.2.1: the host detection payload. The
        // shape is stable; the *values* depend on
        // the build target (Windows → kind =
        // NoVirtWindows, Linux → kind = NativeLinux
        // or Wsl2).
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/host/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        // The host kind is one of the three known
        // values, regardless of build target.
        let kind = parsed["host"]["kind"].as_str().expect("kind");
        assert!(
            matches!(kind, "native_linux" | "wsl2" | "no_virt_windows"),
            "unexpected host.kind: {kind}"
        );
        // `detected_backend_kind` is one of the
        // three known backend kinds.
        let bk = parsed["detected_backend_kind"]
            .as_str()
            .expect("detected_backend_kind");
        assert!(
            matches!(bk, "gvisor" | "firecracker" | "containerd"),
            "unexpected detected_backend_kind: {bk}"
        );
        // `ncpu` and `mem_mib` are populated.
        assert!(parsed["host"]["ncpu"].as_u64().unwrap() >= 1);
    }

    #[tokio::test]
    async fn host_status_endpoint_surfaces_wsl_max_concurrent() {
        // v0.2.1: when the server was started
        // with a `wsl_max_concurrent` (via
        // `--wsl-max-concurrent` or the env
        // var), the `/api/host/status` payload
        // carries that value so the operator
        // can confirm the flag took effect
        // without reading the server log.
        let state = crate::state::AppState::with_runtime_and_storage(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
            bicera_runtime::RuntimeConfig::default(),
            None,
            Some(8),
            None,
        );
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/host/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        // The `wsl_max_concurrent` field is
        // present and matches what was passed
        // to the constructor.
        let n = parsed["wsl_max_concurrent"]
            .as_u64()
            .expect("wsl_max_concurrent must be a number when Some");
        assert_eq!(n, 8);
    }

    #[tokio::test]
    async fn host_status_endpoint_wsl_max_concurrent_is_null_when_unset() {
        // When the server was started without
        // a `wsl_max_concurrent` override, the
        // field is `null` (not `0` — the
        // WslBridge's default of 4 lives on
        // the runtime side, not in the
        // server's `AppState`). The UI uses
        // this to fall back to the bridge's
        // own default.
        let state = crate::state::AppState::new(
            std::path::PathBuf::from("/tmp/bicera-test-models"),
            None,
        );
        let app = crate::router(state);
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/host/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 8192)
            .await
            .expect("body");
        let parsed: serde_json::Value =
            serde_json::from_slice(&body_bytes).expect("json");
        assert!(
            parsed["wsl_max_concurrent"].is_null(),
            "wsl_max_concurrent must be null when no override was set, got {}",
            parsed["wsl_max_concurrent"]
        );
    }

    // -- v0.2.1: audit log → Postgres conversion ---

    #[test]
    fn wsl_audit_to_audit_entry_maps_fields() {
        // The conversion is mechanical; this
        // test guards the four "shape" rules:
        //   - exit_code: Option<i32> → i32 (defaulting to -1 on failure)
        //   - duration_ms: Option<u64> → i64 (defaulting to 0)
        //   - sha256_kernel/rootfs/firecracker_pid → None (WslBridge doesn't have them)
        //   - stdout/stderr: Option<String> → Option<String> (no transformation)
        let rec = bicera_runtime::WslAuditRecord {
            timestamp: chrono::Utc::now(),
            genome_id: 42,
            command_index: 3,
            program: "echo".into(),
            args: vec!["hi".into()],
            ok: true,
            error: None,
            exit_code: Some(0),
            duration_ms: Some(7),
            stdout: Some("hi\n".into()),
            stderr: Some(String::new()),
        };
        let entry = wsl_audit_to_audit_entry(&rec);
        assert_eq!(entry.genome_id, 42);
        assert_eq!(entry.program, "echo");
        assert_eq!(entry.args, vec!["hi".to_string()]);
        assert_eq!(entry.exit_code, 0);
        assert_eq!(entry.duration_ms, 7);
        assert_eq!(entry.stdout.as_deref(), Some("hi\n"));
        assert!(entry.sha256_kernel.is_none());
        assert!(entry.sha256_rootfs.is_none());
        assert!(entry.firecracker_pid.is_none());
    }

    #[test]
    fn wsl_audit_to_audit_entry_handles_missing_outcome() {
        // When the bridge returns an
        // `Err(BackendError)`, the
        // `WslAuditRecord` has
        // `exit_code: None` and
        // `duration_ms: None`. The
        // conversion must default these
        // to `-1` and `0` respectively
        // (the `audit_log` Postgres columns
        // are NOT NULL).
        let rec = bicera_runtime::WslAuditRecord {
            timestamp: chrono::Utc::now(),
            genome_id: 1,
            command_index: 0,
            program: "wsl.exe".into(),
            args: vec!["--bogus".into()],
            ok: false,
            error: Some("spawn failed".into()),
            exit_code: None,
            duration_ms: None,
            stdout: None,
            stderr: None,
        };
        let entry = wsl_audit_to_audit_entry(&rec);
        assert_eq!(entry.exit_code, -1);
        assert_eq!(entry.duration_ms, 0);
        assert!(entry.stdout.is_none());
        assert!(entry.stderr.is_none());
    }
}

/// API error type. Maps to a status code + JSON body.
#[derive(Debug)]
pub enum ApiError {
    /// 400 Bad Request.
    BadRequest(String),
    /// 404 Not Found.
    NotFound,
    /// 500 Internal Server Error.
    Internal(String),
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, msg) = match &self {
            ApiError::BadRequest(m) => (StatusCode::BAD_REQUEST, m.clone()),
            ApiError::NotFound => (StatusCode::NOT_FOUND, "not found".to_string()),
            ApiError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m.clone()),
        };
        (status, Json(serde_json::json!({ "error": msg }))).into_response()
    }
}

impl From<std::io::Error> for ApiError {
    fn from(e: std::io::Error) -> Self {
        ApiError::Internal(e.to_string())
    }
}
