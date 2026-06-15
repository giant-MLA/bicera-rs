//! Application state shared between handlers.

use crate::events::ServerEvent;
use bicera_memory::graph::GraphSnapshot;
use bicera_swarm::Leaderboard;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::broadcast;
use uuid::Uuid;

/// A running or completed job.
#[derive(Clone, Debug)]
pub enum Job {
    /// A training job.
    Train(TrainJob),
    /// A swarm job.
    Swarm(SwarmJob),
}

impl Job {
    /// Job id.
    pub fn id(&self) -> &str {
        match self {
            Job::Train(t) => &t.id,
            Job::Swarm(s) => &s.id,
        }
    }

    /// Job kind as a string.
    pub fn kind(&self) -> &'static str {
        match self {
            Job::Train(_) => "train",
            Job::Swarm(_) => "swarm",
        }
    }
}

/// In-flight training job metadata.
#[derive(Clone, Debug)]
pub struct TrainJob {
    /// Job id.
    pub id: String,
    /// Role.
    pub role: bicera_rl::TrainRole,
    /// Total rollouts to run.
    pub episodes: usize,
    /// Current episode (0-based, advances as progress events fire).
    pub current_episode: usize,
    /// Job status.
    pub status: JobStatus,
    /// Path to the saved checkpoint (set on completion).
    pub checkpoint_path: Option<String>,
    /// Last error message (set on failure).
    pub error: Option<String>,
}

/// In-flight swarm job metadata.
#[derive(Clone, Debug)]
pub struct SwarmJob {
    /// Job id.
    pub id: String,
    /// N attackers.
    pub n_attackers: u32,
    /// M defenders.
    pub n_defenders: u32,
    /// Rounds.
    pub max_rounds: u32,
    /// Current round.
    pub current_round: u32,
    /// Total matches.
    pub matches: u32,
    /// Status.
    pub status: JobStatus,
    /// Latest full graph snapshot. Updated by the swarm
    /// coordinator after each round; served by
    /// `GET /api/swarm/:id/graph`.
    pub graph: Option<GraphSnapshot>,
    /// Latest full leaderboard snapshot. Updated by
    /// the swarm's on_round callback after each round;
    /// served by `GET /api/swarm/:id/leaderboard`
    /// and `GET /api/swarm/:id/pareto`. `None`
    /// until the first round completes.
    pub leaderboard: Option<Arc<Leaderboard>>,
    /// v0.2: the runtime config this swarm was started
    /// with. The server surfaces this on
    /// `GET /api/swarm/:id/runtime-plan` so the
    /// operator can see the pool size, the resource
    /// budget, and the per-round stats without
    /// inspecting the audit log. `None` for
    /// swarms that were started before the v0.2
    /// server-side state was added (or for jobs
    /// restored from a checkpoint).
    pub runtime_config: Option<bicera_runtime::RuntimeConfig>,
    /// v0.2: the latest `PoolStats` from the most
    /// recently completed round. `None` until the
    /// first round's pool dispatch lands.
    pub last_pool_stats: Option<bicera_runtime::PoolStats>,
    /// v0.2: cumulative pool stats since the swarm
    /// was started. The server reads this for the
    /// `/api/swarm/:id/runtime-plan` payload.
    pub cumulative_pool_stats: bicera_runtime::PoolStats,
}

/// Job status.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JobStatus {
    /// Currently running.
    Running,
    /// Finished successfully.
    Completed,
    /// Failed with an error.
    Failed,
    /// Cancelled by the client.
    Cancelled,
}

/// The event hub: a tokio broadcast channel. WebSocket subscribers
/// receive every event; the `/api/train` status endpoint reflects
/// the latest state.
#[derive(Clone)]
pub struct EventHub {
    tx: broadcast::Sender<Arc<ServerEvent>>,
}

impl EventHub {
    /// Build a new hub with the given channel capacity.
    pub fn new(capacity: usize) -> Self {
        let (tx, _rx) = broadcast::channel(capacity);
        Self { tx }
    }

    /// Subscribe a new WebSocket connection.
    pub fn subscribe(&self) -> broadcast::Receiver<Arc<ServerEvent>> {
        self.tx.subscribe()
    }

    /// Broadcast an event. Returns the number of receivers that
    /// saw the event.
    pub fn broadcast(&self, ev: ServerEvent) -> usize {
        self.tx.send(Arc::new(ev)).unwrap_or(0)
    }
}

/// Top-level app state. Cheap to clone (everything inside is
/// behind an `Arc` or a `Mutex`).
#[derive(Clone)]
pub struct AppState {
    /// Live jobs.
    pub jobs: Arc<Mutex<HashMap<String, Job>>>,
    /// Event hub.
    pub hub: EventHub,
    /// Directory where model checkpoints live.
    pub model_dir: PathBuf,
    /// Directory where the Yew SPA bundle lives (optional).
    pub ui_dir: Option<PathBuf>,
    /// The runtime config the server was started with.
    /// Surfaced via `GET /api/runtime/status`. Shared
    /// immutably (the config is set once at startup).
    pub runtime_config: Arc<bicera_runtime::RuntimeConfig>,
    /// v0.2.1: host detection result. Computed once
    /// at startup, served via
    /// `GET /api/host/status`. The v0.2 pool +
    /// the v0.2.1 `WslBridge` both consult this
    /// (the bridge when it's the active backend;
    /// the pool when it's not). The state holds
    /// a copy so the API handlers don't have to
    /// re-probe on every request.
    pub host_info: bicera_runtime::HostInfo,
    /// Optional Postgres storage handle. When
    /// `Some`, the server writes per-agent leaderboard
    /// rows after every round and serves
    /// `GET /api/swarm/:id/pareto` from the in-memory
    /// snapshot (the SQL is for durability, not
    /// read-through — v0.1 of the storage layer is
    /// write-through only).
    pub storage: Option<Arc<bicera_storage::Storage>>,
    /// v0.2.1: the per-WslBridge inner concurrency cap
    /// supplied by the operator (via `--wsl-max-concurrent`
    /// or `BICERA_WSL_MAX_CONCURRENT`). The server
    /// surfaces this on `/api/host/status` (so the
    /// UI can show the configured value) and the
    /// swarm coordinator's WslBridge reads the
    /// matching env var at construction time. `None`
    /// means "no operator override; use the WslBridge
    /// default of 4".
    pub wsl_max_concurrent: Option<usize>,
    /// v0.3: the long-lived `WorkerPool` size
    /// the operator set on the CLI / env
    /// var. `None` means "use the v0.2
    /// oneshot path" — every
    /// `run_plans_concurrent` call boots a
    /// fresh VM per plan. `Some(n)`
    /// activates the v0.3 worker pool with
    /// `n` workers prepared once and
    /// reused across many calls.
    pub worker_pool_size: Option<usize>,
}

impl AppState {
    /// Build a new state with the given model and UI directories
    /// and the default runtime config.
    pub fn new(model_dir: PathBuf, ui_dir: Option<PathBuf>) -> Self {
        Self::with_runtime_and_storage(
            model_dir,
            ui_dir,
            bicera_runtime::RuntimeConfig::default(),
            None,
            None,
            None,
        )
    }

    /// Build a new state with an explicit runtime config. Used
    /// by the binary's `main` to plumb a custom config from
    /// the CLI flags.
    pub fn with_runtime(
        model_dir: PathBuf,
        ui_dir: Option<PathBuf>,
        runtime_config: bicera_runtime::RuntimeConfig,
    ) -> Self {
        Self::with_runtime_and_storage(model_dir, ui_dir, runtime_config, None, None, None)
    }

    /// Build a new state with an explicit runtime config
    /// **and** an optional Postgres storage handle. The
    /// storage handle is `Arc`-shaped so the per-round
    /// callback can hold a clone without re-constructing
    /// the pool.
    ///
    /// v0.2.1: `wsl_max_concurrent` is the per-WslBridge
    /// inner concurrency cap the operator set on the
    /// CLI / env var. Stored on `AppState` so the
    /// `/api/host/status` handler can report it; the
    /// actual env-var injection for the WslBridge
    /// happens in [`crate::run`] before this
    /// constructor is called.
    ///
    /// v0.3: `worker_pool_size` is the long-lived
    /// `WorkerPool` size the operator set on the CLI
    /// / env var. The actual env-var injection for
    /// the swarm coordinator happens in [`crate::run`]
    /// before this constructor is called.
    pub fn with_runtime_and_storage(
        model_dir: PathBuf,
        ui_dir: Option<PathBuf>,
        runtime_config: bicera_runtime::RuntimeConfig,
        storage: Option<Arc<bicera_storage::Storage>>,
        wsl_max_concurrent: Option<usize>,
        worker_pool_size: Option<usize>,
    ) -> Self {
        // Probe the host once at startup. The
        // probe is cheap (a few stat calls +
        // on Windows, a single `reg.exe` read)
        // and side-effect-free; calling it
        // per-request would be wasted work.
        let host_info = bicera_runtime::detect_host();
        Self {
            jobs: Arc::new(Mutex::new(HashMap::new())),
            hub: EventHub::new(1024),
            model_dir,
            ui_dir,
            runtime_config: Arc::new(runtime_config),
            host_info,
            storage,
            wsl_max_concurrent,
            worker_pool_size,
        }
    }

    /// Allocate a new job id.
    pub fn new_job_id(&self) -> String {
        Uuid::new_v4().to_string()
    }

    /// Insert a new job. Returns its id.
    pub fn insert_job(&self, job: Job) -> String {
        let id = job.id().to_string();
        self.jobs.lock().insert(id.clone(), job);
        id
    }

    /// Borrow a job.
    pub fn get_job(&self, id: &str) -> Option<Job> {
        self.jobs.lock().get(id).cloned()
    }

    /// All jobs (cloned).
    pub fn list_jobs(&self) -> Vec<Job> {
        self.jobs.lock().values().cloned().collect()
    }
}
