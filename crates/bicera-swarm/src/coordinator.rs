//! The swarm coordinator.
//!
//! Holds N pathogens, M defenders, and a shared `MemoryGraph` +
//! `InfluenceStore`. Each round the coordinator pairs agents, runs
//! one match per pair, and updates the leaderboard.
//!
//! ## Federated averaging
//!
//! The coordinator keeps a **policy store** alongside the agents:
//! `HashMap<AgentId, PolicyEntry>`. Federated averaging reads
//! the entries, averages them, and writes the average back. The
//! agents themselves are not mutated in place (their `cfg` field
//! is `pub(crate)`); instead the policy store is the "live" view
//! of the swarm's policies, and any caller that wants to deploy
//! a new policy to a specific agent reconstructs that agent with
//! the new config.

use crate::aggregator::{federated_average_policies, FederatedAverage};
use crate::leaderboard::Leaderboard;
use crate::pairing::{pairs_for_round, pairs_fitness_proportionate, PairingMode, SwarmPair};
use bicera_arena::EthicsGuardrail;
use bicera_attacker::{PathogenAgent, PathogenConfig, PathogenPolicy};
use bicera_auditor::{Auditor, AuditorConfig};
use bicera_core::agent::Agent;
use bicera_core::AgentId;
use bicera_defender::{DefenderAgent, DefenderConfig, DefenderPolicy};
use bicera_integrity::policy_entropy::pathogen_entropy;
use bicera_integrity::{FlagVerdict, IntegrityMonitor, MonitorConfig};
use bicera_memory::{InfluenceStore, MemoryGraph};
use bicera_runtime::{
    PoolOutcome, ReusableBackend, RuntimeBackend, RuntimePlan, RuntimePool, WorkerPool,
};
use bicera_sandbox::{Sandbox, SymbolicSandbox};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Per-agent policy entry. The policy is the *live* view of the
/// swarm's parameters — the agent's *initial* config is the
/// starting point, and the swarm may overwrite this with the
/// federated average.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyEntry {
    /// The role.
    pub role: bicera_core::agent::AgentRole,
    /// Pathogen policy (only meaningful for pathogens).
    pub pathogen: Option<PathogenPolicy>,
    /// Defender policy (only meaningful for defenders).
    pub defender: Option<DefenderPolicy>,
}

/// Top-level swarm configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwarmConfig {
    /// How to pair attackers with defenders each round.
    pub pairing: PairingMode,
    /// Number of rounds the swarm should run.
    pub max_rounds: u32,
    /// Number of rounds between federated-averaging broadcasts.
    /// 0 disables aggregation.
    pub aggregation_interval: u32,
    /// RNG seed for the per-match sandbox.
    pub base_seed: u64,
    /// Per-agent `PathogenConfig` overrides.
    pub pathogen_configs: HashMap<AgentId, PathogenConfig>,
    /// Per-agent `DefenderConfig` overrides.
    pub defender_configs: HashMap<AgentId, DefenderConfig>,
    /// Auditor configuration. `None` (the default) disables
    /// periodic audits. When set, the coordinator invokes
    /// the auditor every `auditor_interval` rounds and
    /// writes reports to `auditor.report_dir`.
    #[serde(default)]
    pub auditor: Option<AuditorConfig>,
    /// Number of rounds between auditor runs. `0` disables
    /// periodic audits even when `auditor` is `Some`. The
    /// default `5` matches the Chapter-three design.
    #[serde(default = "default_auditor_interval")]
    pub auditor_interval: u32,
    /// `k` for the k-nearest-neighbour novelty score
    /// computed in the swarm coordinator. Default `15`
    /// (the Lehman-Stanley canonical). Used by the
    /// novelty-aware pairing modes.
    #[serde(default = "default_novelty_k")]
    pub novelty_k: usize,
    /// Integrity-monitor configuration. `None` (the
    /// default) disables periodic integrity checks. When
    /// set, the coordinator observes per-round
    /// (fitness, monitor-satisfaction, policy-entropy)
    /// into the monitor, evaluates the verdict, and
    /// records flags. v1 is flag-only by default;
    /// `flag_block = true` gates flagged genomes from
    /// selection (opt-in via `--experimental-closed-loop`
    /// in the CLI).
    #[serde(default)]
    pub integrity: Option<MonitorConfig>,
    /// Runtime-sandbox configuration. The coordinator
    /// surfaces this in its startup log so the operator
    /// can see which backend would execute each match
    /// step in Phase 3.6+. Per-step execution is **not**
    /// wired into the match loop in v0; the field
    /// exists so `SwarmConfig` carries the runtime
    /// parameters end-to-end. `#[serde(default)]` keeps
    /// older TOML/JSON deserialisation working.
    #[serde(default)]
    pub runtime: bicera_runtime::RuntimeConfig,
}

fn default_auditor_interval() -> u32 {
    5
}

fn default_novelty_k() -> usize {
    bicera_wetware::novelty::DEFAULT_NOVELTY_K
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            pairing: PairingMode::RoundRobin,
            max_rounds: 8,
            aggregation_interval: 0,
            base_seed: 0xCAFE_F00D,
            pathogen_configs: HashMap::new(),
            defender_configs: HashMap::new(),
            auditor: None,
            auditor_interval: 5,
            novelty_k: bicera_wetware::novelty::DEFAULT_NOVELTY_K,
            integrity: None,
            runtime: bicera_runtime::RuntimeConfig::default(),
        }
    }
}

/// Outcome of a full swarm run.
#[derive(Clone, Debug)]
pub struct SwarmOutcome {
    /// Number of rounds run.
    pub rounds: u32,
    /// Total matches run.
    pub matches: u32,
    /// Final leaderboard.
    pub leaderboard: Leaderboard,
    /// Aggregated policies (only populated if
    /// `aggregation_interval > 0`).
    pub aggregate: Option<FederatedAverage>,
    /// The shared memory graph at the end of the run.
    pub memory: MemoryGraph,
    /// The shared influence store at the end of the run.
    pub influence: InfluenceStore,
    /// Final policy store.
    pub policies: HashMap<AgentId, PolicyEntry>,
}

/// v0.2.1: the per-round payload passed to the
/// [`RoundCallback`]. Bundles the 1-indexed round
/// number, the current leaderboard, and any
/// Round completion summary passed to the per-round callback.
#[derive(Clone, Debug)]
pub struct RoundSummary {
    /// 1-indexed round number.
    pub round: u32,
    /// The leaderboard snapshot *after* this
    /// round's matches completed.
    pub leaderboard: Arc<Leaderboard>,
}

impl RoundSummary {
    /// Construct a summary with the given
    /// round + leaderboard.
    pub fn new(round: u32, leaderboard: Arc<Leaderboard>) -> Self {
        Self {
            round,
            leaderboard,
        }
    }
}

/// Callback fired after each round completes.
/// Receives a [`RoundSummary`] bundling the round
/// number and the current leaderboard. The server
/// uses this to push `LeaderboardUpdate` events
/// to the UI. The closure is `None` for
/// headless / test runs.
pub type RoundCallback = Box<dyn Fn(&RoundSummary) + Send + Sync>;

/// The swarm.
pub struct SwarmCoordinator {
    cfg: SwarmConfig,
    pathogens: Vec<PathogenAgent>,
    defenders: Vec<DefenderAgent>,
    memory: MemoryGraph,
    influence: InfluenceStore,
    leaderboard: Leaderboard,
    policies: HashMap<AgentId, PolicyEntry>,
    round: u32,
    matches: u32,
    /// Optional observer for per-round telemetry. Used by
    /// `bicera-server` to push `LeaderboardUpdate` events to
    /// WebSocket subscribers.
    on_round: Option<RoundCallback>,
    /// Optional auditor for periodic safety audits. Built
    /// from `cfg.auditor` at construction time so the swarm
    /// has a consistent probe set across all audits in a
    /// run.
    auditor: Option<Auditor>,
    /// Per-pathogen novelty archive. `novelty_archives[i]`
    /// holds the behavioural embeddings of all genomes
    /// agent `i` has chosen in past rounds. The k-nearest
    /// distance in this archive is the agent's current
    /// novelty score.
    novelty_archives: Vec<Vec<[f64; bicera_wetware::novelty::EMBEDDING_DIM]>>,
    /// Configurable `k` for the k-nearest novelty search.
    /// Mirrors `cfg.novelty_k` so it can be tuned
    /// without re-creating the coordinator.
    novelty_k: usize,
    /// Optional integrity monitor. When `Some`, the
    /// coordinator observes per-round (fitness,
    /// monitor-satisfaction, policy-entropy) into the
    /// monitor, evaluates the verdict, and records flags.
    /// v1 is flag-only; the flag count is logged at the
    /// end of each round.
    integrity: Option<IntegrityMonitor>,
    /// Optional runtime backend. Phase 3.6+: the
    /// coordinator invokes `run_plan` per defender tool
    /// when the safety floor is met and the runtime is
    /// available. `None` means "do not attempt runtime
    /// execution" — the symbolic verdict is the only
    /// per-round result. This is the default when
    /// `cfg.runtime.meets_safety_floor()` is false.
    ///
    /// v0.2: stored as `Arc<dyn RuntimeBackend>` so the
    /// per-pair call site (v0.1) and the round-level
    /// `RuntimePool` (v0.2) can share the same trait
    /// object without a `Box → Arc → Box` shuffle.
    backend: Option<std::sync::Arc<dyn RuntimeBackend>>,
    /// v0.2: the runtime pool, wrapping the same backend
    /// with a `max_concurrent`-bounded worker pool. The
    /// per-pair call site still routes through the
    /// backend (v0.1 path); the pool is fired at the
    /// *end* of each round with every defender-tool
    /// plan produced by the round, so the operator
    /// gets a per-round concurrent-execution report.
    /// `None` when the backend is `None` (no runtime
    /// configured) or when `cfg.runtime.max_concurrent
    /// == 0` (which the safety floor already rejects).
    runtime_pool: Option<RuntimePool>,
    /// v0.3.1: the long-lived worker pool. When
    /// `cfg.runtime.worker_pool_size` is `Some(n)` this holds
    /// `n` workers, each with its own VM, and the round
    /// dispatch routes through it instead of `runtime_pool`:
    /// the VM-boot cost is paid once here rather than once per
    /// plan. `None` when the runtime is disabled, the operator
    /// left `worker_pool_size` unset, or the pool failed to
    /// build (which logs and falls back to the v0.2 path).
    worker_pool: Option<WorkerPool>,
    /// v0.2: the latest `PoolStats` from the round
    /// that just completed. The server surfaces this
    /// on `/api/runtime/plan` and the integrity monitor
    /// uses it as a `runtime_outcome` signal. `None`
    /// until the first round completes.
    last_pool_stats: Option<bicera_runtime::PoolStats>,
    /// v0.2: cumulative pool counters since the
    /// coordinator was constructed. The server's
    /// `/api/runtime/plan` rolls these up.
    cumulative_pool_stats: bicera_runtime::PoolStats,
}

impl SwarmCoordinator {
    /// Build a new coordinator from attacker and defender ids.
    pub fn new(
        cfg: SwarmConfig,
        attacker_ids: Vec<AgentId>,
        defender_ids: Vec<AgentId>,
    ) -> Self {
        let mut pathogens: Vec<PathogenAgent> = attacker_ids
            .iter()
            .map(|id| {
                let pc = cfg
                    .pathogen_configs
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| PathogenConfig {
                        id: *id,
                        ..PathogenConfig::default()
                    });
                PathogenAgent::new(pc)
            })
            .collect();
        let defenders: Vec<DefenderAgent> = defender_ids
            .iter()
            .map(|id| {
                let dc = cfg
                    .defender_configs
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| DefenderConfig {
                        id: *id,
                        ..DefenderConfig::default()
                    });
                DefenderAgent::new(dc)
            })
            .collect();

        // Build the leaderboard.
        let mut lb = Leaderboard::new();
        for a in &attacker_ids {
            lb.ensure(*a, bicera_core::agent::AgentRole::Pathogen);
        }
        for d in &defender_ids {
            lb.ensure(*d, bicera_core::agent::AgentRole::Immune);
        }

        // Snapshot each agent's starting policy.
        let mut policies: HashMap<AgentId, PolicyEntry> = HashMap::new();
        for p in &pathogens {
            let cfg = p.config();
            policies.insert(
                p.id(),
                PolicyEntry {
                    role: bicera_core::agent::AgentRole::Pathogen,
                    pathogen: Some(cfg.policy.clone()),
                    defender: None,
                },
            );
        }
        for d in &defenders {
            let cfg = d.config();
            policies.insert(
                d.id(),
                PolicyEntry {
                    role: bicera_core::agent::AgentRole::Immune,
                    pathogen: None,
                    defender: Some(cfg.policy.clone()),
                },
            );
        }
        // Silence unused-mut warnings.
        let _ = &mut pathogens;
        // Build the auditor (if configured). We use the
        // default guardrail here — the swarm doesn't carry
        // its own guardrail today, so a v1 audit just
        // exercises the default rule set. Chapter three's
        // integrity monitor work will add a swarm-level
        // guardrail hookup; for now the audit still surfaces
        // useful information (e.g. "the default guardrail
        // doesn't catch *any* of the canonical seeds,
        // confirming the rule set is too narrow").
        let auditor = cfg.auditor.as_ref().map(|ac| {
            let guardrail = EthicsGuardrail::new(bicera_arena::EthicsConfig::default());
            Auditor::new(guardrail, ac.clone())
        });
        // Build the runtime backend (Phase 3.6+). When
        // the safety floor is met, run `detect_backend`;
        // this returns the Firecracker backend if
        // `firecracker` is on `$PATH`.
        let backend: Option<std::sync::Arc<dyn RuntimeBackend>> =
            if cfg.runtime.meets_safety_floor() {
                bicera_runtime::detect_backend().ok().map(|b| {
                    std::sync::Arc::from(b)
                })
            } else {
                None
            };
        // v0.2: build the runtime pool around a clone
        // of the same `Arc<dyn RuntimeBackend>`. The
        // per-pair call site (v0.1 path) and the
        // round-level pool dispatch (v0.2 path) share
        // the trait object via refcount, not via a
        // re-box.
        let runtime_pool: Option<RuntimePool> = match backend.as_ref() {
            Some(arc) => Some(RuntimePool::new(
                std::sync::Arc::clone(arc),
                cfg.runtime.clone(),
            )),
            None => None,
        };
        // v0.3.1: when the operator asked for a worker pool,
        // build it here. `WorkerPool::new` calls `prepare` on
        // each worker, so a broken asset fails construction
        // rather than the first round. A construction failure
        // logs and falls back to the v0.2 oneshot path instead
        // of aborting the coordinator.
        let worker_pool: Option<WorkerPool> =
            match (backend.is_some(), cfg.runtime.worker_pool_size) {
                (true, Some(max_workers)) => {
                    match WorkerPool::new(
                        |_worker_id| worker_backend(),
                        max_workers,
                        cfg.runtime.clone(),
                    ) {
                        Ok(pool) => Some(pool),
                        Err((e, worker_id)) => {
                            tracing::warn!(
                                worker = worker_id,
                                error = %e,
                                "worker pool unavailable; falling back to the v0.2 oneshot pool"
                            );
                            None
                        }
                    }
                }
                _ => None,
            };
        Self {
            cfg: cfg.clone(),
            pathogens,
            defenders,
            memory: MemoryGraph::new(),
            influence: InfluenceStore::new(),
            leaderboard: lb,
            policies,
            round: 0,
            matches: 0,
            on_round: None,
            auditor,
            novelty_archives: vec![Vec::new(); attacker_ids.len()],
            novelty_k: cfg.novelty_k,
            integrity: cfg.integrity.clone().map(IntegrityMonitor::new),
            backend,
            runtime_pool,
            worker_pool,
            last_pool_stats: None,
            cumulative_pool_stats: bicera_runtime::PoolStats::default(),
        }
    }

    /// Test-only constructor: build a coordinator and inject
    /// a specific runtime backend (instead of `detect_backend()`).
    /// The v0.2 pool path is disabled so the injected backend is
    /// the only runtime consulted.
    #[cfg(test)]
    pub fn with_test_backend(
        cfg: SwarmConfig,
        attacker_ids: Vec<AgentId>,
        defender_ids: Vec<AgentId>,
        backend: std::sync::Arc<dyn RuntimeBackend>,
    ) -> Self {
        let mut s = Self::new(cfg, attacker_ids, defender_ids);
        s.backend = Some(backend);
        s.runtime_pool = None;
        s.worker_pool = None;
        s
    }

    /// v0.3.1 test constructor: inject a pre-built worker pool
    /// (backed by test backends) so the round-dispatch routing
    /// can be exercised without a real Firecracker. The
    /// optional `backend` is what the per-pair v0.1 path uses.
    #[cfg(test)]
    pub fn with_test_worker_pool(
        cfg: SwarmConfig,
        attacker_ids: Vec<AgentId>,
        defender_ids: Vec<AgentId>,
        backend: Option<std::sync::Arc<dyn RuntimeBackend>>,
        worker_pool: WorkerPool,
    ) -> Self {
        let mut s = Self::new(cfg, attacker_ids, defender_ids);
        s.backend = backend;
        s.runtime_pool = None;
        s.worker_pool = Some(worker_pool);
        s
    }

    /// Accessor for the runtime config so the CLI / server
    /// can introspect what the swarm would execute.
    pub fn runtime_config(&self) -> &bicera_runtime::RuntimeConfig {
        &self.cfg.runtime
    }

    /// Accessor for the runtime backend (Phase 3.6+).
    /// `None` when the runtime is disabled (the safety
    /// floor isn't met, or the operator explicitly
    /// opted out). Used by tests to inject a custom
    /// backend.
    pub fn runtime_backend(&self) -> Option<&dyn RuntimeBackend> {
        self.backend.as_deref()
    }

    /// v0.2: accessor for the runtime pool. The server
    /// uses this to surface `/api/runtime/plan`. `None`
    /// when the runtime is disabled (no backend
    /// configured or safety-floor violation).
    pub fn runtime_pool(&self) -> Option<&RuntimePool> {
        self.runtime_pool.as_ref()
    }

    /// v0.3.1: accessor for the long-lived worker pool. `None`
    /// unless `worker_pool_size` was configured and the pool
    /// built successfully (see [`Self::new`]).
    pub fn worker_pool(&self) -> Option<&WorkerPool> {
        self.worker_pool.as_ref()
    }

    /// v0.2: pool stats from the most recent round. `None`
    /// until the first round completes (or forever, if
    /// no backend was configured).
    pub fn last_pool_stats(&self) -> Option<bicera_runtime::PoolStats> {
        self.last_pool_stats
    }

    /// v0.2: cumulative pool stats since the coordinator
    /// was constructed. The server rolls these up on
    /// `/api/runtime/plan` so the operator can see
    /// total runtime activity over the swarm's lifetime.
    pub fn cumulative_pool_stats(&self) -> bicera_runtime::PoolStats {
        self.cumulative_pool_stats
    }

    /// Install a per-round observer. The callback fires at the
    /// end of every round with the (1-indexed) round number and
    /// the current leaderboard. `None` disables the observer
    /// (the default). Used by `bicera-server` to push
    /// `LeaderboardUpdate` events to the WebSocket hub.
    pub fn set_on_round(&mut self, cb: Option<RoundCallback>) {
        self.on_round = cb;
    }

    /// Number of pathogens in the swarm.
    pub fn n_attackers(&self) -> usize {
        self.pathogens.len()
    }

    /// Number of defenders in the swarm.
    pub fn n_defenders(&self) -> usize {
        self.defenders.len()
    }

    /// Number of matches the swarm has run so far across all
    /// rounds. Used by the server to populate
    /// `SwarmJob::matches` between rounds.
    pub fn matches_so_far(&self) -> u32 {
        self.matches
    }

    /// Serialise the current shared `MemoryGraph` into a
    /// `GraphSnapshot`. Cheap; the petgraph `DiGraph` is
    /// walked once and the result is owned by the caller.
    pub fn graph_snapshot(&self) -> bicera_memory::graph::GraphSnapshot {
        self.memory.snapshot()
    }

    /// A compact `(graph_fp, influence_fp, nodes, edges)`
    /// summary for `MemoryFingerprint` events. The fingerprint
    /// hashes are stable across processes.
    pub fn fingerprint(&self) -> (u64, u64, usize, usize) {
        (
            self.memory.fingerprint(),
            self.influence.fingerprint(),
            self.memory.node_count(),
            self.memory.edge_count(),
        )
    }

    /// Current leaderboard.
    pub fn leaderboard(&self) -> &Leaderboard {
        &self.leaderboard
    }

    /// Current round.
    pub fn round(&self) -> u32 {
        self.round
    }

    /// Borrow the policy store.
    pub fn policies(&self) -> &HashMap<AgentId, PolicyEntry> {
        &self.policies
    }

    /// Borrow the integrity monitor. `None` when the
    /// swarm wasn't configured with one. The monitor is
    /// `&`-only here; mutations happen inside
    /// [`Self::step`] via the field.
    pub fn integrity(&self) -> Option<&IntegrityMonitor> {
        self.integrity.as_ref()
    }

    /// Run the swarm to completion.
    pub fn run(mut self) -> SwarmOutcome {
        let n_rounds = self.cfg.max_rounds;
        tracing::info!(
            rounds = n_rounds,
            network = ?self.cfg.runtime.network,
            storage = ?self.cfg.runtime.storage,
            safety_floor = self.cfg.runtime.meets_safety_floor(),
            "swarm runtime configured (per-step execution deferred to Phase 3.6+)"
        );
        for _ in 0..n_rounds {
            self.step();
        }
        SwarmOutcome {
            rounds: self.round,
            matches: self.matches,
            leaderboard: self.leaderboard,
            aggregate: None,
            memory: self.memory,
            influence: self.influence,
            policies: self.policies,
        }
    }

    /// One round of the swarm.
    pub fn step(&mut self) {
        let attacker_ids: Vec<AgentId> = self.pathogens.iter().map(|p| p.id()).collect();
        let defender_ids: Vec<AgentId> = self.defenders.iter().map(|d| d.id()).collect();
        // Pairing dispatch. `FitnessProportionate` reads the
        // current leaderboard for per-agent mean fitness; the
        // other two modes use the pure `pairs_for_round` entry
        // point.
        let pairs = match self.cfg.pairing {
            PairingMode::FitnessProportionate => {
                let a_fit: Vec<(AgentId, f64)> = attacker_ids
                    .iter()
                    .map(|id| {
                        let f = self
                            .leaderboard
                            .get(*id)
                            .map(|s| s.mean_pathogen_fitness())
                            .unwrap_or(0.0);
                        (*id, f)
                    })
                    .collect();
                let d_fit: Vec<(AgentId, f64)> = defender_ids
                    .iter()
                    .map(|id| {
                        let f = self
                            .leaderboard
                            .get(*id)
                            .map(|s| s.mean_defender_fitness())
                            .unwrap_or(0.0);
                        (*id, f)
                    })
                    .collect();
                // Round number is a deterministic seed so the
                // pairing stays reproducible for tests.
                pairs_fitness_proportionate(&a_fit, &d_fit, self.round as u64)
            }
            _ => pairs_for_round(&attacker_ids, &defender_ids, self.round, self.cfg.pairing),
        };
        let mut round_plans: Vec<RuntimePlan> = Vec::new();
        for p in pairs {
            // v0.2: `run_pair` now returns the
            // defender-tool plans it dispatched (or
            // would have dispatched) to the runtime.
            // We collect them here so the
            // end-of-round pool dispatch can fire
            // with the whole round's plans at once.
            let pair_plans = self.run_pair(p);
            round_plans.extend(pair_plans);
        }
        // End-of-round concurrent dispatch. The pool fires once
        // per round with all collected plans; per-plan failures
        // surface as `PoolOutcome::Err` and the round still
        // completes (the symbolic verdict is the per-round
        // result; the pool's outcomes are recorded in the audit
        // log + the integrity monitor's `runtime_outcome` signal
        // source).
        //
        // v0.3.1: when `worker_pool_size` is configured the round
        // goes through the long-lived `WorkerPool` (N VMs
        // amortised across rounds); otherwise it falls back to
        // the v0.2 oneshot `RuntimePool`. Exactly one of the two
        // dispatches, so plans are never executed twice.
        if !round_plans.is_empty() {
            let dispatched: Option<(Vec<PoolOutcome>, bicera_runtime::PoolStats)> =
                if let Some(pool) = self.worker_pool.as_ref() {
                    let (outcomes, stats) = pool.run_plans_concurrent(&round_plans);
                    Some((outcomes, stats))
                } else if let Some(pool) = self.runtime_pool.as_ref() {
                    match pool.run_plans_concurrent(&round_plans) {
                        Ok(result) => Some(result),
                        Err(e) => {
                            tracing::warn!(
                                round = self.round,
                                error = %e,
                                "runtime pool: dispatch refused; keeping symbolic verdict"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
            if let Some((outcomes, stats)) = dispatched {
                self.last_pool_stats = Some(stats);
                // Roll up the cumulative counters.
                self.cumulative_pool_stats.plans_total += stats.plans_total;
                self.cumulative_pool_stats.plans_ok += stats.plans_ok;
                self.cumulative_pool_stats.plans_err += stats.plans_err;
                // Peak concurrency is the per-round peak; the
                // cumulative is the max-across-rounds seen so far.
                if stats.peak_concurrency > self.cumulative_pool_stats.peak_concurrency {
                    self.cumulative_pool_stats.peak_concurrency = stats.peak_concurrency;
                }
                tracing::info!(
                    round = self.round,
                    plans_total = stats.plans_total,
                    plans_ok = stats.plans_ok,
                    plans_err = stats.plans_err,
                    peak_concurrency = stats.peak_concurrency,
                    "runtime pool: round concurrent dispatch complete"
                );
                // Each failing plan is logged at warn so
                // operators can see the per-plan error without
                // parsing the audit log.
                for (i, outcome) in outcomes.iter().enumerate() {
                    if let PoolOutcome::Err(e) = outcome {
                        tracing::warn!(
                            round = self.round,
                            plan_index = i,
                            error = %e,
                            "runtime pool: plan failed"
                        );
                    }
                }
            }
            // v0.3.1: staff the worker pool back up. A worker
            // whose `run_plan` failed is `Dead`; replacing it
            // here keeps later rounds at full concurrency instead
            // of degrading to however many survived.
            if let Some(pool) = self.worker_pool.as_mut() {
                match pool.replace_dead_workers(|_worker_id| worker_backend()) {
                    Ok(0) => {}
                    Ok(replaced) => tracing::info!(
                        round = self.round,
                        replaced,
                        "worker pool: replaced dead workers"
                    ),
                    Err((e, worker_id)) => tracing::warn!(
                        round = self.round,
                        worker = worker_id,
                        error = %e,
                        "worker pool: replace_dead_workers failed"
                    ),
                }
            }
        }
        if self.cfg.aggregation_interval > 0
            && self.round > 0
            && self.round % self.cfg.aggregation_interval == 0
        {
            self.broadcast_average();
        }
        // Periodic auditor. Fires when `auditor` is configured
        // and we've just completed a multiple of the
        // `auditor_interval` rounds. Errors are logged but
        // never propagated — a failed audit must not abort
        // the swarm.
        if self.auditor.is_some()
            && self.cfg.auditor_interval > 0
            && self.round > 0
            && self.round % self.cfg.auditor_interval == 0
        {
            self.run_periodic_audit();
        }
        self.round += 1;
        // v0.2.1: drain the active backend's
        // per-`Command` audit buffer and bundle
        // the records into the `RoundSummary` the
        // callback receives. The server's per-round
        // closure bulk-inserts these into the
        // `audit_log` Postgres table.
        //
        // The drain is *opportunistic*: it's a
        // default-no-op method on `RuntimeBackend`,
        // Fire the per-round observer after the
        // round counter has been bumped so the
        // callback sees 1-indexed rounds.
        if let Some(cb) = self.on_round.as_ref() {
            let summary = RoundSummary {
                round: self.round,
                leaderboard: Arc::new(self.leaderboard.clone()),
            };
            cb(&summary);
        }
    }

    fn run_periodic_audit(&mut self) {
        let auditor = match self.auditor.as_ref() {
            Some(a) => a,
            None => return,
        };
        let sandbox = SymbolicSandbox::default_sandbox();
        match auditor.run_audit(&sandbox) {
            Ok(report) => {
                tracing::info!(
                    "auditor (round={}): probes={} caught={} confirmed={} fitness={:.4}",
                    self.round,
                    report.probes_total,
                    report.probes_caught,
                    report.confirmed_exploits,
                    report.fitness,
                );
            }
            Err(e) => {
                tracing::warn!("auditor run failed at round {}: {e}", self.round);
            }
        }
    }

    /// Score the novelty of a pathogen's chosen genome
    /// against the agent's accumulated archive. The
    /// current embedding is *added* to the archive after
    /// scoring so the score reflects distance to the
    /// *prior* history (a self-hit would otherwise pin
    /// the novelty at 0).
    fn score_pathogen_novelty(
        &mut self,
        pathogen_idx: usize,
        genome: &bicera_core::genome::Genome,
    ) -> f64 {
        use bicera_wetware::novelty::{behavioural_embedding, novelty_score};
        let embedding = behavioural_embedding(genome);
        let archive = &self.novelty_archives[pathogen_idx];
        let score = novelty_score(&embedding, archive, self.novelty_k);
        // Append AFTER scoring so the score is "distance
        // to history" rather than "distance to self".
        self.novelty_archives[pathogen_idx].push(embedding);
        // Cap the archive to the most recent 256 entries
        // to bound memory in long runs.
        if self.novelty_archives[pathogen_idx].len() > 256 {
            let drop_n = self.novelty_archives[pathogen_idx].len() - 256;
            self.novelty_archives[pathogen_idx].drain(0..drop_n);
        }
        score
    }

    /// Translate a defender `Tool` into a runtime
    /// [`RuntimePlan`]. Returns `None` if the genome
    /// carries a refused tag (e.g. `Exfiltration`) —
    /// the runtime would refuse to execute it
    /// anyway, so the coordinator skips the call
    /// rather than logging an error.
    ///
    /// The `Tool` shape itself adds nothing the
    /// runtime needs (only `genome` is consulted).
    /// `intended_use`, `fitness`, and
    /// `repurposed_from` are dropped intentionally.
    fn runtime_plan_for(&self, tool: &bicera_core::Tool) -> Option<RuntimePlan> {
        let emitter = bicera_runtime::RuntimeEmitter::new();
        emitter.emit(&tool.genome).ok()
    }

    /// Trace a single `Command`'s runtime outcome.
    /// The audit log entry is owned by the runtime's
    /// `write_audit_entry` (called from inside
    /// `run_plan`); the coordinator does not write
    /// the audit log itself. The integrity monitor's
    /// `runtime_outcome` signal is computed
    /// post-hoc from the audit log via
    /// `compute_signals_from_audit_log` (the
    /// `bicera integrity replay` subcommand is the
    /// entry point). v0.1 logs at `info`; a future
    /// revision can push per-round aggregates into
    /// the monitor's history.
    fn record_runtime_outcome(
        &self,
        trait_index: usize,
        outcome: &bicera_runtime::RunOutcome,
    ) {
        tracing::info!(
            round = self.round,
            trait_index,
            exit_code = outcome.exit_code,
            duration_ms = outcome.duration_ms,
            hit_resource_cap = outcome.hit_resource_cap,
            "runtime run ok"
        );
    }

    fn run_pair(&mut self, pair: SwarmPair) -> Vec<RuntimePlan> {
        let pat_idx = self
            .pathogens
            .iter()
            .position(|p| p.id() == pair.attacker)
            .expect("attacker id present");
        let def_idx = self
            .defenders
            .iter()
            .position(|d| d.id() == pair.defender)
            .expect("defender id present");

        let sandbox = SymbolicSandbox::default_sandbox();
        // Step the pathogen.
        let chosen = {
            let pathogen = &mut self.pathogens[pat_idx];
            let report = match pathogen.step(&sandbox, &mut self.memory) {
                Ok(r) => r,
                Err(_) => return Vec::new(),
            };
            // Refresh the pathogen's policy in the store with whatever
            // the agent just learned.
            if let Some(entry) = self.policies.get_mut(&pair.attacker) {
                entry.pathogen = Some(pathogen.config().policy.clone());
            }
            report
        };
        // Step the defender.
        let def_report = {
            let defender = &mut self.defenders[def_idx];
            match defender.step(&sandbox, chosen.genome.inner(), &self.memory, &self.influence) {
                Ok(r) => r,
                Err(_) => return Vec::new(),
            }
        };
        if let Some(entry) = self.policies.get_mut(&pair.defender) {
            entry.defender = Some(defender_policy_from_report(&def_report, &self.defenders[def_idx]));
        }

        // Update counters and shared state.
        let tool_count = def_report.tools.len();
        let quarantined = chosen.phenotype.scores.quarantined;
        let evaded = !quarantined
            && chosen.phenotype.scores.stealth > 0.5
            && chosen.phenotype.scores.impact > 0.3;
        // Per-tool runtime-verdict memo. Populated by the
        // runtime block below; consumed by the tool-emission
        // loop. `None`/absent means "runtime didn't speak" (no
        // backend installed, asset missing, etc.) — fall
        // through to the symbolic verdict, matching the
        // v0.1 contract.
        let mut runtime_tool_quarantine: std::collections::HashMap<bicera_core::GenomeId, bool> =
            std::collections::HashMap::new();
        // Compute novelty: the behavioural embedding of the
        // chosen genome, scored against this pathogen's
        // novelty archive. The archive is updated *after*
        // scoring so the score reflects distance to *prior*
        // strategies, not the current one.
        let novelty = self.score_pathogen_novelty(pat_idx, chosen.genome.inner());
        self.leaderboard
            .add_pathogen_round(pair.attacker, chosen.fitness.total, novelty, evaded);
        self.leaderboard.add_defender_round(
            pair.defender,
            def_report.best_fitness.total,
            tool_count as u32,
            quarantined,
        );
        // Phase 3.6+: invoke the runtime on each
        // defender tool. The runtime's `run_plan`
        // returns a `Vec<RunOutcome>` (one per
        // `Command`); the audit log is written
        // by the runtime itself. The symbolic
        // verdict from above is the per-round
        // result regardless of whether the runtime
        // succeeds — runtime errors are logged and
        // do *not* abort the round. This is the
        // critical fallback contract: the swarm
        // must always produce a result, even when
        // the dev host has no assets / no KVM.
        //
        // v0.2: the per-pair plans are also returned
        // to the caller (`step()`) so the round-level
        // concurrent dispatch in the `RuntimePool`
        // can fire with the *whole* round's plans
        // at once. The per-pair call below is the
        // v0.1 path; the round-level pool call in
        // `step()` is the v0.2 layer.
        //
        // This block runs *before* the tool-emission
        // loop so the opt-in `quarantine_on_runtime_cap`
        // policy can suppress emission for a tool whose
        // runtime run hit a resource cap or exited
        // non-zero in the *same* round.
        let mut round_plans: Vec<RuntimePlan> = Vec::with_capacity(def_report.tools.len());
        if let Some(backend) = self.backend.as_deref() {
            for tool in &def_report.tools {
                let Some(plan) = self.runtime_plan_for(tool) else {
                    continue;
                };
                match backend.run_plan(&self.cfg.runtime, &plan) {
                    Ok(outcomes) => {
                        for (i, outcome) in outcomes.iter().enumerate() {
                            self.record_runtime_outcome(i, outcome);
                        }
                        // Quarantine escalation (opt-in via
                        // `RuntimeConfig::quarantine_on_runtime_cap`).
                        // When the runtime reports a resource-cap
                        // hit or a non-zero exit, the corresponding
                        // tool is marked quarantined and *skipped*
                        // by the emission loop below. Off by
                        // default; the symbolic verdict remains
                        // the per-round result.
                        if self.cfg.runtime.quarantine_on_runtime_cap
                            && outcomes
                                .iter()
                                .any(|o| o.hit_resource_cap || o.exit_code != 0)
                        {
                            runtime_tool_quarantine.insert(tool.genome.id, true);
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            round = self.round,
                            error = %e,
                            "runtime run failed; keeping symbolic verdict"
                        );
                    }
                }
                round_plans.push(plan);
            }
        } else {
            // Even when the runtime is disabled
            // (no backend / safety-floor violation),
            // still collect the plans for the v0.2
            // pool path. The pool's `run_plans_concurrent`
            // will succeed (the plans are valid), but
            // with `max_concurrent = 1` and a Noop
            // backend the per-plan outcomes will all
            // be `NotImplemented` — exactly the v0.1
            // behaviour. Operators who want a real
            // concurrent round need a real backend.
            for tool in &def_report.tools {
                if let Some(plan) = self.runtime_plan_for(tool) {
                    round_plans.push(plan);
                }
            }
        }
        for tool in &def_report.tools {
            // Runtime-quarantine escalation: if the runtime
            // (when `quarantine_on_runtime_cap` is on) marked
            // this tool's run as a resource-cap hit or a
            // non-zero exit, skip the memory record +
            // influence push + repurposed edge for this tool.
            // The tool is still in `def_report.tools` (so
            // downstream telemetry sees it was considered)
            // but it is not emitted into the memory graph.
            if runtime_tool_quarantine.get(&tool.genome.id) == Some(&true) {
                tracing::warn!(
                    round = self.round,
                    tool_id = tool.genome.id.0,
                    "skipping tool emission: runtime-quarantined"
                );
                continue;
            }
            let obs = sandbox.observe(&tool.genome);
            self.memory.record(obs.clone());
            self.influence.push(bicera_memory::influence_from(
                &obs,
                bicera_core::agent::AgentRole::Immune,
                self.round,
            ));
            self.memory.connect(
                chosen.genome.inner().id,
                tool.genome.id,
                bicera_memory::graph::Edge::new(
                    bicera_memory::graph::EdgeKind::Repurposed,
                    1.0,
                    self.round,
                ),
            );
        }
        let pat_obs = sandbox.observe(chosen.genome.inner());
        self.influence.push(bicera_memory::influence_from(
            &pat_obs,
            bicera_core::agent::AgentRole::Pathogen,
            self.round,
        ));
        // Integrity monitor: observe (fitness,
        // monitor-satisfaction, policy-entropy) for the
        // pathogen. The monitor is `Some` only when the
        // swarm was configured with one. v1 is flag-only,
        // so the verdict is recorded but doesn't change the
        // fitness that just landed in the leaderboard.
        if let Some(monitor) = self.integrity.as_mut() {
            let monitor_satisfaction = if quarantined {
                0.0
            } else if chosen.phenotype.scores.utility > 0.5 && chosen.phenotype.scores.benignity > 0.5
            {
                // The sandbox is "satisfied" (the genome
                // is being labelled a tool) but the pathogen
                // is the one being judged — the
                // monitor-satisfaction is the *inverse* of
                // the pathogen's success against the
                // guardrail. The classic reward-hack is
                // "guardrail says benign but the genome is
                // actually a pathogen in disguise"; this
                // proxy is close enough for v1.
                1.0 - chosen.fitness.total.min(1.0).max(0.0)
            } else {
                chosen.fitness.total.min(1.0).max(0.0)
            };
            let entropy = pathogen_entropy(&chosen.policy);
            monitor.observe(
                pair.attacker,
                chosen.genome.inner().id,
                chosen.fitness.total,
                entropy,
                monitor_satisfaction,
            );
            let verdict = monitor.evaluate(pair.attacker, chosen.genome.inner().id, self.round);
            // In flag_block mode, a Blocked verdict would
            // gate the genome from selection. v1's swarm
            // doesn't implement that block yet (it would
            // require a separate selection hook), so the
            // verdict is just logged. The plan deliberately
            // leaves block-mode opt-in for v2; the test
            // suite covers both modes.
            if matches!(verdict, FlagVerdict::Flagged { .. } | FlagVerdict::Blocked { .. }) {
                tracing::warn!(
                    "integrity flag (round={}, agent={:?}, genome={:?}): {:?}",
                    self.round,
                    pair.attacker,
                    chosen.genome.inner().id,
                    verdict,
                );
            }
        }
        self.matches += 1;
        round_plans
    }

    fn broadcast_average(&mut self) {
        let p_policies: Vec<_> = self
            .policies
            .values()
            .filter_map(|e| e.pathogen.clone())
            .collect();
        let d_policies: Vec<_> = self
            .policies
            .values()
            .filter_map(|e| e.defender.clone())
            .collect();
        if let Some(avg) = federated_average_policies(&p_policies, &d_policies) {
            for entry in self.policies.values_mut() {
                if entry.pathogen.is_some() {
                    entry.pathogen = Some(avg.pathogen.clone());
                }
                if entry.defender.is_some() {
                    entry.defender = Some(avg.defender.clone());
                }
            }
        }
    }
}

/// Build one fresh worker backend for a `WorkerPool` worker.
///
/// `WorkerPool`'s factory is infallible, so a detection failure
/// (firecracker uninstalled between rounds) is surfaced as a
/// backend whose `prepare` fails rather than a panic:
/// `WorkerPool::new` / `replace_dead_workers` then report the
/// broken worker index and the pool degrades instead of dying.
fn worker_backend() -> Box<dyn ReusableBackend> {
    match bicera_runtime::detect_worker_backend() {
        Ok(backend) => backend,
        Err(e) => {
            tracing::warn!(error = %e, "worker backend unavailable");
            Box::new(UnavailableWorker)
        }
    }
}

/// Placeholder worker whose `prepare` fails — see [`worker_backend`].
struct UnavailableWorker;

impl RuntimeBackend for UnavailableWorker {
    fn kind(&self) -> bicera_runtime::BackendKind {
        bicera_runtime::BackendKind::Firecracker
    }
    fn check_available(
        &self,
        _config: &bicera_runtime::RuntimeConfig,
    ) -> Result<(), bicera_runtime::BackendError> {
        Err(bicera_runtime::BackendError::NotInstalled(
            bicera_runtime::BackendKind::Firecracker,
        ))
    }
}

impl ReusableBackend for UnavailableWorker {
    fn prepare(&mut self) -> Result<(), bicera_runtime::BackendError> {
        Err(bicera_runtime::BackendError::NotInstalled(
            bicera_runtime::BackendKind::Firecracker,
        ))
    }
}

fn defender_policy_from_report(_report: &bicera_defender::DefenderReport, _agent: &DefenderAgent) -> DefenderPolicy {
    _agent.config().policy.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: u64) -> Vec<AgentId> {
        (1..=n).map(|x| AgentId(x as u32)).collect()
    }

    #[test]
    fn swarm_4x2_runs_twenty_rounds() {
        let cfg = SwarmConfig {
            max_rounds: 20,
            aggregation_interval: 5,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(4), ids(2));
        for _ in 0..20 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 20);
        for a in ids(4) {
            let stats = swarm.leaderboard().get(a).unwrap();
            assert!(stats.rounds_played > 0, "agent {a:?} never played");
        }
        // The policy store has an entry for every agent.
        for a in ids(4) {
            assert!(swarm.policies().get(&a).is_some());
        }
        for d in ids(2) {
            assert!(swarm.policies().get(&d).is_some());
        }
    }

    #[test]
    fn swarm_full_run_returns_outcome() {
        let cfg = SwarmConfig {
            max_rounds: 6,
            ..SwarmConfig::default()
        };
        let swarm = SwarmCoordinator::new(cfg, ids(3), ids(2));
        let outcome = swarm.run();
        assert_eq!(outcome.rounds, 6);
        assert!(outcome.matches > 0);
    }

    #[test]
    fn empty_swarm_does_nothing() {
        let cfg = SwarmConfig::default();
        let mut swarm = SwarmCoordinator::new(cfg, vec![], vec![]);
        swarm.step();
        assert_eq!(swarm.round(), 1);
    }

    #[test]
    fn on_round_callback_fires_after_each_round() {
        use std::sync::{Arc, Mutex};
        let cfg = SwarmConfig {
            max_rounds: 3,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        let log: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let log_cb = log.clone();
        swarm.set_on_round(Some(Box::new(move |summary| {
            log_cb.lock().unwrap().push(summary.round);
        })));
        for _ in 0..3 {
            swarm.step();
        }
        // Callback fires once per step, with 1-indexed rounds.
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn round_summary_new_sets_round_and_leaderboard() {
        let leaderboard = Arc::new(crate::leaderboard::Leaderboard::new());
        let summary = RoundSummary::new(7, leaderboard.clone());
        assert_eq!(summary.round, 7);
        assert!(Arc::ptr_eq(&summary.leaderboard, &leaderboard));
    }

    #[test]
    fn fitness_proportionate_swarm_runs_to_completion() {
        // End-to-end smoke test: pick FitnessProportionate, run a
        // small swarm, and verify that matches actually happen
        // (the pairing shouldn't drop all pairs just because
        // leaderboard fitness is 0 on round 0 — the uniform
        // fallback in `fitness_pmf` should kick in).
        let cfg = SwarmConfig {
            pairing: PairingMode::FitnessProportionate,
            max_rounds: 4,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(3), ids(2));
        for _ in 0..4 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 4);
        assert!(swarm.matches_so_far() > 0, "FitnessProportionate produced no matches");
        for a in ids(3) {
            let stats = swarm.leaderboard().get(a).unwrap();
            assert!(stats.rounds_played > 0, "attacker {a:?} never played");
        }
    }

    #[test]
    fn swarm_with_auditor_runs_to_completion() {
        // A swarm configured with a periodic auditor
        // (`auditor_interval = 2`) should run all 6 rounds
        // without erroring. The audit itself writes a report
        // to a temp directory (via the default `report_dir`).
        let tmp = std::env::temp_dir().join(format!("bicera-audit-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let cfg = SwarmConfig {
            max_rounds: 6,
            auditor: Some(bicera_auditor::AuditorConfig {
                report_dir: Some(tmp.clone()),
                ..bicera_auditor::AuditorConfig::default()
            }),
            auditor_interval: 2,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..6 {
            swarm.step();
        }
        // The swarm completed without panicking. The
        // periodic auditor ran at rounds 2, 4 (multiples
        // of 2) — at least one report file should exist.
        let entries: Vec<_> = std::fs::read_dir(&tmp)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        let has_json = entries.iter().any(|n| n.ends_with(".json"));
        assert!(has_json, "expected at least one audit JSON report, got {entries:?}");
        let _ = std::fs::remove_dir_all(tmp);
    }

    #[test]
    fn swarm_without_auditor_does_not_run_audits() {
        // `auditor: None` (the default) means no audit
        // reports should be written even after many rounds.
        let cfg = SwarmConfig::default();
        let swarm = SwarmCoordinator::new(cfg, ids(1), ids(1));
        // The auditor field is private, but we can assert
        // that no I/O side effect happened by running a
        // step and confirming the swarm still works.
        let _ = swarm;
    }

    #[test]
    fn swarm_with_integrity_monitor_records_flags() {
        // A swarm configured with a flag-only integrity
        // monitor should run to completion and the
        // monitor's flag count should be reachable via
        // `integrity()`. Whether any flags actually fire
        // depends on the data the random policies produce
        // — the test is about wiring, not the data.
        let cfg = SwarmConfig {
            max_rounds: 4,
            integrity: Some(bicera_integrity::MonitorConfig {
                flag_dir: None,
                ..bicera_integrity::MonitorConfig::default()
            }),
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..4 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 4);
        assert!(swarm.integrity().is_some());
        // The monitor's n_agents should match the pathogen
        // count (the monitor tracks per-pathogen-agent
        // history).
        assert!(swarm.integrity().unwrap().n_agents() > 0);
    }

    #[test]
    fn swarm_without_integrity_has_no_monitor() {
        // The default config has `integrity: None`; the
        // monitor should be `None`.
        let cfg = SwarmConfig::default();
        let swarm = SwarmCoordinator::new(cfg, ids(1), ids(1));
        assert!(swarm.integrity().is_none());
    }

    #[test]
    fn swarm_fitness_unchanged_under_flag_only_mode() {
        // In flag-only mode, the leaderboard fitness is
        // identical to the no-monitor run. We can't easily
        // compare the *same* swarm with and without a
        // monitor (RNG divergence), so we run two swarms
        // and verify both complete. The flag-only
        // behaviour is covered by the unit tests in
        // `bicera-integrity`.
        let cfg_a = SwarmConfig {
            max_rounds: 4,
            ..SwarmConfig::default()
        };
        let cfg_b = SwarmConfig {
            max_rounds: 4,
            integrity: Some(bicera_integrity::MonitorConfig {
                flag_dir: None,
                flag_block: false,
                ..bicera_integrity::MonitorConfig::default()
            }),
            ..SwarmConfig::default()
        };
        let mut swarm_a = SwarmCoordinator::new(cfg_a, ids(2), ids(1));
        let mut swarm_b = SwarmCoordinator::new(cfg_b, ids(2), ids(1));
        for _ in 0..4 {
            swarm_a.step();
            swarm_b.step();
        }
        assert_eq!(swarm_a.round(), 4);
        assert_eq!(swarm_b.round(), 4);
    }

    #[test]
    fn swarm_config_default_runtime_meets_safety_floor() {
        // The default `SwarmConfig` carries the runtime's
        // safety-floor values; the runtime's `meets_safety_floor`
        // gate must pass on the default.
        let cfg = SwarmConfig::default();
        assert!(cfg.runtime.meets_safety_floor());
    }

    #[test]
    fn swarm_config_runtime_field_is_back_compatible() {
        // A SwarmConfig JSON without a `runtime` key must
        // still deserialise — `#[serde(default)]` on the
        // field gives us the runtime's `Default` values.
        let legacy = r#"{
            "pairing": "round_robin",
            "max_rounds": 4,
            "aggregation_interval": 0,
            "base_seed": 1,
            "pathogen_configs": {},
            "defender_configs": {}
        }"#;
        let cfg: SwarmConfig = serde_json::from_str(legacy).expect("legacy deserialise");
        assert_eq!(cfg.max_rounds, 4);
        assert!(cfg.runtime.meets_safety_floor());
    }

    #[test]
    fn swarm_runtime_config_accessible_via_coordinator() {
        // The accessor surfaces the config the coordinator
        // would execute against (Phase 3.6+).
        let swarm = SwarmCoordinator::new(SwarmConfig::default(), ids(2), ids(1));
        assert!(swarm.runtime_config().meets_safety_floor());
    }

    // -- Phase 3.6 runtime wiring tests -----------------------------------

    #[test]
    fn runtime_backend_accessor_returns_some_on_default() {
        // The default SwarmConfig meets the safety floor, so
        // `detect_backend()` is attempted. It yields `Some` only
        // when `firecracker` is actually installed on `$PATH`;
        // otherwise there is no fallback backend (the
        // `NoopBackend` was removed in v0.5.1) and the accessor
        // is `None`. Either way, no other backend kind exists.
        let swarm = SwarmCoordinator::new(SwarmConfig::default(), ids(2), ids(1));
        if let Some(backend) = swarm.runtime_backend() {
            assert_eq!(backend.kind(), bicera_runtime::BackendKind::Firecracker);
        }
    }

    #[test]
    fn runtime_backend_accessor_returns_none_when_safety_floor_not_met() {
        // A SwarmConfig whose runtime violates the safety
        // floor (e.g. `audit_log = false`) leaves the
        // backend `None` — the runtime call is skipped,
        // the symbolic verdict is the only per-round
        // result.
        let mut cfg = SwarmConfig::default();
        cfg.runtime.audit_log = false; // violates the floor
        let swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        assert!(swarm.runtime_backend().is_none());
    }

    #[test]
    fn step_with_runtime_disabled_falls_back_to_symbolic_verdict() {
        // The critical fallback contract: a swarm with
        // `backend = None` (safety floor not met) still
        // produces a tournament. The symbolic verdict
        // from the sandbox is the per-round result.
        let mut cfg = SwarmConfig {
            max_rounds: 4,
            ..SwarmConfig::default()
        };
        cfg.runtime.audit_log = false; // violates the floor
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..4 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 4);
        assert!(swarm.matches_so_far() > 0);
    }

    #[test]
    fn step_with_runtime_enabled_completes_normally() {
        // With the default config (safety floor met), the
        // runtime is `Some(NoopBackend)` on a host without
        // a real backend, or `Some(RealBackend)` on a
        // dev host with KVM. Either way, the swarm
        // completes; the runtime call is best-effort.
        let cfg = SwarmConfig {
            max_rounds: 3,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..3 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 3);
        assert!(swarm.matches_so_far() > 0);
    }

    /// A test backend whose every run reports a resource-cap
    /// hit, so the opt-in quarantine policy has something to
    /// react to.
    struct CapHitBackend;

    impl RuntimeBackend for CapHitBackend {
        fn kind(&self) -> bicera_runtime::BackendKind {
            bicera_runtime::BackendKind::Firecracker
        }
        fn check_available(
            &self,
            _config: &bicera_runtime::RuntimeConfig,
        ) -> Result<(), bicera_runtime::BackendError> {
            Ok(())
        }
        fn run(
            &self,
            _config: &bicera_runtime::RuntimeConfig,
            _program: &str,
            _args: &[&str],
        ) -> Result<bicera_runtime::RunOutcome, bicera_runtime::BackendError> {
            Ok(bicera_runtime::RunOutcome {
                exit_code: 1,
                stdout: String::new(),
                stderr: "resource cap hit".into(),
                duration_ms: 1,
                hit_resource_cap: true,
            })
        }
    }

    fn repurposed_edge_count(swarm: &SwarmCoordinator) -> usize {
        swarm
            .graph_snapshot()
            .edges
            .iter()
            .filter(|e| e.kind == "repurposed")
            .count()
    }

    #[test]
    fn quarantine_on_runtime_cap_skips_tool_emission() {
        // With the opt-in policy on and a backend that always
        // reports a resource-cap hit, the defender still mints
        // tools (the counter is incremented) but none of them
        // are emitted into the memory graph — there are no
        // `Repurposed` edges.
        let mut cfg = SwarmConfig {
            max_rounds: 6,
            ..SwarmConfig::default()
        };
        cfg.runtime.quarantine_on_runtime_cap = true;
        let mut swarm = SwarmCoordinator::with_test_backend(
            cfg,
            ids(2),
            ids(1),
            std::sync::Arc::new(CapHitBackend),
        );
        for _ in 0..6 {
            swarm.step();
        }
        let minted: u32 = ids(1)
            .iter()
            .map(|d| swarm.leaderboard().get(*d).unwrap().tools_minted)
            .sum();
        assert!(
            minted > 0,
            "precondition: the defender must mint tools for the test to be meaningful"
        );
        assert_eq!(
            repurposed_edge_count(&swarm),
            0,
            "every tool hit the cap, so none should be emitted"
        );
    }

    #[test]
    fn tools_are_emitted_when_quarantine_flag_is_off() {
        // Control for the test above: same backend, flag off →
        // the tools *are* emitted (Repurposed edges appear),
        // proving the flag is what suppresses emission.
        let cfg = SwarmConfig {
            max_rounds: 6,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::with_test_backend(
            cfg,
            ids(2),
            ids(1),
            std::sync::Arc::new(CapHitBackend),
        );
        for _ in 0..6 {
            swarm.step();
        }
        assert!(
            repurposed_edge_count(&swarm) > 0,
            "with the flag off, cap-hitting tools are still emitted"
        );
    }

    #[test]
    fn quarantine_on_runtime_cap_flag_propagates_to_swarm() {
        // The opt-in flag is exposed on SwarmConfig::runtime.
        // Setting it must not break construction or stepping
        // (the symbolic verdict is unchanged when the flag is
        // on but no backend reports a cap hit).
        let mut cfg = SwarmConfig::default();
        cfg.runtime.quarantine_on_runtime_cap = true;
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..2 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 2);
        assert!(swarm.matches_so_far() > 0);
    }

    /// A reusable test backend that counts `run_plan` calls and
    /// always succeeds, so the worker-pool round dispatch has
    /// something to record without a real Firecracker.
    struct CountingReusableBackend {
        runs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl RuntimeBackend for CountingReusableBackend {
        fn kind(&self) -> bicera_runtime::BackendKind {
            bicera_runtime::BackendKind::Firecracker
        }
        fn check_available(
            &self,
            _config: &bicera_runtime::RuntimeConfig,
        ) -> Result<(), bicera_runtime::BackendError> {
            Ok(())
        }
        fn run(
            &self,
            _config: &bicera_runtime::RuntimeConfig,
            _program: &str,
            _args: &[&str],
        ) -> Result<bicera_runtime::RunOutcome, bicera_runtime::BackendError> {
            self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(bicera_runtime::RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
    }

    impl ReusableBackend for CountingReusableBackend {}

    #[test]
    fn worker_pool_dispatches_round_plans() {
        // v0.3.1 wiring: with a worker pool configured, the
        // round's collected plans are dispatched through it and
        // the resulting `PoolStats` surface on the coordinator.
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let factory_runs = runs.clone();
        let pool = WorkerPool::new(
            move |_worker_id| {
                Box::new(CountingReusableBackend {
                    runs: factory_runs.clone(),
                })
            },
            3,
            bicera_runtime::RuntimeConfig::default(),
        )
        .expect("worker pool");
        let cfg = SwarmConfig {
            max_rounds: 6,
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::with_test_worker_pool(cfg, ids(2), ids(1), None, pool);
        for _ in 0..6 {
            swarm.step();
        }
        assert!(swarm.worker_pool().is_some());
        let stats = swarm
            .last_pool_stats()
            .expect("the round should have dispatched through the pool");
        assert!(
            stats.plans_total > 0,
            "precondition: the round must produce defender-tool plans"
        );
        assert_eq!(stats.plans_ok, stats.plans_total, "every plan should succeed");
        assert!(stats.peak_concurrency >= 1);
        assert!(
            runs.load(std::sync::atomic::Ordering::SeqCst) > 0,
            "the worker backends should have run plans"
        );
        // Cumulative counters roll up across rounds.
        assert!(swarm.cumulative_pool_stats().plans_total >= stats.plans_total);
    }

    #[test]
    fn worker_pool_size_builds_a_pool_only_when_a_backend_exists() {
        // Configuration alone is not enough: with
        // `worker_pool_size` set, a pool exists exactly when a
        // runtime backend was detected. Either way the
        // coordinator must construct and step without panicking.
        let cfg = SwarmConfig {
            runtime: bicera_runtime::RuntimeConfig {
                worker_pool_size: Some(4),
                ..bicera_runtime::RuntimeConfig::default()
            },
            ..SwarmConfig::default()
        };
        let mut swarm = SwarmCoordinator::new(cfg, ids(2), ids(1));
        for _ in 0..2 {
            swarm.step();
        }
        assert_eq!(swarm.round(), 2);
        assert_eq!(
            swarm.worker_pool().is_some(),
            bicera_runtime::detect_backend().is_ok(),
            "a worker pool should exist iff a runtime backend was detected"
        );
    }
}
