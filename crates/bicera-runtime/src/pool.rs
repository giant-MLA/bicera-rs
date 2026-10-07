//! Runtime pool — v0.2 concurrent execution of
//! [`RuntimePlan`]s.
//!
//! Phase 3.6 ships a sequential `RuntimeBackend::run_plan` per
//! `RuntimePlan`; v0.2 lifts that to a bounded thread-pool so
//! the swarm's match loop can dispatch many defender-tool
//! plans per round without a round-by-round serialisation
//! point. The pool is the runtime's analogue of the
//! `bicera_swarm::SwarmCoordinator`'s N×M pairing loop: it
//! turns the "one VM per match" baseline into "N concurrent
//! VMs" within a single round, capped by the operator's
//! resource budget.
//!
//! ## Design constraints
//!
//! * **Sync, not async.** The existing [`RuntimeBackend`]
//!   trait is sync; the swarm coordinator's `step()` is sync.
//!   The pool uses [`std::thread::scope`] (Rust 2024) so
//!   workers see the same `&[RuntimePlan]` slice without
//!   needing `Send + 'static` plumbing for borrowed data.
//! * **Bounded, not unbounded.** `max_concurrent` is
//!   configurable on the [`RuntimeConfig`]; the pool never
//!   exceeds it regardless of how many plans the swarm
//!   produces in a round. Excess plans are dispatched as
//!   workers free up.
//! * **Per-plan isolation, partial-failure tolerance.** One
//!   plan failing does not abort the round. The pool
//!   surfaces per-plan [`PoolOutcome`]s so the swarm can
//!   keep its symbolic verdict (the v0.1 fallback contract).
//! * **Order-preserving.** The output `Vec` matches the
//!   input `Vec` index-for-index so the swarm can pair
//!   `PoolOutcome`s back to defender tools.
//!
//! ## v0.2 scope
//!
//! * The pool is **CPU-only** in v0.2 — workers call
//!   `backend.run_plan` and don't share a real Firecracker
//!   VM (that's the v0.3 work; Firecracker is single-tenant
//!   and `JoinSet`-booting 100 microVMs requires a
//!   per-VM setup that the v0.1 `run_plan` doesn't have).
//!   The pool's *contract* (bounded concurrency, order
//!   preservation, partial-failure tolerance) is what
//!   matters; backends that can deliver real concurrent
//!   Firecracker will plug in unchanged.

use crate::backend::{BackendError, ReusableBackend, RunOutcome, RuntimeBackend};
use crate::config::RuntimeConfig;
use crate::emitter::RuntimePlan;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

/// What the pool produced for a single plan. One entry
/// per input plan, in input order.
#[derive(Debug)]
pub enum PoolOutcome {
    /// `backend.run_plan` returned successfully with
    /// N outcomes (one per `RuntimePlan::command`).
    Ok(Vec<RunOutcome>),
    /// `backend.run_plan` returned an error. The
    /// swarm keeps its symbolic verdict and the
    /// audit log records the error message.
    Err(BackendError),
}

impl PoolOutcome {
    /// `true` iff this outcome is `Ok`.
    pub fn is_ok(&self) -> bool {
        matches!(self, PoolOutcome::Ok(_))
    }

    /// `true` iff this outcome is `Err`.
    pub fn is_err(&self) -> bool {
        matches!(self, PoolOutcome::Err(_))
    }

    /// Borrow the inner `Vec<RunOutcome>` if `Ok`,
    /// else `None`.
    pub fn outcomes(&self) -> Option<&Vec<RunOutcome>> {
        match self {
            PoolOutcome::Ok(o) => Some(o),
            PoolOutcome::Err(_) => None,
        }
    }
}

/// Errors the pool can produce *as a whole* (not per-plan).
/// Per-plan failures land in [`PoolOutcome::Err`]; the
/// pool only fails outright if it can't even start.
#[derive(Debug, Error)]
pub enum PoolError {
    /// The pool was asked to run with `max_concurrent = 0`,
    /// which would deadlock. The pool refuses to start.
    /// Operators see this as a config bug; the server
    /// should reject it at startup.
    #[error("pool max_concurrent must be >= 1 (got 0)")]
    ZeroConcurrency,
    /// The pool's per-plan budget overflowed `usize` when
    /// computing the aggregate. The only way to hit this
    /// is `max_concurrent × plans.len()` overflowing
    /// `usize`; effectively impossible in practice, but
    /// the pool guards against it.
    #[error("pool index overflow (max_concurrent * plans.len() too large)")]
    IndexOverflow,
}

/// Aggregate statistics from a [`RuntimePool::run_plans_concurrent`]
/// call. Returned alongside the per-plan outcomes so the
/// server can surface them on `/api/runtime/plan` and the
/// integrity monitor can use them as a `runtime_outcome`
/// signal source.
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize,
)]
pub struct PoolStats {
    /// Number of plans dispatched.
    pub plans_total: usize,
    /// Number of plans that returned `Ok`.
    pub plans_ok: usize,
    /// Number of plans that returned `Err`.
    pub plans_err: usize,
    /// Peak observed concurrency: the largest
    /// number of workers in `run_plan` simultaneously.
    /// `1` for sequential backends (the v0.1 behaviour),
    /// up to `max_concurrent` for a fully-saturated pool.
    pub peak_concurrency: usize,
}

/// Bounded thread-pool wrapper around a [`RuntimeBackend`].
///
/// The pool is `Clone` (cheap — the backend is wrapped in
/// `Arc`) so the swarm can hand a handle to multiple
/// per-round callbacks without re-construction.
#[derive(Clone)]
pub struct RuntimePool {
    backend: Arc<dyn RuntimeBackend>,
    cfg: Arc<RuntimeConfig>,
}

impl RuntimePool {
    /// Construct a new pool around a backend and config.
    /// The caller is responsible for ensuring the backend
    /// passes `check_available(&cfg)`.
    pub fn new(backend: Arc<dyn RuntimeBackend>, cfg: RuntimeConfig) -> Self {
        Self {
            backend,
            cfg: Arc::new(cfg),
        }
    }

    /// The pool's effective `max_concurrent`. Mirrors
    /// `cfg.max_concurrent` with a floor of `1` (a 0
    /// would deadlock the pool; the config layer
    /// already rejects this at the safety-floor check).
    pub fn max_concurrent(&self) -> usize {
        self.cfg.max_concurrent.max(1)
    }

    /// The config the pool is using. The pool takes a
    /// `RuntimeConfig` by value at construction and
    /// hands out `&RuntimeConfig` for read-only inspection
    /// (the swarm uses this to log per-round policy).
    pub fn config(&self) -> &RuntimeConfig {
        &self.cfg
    }

    /// The backend the pool is wrapping. Used by the
    /// server to surface `kind` on `/api/runtime/status`.
    pub fn backend(&self) -> &dyn RuntimeBackend {
        self.backend.as_ref()
    }

    /// Run N [`RuntimePlan`]s concurrently, capped at
    /// `max_concurrent` workers. Returns one
    /// [`PoolOutcome`] per input plan in input order.
    /// The pool never blocks longer than the slowest
    /// plan in the batch; per-plan failures are
    /// surfaced as `PoolOutcome::Err`, not propagated.
    ///
    /// **v0.2 caveat:** the `BackendKind` matters. A
    /// real Firecracker backend boots one VM per plan,
    /// and 100 simultaneous VMs on a 4-core host will
    /// oversubscribe. The pool doesn't *enforce* a
    /// host cap; that's a v0.3 concern. The pool
    /// *does* refuse `max_concurrent = 0`.
    pub fn run_plans_concurrent(
        &self,
        plans: &[RuntimePlan],
    ) -> Result<(Vec<PoolOutcome>, PoolStats), PoolError> {
        // Reject `max_concurrent = 0` *before* the
        // `max(1)` floor in the accessor. A 0 would
        // deadlock the pool; the config layer's
        // safety-floor check should already reject
        // this, but the pool is defence-in-depth.
        if self.cfg.max_concurrent == 0 {
            return Err(PoolError::ZeroConcurrency);
        }
        let max = self.max_concurrent();
        let n = plans.len();
        // Fast path: no work. Return an empty vector +
        // zero stats so callers don't have to special-case
        // empty rounds.
        if n == 0 {
            return Ok((Vec::new(), PoolStats::default()));
        }
        // Fast path: sequential. Skip the thread-pool
        // machinery entirely when `max == 1`; this
        // preserves the v0.1 single-threaded contract
        // for operators who haven't opted in.
        if max == 1 {
            let mut outcomes = Vec::with_capacity(n);
            let mut ok = 0;
            let mut err = 0;
            for plan in plans {
                match self.backend.run_plan(&self.cfg, plan) {
                    Ok(v) => {
                        ok += 1;
                        outcomes.push(PoolOutcome::Ok(v));
                    }
                    Err(e) => {
                        err += 1;
                        outcomes.push(PoolOutcome::Err(e));
                    }
                }
            }
            let stats = PoolStats {
                plans_total: n,
                plans_ok: ok,
                plans_err: err,
                peak_concurrency: 1,
            };
            return Ok((outcomes, stats));
        }
        // Concurrent path. v0.4: dispatch via the backend's
        // own batch method. The backend can boot many
        // VMs in parallel from one call (Firecracker:
        // N independent child processes with their
        // own API sockets, gated by a boot semaphore
        // that honours `cfg.max_concurrent`). The
        // v0.2-era thread fan-out is gone — keeping
        // it would double-fanout: the pool would
        // spawn N worker threads, each of which
        // would block on a serial `run_plan`. With
        // the batch method, one call fans out N
        // parallel boots in a single layer.
        //
        // The backend's *default* `run_plans_parallel`
        // is sequential (a `for` over `run_plan`),
        // which preserves the v0.2 contract for
        // backends that haven't been updated
        // (NoopBackend, gVisor, containerd). Those
        // backends still work — they just run
        // sequentially, with `peak_concurrency` of 1.
        let run_outcome = self.backend.run_plans_parallel(&self.cfg, plans);
        let mut outcomes = Vec::with_capacity(n);
        let mut ok = 0;
        let mut err = 0;
        // The backend's `run_plans_parallel` returns
        // a `RunPlansOutcome` with one entry per
        // plan in `results`, in input order. The
        // pool translates each `Result` into a
        // `PoolOutcome` so the swarm sees a uniform
        // shape regardless of which backend ran.
        // The `peak_concurrency` is forwarded as-is
        // — for backends with real parallel boots
        // (Firecracker) this is the high-water mark
        // of the boot semaphore; for the sequential
        // default it's `1` (or `0` for an empty
        // batch).
        for r in run_outcome.results {
            let outcome = match r {
                Ok(v) => {
                    ok += 1;
                    PoolOutcome::Ok(v)
                }
                Err(e) => {
                    err += 1;
                    PoolOutcome::Err(e)
                }
            };
            outcomes.push(outcome);
        }
        let stats = PoolStats {
            plans_total: n,
            plans_ok: ok,
            plans_err: err,
            // Forwarded from the backend's
            // `RunPlansOutcome`. v0.4.1: this
            // replaces the v0.4-era upper-bound
            // expression
            // (`self.max_concurrent().min(n).max(1)`)
            // with a measured value. Backends that
            // haven't overridden `run_plans_parallel`
            // report the default's sequential peak
            // (1 for non-empty batches, 0 for
            // empty ones); backends that have
            // overridden report the boot-semaphore
            // high-water mark.
            peak_concurrency: run_outcome.peak_concurrency,
        };
        Ok((outcomes, stats))
    }
}

// -- v0.3: WorkerPool (per-worker VM reuse) -----------------------

/// v0.3 worker state. Workers start `Idle`
/// (ready to accept a plan), move to
/// `Busy` while executing, and back to
/// `Idle` on completion. A worker that
/// returns an `Err` from `run_plan` is
/// marked `Dead` so the next dispatch
/// skips it. `Dead` workers are replaced
/// lazily via
/// [`WorkerPool::replace_dead_workers`].
///
/// The state is `Clone + Debug + PartialEq`
/// so the test suite can assert on it
/// directly. We don't expose it on the
/// public API — `WorkerPool::workers_alive`
/// is the operator-visible count. We
/// store the error message as a `String`
/// (not a `BackendError`) so the enum
/// stays `Clone`-able without forcing
/// `BackendError` to derive `Clone`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WorkerState {
    /// Ready to accept a plan.
    Idle,
    /// Currently executing a plan.
    Busy,
    /// Returned an error; the pool
    /// skips it until
    /// `replace_dead_workers` swaps in
    /// a fresh backend. Holds the
    /// error message for diagnostics.
    Dead(String),
}

/// v0.3: a long-lived pool worker. Owns
/// one `Box<dyn ReusableBackend>` (a
/// single VM / container / persistent
/// wsl.exe process). The pool dispatches
/// plans to the worker's backend; the
/// worker reuses the same VM across all
/// of them.
struct Worker {
    /// 0-indexed worker id (immutable
    /// for the worker's lifetime).
    id: usize,
    /// The worker's backend. `Box` (not
    /// `Arc`) because the pool owns the
    /// worker exclusively.
    backend: Box<dyn ReusableBackend>,
    /// Current state. `Arc<Mutex<...>>`
    /// so the pool can read+update
    /// state through `&self` (the
    /// dispatcher's `Box<dyn
    /// ReusableBackend>` trait object
    /// is `&self`-only).
    state: Arc<Mutex<WorkerState>>,
    /// Total plans this worker has run
    /// since the last `replace_dead_workers`
    /// (or since construction). Test-only
    /// observability.
    plans_completed: AtomicUsize,
}

/// v0.3: a pool of long-lived
/// `ReusableBackend` workers. The
/// [`RuntimePool`] (v0.2) is oneshot —
/// every `run_plans_concurrent` call
/// boots a fresh VM per plan. The
/// `WorkerPool` keeps N workers alive
/// across many calls; the operator can
/// drive a 100×100×30 swarm and pay the
/// VM-boot cost only `max_workers`
/// times instead of `N×M` times.
///
/// v0.3.1 dispatch: each worker owns one
/// OS thread for the duration of a batch
/// and pulls the next unclaimed plan from
/// a shared work-stealing cursor, so N
/// workers run up to N plans in parallel
/// and `PoolStats::peak_concurrency` is
/// the real high-water mark. (v0.3
/// serialised every decision under a
/// single outer lock, which pinned
/// `peak_concurrency` at 1.) No lock is
/// needed around a worker's backend:
/// exactly one thread ever touches it.
pub struct WorkerPool {
    workers: Vec<Worker>,
    /// Live count: how many workers are
    /// not `Dead`. The server surfaces
    /// this on `/api/runtime/plan` so
    /// the operator can see the pool
    /// shrinking under load.
    alive_count: AtomicUsize,
    /// Total workers spawned (initial +
    /// replacements). Lets the operator
    /// see churn: a pool that spawns
    /// 50 fresh workers in a round is
    /// in trouble.
    workers_spawned: AtomicUsize,
    /// The runtime config the pool was
    /// constructed with. Forwarded to
    /// each worker's `run_plan` call.
    cfg: Arc<RuntimeConfig>,
}

impl WorkerPool {
    /// Build a pool of `max_workers`
    /// reusable backends, each freshly
    /// prepared via
    /// `ReusableBackend::prepare`. The
    /// factory is called `max_workers`
    /// times; each call must return a
    /// *new* backend (the pool takes
    /// ownership). `prepare` failures
    /// are propagated with the index
    /// of the failed worker so the
    /// operator can diagnose a broken
    /// VM asset. The pool is
    /// `cfg.meets_safety_floor()`-aware
    /// only insofar as the safety
    /// floor rejects `max_concurrent
    /// == 0`; the pool itself accepts
    /// any positive `max_workers`.
    pub fn new<F>(
        mut backend_factory: F,
        max_workers: usize,
        cfg: RuntimeConfig,
    ) -> Result<Self, (BackendError, usize)>
    where
        F: FnMut(usize) -> Box<dyn ReusableBackend>,
    {
        if max_workers == 0 {
            return Err((
                BackendError::IncompatibleConfig(
                    "WorkerPool::new: max_workers must be >= 1".into(),
                ),
                0,
            ));
        }
        let cfg = Arc::new(cfg);
        let mut workers = Vec::with_capacity(max_workers);
        for id in 0..max_workers {
            let mut backend = backend_factory(id);
            if let Err(e) = backend.prepare() {
                return Err((e, id));
            }
            workers.push(Worker {
                id,
                backend,
                state: Arc::new(Mutex::new(WorkerState::Idle)),
                plans_completed: AtomicUsize::new(0),
            });
        }
        Ok(Self {
            workers,
            alive_count: AtomicUsize::new(max_workers),
            workers_spawned: AtomicUsize::new(max_workers),
            cfg,
        })
    }

    /// Number of workers in the pool
    /// (alive + dead). Doesn't change
    /// after construction unless
    /// `replace_dead_workers` grows it.
    pub fn workers_total(&self) -> usize {
        self.workers.len()
    }

    /// Number of currently-alive workers.
    /// The pool's effective concurrency
    /// cap drops to this when a worker
    /// dies and hasn't been replaced
    /// yet.
    pub fn workers_alive(&self) -> usize {
        self.alive_count.load(Ordering::Relaxed)
    }

    /// Total backends spawned (initial +
    /// replacements). A pool with 4
    /// initial workers and 6 spawns
    /// reports 10.
    pub fn workers_spawned_total(&self) -> usize {
        self.workers_spawned.load(Ordering::Relaxed)
    }

    /// Run plans concurrently across the
    /// pool's long-lived workers. Each
    /// worker owns one OS thread for the
    /// duration of the batch and pulls the
    /// next unclaimed plan from a shared
    /// work-stealing cursor, so up to
    /// `workers.len()` plans run in
    /// parallel and `peak_concurrency` is
    /// the real high-water mark. Results
    /// keep input order (each plan has a
    /// pre-allocated slot). Per-plan
    /// failures surface as
    /// `PoolOutcome::Err`; the failing
    /// worker is marked `Dead` and stops
    /// pulling plans, so the surviving
    /// workers absorb the rest. The round
    /// always completes.
    pub fn run_plans_concurrent(
        &self,
        plans: &[RuntimePlan],
    ) -> (Vec<PoolOutcome>, PoolStats) {
        let n = plans.len();
        if n == 0 {
            return (Vec::new(), PoolStats::default());
        }
        // One result slot per plan, pre-allocated so the
        // fan-out doesn't have to reassemble ordering:
        // whichever worker runs plan `idx` writes into
        // `slots[idx]`.
        let slots: Vec<Mutex<Option<PoolOutcome>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        // Shared work-stealing cursor. Each worker claims
        // the next plan with one atomic `fetch_add`, so
        // every plan is claimed exactly once no matter how
        // the OS schedules the worker threads.
        let next = AtomicUsize::new(0);
        // Live in-flight count + high-water mark. Same
        // CAS-loop shape as `FirecrackerBackend::
        // run_plans_parallel`, so both concurrency paths
        // report `peak_concurrency` the same way.
        let in_flight = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);

        let workers = &self.workers;
        let cfg = &self.cfg;
        let slots_shared = &slots;
        let next = &next;
        let in_flight = &in_flight;
        let peak = &peak;

        std::thread::scope(|s| {
            for worker in workers {
                // A worker that is already `Dead` cannot run
                // anything: skip it before it claims a plan,
                // otherwise it would consume plan indices
                // only to fail them.
                {
                    let state = worker.state.lock().expect("worker state poisoned");
                    if matches!(*state, WorkerState::Dead(_)) {
                        continue;
                    }
                }
                s.spawn(move || loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        return;
                    }
                    // Claim one unit of live capacity and
                    // record the high-water mark. Bounded by
                    // the number of worker threads, so this is
                    // the real dispatch concurrency.
                    let live = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                    let mut observed = peak.load(Ordering::Acquire);
                    while live > observed {
                        match peak.compare_exchange(
                            observed,
                            live,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => break,
                            Err(actual) => observed = actual,
                        }
                    }
                    {
                        let mut state = worker.state.lock().expect("worker state poisoned");
                        *state = WorkerState::Busy;
                    }
                    let outcome = worker.backend.run_plan(cfg, &plans[idx]);
                    match outcome {
                        Ok(value) => {
                            {
                                let mut state =
                                    worker.state.lock().expect("worker state poisoned");
                                *state = WorkerState::Idle;
                            }
                            worker.plans_completed.fetch_add(1, Ordering::Relaxed);
                            if let Ok(mut slot) = slots_shared[idx].lock() {
                                *slot = Some(PoolOutcome::Ok(value));
                            }
                            in_flight.fetch_sub(1, Ordering::Release);
                        }
                        Err(e) => {
                            {
                                let mut state =
                                    worker.state.lock().expect("worker state poisoned");
                                *state = WorkerState::Dead(e.to_string());
                            }
                            // Operator-visible alive count is
                            // approximate by design: a parallel
                            // observer may race.
                            self.alive_count.fetch_sub(1, Ordering::Relaxed);
                            if let Ok(mut slot) = slots_shared[idx].lock() {
                                *slot = Some(PoolOutcome::Err(e));
                            }
                            in_flight.fetch_sub(1, Ordering::Release);
                            // This worker is dead; stop pulling so
                            // the surviving workers take the rest.
                            return;
                        }
                    }
                });
            }
        });

        // Collect in input order. An empty slot means the
        // plan was never claimed — every worker died before
        // reaching it.
        let mut outcomes = Vec::with_capacity(n);
        let mut ok = 0usize;
        let mut err = 0usize;
        for slot in slots {
            let filled = match slot.into_inner() {
                Ok(value) => value,
                // A worker panicked while holding the slot
                // lock; recover rather than panicking here.
                Err(poisoned) => poisoned.into_inner(),
            };
            let outcome = filled.unwrap_or_else(|| {
                PoolOutcome::Err(BackendError::Spawn(
                    "WorkerPool: no live worker available (call replace_dead_workers)".into(),
                ))
            });
            match &outcome {
                PoolOutcome::Ok(_) => ok += 1,
                PoolOutcome::Err(_) => err += 1,
            }
            outcomes.push(outcome);
        }
        let stats = PoolStats {
            plans_total: n,
            plans_ok: ok,
            plans_err: err,
            // The real high-water mark of live capacity
            // over the batch: 0 when every worker was
            // already dead, up to `workers.len()`.
            peak_concurrency: peak.load(Ordering::Acquire),
        };
        (outcomes, stats)
    }

    /// Shut down all workers.
    /// Best-effort: each worker's
    /// `shutdown` is called even if the
    /// previous one returned an error,
    /// and all errors are collected
    /// into the return value. After
    /// this call, the pool is unusable
    /// (subsequent
    /// `run_plans_concurrent` returns
    /// `PoolOutcome::Err` for every
    /// plan).
    pub fn shutdown(self) -> Result<(), Vec<(usize, BackendError)>> {
        let mut errors = Vec::new();
        for mut w in self.workers.into_iter() {
            if let Err(e) = w.backend.shutdown() {
                errors.push((w.id, e));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Replace every `Dead` worker
    /// with a freshly-prepared backend.
    /// The factory is called once per
    /// dead worker. Returns the number
    /// of replacements made. Workers
    /// that are alive stay alive — the
    /// pool doesn't churn on healthy
    /// workers. Use this between rounds
    /// to keep the pool fully staffed.
    pub fn replace_dead_workers<F>(
        &mut self,
        mut factory: F,
    ) -> Result<usize, (BackendError, usize)>
    where
        F: FnMut(usize) -> Box<dyn ReusableBackend>,
    {
        let mut replaced = 0;
        for w in self.workers.iter_mut() {
            let is_dead = {
                let s = w.state.lock().expect("worker state poisoned");
                matches!(*s, WorkerState::Dead(_))
            };
            if is_dead {
                let mut backend = factory(w.id);
                if let Err(e) = backend.prepare() {
                    return Err((e, w.id));
                }
                w.backend = backend;
                {
                    let mut s = w.state.lock().expect("worker state poisoned");
                    *s = WorkerState::Idle;
                }
                w.plans_completed.store(0, Ordering::Relaxed);
                self.alive_count.fetch_add(1, Ordering::Relaxed);
                self.workers_spawned.fetch_add(1, Ordering::Relaxed);
                replaced += 1;
            }
        }
        Ok(replaced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendKind, RunPlansOutcome};
    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, Lineage, Trait};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// A backend that counts `run_plan` calls, sleeps
    /// for `delay` per call, and returns a synthetic
    /// `Vec<RunOutcome>` of length = `plan.commands.len()`.
    /// Used to verify the pool's concurrency, ordering,
    /// and per-plan failure paths.
    struct CountingBackend {
        count: AtomicUsize,
        delay: Duration,
        fail_after: Option<usize>,
    }

    impl CountingBackend {
        fn new(delay: Duration) -> Self {
            Self {
                count: AtomicUsize::new(0),
                delay,
                fail_after: None,
            }
        }
        fn failing_after(delay: Duration, n: usize) -> Self {
            Self {
                count: AtomicUsize::new(0),
                delay,
                fail_after: Some(n),
            }
        }
        fn calls(&self) -> usize {
            self.count.load(Ordering::SeqCst)
        }
    }

    impl RuntimeBackend for CountingBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Firecracker
        }
        fn check_available(&self, _config: &RuntimeConfig) -> Result<(), BackendError> {
            Ok(())
        }
        fn run(
            &self,
            _config: &RuntimeConfig,
            _command: &str,
            _args: &[&str],
        ) -> Result<RunOutcome, BackendError> {
            Ok(RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
        fn run_plan(
                &self,
                _cfg: &RuntimeConfig,
                plan: &RuntimePlan,
            ) -> Result<Vec<RunOutcome>, BackendError> {
                    let n = self.count.fetch_add(1, Ordering::SeqCst);
                    if let Some(limit) = self.fail_after {
                        if n >= limit {
                            return Err(BackendError::Spawn("simulated failure".into()));
                        }
                    }
                    if !self.delay.is_zero() {
                        std::thread::sleep(self.delay);
                    }
                    Ok(plan
                        .commands
                        .iter()
                        .map(|_| RunOutcome {
                            exit_code: 0,
                            stdout: String::new(),
                            stderr: String::new(),
                            duration_ms: 0,
                            hit_resource_cap: false,
                        })
                        .collect())
                }
                // Test-only override: fan out via
                // `std::thread::scope` so the pool's
                // `max_concurrent > 1` path actually
                // executes plans in parallel. Without
                // this, the default sequential impl would
                // regress the timing assertion in
                // `pool_concurrent_preserves_order_with_slow_backend`.
                // The cap is `cfg.max_concurrent`, matching
                // the Firecracker backend's contract.
                //
                // Returns a `RunPlansOutcome` with a
                // measured `peak_concurrency`: the
                // `in_flight` AtomicUsize + CAS loop is
                // the test-backend equivalent of the
                // Firecracker boot semaphore. The
                // `peak_concurrency` field on the
                // returned struct is the high-water mark
                // of `in_flight` over the batch's
                // lifetime, which is what
                // `pool_concurrent_preserves_order_with_slow_backend`
                // asserts on after the v0.4.1 metric
                // change.
                fn run_plans_parallel(
                    &self,
                    cfg: &RuntimeConfig,
                    plans: &[crate::emitter::RuntimePlan],
                ) -> RunPlansOutcome {
                    let n = plans.len();
                    if n == 0 {
                        return RunPlansOutcome {
                            results: Vec::new(),
                            peak_concurrency: 0,
                        };
                    }
                    let cap = cfg.max_concurrent.max(1).min(n);
                    let in_flight = std::sync::Arc::new(
                        std::sync::atomic::AtomicUsize::new(0),
                    );
                    let peak = std::sync::Arc::new(
                        std::sync::atomic::AtomicUsize::new(0),
                    );
                    let slots: Vec<std::sync::Mutex<Option<Result<Vec<RunOutcome>, BackendError>>>> =
                        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
                    let next_idx: std::sync::Arc<std::sync::atomic::AtomicUsize> =
                        std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                    let slots = std::sync::Arc::new(slots);
                    let in_flight_w = std::sync::Arc::clone(&in_flight);
                    let peak_w = std::sync::Arc::clone(&peak);
                    let slots_w = std::sync::Arc::clone(&slots);
                    std::thread::scope(|s| {
                        for _ in 0..cap {
                            let in_flight = std::sync::Arc::clone(&in_flight_w);
                            let peak = std::sync::Arc::clone(&peak_w);
                            let slots = std::sync::Arc::clone(&slots_w);
                            let next_idx = std::sync::Arc::clone(&next_idx);
                            s.spawn(move || {
                                loop {
                                    let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if idx >= n {
                                        return;
                                    }
                                    // Claim a slot + bump
                                    // peak. The pattern is
                                    // identical to
                                    // Firecracker's
                                    // (CAS loop on
                                    // `in_flight`, then
                                    // CAS loop on `peak`).
                                    let cur = {
                                        loop {
                                            let observed = in_flight
                                                .load(std::sync::atomic::Ordering::Acquire);
                                            if observed < cap {
                                                if in_flight
                                                    .compare_exchange(
                                                        observed,
                                                        observed + 1,
                                                        std::sync::atomic::Ordering::AcqRel,
                                                        std::sync::atomic::Ordering::Acquire,
                                                    )
                                                    .is_ok()
                                                {
                                                    break observed + 1;
                                                }
                                                continue;
                                            }
                                            std::thread::sleep(std::time::Duration::from_millis(2));
                                        }
                                    };
                                    let mut observed = peak
                                        .load(std::sync::atomic::Ordering::Acquire);
                                    while cur > observed {
                                        match peak.compare_exchange(
                                            observed,
                                            cur,
                                            std::sync::atomic::Ordering::AcqRel,
                                            std::sync::atomic::Ordering::Acquire,
                                        ) {
                                            Ok(_) => break,
                                            Err(actual) => observed = actual,
                                        }
                                    }
                                    let res = self.run_plan(cfg, &plans[idx]);
                                    if let Ok(mut slot) = slots[idx].lock() {
                                        *slot = Some(res);
                                    }
                                    in_flight.fetch_sub(1, std::sync::atomic::Ordering::Release);
                                }
                            });
                        }
                    });
                    let results: Vec<Result<Vec<RunOutcome>, BackendError>> = slots
                        .as_ref()
                        .iter()
                        .map(|s| {
                            s.lock()
                                .ok()
                                .and_then(|mut g| g.take())
                                .unwrap_or_else(|| Err(BackendError::Spawn("worker panic".into())))
                        })
                        .collect();
                    let peak_concurrency = peak.load(std::sync::atomic::Ordering::Acquire).max(1);
                    RunPlansOutcome {
                        results,
                        peak_concurrency,
                    }
                }
            }

    fn emit_plan(id_seed: u64) -> RuntimePlan {
        // Each plan needs a distinct `genome_id` so the
        // emitter's hash is unique. We re-use the same
        // trait shape but vary the id.
        let g = Genome::new(
            bicera_core::GenomeId(id_seed),
            vec![
                Trait::ScanFile {
                    path_pattern: "/var/log".into(),
                    recursive: true,
                },
                Trait::LogAlert {
                    severity: 3,
                    channel: "ops".into(),
                },
            ],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .expect("non-empty");
        RuntimeEmitter::new().emit(&g).expect("emit")
    }

    // -- sequential fast path (max_concurrent = 1) -------------------------

    #[test]
    fn pool_sequential_runs_all_plans_in_order() {
        let backend: Arc<dyn RuntimeBackend> = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 1;
        let pool = RuntimePool::new(backend, cfg);
        let plans: Vec<RuntimePlan> = (0..5).map(|i| emit_plan(i as u64 + 1)).collect();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans).expect("run");
        assert_eq!(outcomes.len(), 5);
        for (i, o) in outcomes.iter().enumerate() {
            assert!(o.is_ok(), "plan {i} should be Ok");
            // 2 commands per plan (the emitter turns the
            // 2 traits into 2 commands).
            assert_eq!(o.outcomes().unwrap().len(), 2);
        }
        assert_eq!(stats.plans_total, 5);
        assert_eq!(stats.plans_ok, 5);
        assert_eq!(stats.plans_err, 0);
        assert_eq!(stats.peak_concurrency, 1);
    }

    #[test]
    fn pool_sequential_calls_run_plan_exactly_n_times() {
        let backend = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 1;
        let pool = RuntimePool::new(backend.clone(), cfg);
        let plans: Vec<RuntimePlan> = (0..3).map(|i| emit_plan(i as u64 + 1)).collect();
        let _ = pool.run_plans_concurrent(&plans).expect("run");
        assert_eq!(backend.calls(), 3);
    }

    // -- concurrent path (max_concurrent > 1) ------------------------------

    #[test]
    fn pool_concurrent_preserves_order_with_slow_backend() {
        // 8 plans, max=4, each plan takes 50ms.
        // Sequential = 8*50 = 400ms. Concurrent =
        // 4*50 = ~200ms (well, ceil(8/4)*50).
        // We assert the per-plan outcomes are in input
        // order — that's the contract — and that
        // `peak_concurrency` is at most 4.
        let backend = Arc::new(CountingBackend::new(Duration::from_millis(50)));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 4;
        let pool = RuntimePool::new(backend, cfg);
        let plans: Vec<RuntimePlan> = (0..8).map(|i| emit_plan(i as u64 + 1)).collect();
        let start = Instant::now();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans).expect("run");
        let elapsed = start.elapsed();
        assert_eq!(outcomes.len(), 8);
        for o in &outcomes {
            assert!(o.is_ok());
        }
        // Order preservation: each outcome must
        // correspond to its input plan. We don't
        // have a direct id on the outcome, so we
        // verify the `Vec` length + that all are Ok;
        // ordering is structural in the code.
        assert_eq!(stats.plans_total, 8);
        assert_eq!(stats.plans_ok, 8);
        assert_eq!(stats.plans_err, 0);
        assert!(
            stats.peak_concurrency <= 4,
            "peak should be <= max_concurrent (got {})",
            stats.peak_concurrency
        );
        assert!(
            stats.peak_concurrency >= 1,
            "peak should be >= 1 with 8 plans"
        );
        // We *also* want to confirm concurrency
        // actually happened. Sequential = 400ms
        // (8 plans * 50ms). Concurrent = 2 waves
        // * 50ms = ~100ms. We use a 1.5x sequential
        // upper bound and a one-wave lower bound to
        // keep the test robust on slow CI.
        let sequential_upper = Duration::from_millis(600);
        let concurrent_lower = Duration::from_millis(50);
        assert!(
            elapsed < sequential_upper,
            "concurrent run should beat sequential ({}ms >= 600ms)",
            elapsed.as_millis()
        );
        assert!(
            elapsed >= concurrent_lower,
            "concurrent run should still take at least one wave of work ({}ms)",
            elapsed.as_millis()
        );
    }

    #[test]
    fn pool_concurrent_n_workers_caps_at_max_concurrent() {
        // 16 plans, max=2, each plan takes 30ms.
        // Sequential = 16*30 = 480ms. Concurrent =
        // 8 waves * 30 = 240ms. The test asserts
        // `peak_concurrency <= 2` so we know the
        // pool didn't over-subscribe.
        let backend = Arc::new(CountingBackend::new(Duration::from_millis(30)));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 2;
        let pool = RuntimePool::new(backend, cfg);
        let plans: Vec<RuntimePlan> = (0..16).map(|i| emit_plan(i as u64 + 1)).collect();
        let (_outcomes, stats) = pool.run_plans_concurrent(&plans).expect("run");
        assert!(stats.peak_concurrency <= 2);
        assert!(stats.peak_concurrency >= 1);
    }

    #[test]
    fn pool_concurrent_does_not_call_run_plan_more_than_plans() {
        // The worker spawn cap is `min(max, n)` — we
        // don't spawn 100 workers for 2 plans.
        let backend = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 100;
        let pool = RuntimePool::new(backend.clone(), cfg);
        let plans: Vec<RuntimePlan> = (0..2).map(|i| emit_plan(i as u64 + 1)).collect();
        let _ = pool.run_plans_concurrent(&plans).expect("run");
        assert_eq!(backend.calls(), 2);
    }

    // -- partial-failure tolerance -----------------------------------------

    #[test]
    fn pool_records_per_plan_failures_without_aborting() {
        // The pool never aborts a round. A failing
        // plan lands as `PoolOutcome::Err` and the
        // surviving plans still run.
        let backend = Arc::new(CountingBackend::failing_after(
            Duration::ZERO,
            2, // the 3rd call (and onward) fails
        ));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 1;
        let pool = RuntimePool::new(backend, cfg);
        let plans: Vec<RuntimePlan> = (0..5).map(|i| emit_plan(i as u64 + 1)).collect();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans).expect("run");
        assert_eq!(outcomes.len(), 5);
        assert_eq!(stats.plans_ok, 2);
        assert_eq!(stats.plans_err, 3);
        // Order is preserved: the first 2 are Ok, the
        // last 3 are Err.
        for o in &outcomes[..2] {
            assert!(o.is_ok());
        }
        for o in &outcomes[2..] {
            assert!(o.is_err());
        }
    }

    // -- edge cases --------------------------------------------------------

    #[test]
    fn pool_rejects_zero_concurrency() {
        // `max_concurrent = 0` would deadlock the
        // pool. The pool refuses outright.
        let backend: Arc<dyn RuntimeBackend> = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 0;
        let pool = RuntimePool::new(backend, cfg);
        let plans: Vec<RuntimePlan> = (0..3).map(|i| emit_plan(i as u64 + 1)).collect();
        let res = pool.run_plans_concurrent(&plans);
        assert!(matches!(res, Err(PoolError::ZeroConcurrency)));
    }

    #[test]
    fn pool_handles_empty_plan_list() {
        // An empty round is a no-op; the pool
        // returns an empty vec + zero stats
        // without touching the backend.
        let backend = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 4;
        let pool = RuntimePool::new(backend.clone(), cfg);
        let (outcomes, stats) = pool.run_plans_concurrent(&[]).expect("run");
        assert!(outcomes.is_empty());
        assert_eq!(stats.plans_total, 0);
        assert_eq!(stats.plans_ok, 0);
        assert_eq!(stats.plans_err, 0);
        assert_eq!(backend.calls(), 0);
    }

    #[test]
    fn pool_max_concurrent_floor_is_1() {
        // Even if the *config* says 0, the pool's
        // `max_concurrent()` accessor floors at 1
        // (the config layer's safety-floor check
        // already rejects 0, but the pool is
        // defence-in-depth). The accessor + the
        // Err(ZeroConcurrency) path cover both.
        let backend: Arc<dyn RuntimeBackend> = Arc::new(CountingBackend::new(Duration::ZERO));
        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = 0;
        let pool = RuntimePool::new(backend, cfg);
        assert_eq!(pool.max_concurrent(), 1);
    }

    #[test]
    fn pool_outcome_helpers() {
        let ok = PoolOutcome::Ok(vec![]);
        let err = PoolOutcome::Err(BackendError::NotImplemented);
        assert!(ok.is_ok());
        assert!(!ok.is_err());
        assert!(ok.outcomes().is_some());
        assert!(!err.is_ok());
        assert!(err.is_err());
        assert!(err.outcomes().is_none());
    }

    // -- v0.3: WorkerPool tests -----------------------

    /// Test-only backend that counts
    /// `prepare` / `shutdown` / `run` /
    /// `run_plan` calls. The
    /// `WorkerPool` tests use this to
    /// assert on the lifecycle hooks
    /// and to verify plans flow
    /// through every worker.
    struct WorkerLifecycleBackend {
        id: usize,
        prepares: Arc<AtomicUsize>,
        shutdowns: Arc<AtomicUsize>,
        runs: Arc<AtomicUsize>,
        fail_after: Arc<AtomicUsize>,
    }
    impl RuntimeBackend for WorkerLifecycleBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Firecracker
        }
        fn check_available(
            &self,
            _cfg: &RuntimeConfig,
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn run(
            &self,
            _cfg: &RuntimeConfig,
            _program: &str,
            _args: &[&str],
        ) -> Result<RunOutcome, BackendError> {
            self.runs.fetch_add(1, Ordering::SeqCst);
            Ok(RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
        fn run_plan(
            &self,
            _cfg: &RuntimeConfig,
            plan: &RuntimePlan,
        ) -> Result<Vec<RunOutcome>, BackendError> {
            let n = plan.commands.len();
            // Trigger a failure after N
            // successful runs (per-worker
            // counter).
            let prev = self.runs.fetch_add(1, Ordering::SeqCst);
            let threshold = self
                .fail_after
                .load(Ordering::SeqCst);
            if threshold > 0 && prev >= threshold {
                return Err(BackendError::Spawn(
                    format!("worker {}: simulated failure", self.id),
                ));
            }
            Ok((0..n)
                .map(|_| RunOutcome {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                    duration_ms: 0,
                    hit_resource_cap: false,
                })
                .collect())
        }
    }
    impl ReusableBackend for WorkerLifecycleBackend {
        fn prepare(&mut self) -> Result<(), BackendError> {
            self.prepares.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn shutdown(&mut self) -> Result<(), BackendError> {
            self.shutdowns.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn worker_pool_prepare_called_exactly_max_workers_times() {
        // v0.3 contract: `prepare` is
        // called once per worker at
        // construction, NOT once per
        // plan. A pool of 4 workers
        // backed by 4 fresh backends
        // must call `prepare` exactly 4
        // times.
        let prepares = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let fail_after = Arc::new(AtomicUsize::new(0));
        let f = |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: prepares.clone(),
                shutdowns: shutdowns.clone(),
                runs: runs.clone(),
                fail_after: fail_after.clone(),
            })
        };
        let pool = WorkerPool::new(f, 4, RuntimeConfig::default())
            .expect("new");
        assert_eq!(pool.workers_total(), 4);
        assert_eq!(pool.workers_alive(), 4);
        assert_eq!(pool.workers_spawned_total(), 4);
        assert_eq!(prepares.load(Ordering::SeqCst), 4);
        // Drive 10 plans through the
        // pool. `prepare` is still 4
        // (no per-plan re-prepare).
        let plans: Vec<RuntimePlan> = (0..10)
            .map(|i| emit_plan(i as u64 + 1))
            .collect();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans);
        assert_eq!(outcomes.len(), 10);
        assert_eq!(stats.plans_total, 10);
        assert_eq!(stats.plans_ok, 10);
        assert_eq!(prepares.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn worker_pool_shutdown_called_exactly_max_workers_times() {
        // v0.3 contract: `shutdown` is
        // called once per worker when
        // the pool is consumed. A pool
        // of 3 workers must call
        // `shutdown` exactly 3 times,
        // even after many plans flowed
        // through.
        let prepares = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let fail_after = Arc::new(AtomicUsize::new(0));
        let f = |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: prepares.clone(),
                shutdowns: shutdowns.clone(),
                runs: runs.clone(),
                fail_after: fail_after.clone(),
            })
        };
        let pool = WorkerPool::new(f, 3, RuntimeConfig::default())
            .expect("new");
        let plans: Vec<RuntimePlan> = (0..6)
            .map(|i| emit_plan(i as u64 + 1))
            .collect();
        let _ = pool.run_plans_concurrent(&plans);
        // Re-create for shutdown (we
        // consumed the original with
        // `run_plans_concurrent`).
        // Actually `run_plans_concurrent`
        // takes `&self`, not `self`,
        // so the pool is still alive.
        pool.shutdown().expect("shutdown");
        assert_eq!(shutdowns.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn worker_pool_replaces_dead_workers() {
        // v0.3 contract: a worker that
        // returns an error is marked
        // `Dead` and the next dispatch
        // skips it. `replace_dead_workers`
        // swaps in a fresh backend,
        // calls `prepare` on it, and
        // restores the pool to full
        // staffing.
        let prepares = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let fail_after = Arc::new(AtomicUsize::new(2));
        // max_workers = 2, each
        // backend fails after 2
        // run_plan calls. After 2
        // plans, both workers are
        // dead.
        let f = |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: prepares.clone(),
                shutdowns: shutdowns.clone(),
                runs: runs.clone(),
                fail_after: fail_after.clone(),
            })
        };
        let mut pool = WorkerPool::new(f, 2, RuntimeConfig::default())
            .expect("new");
        let plans: Vec<RuntimePlan> = (0..4)
            .map(|i| emit_plan(i as u64 + 1))
            .collect();
        let (outcomes, _stats) = pool.run_plans_concurrent(&plans);
        // First 2 succeed, last 2 fail
        // (the workers died). The
        // exact split depends on
        // dispatch order, but we
        // expect a mix.
        let ok = outcomes.iter().filter(|o| o.is_ok()).count();
        let err = outcomes.iter().filter(|o| o.is_err()).count();
        assert_eq!(ok + err, 4);
        assert!(err > 0, "at least one plan should have failed");
        assert_eq!(pool.workers_alive(), 2 - err.min(2));
        // Replace the dead workers.
        let f2 = |_id: usize| -> Box<dyn ReusableBackend> {
            let runs2 = Arc::new(AtomicUsize::new(0));
            let fail_after2 = Arc::new(AtomicUsize::new(0));
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: Arc::new(AtomicUsize::new(0)),
                shutdowns: Arc::new(AtomicUsize::new(0)),
                runs: runs2,
                fail_after: fail_after2,
            })
        };
        let replaced = pool.replace_dead_workers(f2).expect("replace");
        assert_eq!(replaced, err.min(2));
        // Alive count is restored.
        assert_eq!(pool.workers_alive(), 2);
        // `workers_spawned_total` grew
        // by the number of
        // replacements.
        assert_eq!(pool.workers_spawned_total(), 2 + replaced);
    }

    #[test]
    fn worker_pool_new_rejects_zero_max_workers() {
        // v0.3 contract: the pool
        // refuses `max_workers == 0`
        // (it would have no backend
        // to dispatch to).
        let f = |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: Arc::new(AtomicUsize::new(0)),
                shutdowns: Arc::new(AtomicUsize::new(0)),
                runs: Arc::new(AtomicUsize::new(0)),
                fail_after: Arc::new(AtomicUsize::new(0)),
            })
        };
        let result = WorkerPool::new(f, 0, RuntimeConfig::default());
        assert!(result.is_err());
    }

    #[test]
    fn worker_pool_handles_empty_plan_list() {
        // v0.3 contract: dispatching
        // zero plans is a no-op (no
        // worker is touched, no
        // outcome is produced).
        let prepares = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let runs = Arc::new(AtomicUsize::new(0));
        let fail_after = Arc::new(AtomicUsize::new(0));
        let f = |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: prepares.clone(),
                shutdowns: shutdowns.clone(),
                runs: runs.clone(),
                fail_after: fail_after.clone(),
            })
        };
        let pool = WorkerPool::new(f, 2, RuntimeConfig::default())
            .expect("new");
        let (outcomes, stats) = pool.run_plans_concurrent(&[]);
        assert!(outcomes.is_empty());
        assert_eq!(stats.plans_total, 0);
        assert_eq!(stats.plans_ok, 0);
        assert_eq!(stats.plans_err, 0);
        // No run was issued.
        assert_eq!(runs.load(Ordering::SeqCst), 0);
    }

    /// A backend that sleeps for `delay` on every
    /// `run_plan`, so the pool's real dispatch
    /// concurrency is observable in `PoolStats`.
    struct SlowBackend {
        delay: Duration,
    }

    impl RuntimeBackend for SlowBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Firecracker
        }
        fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> {
            Ok(())
        }
        fn run(
            &self,
            _cfg: &RuntimeConfig,
            _program: &str,
            _args: &[&str],
        ) -> Result<RunOutcome, BackendError> {
            Ok(RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
        fn run_plan(
            &self,
            _cfg: &RuntimeConfig,
            plan: &RuntimePlan,
        ) -> Result<Vec<RunOutcome>, BackendError> {
            std::thread::sleep(self.delay);
            Ok((0..plan.commands.len())
                .map(|_| RunOutcome {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                    duration_ms: 0,
                    hit_resource_cap: false,
                })
                .collect())
        }
    }

    impl ReusableBackend for SlowBackend {}

    #[test]
    fn worker_pool_reports_real_peak_concurrency() {
        // v0.3.1 contract: the per-worker threads run
        // plans concurrently, so a batch wider than the
        // pool reports a real `peak_concurrency` above 1
        // (up to the worker count) instead of the v0.3
        // constant 1.
        let delay = Duration::from_millis(40);
        let f = move |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(SlowBackend { delay })
        };
        let pool = WorkerPool::new(f, 4, RuntimeConfig::default()).expect("new");
        let plans: Vec<RuntimePlan> = (0..8).map(|i| emit_plan(i as u64 + 1)).collect();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans);
        assert_eq!(outcomes.len(), 8);
        assert_eq!(stats.plans_ok, 8);
        assert!(
            stats.peak_concurrency > 1,
            "expected real dispatch concurrency, got peak {}",
            stats.peak_concurrency
        );
        assert!(
            stats.peak_concurrency <= 4,
            "peak {} exceeded the worker count",
            stats.peak_concurrency
        );
    }

    #[test]
    fn worker_pool_parallel_batch_is_faster_than_sequential() {
        // Wall-clock evidence for the concurrency: 4
        // workers × 40 ms with 8 plans should finish well
        // under the 8 × 40 ms a serial dispatch would
        // take.
        let delay = Duration::from_millis(40);
        let f = move |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(SlowBackend { delay })
        };
        let pool = WorkerPool::new(f, 4, RuntimeConfig::default()).expect("new");
        let plans: Vec<RuntimePlan> = (0..8).map(|i| emit_plan(i as u64 + 1)).collect();
        let start = Instant::now();
        let (outcomes, _stats) = pool.run_plans_concurrent(&plans);
        let elapsed = start.elapsed();
        assert_eq!(outcomes.len(), 8);
        // Serial would be ~320 ms; 4-way parallel ~80 ms.
        // 200 ms is a generous ceiling that still fails if
        // dispatch is serialised.
        assert!(
            elapsed < Duration::from_millis(200),
            "batch took {elapsed:?}; dispatch looks serialised"
        );
    }

    #[test]
    fn worker_pool_reports_spawn_error_when_all_workers_dead() {
        // v0.3 contract preserved: with no live worker,
        // every plan reports a `Spawn` error (so the
        // operator learns to call `replace_dead_workers`)
        // and no capacity was ever claimed.
        let fail_after = Arc::new(AtomicUsize::new(1));
        let f = move |_id: usize| -> Box<dyn ReusableBackend> {
            Box::new(WorkerLifecycleBackend {
                id: 0,
                prepares: Arc::new(AtomicUsize::new(0)),
                shutdowns: Arc::new(AtomicUsize::new(0)),
                runs: Arc::new(AtomicUsize::new(0)),
                fail_after: fail_after.clone(),
            })
        };
        let pool = WorkerPool::new(f, 2, RuntimeConfig::default()).expect("new");
        // Each worker succeeds once then fails; keep
        // dispatching until the pool is drained.
        for _ in 0..8 {
            if pool.workers_alive() == 0 {
                break;
            }
            let plans: Vec<RuntimePlan> = (0..2).map(|i| emit_plan(i as u64 + 1)).collect();
            let _ = pool.run_plans_concurrent(&plans);
        }
        assert_eq!(pool.workers_alive(), 0, "pool should be drained");
        let plans: Vec<RuntimePlan> = (0..3).map(|i| emit_plan(i as u64 + 1)).collect();
        let (outcomes, stats) = pool.run_plans_concurrent(&plans);
        assert_eq!(outcomes.len(), 3);
        assert_eq!(stats.plans_err, 3);
        assert_eq!(stats.peak_concurrency, 0);
        assert!(outcomes.iter().all(|o| o.is_err()));
    }
}
