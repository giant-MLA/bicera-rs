//! Sandbox backend selection and concrete backend stubs.
//!
//! BICERA runs on Linux only with the Firecracker microVM backend.
//! The `BackendKind` enum has a single variant: `Firecracker`.
//! Auto-detection probes `$PATH` for the `firecracker` binary;
//! if not found, the runtime returns an error at startup rather
//! than falling back to a no-op.

use crate::config::RuntimeConfig;
use crate::emitter::RuntimePlan;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;

/// Which sandbox backend the runtime should use.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Firecracker microVM. Strongest isolation.
    Firecracker,
}

impl BackendKind {
    /// Human-readable name for telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            BackendKind::Firecracker => "Firecracker",
        }
    }

    /// All backends, in preference order (single entry now).
    pub fn all() -> [BackendKind; 1] {
        [BackendKind::Firecracker]
    }

    /// The on-`$PATH` binary name the runtime probes for
    /// this backend.
    pub fn binary_name(&self) -> &'static str {
        match self {
            BackendKind::Firecracker => "firecracker",
        }
    }
}

/// The trait every backend implements. The trait is
/// object-safe; the runtime holds a
/// `Box<dyn RuntimeBackend>` after the auto-detection step.
pub trait RuntimeBackend: Send + Sync {
    /// The backend's kind. Used for telemetry.
    fn kind(&self) -> BackendKind;
    /// Verify the backend is installed and the configuration
    /// is compatible. Returns `Ok(())` if the backend can run
    /// with the given config; otherwise an error.
    fn check_available(&self, config: &RuntimeConfig) -> Result<(), BackendError>;
    /// Run a command in the sandbox.
    fn run(&self, _config: &RuntimeConfig, _command: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
        Err(BackendError::NotImplemented)
    }
    /// Run a [`RuntimePlan`] in the sandbox. Phase 3.6+:
    /// one VM boot, N commands. The default impl iterates
    /// `run` × N so backends that only implement the
    /// per-Command path keep working; backends that override
    /// `run_plan` (Firecracker) get the one-boot fast path.
    fn run_plan(
        &self,
        cfg: &RuntimeConfig,
        plan: &RuntimePlan,
    ) -> Result<Vec<RunOutcome>, BackendError> {
        let mut outcomes = Vec::with_capacity(plan.commands.len());
        for cmd in &plan.commands {
            let args_ref: Vec<&str> = cmd.args.iter().map(String::as_str).collect();
            outcomes.push(self.run(cfg, &cmd.program, &args_ref)?);
        }
        Ok(outcomes)
    }
    /// v0.4: run a batch of [`RuntimePlan`]s with true
    /// parallel VM boots. The default implementation
    /// calls [`Self::run_plan`] sequentially — backends
    /// that can boot many VMs in parallel from one call
    /// (Firecracker: N independent `firecracker` child
    /// processes with their own API sockets) override
    /// this.
    fn run_plans_parallel(
        &self,
        cfg: &RuntimeConfig,
        plans: &[RuntimePlan],
    ) -> RunPlansOutcome {
        let mut results = Vec::with_capacity(plans.len());
        for plan in plans {
            results.push(self.run_plan(cfg, plan));
        }
        let peak_concurrency = if plans.is_empty() { 0 } else { 1 };
        RunPlansOutcome {
            results,
            peak_concurrency,
        }
    }
}

/// A backend that can hold a long-lived VM across many
/// `run_plan` calls. The default [`RuntimeBackend`] is
/// "oneshot" — every call to `run_plan` boots a fresh VM.
pub trait ReusableBackend: RuntimeBackend {
    /// Boot the VM. Called once per worker, before the
    /// worker accepts its first plan.
    fn prepare(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Release any resources held by the backend.
    fn shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Lightweight liveness check. The pool replaces
    /// workers that return `false`.
    fn is_alive(&self) -> bool {
        true
    }
}

/// The outcome of a `run` call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunOutcome {
    /// Exit code.
    pub exit_code: i32,
    /// Captured stdout.
    pub stdout: String,
    /// Captured stderr.
    pub stderr: String,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Whether the run hit a resource cap (memory,
    /// wall-clock, pids, fds).
    pub hit_resource_cap: bool,
}

/// The result of a [`RuntimeBackend::run_plans_parallel`] batch.
#[derive(Clone, Debug)]
pub struct RunPlansOutcome {
    /// One entry per input plan, in input order.
    pub results: Vec<Result<Vec<RunOutcome>, BackendError>>,
    /// The high-water mark of simultaneous boot
    /// attempts observed during the batch.
    pub peak_concurrency: usize,
}

/// Shared fan-out helper for backends that want real
/// parallel `run_plans_parallel` boots without
/// re-implementing the boot-semaphore + CAS-loop pattern.
pub(crate) fn run_plans_parallel_fanout<F>(
    plans: &[RuntimePlan],
    cap: usize,
    f: Arc<F>,
) -> RunPlansOutcome
where
    F: Fn(&RuntimePlan) -> Result<Vec<RunOutcome>, BackendError> + Send + Sync + ?Sized,
{
    let n = plans.len();
    if n == 0 {
        return RunPlansOutcome {
            results: Vec::new(),
            peak_concurrency: 0,
        };
    }
    let cap = cap.max(1).min(n);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let slots: Arc<Vec<Mutex<Option<Result<Vec<RunOutcome>, BackendError>>>>> =
        Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    let n_workers = cap;
    std::thread::scope(|s| {
        for worker_id in 0..n_workers {
            let in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&peak);
            let slots = Arc::clone(&slots);
            let f = Arc::clone(&f);
            s.spawn(move || {
                let mut next_idx = worker_id;
                while next_idx < n {
                    let cur;
                    loop {
                        let observed = in_flight.load(Ordering::Acquire);
                        if observed < cap {
                            if in_flight
                                .compare_exchange(
                                    observed,
                                    observed + 1,
                                    Ordering::AcqRel,
                                    Ordering::Acquire,
                                )
                                .is_ok()
                            {
                                cur = observed + 1;
                                break;
                            }
                            continue;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    let mut observed = peak.load(Ordering::Acquire);
                    while cur > observed {
                        match peak.compare_exchange(
                            observed,
                            cur,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => break,
                            Err(actual) => observed = actual,
                        }
                    }
                    let res = f(&plans[next_idx]);
                    if let Ok(mut slot) = slots[next_idx].lock() {
                        *slot = Some(res);
                    }
                    in_flight.fetch_sub(1, Ordering::Release);
                    next_idx += n_workers;
                }
            });
        }
    });
    let results: Vec<Result<Vec<RunOutcome>, BackendError>> = slots
        .as_ref()
        .iter()
        .map(|s| {
            s.lock().ok().and_then(|mut g| g.take()).unwrap_or_else(|| {
                Err(BackendError::Spawn(
                    "run_plans_parallel_fanout: worker panic (no outcome)".into(),
                ))
            })
        })
        .collect();
    let peak_concurrency = peak.load(Ordering::Acquire).max(1);
    RunPlansOutcome {
        results,
        peak_concurrency,
    }
}

/// Errors a backend can produce.
#[derive(Clone, Debug, Error)]
pub enum BackendError {
    /// The backend is not installed on the host.
    #[error("backend {0:?} not installed")]
    NotInstalled(BackendKind),
    /// The configuration is incompatible with the backend.
    #[error("incompatible config: {0}")]
    IncompatibleConfig(String),
    /// The runtime isn't implemented for v0.
    #[error("runtime not implemented (Phase 3 scaffold)")]
    NotImplemented,
    /// I/O error talking to the backend.
    #[error("io: {0}")]
    Io(String),
    /// The runtime was killed by the watchdog.
    #[error("watchdog killed run after {0} ms (wall-clock cap)")]
    WatchdogTimeout(u32),
    /// Failed to spawn the backend process.
    #[error("spawn: {0}")]
    Spawn(String),
    /// Failed to talk to the backend's API socket.
    #[error("api socket: {0}")]
    ApiSocket(String),
    /// Failed to fetch / verify a backend asset.
    #[error("asset: {0}")]
    Asset(String),
    /// Failed to write the audit log entry.
    #[error("audit log: {0}")]
    AuditLog(String),
}

// -- Firecracker backend --------------------------------------------------

/// Firecracker microVM backend.
pub struct FirecrackerBackend {
    #[allow(dead_code)]
    explicit_path: Option<PathBuf>,
    /// The prepared microVM, if any.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) session: Mutex<Option<crate::firecracker::VmSession>>,
    /// The config used at `prepare` time.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) boot_config: Mutex<RuntimeConfig>,
}

impl FirecrackerBackend {
    /// Construct with the default PATH-probe.
    pub fn new() -> Self {
        Self {
            explicit_path: None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(RuntimeConfig::default()),
        }
    }
    /// Pin the backend to a specific `firecracker` path.
    pub fn with_explicit_path(path: PathBuf) -> Self {
        Self {
            explicit_path: Some(path),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(RuntimeConfig::default()),
        }
    }
    /// Construct with an explicit boot config.
    pub fn with_config(cfg: RuntimeConfig) -> Self {
        Self {
            explicit_path: None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(cfg),
        }
    }
    /// Set the boot config in place.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn set_boot_config(&self, cfg: RuntimeConfig) {
        *self.boot_config.lock().unwrap() = cfg;
    }
}

impl Default for FirecrackerBackend {
    fn default() -> Self {
        Self::new()
    }
}

// The `impl RuntimeBackend for FirecrackerBackend` block
// lives in `firecracker.rs`.

// -- auto-detection -------------------------------------------------------

/// Walk the preference order (only Firecracker) and return
/// it if `check_available` succeeds. Returns an error if the
/// `firecracker` binary is not found on `$PATH`.
///
/// Only available on Linux + x86_64 where Firecracker is
/// supported.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn detect_backend() -> Result<Box<dyn RuntimeBackend>, BackendError> {
    let backend: Box<dyn RuntimeBackend> = Box::new(FirecrackerBackend::new());
    backend.check_available(&RuntimeConfig::default())?;
    Ok(backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_kind_has_name() {
        assert_eq!(BackendKind::Firecracker.name(), "Firecracker");
    }

    #[test]
    fn backend_kind_has_binary_name() {
        assert_eq!(BackendKind::Firecracker.binary_name(), "firecracker");
    }

    #[test]
    fn backend_kinds_all_returns_firecracker() {
        let all = BackendKind::all();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0], BackendKind::Firecracker);
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn detect_backend_fails_without_firecracker() {
        let res = detect_backend();
        match &res {
            Err(BackendError::NotInstalled(kind)) => {
                assert_eq!(*kind, BackendKind::Firecracker);
            }
            Ok(_) => {} // firecracker is on $PATH
            Err(_) => panic!("unexpected error variant from detect_backend"),
        }
    }

    // -- v0.4: default `run_plans_parallel` ---------

    fn emit_plan(id_seed: u64) -> RuntimePlan {
        let g = bicera_core::Genome::new(
            bicera_core::GenomeId(id_seed),
            vec![
                bicera_core::Trait::ScanFile {
                    path_pattern: "/var/log".into(),
                    recursive: true,
                },
                bicera_core::Trait::LogAlert {
                    severity: 3,
                    channel: "ops".into(),
                },
            ],
            bicera_core::Generation(0),
            bicera_core::Lineage::seed(),
            "test",
        )
        .expect("non-empty");
        crate::emitter::RuntimeEmitter::new().emit(&g).expect("emit")
    }

    #[test]
    fn run_plans_parallel_default_iterates_in_input_order() {
        let order = Arc::new(AtomicUsize::new(0));
        struct SeqOrderBackend {
            order: Arc<AtomicUsize>,
        }
        impl RuntimeBackend for SeqOrderBackend {
            fn kind(&self) -> BackendKind { BackendKind::Firecracker }
            fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> { Ok(()) }
            fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
                Ok(RunOutcome { exit_code: 0, stdout: String::new(), stderr: String::new(), duration_ms: 0, hit_resource_cap: false })
            }
            fn run_plan(&self, _cfg: &RuntimeConfig, plan: &RuntimePlan) -> Result<Vec<RunOutcome>, BackendError> {
                let n = self.order.fetch_add(1, Ordering::SeqCst);
                Ok((0..plan.commands.len())
                    .map(|i| RunOutcome {
                        exit_code: i as i32 + n as i32 * 1000,
                        stdout: format!("plan {n} cmd {i}"),
                        stderr: String::new(),
                        duration_ms: 0,
                        hit_resource_cap: false,
                    })
                    .collect())
            }
        }
        let order = order.clone();
        let backend = SeqOrderBackend { order };
        let plans: Vec<RuntimePlan> = (0..4).map(|i| emit_plan(i as u64 + 1)).collect();
        let outcome = backend.run_plans_parallel(&RuntimeConfig::default(), &plans);
        assert_eq!(outcome.results.len(), 4);
        assert_eq!(outcome.peak_concurrency, 1);
        for (i, r) in outcome.results.iter().enumerate() {
            let outcomes = r.as_ref().expect("ok");
            assert_eq!(outcomes.len(), 2, "plan {i} expected 2 outcomes");
            assert_eq!(outcomes[0].exit_code, i as i32 * 1000);
            assert_eq!(outcomes[1].exit_code, i as i32 * 1000 + 1);
        }
    }

    #[test]
    fn run_plans_parallel_default_empty_input_is_noop() {
        struct EmptyBackend;
        impl RuntimeBackend for EmptyBackend {
            fn kind(&self) -> BackendKind { BackendKind::Firecracker }
            fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> { Ok(()) }
            fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
                Ok(RunOutcome { exit_code: 0, stdout: String::new(), stderr: String::new(), duration_ms: 0, hit_resource_cap: false })
            }
        }
        let outcome = EmptyBackend.run_plans_parallel(&RuntimeConfig::default(), &[]);
        assert!(outcome.results.is_empty());
        assert_eq!(outcome.peak_concurrency, 0);
    }

    // -- v0.3: ReusableBackend subtrait ------

    #[test]
    fn reusable_backend_default_lifecycle_is_noop() {
        struct NoLifecycle;
        impl RuntimeBackend for NoLifecycle {
            fn kind(&self) -> BackendKind { BackendKind::Firecracker }
            fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> { Ok(()) }
            fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
                Err(BackendError::NotImplemented)
            }
        }
        impl ReusableBackend for NoLifecycle {}
        let mut b = NoLifecycle;
        assert!(b.prepare().is_ok());
        assert!(b.shutdown().is_ok());
        assert!(b.is_alive());
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn detect_backend_returns_error_without_firecracker() {
        match detect_backend() {
            Err(BackendError::NotInstalled(kind)) => assert_eq!(kind, BackendKind::Firecracker),
            Ok(_) => {} // firecracker is on $PATH
            Err(_) => panic!("unexpected error variant from detect_backend"),
        }
    }

    // -- run_plan tests (Phase 3.6) ----------

    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, GenomeId, Lineage, Trait};

    #[test]
    fn runtime_plan_default_calls_run_n_times() {
        let plan = RuntimeEmitter::new()
            .emit(&Genome::new(
                GenomeId(99),
                vec![
                    Trait::ScanFile { path_pattern: "/var/log".into(), recursive: true },
                    Trait::LogAlert { severity: 3, channel: "ops".into() },
                ],
                Generation(0),
                Lineage::seed(),
                "test",
            ).expect("non-empty"))
            .expect("emit");
        assert_eq!(plan.commands.len(), 2);
        struct CountingBackend { count: AtomicUsize }
        impl RuntimeBackend for CountingBackend {
            fn kind(&self) -> BackendKind { BackendKind::Firecracker }
            fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> { Ok(()) }
            fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
                self.count.fetch_add(1, Ordering::SeqCst);
                Ok(RunOutcome { exit_code: 0, stdout: String::new(), stderr: String::new(), duration_ms: 0, hit_resource_cap: false })
            }
        }
        let backend = CountingBackend { count: AtomicUsize::new(0) };
        let outcomes = backend.run_plan(&RuntimeConfig::default(), &plan).expect("plan");
        assert_eq!(outcomes.len(), 2);
        assert_eq!(backend.count.load(Ordering::SeqCst), 2);
    }
}
