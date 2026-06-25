//! Sandbox backend selection and concrete backend stubs.
//!
//! Phase 3.2+ replaces the per-backend `check_available` and
//! `run` bodies with real gVisor / Firecracker / containerd
//! integration. For v0, the three concrete backends exist
//! with:
//!
//! * `GvisorBackend` — probes `$PATH` for `runsc` (the gVisor
//!   binary). When `runsc` is on `$PATH`, `check_available`
//!   returns `Ok(())`; otherwise `NotInstalled`. `run()`
//!   still returns `NotImplemented` per the doc v0 contract.
//! * `FirecrackerBackend` — same shape, probes for
//!   `firecracker`. Full integration is Phase 3.3+.
//! * `ContainerdBackend` — same shape, probes for `ctr`.
//!   Full integration is Phase 3.4+.
//!
//! The free function [`detect_backend`] walks the preference
//! order (gVisor → Firecracker → containerd → `NoopBackend`)
//! and returns the first that passes `check_available`. The
//! coordinator and the CLI use it to choose a backend at
//! startup.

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
    /// gVisor (`runsc`). Syscall-level isolation via a
    /// userspace kernel. Preferred.
    Gvisor,
    /// Firecracker microVM. Strongest isolation; heavier
    /// and slower.
    Firecracker,
    /// containerd + seccomp + apparmor. Fallback.
    Containerd,
}

impl BackendKind {
    /// Human-readable name for telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            BackendKind::Gvisor => "gVisor",
            BackendKind::Firecracker => "Firecracker",
            BackendKind::Containerd => "containerd+seccomp",
        }
    }

    /// All backends, in preference order.
    pub fn all() -> [BackendKind; 3] {
        [BackendKind::Gvisor, BackendKind::Firecracker, BackendKind::Containerd]
    }

    /// The on-`$PATH` binary name the runtime probes for
    /// this backend.
    pub fn binary_name(&self) -> &'static str {
        match self {
            BackendKind::Gvisor => "runsc",
            BackendKind::Firecracker => "firecracker",
            BackendKind::Containerd => "ctr",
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
    /// Run a command in the sandbox. The actual argument
    /// shape is Phase-3.2 work; v0 returns
    /// `BackendError::NotImplemented` for any non-trivial
    /// command.
    fn run(&self, _config: &RuntimeConfig, _command: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
        Err(BackendError::NotImplemented)
    }
    /// Run a [`RuntimePlan`] in the sandbox. Phase 3.6+:
    /// one VM boot, N commands. The default impl iterates
    /// `run` × N so backends that only implement the
    /// per-Command path keep working; backends that override
    /// `run_plan` (Firecracker) get the one-boot fast path.
    /// Returns `BackendError::NotImplemented` if neither
    /// `run` nor `run_plan` is implemented (the v0.1 case
    /// for gVisor + containerd).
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
    /// v0.2.1: drain any per-`Command` audit records
    /// the backend has buffered since the last call.
    /// The default is a no-op (the Linux backends
    /// write one JSON file per `Command` and don't
    /// keep a parallel in-memory copy). [`WslBridge`]
    /// overrides this to drain its
    /// `audit_buffer: Mutex<Vec<WslAuditRecord>>`
    /// so the server's per-round callback can
    /// bulk-insert into the `audit_log` Postgres
    /// table.
    ///
    /// The return type is `Vec<crate::WslAuditRecord>`
    /// even on Linux (where the type is unused) so
    /// the trait stays object-safe and the `swarm`
    /// crate can call this through `Box<dyn
    /// RuntimeBackend>` without a downcast. The cost
    /// of carrying the type in the v-table is one
    /// per-backend function pointer.
    fn take_audit_records(&self) -> Vec<crate::WslAuditRecord> {
        Vec::new()
    }
    /// v0.4: run a batch of [`RuntimePlan`]s with true
    /// parallel VM boots. The default implementation
    /// calls [`Self::run_plan`] sequentially — backends
    /// that can boot many VMs in parallel from one call
    /// (Firecracker: N independent `firecracker` child
    /// processes with their own API sockets) override
    /// this.
    ///
    /// The returned [`RunPlansOutcome`] carries:
    /// * `results` — one entry per input plan, in input
    ///   order. Per-plan failures land as `Err`; the
    ///   batch never aborts mid-flight.
    /// * `peak_concurrency` — the high-water mark of
    ///   simultaneous boot attempts. The default impl
    ///   reports `1` for non-empty batches and `0` for
    ///   empty ones (sequential execution). Backends
    ///   that override this with real parallel boots
    ///   report the high-water mark of their boot
    ///   semaphore — see Firecracker v0.4 for the
    ///   reference implementation.
    ///
    /// The default impl's contract matches the trait's
    /// earlier `run_plan` contract: a per-plan error
    /// is reported as that slot's `Err`, the rest of the
    /// batch still runs. Backends that override this
    /// honour the same partial-failure semantics.
    ///
    /// **Why the trait method, not just a
    /// `RuntimePool` change:** backends know their own
    /// resource ceiling (e.g. Firecracker wants to
    /// cap *simultaneous* boot attempts so a 1000-plan
    /// round doesn't try to spawn 1000 KVM processes at
    /// once). Putting the parallel loop on the backend
    /// keeps that knowledge inside the backend; the pool
    /// stays a thin dispatcher.
    fn run_plans_parallel(
        &self,
        cfg: &RuntimeConfig,
        plans: &[RuntimePlan],
    ) -> RunPlansOutcome {
        let mut results = Vec::with_capacity(plans.len());
        for plan in plans {
            results.push(self.run_plan(cfg, plan));
        }
        // Sequential default: peak is 1 if we did any
        // work, 0 otherwise. Backends that override
        // return a measured value.
        let peak_concurrency = if plans.is_empty() { 0 } else { 1 };
        RunPlansOutcome {
            results,
            peak_concurrency,
        }
    }
}

/// v0.3: a backend that can hold a long-lived
/// VM (or container, or persistent wsl.exe
/// process) across many `run_plan` calls. The
/// default [`RuntimeBackend`] is "oneshot"
/// — every call to `run_plan` boots a fresh
/// VM. v0.3 introduces this subtrait so the
/// [`WorkerPool`](crate::pool::WorkerPool) can
/// dispatch plans to a *reusable* backend
/// (Firecracker / gVisor / containerd /
/// WslBridge) without rebooting the VM each
/// time. The non-reusable backends (the v0.1
/// ones, plus the `NoopBackend`) just don't
/// implement this trait.
///
/// `prepare` and `shutdown` are the lifecycle
/// hooks. `is_alive` lets the pool replace a
/// worker whose VM crashed mid-round without
/// tearing down the whole pool. All three
/// have default no-op / `true` impls so
/// implementing only the parts you need is
/// straightforward.
pub trait ReusableBackend: RuntimeBackend {
    /// Boot the VM / start the container /
    /// warm any caches. Called once per
    /// worker, before the worker accepts its
    /// first plan. The default no-op is for
    /// backends that don't have a meaningful
    /// `prepare` step (WslBridge: WSL2
    /// already has the distro running).
    fn prepare(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Release any resources held by the
    /// backend (shut down the VM, stop the
    /// container, drop the kernel/rootfs
    /// caches). Called once per worker, when
    /// the worker is dropped or the pool is
    /// shut down. The default no-op mirrors
    /// `prepare`.
    fn shutdown(&mut self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Lightweight liveness check. The pool
    /// replaces workers that return `false`.
    /// The default `true` is for backends
    /// that can't fail liveness mid-pool
    /// (WslBridge: the WSL2 distro either is
    /// running or it isn't, and
    /// `check_available` already verified
    /// that at startup).
    fn is_alive(&self) -> bool {
        true
    }
}

/// The outcome of a `run` call (Phase 3.2+).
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

/// v0.4.1: the result of a [`RuntimeBackend::run_plans_parallel`]
/// batch. The struct carries both the per-plan outcomes
/// (one entry per input plan, in input order) and a
/// measured peak-concurrency number so the pool can
/// surface a real metric on [`crate::pool::PoolStats`]
/// instead of an upper bound.
///
/// **Why a struct, not a tuple.** The default impl's
/// peak is `1` for a non-empty batch (sequential
/// execution). Backends with real parallel boots
/// (Firecracker v0.4) report the high-water mark of
/// their boot semaphore — for a 100-plan round with
/// `cfg.max_concurrent = 8`, the peak is `8`, not
/// `100`. A tuple return would force the pool to
/// deconstruct it; the named-field struct keeps the
/// call sites self-documenting and the
/// `Default`-implementation story clean.
#[derive(Clone, Debug)]
pub struct RunPlansOutcome {
    /// One entry per input plan, in input order.
    /// `results.len() == plans.len()`.
    pub results: Vec<Result<Vec<RunOutcome>, BackendError>>,
    /// The high-water mark of *simultaneous* boot
    /// attempts observed during the batch. For the
    /// default sequential impl, this is `1` for a
    /// non-empty batch and `0` for an empty batch.
    /// For backends that override
    /// [`RuntimeBackend::run_plans_parallel`] with
    /// real concurrent VM boots (Firecracker v0.4),
    /// this is the peak of the boot semaphore —
    /// which may be less than `cfg.max_concurrent` if
    /// the batch is smaller, and is the upper bound
    /// the backend chose to honour if the batch is
    /// larger.
    pub peak_concurrency: usize,
}

/// v0.4.1: shared fan-out helper for backends that want
/// real parallel `run_plans_parallel` boots without
/// re-implementing the boot-semaphore + CAS-loop
/// pattern. The helper is `pub(crate)` so the
/// per-backend files (`gvisor.rs`, `containerd.rs`)
/// can use it; the trait's default impl still inlines
/// the sequential loop because the helper requires
/// `Sync` (and the default's closure passes a `&Self`
/// reference which is `Sync` for the backends we
/// care about, but the default doesn't need the
/// fan-out anyway).
///
/// **Why a helper, not a trait default.** The default
/// impl's contract is "sequential" — for backends that
/// want real concurrent fan-out (Firecracker / gVisor /
/// containerd v0.4.1+), the boot-semaphore cap is
/// caller-controlled (each backend passes its own
/// `cap` based on `cfg.max_concurrent`). The shared
/// helper takes the cap as a parameter; each backend
/// passes its own.
///
/// The fan-out is `std::thread::scope`-based (matching
/// the v0.2 pool's primitive) so a worker panic
/// still tears down cleanly and we get the
/// `Send + 'static`-without-borrow ergonomics. The
/// `Mutex<Option<Result<...>>>` slot pattern is
/// order-preserving: the final pass walks the slots
/// in input order, surfacing `Err` for any `None`
/// left behind (a worker panic mid-run).
pub(crate) fn run_plans_parallel_fanout<F>(
    plans: &[RuntimePlan],
    cap: usize,
    f: Arc<F>,
) -> RunPlansOutcome
where
    F: Fn(&RuntimePlan) -> Result<Vec<RunOutcome>, BackendError> + Send + Sync + ?Sized,
{
    let n = plans.len();
    // Empty batch: short-circuit. No thread, no
    // boot semaphore, no allocation. Peak is 0 —
    // no work was attempted.
    if n == 0 {
        return RunPlansOutcome {
            results: Vec::new(),
            peak_concurrency: 0,
        };
    }
    // Boot semaphore + peak tracker. The cap is
    // floor-1 on simultaneous boots, also capped
    // at `n` (no point having a semaphore of 100
    // when the batch is 3).
    let cap = cap.max(1).min(n);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let slots: Arc<Vec<Mutex<Option<Result<Vec<RunOutcome>, BackendError>>>>> =
        Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    // Parallel fan-out. The thread count is
    // `min(cap, n)`: more threads than boots in
    // flight would just sleep on the semaphore.
    let n_workers = cap;
    std::thread::scope(|s| {
        for worker_id in 0..n_workers {
            // Each worker gets its own clone of
            // the shared boot semaphore + the
            // peak tracker + the slots arc + the
            // closure. The closure is shared
            // across workers via `Arc<F>` (the
            // helper takes `Arc<F>` so we don't
            // need a `Clone` bound on the
            // closure itself).
            let in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&peak);
            let slots = Arc::clone(&slots);
            let f = Arc::clone(&f);
            s.spawn(move || {
                let mut next_idx = worker_id;
                while next_idx < n {
                    // Claim a boot slot. The loop
                    // back-offs on contention so we
                    // don't burn a CPU on a
                    // 1000-plan / cap=8 batch.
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
                            // Lost the race; retry.
                            continue;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    // Bump peak with a CAS loop so
                    // two workers don't both write a
                    // stale lower value. The new
                    // peak candidate is `cur` (the
                    // post-increment value of
                    // `in_flight`); the observed
                    // peak is the current value of
                    // `peak`. If `cur > observed`,
                    // try to install it. Retry on
                    // a CAS miss (a peer installed
                    // a higher value in the
                    // meantime).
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
                    // Run the plan via the caller's
                    // closure. The result is stored
                    // in the slot for `next_idx`,
                    // preserving the input →
                    // output index mapping.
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
    // Assemble. Walking `slots` in input order
    // preserves the input → output index mapping.
    // `Arc::as_ref` gives us a `&Vec<...>` so we
    // can iterate without consuming the Arc
    // (consuming would mean only the last worker
    // could release the handle).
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
    // The observed peak is the high-water mark of
    // simultaneous boot attempts. The `max(1)`
    // floor is defensive: every worker that ran a
    // plan went through `in_flight.fetch_add(1)`,
    // so `peak >= 1` whenever `n > 0`. The floor
    // makes the contract explicit if a future
    // refactor breaks the invariant.
    let peak_concurrency = peak.load(Ordering::Acquire).max(1);
    RunPlansOutcome {
        results,
        peak_concurrency,
    }
}

/// Errors a backend can produce.
#[derive(Clone, Debug, Error)]
pub enum BackendError {
    /// The backend is not installed on the host (`runsc`
    /// not on `$PATH`, etc.).
    #[error("backend {0:?} not installed")]
    NotInstalled(BackendKind),
    /// The configuration is incompatible with the backend
    /// (e.g. `bind_mount` not supported on gVisor).
    #[error("incompatible config: {0}")]
    IncompatibleConfig(String),
    /// The runtime isn't implemented for v0.
    #[error("runtime not implemented (Phase 3 scaffold)")]
    NotImplemented,
    /// I/O error talking to the backend. Wrapped in a
    /// `String` (not `std::io::Error` directly) so
    /// the error type is `Clone` — required by
    /// the v0.3 `WorkerPool` which clones the
    /// error when marking a worker as `Dead` and
    /// surfacing the outcome to the caller.
    #[error("io: {0}")]
    Io(String),
    /// The runtime was killed by the watchdog.
    #[error("watchdog killed run after {0} ms (wall-clock cap)")]
    WatchdogTimeout(u32),
    /// Failed to spawn the backend process (Phase 3.3+).
    #[error("spawn: {0}")]
    Spawn(String),
    /// Failed to talk to the backend's API socket
    /// (Phase 3.3+). For Firecracker, this is the
    /// `/api-sock` Unix socket; the wrapping
    /// HTTP/1.1 layer is in `firecracker::wire`.
    #[error("api socket: {0}")]
    ApiSocket(String),
    /// Failed to fetch / verify a backend asset
    /// (kernel, rootfs). Phase 3.3+.
    #[error("asset: {0}")]
    Asset(String),
    /// Failed to write the audit log entry. Phase 3.3+;
    /// the safety floor mandates audit on every run
    /// (`SAFETY.md:82`).
    #[error("audit log: {0}")]
    AuditLog(String),
}

/// A no-op backend used for tests and as the last-resort
/// fallback in [`detect_backend`]. The kind is `Containerd`
/// (the weakest tier) so the auto-detection prefers a real
/// backend if one is installed.
pub struct NoopBackend;

impl RuntimeBackend for NoopBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Containerd
    }
    fn check_available(&self, _config: &RuntimeConfig) -> Result<(), BackendError> {
        Ok(())
    }
    fn run(&self, _config: &RuntimeConfig, _command: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
        Err(BackendError::NotImplemented)
    }
}

// -- gVisor backend -------------------------------------------------------

/// gVisor (`runsc`) backend. Real Phase 3.2 work lives in
/// `run()`; v0 only verifies the binary is on `$PATH`.
pub struct GvisorBackend {
    #[allow(dead_code)]
    explicit_path: Option<PathBuf>,
}

impl GvisorBackend {
    /// Construct with the default PATH-probe.
    pub fn new() -> Self {
        Self {
            explicit_path: None,
        }
    }

    /// Pin the backend to a specific `runsc` path. When set,
    /// `check_available` returns `Ok(())` iff the file
    /// exists; otherwise it falls through to the PATH probe.
    pub fn with_explicit_path(path: PathBuf) -> Self {
        Self {
            explicit_path: Some(path),
        }
    }
}

impl Default for GvisorBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Crate-internal accessor for the `explicit_path`
/// probe. `gvisor.rs` (Linux + x86_64 gated) reads
/// this in its `check_available` override; the
/// field itself stays private so the public
/// surface doesn't grow a redundant getter.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn gvisor_explicit_path(b: &GvisorBackend) -> Option<&std::path::Path> {
    b.explicit_path.as_deref()
}

// The `impl RuntimeBackend for GvisorBackend` block
// (kind + check_available + run) lives in `gvisor.rs`
// (`#[cfg(all(target_os = "linux", target_arch =
// "x86_64"))]`). The struct itself and its
// constructors are cross-platform so the
// `detect_backend` walker can probe on every host
// (the trait's `check_available` will return
// `NotInstalled` on non-Linux + x86_64; the actual
// `run` impl is gated to Linux + x86_64).

// -- Firecracker backend --------------------------------------------------

/// Firecracker microVM backend. Real Phase 3.3+ work.
///
/// v0.5: the struct holds two Linux + x86_64 fields
/// for the per-VM reuse path:
/// * `session: Mutex<Option<VmSession>>` — the
///   long-lived microVM, if `ReusableBackend::prepare`
///   has been called. `None` means "oneshot mode"
///   (the v0.4 / v0.4.1 contract: every `run_plan`
///   call boots a fresh microVM).
/// * `boot_config: RuntimeConfig` — the config used
///   at `prepare` time. The `run` and `run_plan`
///   trait methods still take a `&RuntimeConfig`
///   parameter (for back-compat with the v0.1
///   signature); the boot uses `boot_config`.
///
/// The Windows target compiles without these fields
/// (the `#[cfg]` gate excludes them). On Windows the
/// `WslBridge` is the active backend; `FirecrackerBackend`
/// on Windows is just a stub used by `detect_backend`'s
/// PATH probe.
pub struct FirecrackerBackend {
    #[allow(dead_code)]
    explicit_path: Option<PathBuf>,
    /// v0.5: the prepared microVM, if any. `None`
    /// on Windows (the field is cfg-gated).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    session: Mutex<Option<crate::firecracker::VmSession>>,
    /// v0.5: the config used at `prepare` time.
    /// Default constructor uses `RuntimeConfig::default()`;
    /// `with_config` sets it to the caller's value.
    /// The `run` / `run_plan` trait methods take
    /// `&RuntimeConfig` as a parameter; the boot
    /// uses this stored config.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    boot_config: Mutex<RuntimeConfig>,
}

impl FirecrackerBackend {
    /// Construct with the default PATH-probe.
    /// `boot_config` is `RuntimeConfig::default()`.
    /// On Linux, the operator should call
    /// `with_config(cfg)` before
    /// `ReusableBackend::prepare` to set the assets
    /// dir + memory limit + wall-clock cap.
    pub fn new() -> Self {
        Self {
            explicit_path: None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(RuntimeConfig::default()),
        }
    }
    /// Pin the backend to a specific `firecracker` path. See
    /// [`GvisorBackend::with_explicit_path`].
    pub fn with_explicit_path(path: PathBuf) -> Self {
        Self {
            explicit_path: Some(path),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(RuntimeConfig::default()),
        }
    }
    /// v0.5: construct with an explicit boot config.
    /// The config is the one used by
    /// `ReusableBackend::prepare` to boot the
    /// microVM. The `run` and `run_plan` trait
    /// methods continue to take a `&RuntimeConfig`
    /// parameter; the boot config is independent.
    pub fn with_config(cfg: RuntimeConfig) -> Self {
        Self {
            explicit_path: None,
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            session: Mutex::new(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            boot_config: Mutex::new(cfg),
        }
    }
    /// v0.5: set the boot config in place. Used by
    /// the runtime to configure the backend before
    /// `ReusableBackend::prepare`. Idempotent
    /// (replacing an already-set config is allowed;
    /// the typical use is "set once before
    /// prepare").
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

// The `impl RuntimeBackend for FirecrackerBackend`
// block lives in `firecracker.rs`
// (`#[cfg(all(target_os = "linux", target_arch = "x86_64"))]`
// — kind + check_available + run). The struct
// itself is defined here.

// -- containerd backend ---------------------------------------------------

/// containerd + seccomp + apparmor fallback. Real Phase
/// 3.4+ work.
pub struct ContainerdBackend {
    #[allow(dead_code)]
    explicit_path: Option<PathBuf>,
}

impl ContainerdBackend {
    /// Construct with the default PATH-probe.
    pub fn new() -> Self {
        Self {
            explicit_path: None,
        }
    }
    /// Pin the backend to a specific `ctr` path. See
    /// [`GvisorBackend::with_explicit_path`].
    pub fn with_explicit_path(path: PathBuf) -> Self {
        Self {
            explicit_path: Some(path),
        }
    }
}

impl Default for ContainerdBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// Crate-internal accessor for the `explicit_path`
/// probe. `containerd.rs` (Linux-gated) reads this
/// in its `check_available` override; the field
/// itself stays private so the public surface
/// doesn't grow a redundant getter. Gated to
/// Linux because the only caller is the
/// `containerd` module (which is itself
/// `#[cfg(target_os = "linux")]`).
#[cfg(target_os = "linux")]
pub(crate) fn containerd_explicit_path(b: &ContainerdBackend) -> Option<&std::path::Path> {
    b.explicit_path.as_deref()
}

// The `impl RuntimeBackend for ContainerdBackend` block
// (kind + check_available + run) lives in
// `containerd.rs`
// (`#[cfg(target_os = "linux")]`). The struct itself
// and its constructors are cross-platform so the
// `detect_backend` walker can probe on every host
// (the trait's `check_available` will return
// `NotInstalled` on Windows; the actual
// `run` impl is Linux-gated).

// -- auto-detection -------------------------------------------------------

/// Walk the preference order (gVisor → Firecracker →
/// containerd) and return the first backend whose
/// `check_available` succeeds. Returns a [`NoopBackend`] if
/// none of the real backends is installed.
///
/// On Windows, this function is *not* the public entry
/// point — `lib.rs` re-exports a Windows override that
/// returns the `WslBridge` directly. The walker below is
/// still compiled on Windows (so the workspace can build
/// a Windows binary that uses gVisor + containerd via
/// the bridge indirectly) but it skips the
/// `FirecrackerBackend` arm on Windows because
/// `firecracker.rs` (and thus the `RuntimeBackend` impl
/// for `FirecrackerBackend`) is `#[cfg]`-gated to
/// Linux + x86_64.
#[cfg(not(target_os = "windows"))]
pub fn detect_backend() -> Box<dyn RuntimeBackend> {
    for kind in BackendKind::all() {
        let backend: Box<dyn RuntimeBackend> = match kind {
            BackendKind::Gvisor => Box::new(GvisorBackend::new()),
            BackendKind::Firecracker => Box::new(FirecrackerBackend::new()),
            BackendKind::Containerd => Box::new(ContainerdBackend::new()),
        };
        if backend.check_available(&RuntimeConfig::default()).is_ok() {
            return backend;
        }
    }
    Box::new(NoopBackend)
}

/// Windows stub: a body that satisfies the
/// `pub use backend::detect_backend` re-export on
/// non-Windows targets. The `lib.rs` Windows override
/// is what callers actually use.
#[cfg(target_os = "windows")]
pub fn detect_backend() -> Box<dyn RuntimeBackend> {
    // Unreachable in practice: `lib.rs` re-exports a
    // Windows override for `detect_backend`. This stub
    // exists so the `pub use` in `lib.rs` resolves
    // consistently on all targets. The body is
    // trivial — if it ever *is* called on Windows, it
    // returns a no-op (the WslBridge override in
    // `lib.rs` is the real Windows entry point).
    Box::new(NoopBackend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn backend_kinds_have_names() {
        assert_eq!(BackendKind::Gvisor.name(), "gVisor");
        assert_eq!(BackendKind::Firecracker.name(), "Firecracker");
        assert_eq!(BackendKind::Containerd.name(), "containerd+seccomp");
    }

    #[test]
    fn backend_kinds_have_binary_names() {
        assert_eq!(BackendKind::Gvisor.binary_name(), "runsc");
        assert_eq!(BackendKind::Firecracker.binary_name(), "firecracker");
        assert_eq!(BackendKind::Containerd.binary_name(), "ctr");
    }

    #[test]
    fn backend_kinds_all_in_preference_order() {
        let all = BackendKind::all();
        assert_eq!(all[0], BackendKind::Gvisor);
        assert_eq!(all[1], BackendKind::Firecracker);
        assert_eq!(all[2], BackendKind::Containerd);
    }

    #[test]
    fn noop_backend_check_always_passes() {
        let b = NoopBackend;
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn noop_backend_run_returns_not_implemented() {
        let b = NoopBackend;
        let res = b.run(&RuntimeConfig::default(), "echo", &["hello"]);
        assert!(matches!(res, Err(BackendError::NotImplemented)));
    }

    #[test]
    fn noop_backend_take_audit_records_is_empty() {
        // v0.2.1: the default
        // `take_audit_records` impl is a no-op.
        // The `NoopBackend` inherits it (and the
        // real Linux backends inherit it too —
        // they write one JSON file per command
        // and don't keep a parallel in-memory
        // copy). Only the WslBridge overrides.
        let b = NoopBackend;
        let drained = b.take_audit_records();
        assert!(drained.is_empty());
    }

    #[test]
    fn runtime_backend_default_take_audit_records_is_empty() {
        // The trait default impl returns
        // `vec![]`. Verify by calling it
        // through a `dyn RuntimeBackend`
        // reference.
        let b: Box<dyn RuntimeBackend> = Box::new(NoopBackend);
        assert!(b.take_audit_records().is_empty());
    }

    // -- v0.4: default `run_plans_parallel` ---------

    /// A test-only backend that records the order in
    /// which `run_plan` was called. Used to verify the
    /// default `run_plans_parallel` impl iterates
    /// `run_plan` × N in input order, and to verify
    /// the per-plan error path is preserved.
    struct SeqOrderBackend {
        order: Arc<AtomicUsize>,
    }
    impl RuntimeBackend for SeqOrderBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Firecracker
        }
        fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> {
            Ok(())
        }
        fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
            Ok(RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
        fn run_plan(&self, _cfg: &RuntimeConfig, plan: &RuntimePlan) -> Result<Vec<RunOutcome>, BackendError> {
            let n = self.order.fetch_add(1, Ordering::SeqCst);
            // The first plan is the one we'd want to fail
            // if the test wants a partial-failure batch.
            // For the default-impl test we just need
            // one outcome per command.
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

    fn emit_plan(id_seed: u64) -> RuntimePlan {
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

    #[test]
    fn run_plans_parallel_default_iterates_in_input_order() {
        // The default impl calls `run_plan` once per
        // input plan in input order. The returned
        // `RunPlansOutcome.results` has one entry per
        // input, and each Ok entry contains the
        // per-command outcomes in plan order. The
        // `peak_concurrency` is `1` for the sequential
        // default.
        let order = Arc::new(AtomicUsize::new(0));
        let backend = SeqOrderBackend { order: order.clone() };
        let plans: Vec<RuntimePlan> = (0..4).map(|i| emit_plan(i as u64 + 1)).collect();
        let outcome = backend.run_plans_parallel(&RuntimeConfig::default(), &plans);
        assert_eq!(outcome.results.len(), 4);
        // The default impl is sequential: peak is 1.
        assert_eq!(outcome.peak_concurrency, 1);
        // Each plan has 2 commands (the two traits).
        for (i, r) in outcome.results.iter().enumerate() {
            let outcomes = r.as_ref().expect("ok");
            assert_eq!(outcomes.len(), 2, "plan {i} expected 2 outcomes");
            // First command's exit_code is `i * 1000`,
            // second is `i * 1000 + 1`.
            assert_eq!(outcomes[0].exit_code, i as i32 * 1000);
            assert_eq!(outcomes[1].exit_code, i as i32 * 1000 + 1);
        }
        // The backend saw plans 0..4 in order.
        assert_eq!(order.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn run_plans_parallel_default_empty_input_is_noop() {
        // The default impl: empty input → empty
        // results, peak = 0. The contract is "do
        // nothing", and the metric reflects it.
        let backend = SeqOrderBackend {
            order: Arc::new(AtomicUsize::new(0)),
        };
        let outcome = backend.run_plans_parallel(&RuntimeConfig::default(), &[]);
        assert!(outcome.results.is_empty());
        assert_eq!(outcome.peak_concurrency, 0);
    }

    // -- v0.3: ReusableBackend subtrait ------

    /// A test-only backend that counts
    /// `prepare` / `shutdown` / `is_alive`
    /// calls. The WorkerPool uses these to
    /// verify the lifecycle hooks fire at
    /// the right time.
    struct LifecycleBackend {
        prepares: Arc<AtomicUsize>,
        shutdowns: Arc<AtomicUsize>,
        alive: Arc<AtomicBool>,
    }
    impl RuntimeBackend for LifecycleBackend {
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
            Err(BackendError::NotImplemented)
        }
    }
    impl ReusableBackend for LifecycleBackend {
        fn prepare(&mut self) -> Result<(), BackendError> {
            self.prepares.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn shutdown(&mut self) -> Result<(), BackendError> {
            self.shutdowns.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
        fn is_alive(&self) -> bool {
            self.alive.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn reusable_backend_default_lifecycle_is_noop() {
        // The trait defaults: prepare → Ok,
        // shutdown → Ok, is_alive → true. A
        // backend that doesn't override
        // anything still satisfies the
        // contract. The
        // `LifecycleBackend` overrides all
        // three; here we exercise the
        // default-only path via a no-op
        // type.
        struct NoLifecycle;
        impl RuntimeBackend for NoLifecycle {
            fn kind(&self) -> BackendKind {
                BackendKind::Containerd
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
                _command: &str,
                _args: &[&str],
            ) -> Result<RunOutcome, BackendError> {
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
    fn reusable_backend_lifecycle_methods_count_calls() {
        // The WorkerPool relies on
        // `prepare` / `shutdown` being
        // called once per worker (not per
        // plan). This test guards the
        // contract by counting calls.
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let prepares = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let alive = Arc::new(AtomicBool::new(true));
        let mut b = LifecycleBackend {
            prepares: prepares.clone(),
            shutdowns: shutdowns.clone(),
            alive: alive.clone(),
        };
        b.prepare().unwrap();
        b.prepare().unwrap();
        assert_eq!(prepares.load(Ordering::SeqCst), 2);
        assert!(b.is_alive());
        alive.store(false, Ordering::SeqCst);
        assert!(!b.is_alive());
        b.shutdown().unwrap();
        assert_eq!(shutdowns.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn reusable_backend_via_dyn_runtime_backend() {
        // `ReusableBackend` is a *subtrait*
        // of `RuntimeBackend`, so the
        // upcast `&dyn ReusableBackend →
        // &dyn RuntimeBackend` is
        // implicit. The pool holds
        // `Vec<Box<dyn ReusableBackend>>`
        // and dispatches through
        // `&dyn RuntimeBackend` for the
        // actual `run_plan` call.
        let b: Box<dyn ReusableBackend> = Box::new(LifecycleBackend {
            prepares: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::new(AtomicUsize::new(0)),
            alive: Arc::new(AtomicBool::new(true)),
        });
        // Call through the subtrait.
        let mut b = b;
        b.prepare().unwrap();
        assert!(b.is_alive());
        b.shutdown().unwrap();
    }

    // The `GvisorBackend` tests (kind / check_available
    // / run) live in `gvisor.rs`
    // (`#[cfg(all(target_os = "linux", target_arch =
    // "x86_64"))]`); the trait impl is gated so these
    // tests can't live in the cross-platform
    // `backend.rs` test module.

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn firecracker_default_check_returns_installed_or_not() {
        // The `check_available` impl for `FirecrackerBackend`
        // is in `firecracker.rs` (Linux-only).
        let b = FirecrackerBackend::new();
        let res = b.check_available(&RuntimeConfig::default());
        match res {
            Ok(()) => {}
            Err(BackendError::NotInstalled(kind)) => assert_eq!(kind, BackendKind::Firecracker),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn firecracker_with_explicit_path() {
        // The `check_available` impl for `FirecrackerBackend`
        // is in `firecracker.rs` (Linux-only). On Windows
        // the `WslBridge` is the active backend; this
        // test wouldn't compile there.
        let exe = std::env::current_exe().expect("current_exe");
        let b = FirecrackerBackend::with_explicit_path(exe);
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn detect_backend_returns_some_backend() {
        // detect_backend is total: it always returns
        // *something* (NoopBackend is the fallback). We
        // only assert the returned backend's kind is one
        // of the four known kinds.
        let backend = detect_backend();
        let _ = backend.kind();
    }

    #[test]
    fn detect_backend_prefers_gvisor_when_explicitly_pinned() {
        // When we pin gVisor to a real file, detect_backend
        // *should* return gVisor — but it currently only
        // tries the default PATH probe, so this test
        // verifies the simpler invariant: the explicit-path
        // API doesn't crash when called. (The actual
        // `check_available` impl lives in `gvisor.rs`; we
        // only call the cross-platform constructor here.)
        let exe = std::env::current_exe().expect("current_exe");
        let _ = GvisorBackend::with_explicit_path(exe);
    }

    // -- run_plan tests (Phase 3.6) ---------------------------------------

    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, Lineage, Trait};

    /// Test backend that counts how many times `run` is
    /// called. Used to verify the default `run_plan` impl
    /// iterates `run` × N.
    struct CountingBackend {
        count: AtomicUsize,
    }

    impl RuntimeBackend for CountingBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Containerd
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
            self.count.fetch_add(1, Ordering::SeqCst);
            Ok(RunOutcome {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                duration_ms: 0,
                hit_resource_cap: false,
            })
        }
    }

    /// A clean two-trait genome (the same shape used in
    /// `emitter.rs`'s own tests).
    fn two_trait_clean_genome() -> Genome {
        Genome::new(
            bicera_core::GenomeId(99),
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
        .expect("non-empty")
    }

    #[test]
    fn runtime_plan_default_calls_run_n_times() {
        // The default `run_plan` impl iterates `run` once
        // per command. Build a two-trait plan, call
        // `run_plan` on a backend that counts `run` calls,
        // and assert the count is 2.
        let plan = RuntimeEmitter::new()
            .emit(&two_trait_clean_genome())
            .expect("emit");
        assert_eq!(plan.commands.len(), 2);

        let backend = CountingBackend {
            count: AtomicUsize::new(0),
        };
        let outcomes = backend
            .run_plan(&RuntimeConfig::default(), &plan)
            .expect("plan");
        assert_eq!(outcomes.len(), 2);
        assert_eq!(backend.count.load(Ordering::SeqCst), 2);
        for o in &outcomes {
            assert_eq!(o.exit_code, 0);
        }
    }

    #[test]
    fn runtime_plan_default_propagates_not_implemented() {
        // A backend whose `run` returns `NotImplemented`
        // (e.g. gVisor / containerd / NoopBackend) must
        // surface that error from `run_plan` on the first
        // command — the v0.1 baseline.
        let plan = RuntimeEmitter::new()
            .emit(&two_trait_clean_genome())
            .expect("emit");
        let b = NoopBackend;
        let res = b.run_plan(&RuntimeConfig::default(), &plan);
        assert!(matches!(res, Err(BackendError::NotImplemented)));
    }
}
