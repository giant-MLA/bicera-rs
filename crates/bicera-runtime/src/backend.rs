//! Sandbox backend selection and the concrete backend.
//!
//! As of the Linux-only consolidation, the runtime has a
//! single concrete backend — `FirecrackerBackend` — which
//! boots a real microVM on Linux + x86_64. The
//! [`NoopBackend`] is the test + missing-binary fallback.
//!
//! The free function [`detect_backend`] returns a
//! `FirecrackerBackend` when `firecracker` is on `$PATH`
//! (or an explicit-path override resolved), otherwise a
//! `NoopBackend`. The coordinator and the CLI use it to
//! choose a backend at startup.

use crate::config::RuntimeConfig;
use crate::emitter::RuntimePlan;
use crate::probe::probe_on_path;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Which sandbox backend the runtime should use.
///
/// After the Linux-only consolidation there is a single
/// real variant: `Firecracker`. The enum is kept (rather
/// than collapsed to a unit struct) because the wire format
/// on `/api/runtime/status::detected_backend_kind` still
/// serialises the snake_case tag.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// Firecracker microVM. Sole execution backend
    /// (Linux + x86_64).
    Firecracker,
}

impl BackendKind {
    /// Human-readable name for telemetry.
    pub fn name(&self) -> &'static str {
        match self {
            BackendKind::Firecracker => "Firecracker",
        }
    }

    /// Single-element slice; preserves the call sites that
    /// iterate `BackendKind::all()` for parity with the
    /// previous multi-arm walker.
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
    /// Run a command in the sandbox. The actual argument
    /// shape is Phase-3.2 work; v0 returns
    /// `BackendError::NotImplemented` for any non-trivial
    /// command.
    fn run(
        &self,
        _config: &RuntimeConfig,
        _command: &str,
        _args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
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

/// Errors a backend can produce.
#[derive(Debug, Error)]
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
    /// I/O error talking to the backend.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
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
/// fallback in [`detect_backend`]. The kind is
/// `BackendKind::Firecracker` (the only real backend) so
/// the enum stays single-variant; callers distinguish the
/// real backend from the fallback via
/// `check_available(...).is_ok()`.
pub struct NoopBackend;

impl RuntimeBackend for NoopBackend {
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
        Err(BackendError::NotImplemented)
    }
}

// -- Firecracker backend --------------------------------------------------

/// Firecracker microVM backend. Real Phase 3.3+ work.
pub struct FirecrackerBackend {
    explicit_path: Option<PathBuf>,
}

impl FirecrackerBackend {
    /// Construct with the default PATH-probe.
    pub fn new() -> Self {
        Self {
            explicit_path: None,
        }
    }
    /// Pin the backend to a specific `firecracker` path. See
    /// [`GvisorBackend::with_explicit_path`].
    pub fn with_explicit_path(path: PathBuf) -> Self {
        Self {
            explicit_path: Some(path),
        }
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

/// Crate-internal accessor for the `explicit_path`
/// probe. `firecracker.rs` (Linux + x86_64 gated)
/// reads this in its `check_available` override;
/// the field itself stays private so the public
/// surface doesn't grow a redundant getter.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn firecracker_explicit_path(b: &FirecrackerBackend) -> Option<&std::path::Path> {
    b.explicit_path.as_deref()
}

// -- auto-detection -------------------------------------------------------

/// Auto-detect the best available backend. Returns a
/// [`FirecrackerBackend`] when `firecracker` is on `$PATH`
/// (or an explicit-path override resolves to a file);
/// otherwise a [`NoopBackend`].
pub fn detect_backend() -> Box<dyn RuntimeBackend> {
    let backend = FirecrackerBackend::new();
    if backend.check_available(&RuntimeConfig::default()).is_ok() {
        Box::new(backend)
    } else {
        Box::new(NoopBackend)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_kinds_have_names() {
        assert_eq!(BackendKind::Firecracker.name(), "Firecracker");
    }

    #[test]
    fn backend_kinds_have_binary_names() {
        assert_eq!(BackendKind::Firecracker.binary_name(), "firecracker");
    }

    #[test]
    fn backend_kind_has_one_real_variant() {
        // After the multi-backend cleanup, the only real
        // BackendKind variant is Firecracker. NoopBackend
        // piggybacks on Firecracker's kind.
        assert_eq!(BackendKind::all().len(), 1);
        assert_eq!(BackendKind::all()[0], BackendKind::Firecracker);
    }

    #[test]
    fn noop_backend_check_always_passes() {
        let b = NoopBackend;
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn noop_backend_kind_is_firecracker() {
        // The NoopBackend piggybacks on the Firecracker
        // variant; the enum stays single-variant. Callers
        // distinguish the real backend from the fallback
        // via `check_available(...).is_ok()`.
        let b = NoopBackend;
        assert_eq!(b.kind(), BackendKind::Firecracker);
    }

    #[test]
    fn noop_backend_run_returns_not_implemented() {
        let b = NoopBackend;
        let res = b.run(&RuntimeConfig::default(), "echo", &["hello"]);
        assert!(matches!(res, Err(BackendError::NotImplemented)));
    }

    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn firecracker_default_check_returns_installed_or_not() {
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
        let exe = std::env::current_exe().expect("current_exe");
        let b = FirecrackerBackend::with_explicit_path(exe);
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn detect_backend_always_returns_firecracker_kind_or_noop() {
        // After the Linux-only consolidation, detect_backend
        // returns either a FirecrackerBackend or a
        // NoopBackend; both report BackendKind::Firecracker.
        let backend = detect_backend();
        assert_eq!(backend.kind(), BackendKind::Firecracker);
    }

    // -- run_plan tests (Phase 3.6) ---------------------------------------

    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, Lineage, Trait};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Test backend that counts how many times `run` is
    /// called. Used to verify the default `run_plan` impl
    /// iterates `run` × N when `run_plan` is not overridden.
    struct CountingBackend {
        count: AtomicUsize,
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
        // (the NoopBackend) must surface that error from
        // `run_plan` on the first command.
        let plan = RuntimeEmitter::new()
            .emit(&two_trait_clean_genome())
            .expect("emit");
        let b = NoopBackend;
        let res = b.run_plan(&RuntimeConfig::default(), &plan);
        assert!(matches!(res, Err(BackendError::NotImplemented)));
    }
}
