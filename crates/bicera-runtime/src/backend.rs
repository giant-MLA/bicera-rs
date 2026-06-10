//! Sandbox backend selection.

use crate::config::RuntimeConfig;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Which sandbox backend the runtime should use.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    /// gVisor (`runsc`). Syscall-level isolation via
    /// a userspace kernel. Preferred.
    Gvisor,
    /// Firecracker microVM. Strongest isolation;
    /// heavier and slower.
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
}

/// The trait every backend implements. The trait is
/// object-safe; the runtime holds a
/// `Box<dyn RuntimeBackend>` after the auto-detection
/// step.
pub trait RuntimeBackend: Send + Sync {
    /// The backend's kind. Used for telemetry.
    fn kind(&self) -> BackendKind;
    /// Verify the backend is installed and the
    /// configuration is compatible. Returns
    /// `Ok(())` if the backend can run with the
    /// given config; otherwise an error.
    fn check_available(&self, config: &RuntimeConfig) -> Result<(), BackendError>;
    /// Run a command in the sandbox. The actual
    /// argument shape is Phase-3.2 work; v0 returns
    /// `BackendError::NotImplemented` for any
    /// non-trivial command.
    fn run(&self, _config: &RuntimeConfig, _command: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
        Err(BackendError::NotImplemented)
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
    /// The backend is not installed on the host
    /// (`runsc` not on `$PATH`, etc.).
    #[error("backend {0:?} not installed")]
    NotInstalled(BackendKind),
    /// The configuration is incompatible with the
    /// backend (e.g. `bind_mount` not supported on
    /// gVisor).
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
}

/// A no-op backend used for tests. The kind is
/// `Containerd` (the weakest tier) so the auto-
/// detection prefers a real backend if one is
/// installed.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuntimeConfig;

    #[test]
    fn backend_kinds_have_names() {
        assert_eq!(BackendKind::Gvisor.name(), "gVisor");
        assert_eq!(BackendKind::Firecracker.name(), "Firecracker");
        assert_eq!(BackendKind::Containerd.name(), "containerd+seccomp");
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
}
