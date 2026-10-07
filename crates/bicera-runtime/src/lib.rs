//! # BICERA runtime
//!
//! The execution layer for **real** trait execution.
//! Phase 3 of the four-phase plan
//! (`docs/runtime-sandbox.md`):
//!
//! 1. Real tool emission (✅ shipped: `bicera-toolgen`)
//! 2. Real ML scoring (planned: v2)
//! 3. **Real execution sandbox** ← this crate
//! 4. Real CVE / MITRE feeds (planned: v2)
//!
//! ## Status
//!
//! The runtime uses the **Firecracker** microVM backend
//! exclusively. `FirecrackerBackend::run` boots a real
//! microVM on Linux + x86_64 and runs a single command;
//! `run_plan` boots once and runs N commands, populating
//! the per-`Command` audit log with the plan's `genome_id`.
//!
//! ## Safety boundary
//!
//! The runtime enforces the safety properties listed
//! in `SAFETY.md`. The defaults are conservative:
//!
//! * No outbound network.
//! * No inbound network.
//! * No persistent storage.
//! * No privileged operations.
//! * CPU + memory + wall-clock caps.
//! * Audit log for every syscall.
//!
//! The operator may relax individual properties with
//! explicit flags, but the defaults are mandatory in the
//! absence of an explicit override.
//!
//! ## Sandbox tech
//!
//! **Firecracker** — microVM; strong isolation via a
//! separate kernel. Requires Linux + x86_64 + `/dev/kvm`.

// The crate's API surface (config / emitter / pool / shell /
// threat / host types) is cross-platform by design: the
// `swarm`, `server` and `cli` crates consume these types on
// every target, and the dev loop (`cargo test --workspace`)
// runs on Windows. Only the Firecracker *implementation* is
// Linux + x86_64 — see the per-module gates below plus the
// non-Linux `detect_backend` stub, which reports
// `NotInstalled` rather than silently substituting a backend
// that cannot exist.
#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod backend;
pub mod config;
pub mod emitter;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod firecracker;
pub mod host;
pub mod pool;
pub mod probe;
pub mod shell;
pub mod threat;

pub use backend::{
    BackendError, BackendKind, FirecrackerBackend, ReusableBackend, RunOutcome, RuntimeBackend,
};
pub use config::{NetworkPolicy, ResourceBudget, ResourceLimits, RuntimeConfig, StoragePolicy};
pub use emitter::{RuntimeEmitter, RuntimeError, RuntimeManifest, RuntimePlan};
pub use host::{HostBackend, HostInfo, HostKind, KvmState, detect_host};
pub use probe::probe_on_path;
pub use pool::{PoolError, PoolOutcome, PoolStats, RuntimePool, WorkerPool};
pub use shell::{Command, FORBIDDEN_FOR_RUN, is_safe_to_run, refused_tags, shell_for_trait, shell_quote};
pub use threat::{ThreatModel, ThreatSeverity};

/// Auto-detect the best available backend. Probes `$PATH`
/// for `firecracker`. On non-Linux hosts, returns an error
/// indicating the platform is unsupported.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn detect_backend() -> Result<Box<dyn RuntimeBackend>, BackendError> {
    backend::detect_backend()
}

/// Stub for non-Linux platforms.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn detect_backend() -> Result<Box<dyn RuntimeBackend>, BackendError> {
    Err(BackendError::NotInstalled(BackendKind::Firecracker))
}

/// Same auto-detection, but with a `BackendKind` returned
/// alongside the trait object (for telemetry).
pub fn detect_backend_with_kind() -> (Result<Box<dyn RuntimeBackend>, BackendError>, BackendKind) {
    let res = detect_backend();
    let kind = res.as_ref().map(|b| b.kind()).unwrap_or(BackendKind::Firecracker);
    (res, kind)
}

/// Build a **fresh** reusable backend for one [`WorkerPool`]
/// worker. Each call returns an independent backend with its own
/// VM — a pool of N workers must not share a single backend,
/// which is why this exists alongside [`detect_backend`] (whose
/// trait object is typically wrapped in one `Arc` and reused).
///
/// Probes `$PATH` first so the error matches `detect_backend`'s
/// when no runtime is installed.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn detect_worker_backend() -> Result<Box<dyn ReusableBackend>, BackendError> {
    detect_backend()?;
    Ok(Box::new(FirecrackerBackend::new()))
}

/// Stub for non-Linux platforms.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub fn detect_worker_backend() -> Result<Box<dyn ReusableBackend>, BackendError> {
    Err(BackendError::NotInstalled(BackendKind::Firecracker))
}
