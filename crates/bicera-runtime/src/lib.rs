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
//! Linux + x86_64 only. The single concrete backend is
//! [`FirecrackerBackend`]; the full `run` and `run_plan`
//! implementations live in [`firecracker`]. Phase 3.6+:
//! one microVM boot, N commands per `RuntimePlan`.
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
//! explicit flags, but the defaults are mandatory in
//! the absence of an explicit override.
//!
//! ## Sandbox tech
//!
//! The integration is single-backend:
//!
//! * **Firecracker** — microVM with the strongest
//!   isolation (separate kernel). One VM boot per
//!   `RuntimePlan`; each command runs in a fresh
//!   shell inside the guest. See `firecracker.rs`
//!   for the full implementation.
//!
//! See `docs/runtime-sandbox.md` for the full
//! decision matrix.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod backend;
pub mod config;
pub mod emitter;
pub mod probe;
pub mod shell;
pub mod threat;

// Phase 3.3: the Firecracker `run()` and `run_plan()`
// implementations are Linux + x86_64 only (the
// kernel/rootfs the maintainer builds/publishes target
// that combo). The struct + constructors are exposed
// cross-platform so the auto-detection walker can run
// on every host; the actual `run` impl is gated.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod firecracker;

/// The crate's re-exports. The runtime is configured
/// via [`RuntimeConfig`]; backends are selected via
/// [`BackendKind`]; trait execution goes through the
/// [`emitter::RuntimeEmitter`] + [`shell::Command`]
/// pipeline.
pub use backend::{
    BackendError, BackendKind, FirecrackerBackend, NoopBackend, RunOutcome, RuntimeBackend,
};
pub use config::{NetworkPolicy, ResourceLimits, RuntimeConfig, StoragePolicy};
pub use emitter::{RuntimeEmitter, RuntimeError, RuntimeManifest, RuntimePlan};
pub use probe::probe_on_path;
pub use shell::{
    is_safe_to_run, refused_tags, shell_for_trait, shell_quote, Command, FORBIDDEN_FOR_RUN,
};
pub use threat::{ThreatModel, ThreatSeverity};

/// Auto-detect the best available backend. Returns a
/// [`FirecrackerBackend`] when `firecracker` is on
/// `$PATH` (or an explicit-path override resolves to a
/// file); otherwise a [`NoopBackend`].
pub use backend::detect_backend;
