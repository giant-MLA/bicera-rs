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
//! All three backends have live `run` impls (Phase
//! 3.7+):
//! - `FirecrackerBackend::run` boots a real
//!   microVM on Linux + x86_64 and runs a single
//!   command; `run_plan` boots once and runs N
//!   commands, populating the per-`Command` audit
//!   log with the plan's `genome_id` (Phase 3.6+).
//! - `ContainerdBackend::run` uses the `ctr run
//!   --rm` CLI shim on Linux with a vanilla Alpine
//!   image (Phase 3.4+).
//! - `GvisorBackend::run` spawns `runsc run
//!   --bundle <dir> <id>` with the BICERA rootfs
//!   and a programmatically-generated OCI
//!   `config.json` (Phase 3.7+). v0.1 is ptrace
//!   mode; v0.2 will add KVM mode and the
//!   `runsc exec` fast path.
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
//! The integration picks between three backends:
//!
//! * **gVisor** (runsc) — preferred. Strong
//!   syscall-level isolation; userspace kernel
//!   intercepts every syscall before the host
//!   kernel sees it.
//! * **Firecracker** — microVM; stronger
//!   isolation than gVisor (separate kernel)
//!   but heavier and slower to start.
//! * **containerd + seccomp** — fallback for
//!   environments where neither gVisor nor
//!   Firecracker is available. Weaker
//!   isolation; the runtime enforces
//!   `seccomp` + `apparmor` profiles to
//!   compensate.
//!
//! See `docs/runtime-sandbox.md` for the full
//! decision matrix.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod backend;
pub mod config;
pub mod emitter;
pub mod host;
pub mod pool;
pub mod probe;
pub mod shell;
pub mod threat;

// Phase 3.3: the Firecracker `run()` implementation is
// Linux + x86_64 only (the kernel/rootfs the maintainer
// builds/publishes target that combo). The Windows side
// is a separate `WslBridge` that shells to WSL2. Both
// modules are `#[cfg]`-gated so the runtime compiles
// cleanly on every host.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod firecracker;
// Phase 3.4: the containerd `run()` implementation is
// Linux-only (containerd is a Linux userspace tool) but
// arch-agnostic — works on x86_64 + aarch64. The
// `ContainerdBackend` struct + `check_available` are in
// `backend.rs` (cross-platform, Windows-testable); only
// the `run` impl is gated to Linux.
#[cfg(target_os = "linux")]
pub mod containerd;
// Phase 3.7: the gVisor `run()` implementation. Like
// Firecracker, gated to Linux + x86_64 because the
// BICERA rootfs is x86_64-only (v0.1). The v0.2 path
// uses the OCI bundle from `tools/make-oci.sh` and
// lifts the x86_64 restriction (the OCI bundle is
// arch-portable). The `GvisorBackend` struct +
// `check_available` are in `backend.rs` (cross-
// platform, Windows-testable).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod gvisor;
#[cfg(target_os = "windows")]
pub mod wsl_bridge;

/// The crate's re-exports. The runtime is configured
/// via [`RuntimeConfig`]; backends are selected via
/// [`BackendKind`]; trait execution goes through the
/// [`emitter::RuntimeEmitter`] + [`shell::Command`]
/// pipeline.
pub use backend::{
    BackendError, BackendKind, ContainerdBackend, FirecrackerBackend, GvisorBackend,
    NoopBackend, ReusableBackend, RunOutcome, RuntimeBackend,
};
pub use config::{NetworkPolicy, ResourceBudget, ResourceLimits, RuntimeConfig, StoragePolicy};
pub use emitter::{RuntimeEmitter, RuntimeError, RuntimeManifest, RuntimePlan};
pub use host::{HostBackend, HostInfo, HostKind, KvmState, detect_host};
pub use probe::probe_on_path;
pub use pool::{PoolError, PoolOutcome, PoolStats, RuntimePool, WorkerPool};
pub use shell::{Command, FORBIDDEN_FOR_RUN, is_safe_to_run, refused_tags, shell_for_trait, shell_quote};
pub use threat::{ThreatModel, ThreatSeverity};
// v0.2.1: `WslAuditRecord` is the per-`Command`
// audit record the WslBridge writes to
// `wsl-bridge-audit.jsonl` and also buffers
// in memory for the server's per-round
// callback to drain into Postgres
// (`audit_log` table). The struct itself is
// platform-independent (pure data, no
// Windows-specific types) so it's re-exported
// unconditionally — the swarm compiles on
// every platform and needs the type to type
// its `RoundSummary::audit_records` field.
// The bridge that *populates* the record is
// still Windows-gated in `wsl_bridge`.
#[cfg(target_os = "windows")]
pub use wsl_bridge::WslAuditRecord;
// On non-Windows hosts the type isn't
// defined (the WslBridge doesn't compile
// there), but the swarm's
// `RoundSummary.audit_records` field still
// needs a type. The cleanest no-op:
// re-export a unit type so the field
// compiles. The actual data path on
// non-Windows is empty (no bridge, no
// records).
#[cfg(not(target_os = "windows"))]
pub type WslAuditRecord = ();

// Phase 3.3: `detect_backend` is overridden on Windows
// to return the WSL bridge. On every other platform it
// walks PATH (gVisor → Firecracker → containerd → Noop)
// exactly as in v0.
#[cfg(target_os = "windows")]
/// Auto-detect the best available backend. On Windows
/// this returns the [`wsl_bridge::WslBridge`] directly:
/// the Windows binary becomes a transparent shim that
/// spawns `wsl.exe -- bash -lc "..."` to host the actual
/// Firecracker invocation. On every other host the
/// original PATH-walking logic (re-exported below) is
/// used.
pub fn detect_backend() -> Box<dyn RuntimeBackend> {
    Box::new(wsl_bridge::WslBridge::new())
}
#[cfg(not(target_os = "windows"))]
pub use backend::detect_backend;

/// v0.2.1: the same auto-detection, but with a
/// `BackendKind` returned alongside the trait
/// object. Useful for telemetry + the server's
/// `/api/host/status` payload. The `kind` is
/// what the v0.1 `detect_backend()` actually
/// picked — i.e. `BackendKind::NoopBackend` if
/// none of the real binaries is on `$PATH` and
/// the host isn't Windows.
pub fn detect_backend_with_kind() -> (Box<dyn RuntimeBackend>, BackendKind) {
    let b = detect_backend();
    let kind = b.kind();
    (b, kind)
}
