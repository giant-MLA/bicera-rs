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
//! v0 of this crate is a **scaffold only**. It defines
//! the configuration, the threat model, and the public
//! API surface; the actual gVisor / Firecracker
//! integration is Phase 3.2+. The scaffolding exists
//! so the dependency direction is correct (other
//! crates can depend on `bicera-runtime` types
//! without pulling in the sandbox tech), and so the
//! configuration can be reviewed *before* the
//! integration ships.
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
#[cfg(target_os = "windows")]
pub mod wsl_bridge;

/// The crate's re-exports. The runtime is configured
/// via [`RuntimeConfig`]; backends are selected via
/// [`BackendKind`]; trait execution goes through the
/// [`emitter::RuntimeEmitter`] + [`shell::Command`]
/// pipeline.
pub use backend::{
    BackendKind, ContainerdBackend, FirecrackerBackend, GvisorBackend, NoopBackend,
    RuntimeBackend,
};
pub use config::{NetworkPolicy, ResourceLimits, RuntimeConfig, StoragePolicy};
pub use emitter::{RuntimeEmitter, RuntimeError, RuntimeManifest, RuntimePlan};
pub use probe::probe_on_path;
pub use shell::{Command, FORBIDDEN_FOR_RUN, is_safe_to_run, refused_tags, shell_for_trait, shell_quote};
pub use threat::{ThreatModel, ThreatSeverity};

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
