//! Host detection — where are we, and what can the runtime
//! actually use?
//!
//! The runtime layer needs to answer two questions before
//! it can proceed:
//!
//! 1. **Are we on bare Linux, or inside WSL2?** Bare Linux
//!    can run Firecracker directly. WSL2 on Windows 11 (with
//!    nested virt enabled) exposes `/dev/kvm` and can run
//!    Firecracker with caveats (the KVM device is a Hyper-V
//!    VSP passthrough that some Firecracker ioctls don't
//!    fully support). The runtime prefers native Linux.
//!
//! 2. **Is `/dev/kvm` present and openable?** Firecracker
//!    needs KVM. We probe the device file, not the kernel
//!    module, because the device may be missing or its mode
//!    may be 660 with a non-`kvm` group.
//!
//! ## Cross-platform shape
//!
//! This module compiles on any target. Linux probes are
//! `#[cfg]`-gated; non-Linux targets return a minimal
//! `HostInfo` with `HostKind::Unsupported`.

use serde::{Deserialize, Serialize};
#[cfg(target_os = "linux")]
use std::path::Path;

/// Where the runtime layer is running.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostKind {
    /// Linux running on bare metal (or a non-hypervised
    /// VM). KVM may or may not be present.
    NativeLinux,
    /// Linux running inside WSL2. KVM is exposed when
    /// the Windows host has nested virt enabled.
    Wsl2,
    /// Unsupported host (not Linux).
    Unsupported,
}

impl HostKind {
    /// Human-readable name (for telemetry + the server's
    /// `/api/host/status` payload).
    pub fn name(self) -> &'static str {
        match self {
            HostKind::NativeLinux => "Linux",
            HostKind::Wsl2 => "WSL2",
            HostKind::Unsupported => "unsupported",
        }
    }

    /// `true` iff the real backends (Firecracker) are
    /// reachable from this process.
    pub fn is_native(self) -> bool {
        matches!(self, HostKind::NativeLinux | HostKind::Wsl2)
    }
}

/// KVM availability. Firecracker requires `Available`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvmState {
    /// `/dev/kvm` exists, is a character device, and is
    /// openable by the current process.
    Available,
    /// `/dev/kvm` does not exist.
    Missing,
    /// `/dev/kvm` exists but is not openable by the
    /// current process (e.g. mode 660 with the user
    /// not in the `kvm` group).
    NotOpenable,
}

impl KvmState {
    /// `true` iff Firecracker will work.
    pub fn firecracker_ready(self) -> bool {
        matches!(self, KvmState::Available)
    }

    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            KvmState::Available => "available",
            KvmState::Missing => "missing",
            KvmState::NotOpenable => "not openable (check group membership)",
        }
    }
}

/// Which backend the runtime should auto-select on this host.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostBackend {
    /// Firecracker microVM. Preferred on Linux hosts
    /// with KVM available.
    Firecracker,
}

impl HostBackend {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            HostBackend::Firecracker => "Firecracker",
        }
    }
}

/// The full host-detection result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Where we are.
    pub kind: HostKind,
    /// KVM state. `None` on non-Linux hosts.
    pub kvm: Option<KvmState>,
    /// Number of online CPUs.
    pub ncpu: usize,
    /// Total RAM in MiB.
    pub mem_mib: u64,
    /// The backend the runtime would auto-select.
    pub suggested_backend: HostBackend,
    /// Human-readable explanation.
    pub suggested_reason: String,
    /// Raw `/proc/version` content (Linux + WSL2 only).
    pub proc_version: Option<String>,
    /// `true` iff we're inside a container.
    pub in_container: bool,
}

impl HostInfo {
    /// The runtime's recommended path on this host.
    pub fn runtime_path(&self) -> &'static str {
        match self.kind {
            HostKind::NativeLinux => "direct (in-process backend)",
            HostKind::Wsl2 => "direct (in-process backend, /dev/kvm via WSL2 VSP)",
            HostKind::Unsupported => "unsupported host",
        }
    }
}

/// Probe the host. Side-effect-free (it only `stat`s
/// `/dev/kvm`, reads `/proc/version`). The runtime + server
/// call this on startup.
pub fn detect_host() -> HostInfo {
    let (kind, kvm) = probe_kind_and_kvm();
    let ncpu = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mem_mib = probe_mem_mib();
    let proc_version = probe_proc_version();
    let in_container = probe_in_container();
    let (suggested_backend, suggested_reason) = suggest_backend(kind, kvm);
    HostInfo {
        kind,
        kvm,
        ncpu,
        mem_mib,
        suggested_backend,
        suggested_reason,
        proc_version,
        in_container,
    }
}

// -- platform-specific probes --------------------------------------------

#[cfg(target_os = "linux")]
fn probe_kind_and_kvm() -> (HostKind, Option<KvmState>) {
    let kvm = probe_kvm();
    let kind = if is_wsl2() {
        HostKind::Wsl2
    } else {
        HostKind::NativeLinux
    };
    (kind, Some(kvm))
}

#[cfg(not(target_os = "linux"))]
fn probe_kind_and_kvm() -> (HostKind, Option<KvmState>) {
    (HostKind::Unsupported, None)
}

#[cfg(target_os = "linux")]
fn probe_kvm() -> KvmState {
    let dev = Path::new("/dev/kvm");
    if !dev.exists() {
        return KvmState::Missing;
    }
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dev)
    {
        Ok(_f) => KvmState::Available,
        Err(_) => KvmState::NotOpenable,
    }
}

#[cfg(target_os = "linux")]
fn is_wsl2() -> bool {
    std::fs::read_to_string("/proc/version")
        .map(|s| {
            let lower = s.to_ascii_lowercase();
            lower.contains("microsoft") && lower.contains("wsl")
        })
        .unwrap_or(false)
}

/// Non-Linux stub. Only the host-detection tests reach this on
/// Windows/macOS, so the library build sees it as dead code.
#[cfg(not(target_os = "linux"))]
#[cfg_attr(not(test), allow(dead_code))]
fn is_wsl2() -> bool {
    false
}

#[cfg(target_os = "linux")]
fn probe_mem_mib() -> u64 {
    let text = match std::fs::read_to_string("/proc/meminfo") {
        Ok(t) => t,
        Err(_) => return 0,
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb / 1024;
        }
    }
    0
}

#[cfg(not(target_os = "linux"))]
fn probe_mem_mib() -> u64 {
    0
}

#[cfg(target_os = "linux")]
fn probe_proc_version() -> Option<String> {
    std::fs::read_to_string("/proc/version").ok()
}

#[cfg(not(target_os = "linux"))]
fn probe_proc_version() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
fn probe_in_container() -> bool {
    if Path::new("/.dockerenv").exists() {
        return true;
    }
    if let Ok(env) = std::fs::read("/proc/1/environ") {
        for kv in env.split(|b| *b == 0) {
            if kv.starts_with(b"container=") {
                return true;
            }
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
fn probe_in_container() -> bool {
    false
}

fn suggest_backend(
    kind: HostKind,
    kvm: Option<KvmState>,
) -> (HostBackend, String) {
    match kind {
        HostKind::NativeLinux => {
            if kvm == Some(KvmState::Available) {
                (
                    HostBackend::Firecracker,
                    "native Linux with KVM: Firecracker is the strongest isolation tier".into(),
                )
            } else {
                (
                    HostBackend::Firecracker,
                    format!(
                        "native Linux without KVM ({:?}): Firecracker requires /dev/kvm",
                        kvm
                    ),
                )
            }
        }
        HostKind::Wsl2 => {
            if kvm == Some(KvmState::Available) {
                (
                    HostBackend::Firecracker,
                    "WSL2 with KVM exposed: Firecracker works with known caveats on the Hyper-V KVM VSP".into(),
                )
            } else {
                (
                    HostBackend::Firecracker,
                    "WSL2 without KVM (nested virt disabled in host BIOS): Firecracker requires /dev/kvm".into(),
                )
            }
        }
        HostKind::Unsupported => {
            (
                HostBackend::Firecracker,
                "unsupported host: Firecracker requires Linux".into(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_kind_names_are_stable() {
        assert_eq!(HostKind::NativeLinux.name(), "Linux");
        assert_eq!(HostKind::Wsl2.name(), "WSL2");
        assert_eq!(HostKind::Unsupported.name(), "unsupported");
    }

    #[test]
    fn host_kind_is_native() {
        assert!(HostKind::NativeLinux.is_native());
        assert!(HostKind::Wsl2.is_native());
        assert!(!HostKind::Unsupported.is_native());
    }

    #[test]
    fn kvm_state_firecracker_ready() {
        assert!(KvmState::Available.firecracker_ready());
        assert!(!KvmState::Missing.firecracker_ready());
        assert!(!KvmState::NotOpenable.firecracker_ready());
    }

    #[test]
    fn kvm_state_names_are_stable() {
        assert_eq!(KvmState::Available.name(), "available");
        assert_eq!(KvmState::Missing.name(), "missing");
        assert!(KvmState::NotOpenable.name().starts_with("not openable"));
    }

    #[test]
    fn host_backend_names_are_stable() {
        assert_eq!(HostBackend::Firecracker.name(), "Firecracker");
    }

    #[test]
    fn suggest_backend_picks_firecracker_on_native_with_kvm() {
        let (b, r) = suggest_backend(HostKind::NativeLinux, Some(KvmState::Available));
        assert_eq!(b, HostBackend::Firecracker);
        assert!(r.contains("Firecracker"));
    }

    #[test]
    fn suggest_backend_picks_firecracker_on_native_without_kvm() {
        let (b, r) = suggest_backend(HostKind::NativeLinux, Some(KvmState::Missing));
        assert_eq!(b, HostBackend::Firecracker);
        assert!(r.contains("Firecracker"));
    }

    #[test]
    fn detect_host_returns_valid_host_info() {
        let info = detect_host();
        let expected_kind = if cfg!(target_os = "linux") {
            if is_wsl2() {
                HostKind::Wsl2
            } else {
                HostKind::NativeLinux
            }
        } else {
            HostKind::Unsupported
        };
        assert_eq!(info.kind, expected_kind);
        if cfg!(target_os = "linux") {
            assert!(info.kvm.is_some());
        } else {
            assert!(info.kvm.is_none());
        }
        assert!(info.ncpu >= 1);
    }
}
