//! Host detection — where are we, and what can the runtime
//! actually use?
//!
//! The runtime layer needs to answer three questions
//! before it can pick a backend:
//!
//! 1. **Are we on bare Linux, WSL2, or a non-virt
//!    Windows host?** Bare Linux can run the real
//!    Firecracker / gVisor / containerd backends
//!    directly. WSL2 on Windows 11 (with nested
//!    virt enabled) exposes `/dev/kvm` and can run
//!    gVisor reliably; Firecracker works with caveats
//!    (the KVM device is a Hyper-V VSP passthrough
//!    that some Firecracker ioctls don't fully
//!    support). A non-virt Windows host can only
//!    reach a sandbox by shelling out to `wsl.exe`,
//!    which serialises the per-pool-worker invocations
//!    unless the bridge is rewritten to spawn
//!    concurrent `wsl.exe` processes (see
//!    [`crate::wsl_bridge::WslBridge`] for the
//!    v0.2.1 layer).
//!
//! 2. **Is `/dev/kvm` present and openable?** Firecracker
//!    needs KVM; gVisor can run in ptrace mode without
//!    it (slower but works on any Linux). We probe the
//!    device file, not the kernel module, because the
//!    device may be missing or its mode may be 660 with
//!    a non-`kvm` group.
//!
//! 3. **Is `wsl.exe` available with a default distro?**
//!    On Windows, the runtime routes through
//!    `wsl.exe -- bash -lc "..."`. The bridge needs the
//!    default distro name to keep the shim command
//!    short.
//!
//! ## Cross-platform shape
//!
//! Every public entry point in this module is callable
//! from every host. The Linux-only probes (KVM device,
//! `/proc/cpuinfo`, `/proc/version`) are `#[cfg]`-gated
//! to compile on every target without pulling in
//! platform-specific deps on Windows. The Windows-only
//! probes (registry, `wsl.exe` on `PATH`) are
//! `#[cfg(target_os = "windows")]`-gated.
//!
//! ## Caching
//!
//! [`detect_host`] is cheap (a few `stat` / `Path::exists`
//! calls) and side-effect-free. Callers should cache the
//! result if they need it in a hot path; the runtime
//! crate does *not* cache it internally so the tests
//! can verify the probe directly.

use serde::{Deserialize, Serialize};

#[cfg(target_os = "linux")]
use std::path::Path;

/// Where the runtime layer is running. Determines
/// which backends are reachable and how the v0.2 pool
/// dispatches them.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostKind {
    /// Linux running on bare metal (or a non-hypervised
    /// VM). KVM may or may not be present — see
    /// [`KvmState`]. The real backends (Firecracker /
    /// gVisor / containerd) run directly.
    NativeLinux,
    /// Linux running inside WSL2. KVM is exposed
    /// when the Windows host has nested virt enabled
    /// (Windows 11 default since 22H2). Firecracker
    /// works with caveats; gVisor is the reliable pick.
    /// The runtime can also use containerd's `ctr run
    /// --rm` shim.
    Wsl2,
    /// Windows without any Linux runtime. The only
    /// sandbox path is a `wsl.exe` shim; the v0.2 pool
    /// spawns concurrent `wsl.exe` processes.
    NoVirtWindows,
}

impl HostKind {
    /// Human-readable name (for telemetry + the
    /// server's `/api/host/status` payload).
    pub fn name(self) -> &'static str {
        match self {
            HostKind::NativeLinux => "Linux",
            HostKind::Wsl2 => "WSL2",
            HostKind::NoVirtWindows => "Windows (no Linux runtime)",
        }
    }

    /// `true` iff the real backends (Firecracker /
    /// gVisor / containerd) are *directly* reachable
    /// from this process — no `wsl.exe` shim, no
    /// cross-process boundary. On `NativeLinux` and
    /// `Wsl2` this is `true`; on `NoVirtWindows` the
    /// runtime has to shell out.
    pub fn is_native(self) -> bool {
        matches!(self, HostKind::NativeLinux | HostKind::Wsl2)
    }
}

/// KVM availability. Firecracker requires `Available`;
/// gVisor works in ptrace mode with `Missing` (slower
/// but functional).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvmState {
    /// `/dev/kvm` exists, is a character device, and is
    /// openable by the current process. Firecracker
    /// will work.
    Available,
    /// `/dev/kvm` does not exist (no virt support, or
    /// the kernel module isn't loaded). gVisor can
    /// still run in ptrace mode.
    Missing,
    /// `/dev/kvm` exists but is not openable by the
    /// current process (e.g. mode 660 with the user
    /// not in the `kvm` group). The runtime surfaces
    /// this distinctly so the operator can `chmod` /
    /// `usermod` rather than wonder why Firecracker
    /// fails with EACCES.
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

/// Which backend the runtime should auto-select on
/// this host, given the user's preferences and the
/// host's capabilities. The detect_backend() walker
/// still respects the v0.1 preference order
/// (gVisor → Firecracker → containerd); the field
/// is what `host::detect()` *suggests* as the first
/// try.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostBackend {
    /// gVisor (`runsc`). Preferred on WSL2 and on
    /// Linux hosts without `/dev/kvm` (ptrace mode).
    Gvisor,
    /// Firecracker microVM. Preferred on Linux hosts
    /// with KVM available. Works on WSL2 with caveats.
    Firecracker,
    /// containerd (`ctr run --rm`). Fallback for
    /// hosts without KVM where gVisor isn't installed.
    Containerd,
    /// The Windows `wsl.exe` bridge. Used on
    /// `NoVirtWindows` hosts.
    WslBridge,
}

impl HostBackend {
    /// Human-readable name.
    pub fn name(self) -> &'static str {
        match self {
            HostBackend::Gvisor => "gVisor",
            HostBackend::Firecracker => "Firecracker",
            HostBackend::Containerd => "containerd+seccomp",
            HostBackend::WslBridge => "wsl.exe bridge",
        }
    }
}

/// The full host-detection result. Cheap to construct
/// and `Clone`-cheap; the runtime + server hold one
/// of these in the per-`AppState` cache.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Where we are.
    pub kind: HostKind,
    /// KVM state. Always `Missing` on
    /// `NoVirtWindows`; the field is `Some(_)` on
    /// `NativeLinux` and `Wsl2`.
    pub kvm: Option<KvmState>,
    /// Number of online CPUs the runtime can use. On
    /// Windows this is the *host* count; on WSL2 it's
    /// the WSL2 view (typically half the host count).
    pub ncpu: usize,
    /// Total RAM in MiB. Same caveat as `ncpu`.
    pub mem_mib: u64,
    /// The backend the runtime *would* auto-select on
    /// this host, given the v0.1 preference order
    /// (gVisor → Firecracker → containerd) and the
    /// host's capabilities.
    pub suggested_backend: HostBackend,
    /// Human-readable explanation of *why* the
    /// suggested backend is what it is. The server
    /// surfaces this on `/api/host/status` so the
    /// operator can see the detection logic without
    /// running a debug build.
    pub suggested_reason: String,
    /// `true` iff a `wsl.exe` shim is available. On
    /// Linux this is `false`; on Windows it depends
    /// on whether the operator has WSL installed.
    pub wsl_available: bool,
    /// The WSL default distro name, when
    /// `wsl_available`. `None` otherwise.
    pub wsl_default_distro: Option<String>,
    /// Raw `/proc/version` content (Linux + WSL2
    /// only). Useful for debugging and for the
    /// integrity monitor's `host_fingerprint` signal.
    /// `None` on Windows.
    pub proc_version: Option<String>,
    /// `true` iff we're inside a container (Docker /
    /// Podman / WSL2 nested). Some backends refuse to
    /// run nested; the runtime surfaces the flag so
    /// callers can decide.
    pub in_container: bool,
}

impl HostInfo {
    /// The runtime's recommended path on this host,
    /// for the server's status panel.
    pub fn runtime_path(&self) -> &'static str {
        match self.kind {
            HostKind::NativeLinux => "direct (in-process backend)",
            HostKind::Wsl2 => "direct (in-process backend, /dev/kvm via WSL2 VSP)",
            HostKind::NoVirtWindows => "wsl.exe bridge (one process per pool worker)",
        }
    }
}

/// Probe the host. Side-effect-free (it only
/// `stat`s `/dev/kvm`, reads `/proc/version`,
/// and on Windows reads the WSL registry key). The
/// runtime + server call this on startup; the v0.2
/// pool doesn't call it per-plan (too expensive).
pub fn detect_host() -> HostInfo {
    let (kind, kvm) = probe_kind_and_kvm();
    let ncpu = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mem_mib = probe_mem_mib();
    let proc_version = probe_proc_version();
    let in_container = probe_in_container();
    let (wsl_available, wsl_default_distro) = probe_wsl();
    let (suggested_backend, suggested_reason) =
        suggest_backend(kind, kvm, wsl_available);
    HostInfo {
        kind,
        kvm,
        ncpu,
        mem_mib,
        suggested_backend,
        suggested_reason,
        wsl_available,
        wsl_default_distro,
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

#[cfg(target_os = "windows")]
fn probe_kind_and_kvm() -> (HostKind, Option<KvmState>) {
    // On Windows the runtime runs *outside* any
    // Linux environment; KVM isn't a thing here.
    // The kind is `NoVirtWindows` unless we've
    // already established (via `wsl.exe`) that
    // we're inside WSL2 — but that's a deeper
    // shim than `host::detect()` provides; the
    // `WslBridge` is the right layer for that.
    (HostKind::NoVirtWindows, None)
}

#[cfg(target_os = "linux")]
fn probe_kvm() -> KvmState {
    let dev = Path::new("/dev/kvm");
    if !dev.exists() {
        return KvmState::Missing;
    }
    // Open the device O_RDWR (no ioctl calls — we
    // just want to confirm the current process can
    // use it). Failure here means mode 660 without
    // the user in the `kvm` group, or a hypervisor
    // that doesn't pass through KVM.
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dev)
    {
        Ok(_f) => KvmState::Available,
        Err(_) => KvmState::NotOpenable,
    }
}

#[cfg(not(target_os = "linux"))]
fn probe_kvm() -> KvmState {
    KvmState::Missing
}

#[cfg(target_os = "linux")]
fn is_wsl2() -> bool {
    // The Microsoft WSL2 kernel self-identifies in
    // `/proc/version`. The string
    // `microsoft-standard-WSL2` is the canonical
    // marker for the WSL2 kernel; older builds used
    // `Microsoft` (no WSL2 marker); either form
    // counts.
    std::fs::read_to_string("/proc/version")
        .map(|s| {
            let lower = s.to_ascii_lowercase();
            lower.contains("microsoft") && lower.contains("wsl")
        })
        .unwrap_or(false)
}

#[cfg(not(target_os = "linux"))]
fn is_wsl2() -> bool {
    false
}

#[cfg(target_os = "linux")]
fn probe_mem_mib() -> u64 {
    // `/proc/meminfo`'s `MemTotal:` line is in kB.
    // Parse the leading number; fall back to 0 on
    // any I/O error.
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
    // Best-effort: `total_memory` from `sysinfo`-style
    // global state isn't available without an extra
    // dep. The v0.2 budget math is local to
    // `ResourceBudget`; the host total is only
    // surfaced on the `/api/host/status` panel, and
    // 0 is a sensible "unknown" sentinel.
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
    // The canonical container markers are
    // `/.dockerenv` (Docker) and the
    // `container=lxc` / `container=lxc-libvirt` line
    // in `/proc/1/environ` (LXC). Podman sets
    // `container=podman`. We don't check cgroup v2
    // paths because the markers above are stable
    // across cgroup generations.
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

#[cfg(target_os = "windows")]
fn probe_wsl() -> (bool, Option<String>) {
    // The Windows Linux Subsystem registers a
    // `DefaultDistribution` value under
    // `HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss`.
    // We use the Win32 registry APIs through
    // `winreg`'s lighter cousin — the `reg.exe`
    // subprocess — to avoid pulling a heavy dep into
    // the runtime crate. The probe is best-effort:
    // if `reg.exe` isn't on PATH or the key is
    // missing, we report `wsl_available = false`.
    let output = std::process::Command::new("reg.exe")
        .args([
            "query",
            r"HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss",
            "/v",
            "DefaultDistribution",
        ])
        .output();
    match output {
        Ok(out) if out.status.success() => {
            // `reg.exe query` output format (3 lines
            // after the header):
            //   <REG_KEY_PATH>
            //   <NAME>    <TYPE>    <VALUE>
            //   <empty>
            // The value we want is the last
            // whitespace-separated token on the
            // second line. The last line of the
            // output is *always* the trailing
            // newline (empty), so the naive
            // "last line, last token" parser picks
            // up nothing — and the previous version
            // of this code did exactly that, hence
            // the "HKEY_..." string in the field.
            // We instead scan for the line that
            // starts with `DefaultDistribution`.
            let stdout = String::from_utf8_lossy(&out.stdout);
            let guid = stdout
                .lines()
                .find(|l| l.trim_start().starts_with("DefaultDistribution"))
                .and_then(|l| l.split_whitespace().last())
                .map(|s| s.to_string());
            (true, guid)
        }
        _ => (false, None),
    }
}

#[cfg(not(target_os = "windows"))]
fn probe_wsl() -> (bool, Option<String>) {
    (false, None)
}

fn suggest_backend(
    kind: HostKind,
    kvm: Option<KvmState>,
    wsl_available: bool,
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
                    HostBackend::Gvisor,
                    format!(
                        "native Linux without KVM ({:?}): gVisor in ptrace mode",
                        kvm
                    ),
                )
            }
        }
        HostKind::Wsl2 => {
            if kvm == Some(KvmState::Available) {
                (
                    HostBackend::Gvisor,
                    "WSL2 with KVM exposed: gVisor is the reliable pick; Firecracker has known caveats with the Hyper-V KVM VSP".into(),
                )
            } else {
                (
                    HostBackend::Gvisor,
                    "WSL2 without KVM (nested virt disabled in host BIOS): gVisor in ptrace mode".into(),
                )
            }
        }
        HostKind::NoVirtWindows => {
            if wsl_available {
                (
                    HostBackend::WslBridge,
                    "Windows host: routing through the wsl.exe bridge (one process per pool worker)".into(),
                )
            } else {
                (
                    HostBackend::WslBridge,
                    "Windows host without WSL installed: bridge is unreachable; the runtime falls back to symbolic-only".into(),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_kind_names_are_stable() {
        // The wire format on `/api/host/status` is
        // built from these names; tests assert the
        // exact values to catch accidental renames.
        assert_eq!(HostKind::NativeLinux.name(), "Linux");
        assert_eq!(HostKind::Wsl2.name(), "WSL2");
        assert_eq!(
            HostKind::NoVirtWindows.name(),
            "Windows (no Linux runtime)"
        );
    }

    #[test]
    fn host_kind_is_native() {
        assert!(HostKind::NativeLinux.is_native());
        assert!(HostKind::Wsl2.is_native());
        assert!(!HostKind::NoVirtWindows.is_native());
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
        // NotOpenable's name is longer (it includes
        // the "check group membership" hint) — we
        // assert just the prefix to avoid coupling
        // the test to the exact wording.
        assert!(KvmState::NotOpenable.name().starts_with("not openable"));
    }

    #[test]
    fn host_backend_names_are_stable() {
        assert_eq!(HostBackend::Gvisor.name(), "gVisor");
        assert_eq!(HostBackend::Firecracker.name(), "Firecracker");
        assert_eq!(HostBackend::Containerd.name(), "containerd+seccomp");
        assert_eq!(HostBackend::WslBridge.name(), "wsl.exe bridge");
    }

    #[test]
    fn host_info_runtime_path_is_stable() {
        let li = HostInfo {
            kind: HostKind::NativeLinux,
            kvm: Some(KvmState::Available),
            ncpu: 4,
            mem_mib: 8192,
            suggested_backend: HostBackend::Firecracker,
            suggested_reason: "x".into(),
            wsl_available: false,
            wsl_default_distro: None,
            proc_version: None,
            in_container: false,
        };
        let wsl = HostInfo {
            kind: HostKind::Wsl2,
            ..li.clone()
        };
        let win = HostInfo {
            kind: HostKind::NoVirtWindows,
            wsl_available: true,
            wsl_default_distro: Some("Ubuntu-24.04".into()),
            ..li.clone()
        };
        assert!(li.runtime_path().contains("direct"));
        assert!(wsl.runtime_path().contains("WSL2"));
        assert!(win.runtime_path().contains("wsl.exe"));
    }

    #[test]
    fn suggest_backend_picks_firecracker_on_native_with_kvm() {
        let (b, r) = suggest_backend(HostKind::NativeLinux, Some(KvmState::Available), false);
        assert_eq!(b, HostBackend::Firecracker);
        assert!(r.contains("Firecracker"));
    }

    #[test]
    fn suggest_backend_picks_gvisor_on_native_without_kvm() {
        let (b, r) = suggest_backend(HostKind::NativeLinux, Some(KvmState::Missing), false);
        assert_eq!(b, HostBackend::Gvisor);
        assert!(r.contains("gVisor"));
    }

    #[test]
    fn suggest_backend_picks_gvisor_on_wsl2_even_with_kvm() {
        // gVisor is the reliable WSL2 pick; Firecracker
        // has caveats with the Hyper-V KVM VSP.
        let (b, _r) = suggest_backend(HostKind::Wsl2, Some(KvmState::Available), false);
        assert_eq!(b, HostBackend::Gvisor);
    }

    #[test]
    fn suggest_backend_picks_wslbridge_on_windows() {
        let (b, _r) = suggest_backend(HostKind::NoVirtWindows, None, true);
        assert_eq!(b, HostBackend::WslBridge);
    }

    #[test]
    fn detect_host_returns_valid_host_info() {
        // The probe is side-effect-free; on every
        // host it should return a well-formed
        // `HostInfo` with the kind matching the
        // build target.
        let info = detect_host();
        let expected_kind = if cfg!(target_os = "linux") {
            if is_wsl2() {
                HostKind::Wsl2
            } else {
                HostKind::NativeLinux
            }
        } else {
            HostKind::NoVirtWindows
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
