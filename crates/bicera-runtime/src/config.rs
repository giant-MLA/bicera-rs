//! Runtime configuration — the safety properties the
//! operator can set per execution. The defaults match
//! `SAFETY.md` (no network, no persistence, no privs).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Network policy for the sandbox.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    /// No network at all. The default.
    Disabled,
    /// Loopback only (`127.0.0.1` / `::1`).
    Loopback,
    /// Outbound to a curated allow-list. Requires
    /// explicit `--allow-outbound <host>` per
    /// destination.
    AllowList,
}

/// Storage policy for the sandbox.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoragePolicy {
    /// Ephemeral overlay; wiped between runs. Default.
    Ephemeral,
    /// Bind-mount a host directory (read-only by
    /// default). The operator must specify
    /// `bind_mount`.
    BindMount,
    /// Persistent volume (survives across runs).
    /// Strongly discouraged; off by default.
    Persistent,
}

/// Resource caps. The default is conservative.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourceLimits {
    /// CPU cap in millicores. Default 1000 (1 CPU).
    pub cpu_millicores: u32,
    /// Memory cap in MB. Default 512.
    pub memory_mb: u32,
    /// Wall-clock cap in seconds. Default 30.
    pub wall_clock_seconds: u32,
    /// PIDs cap. Default 64.
    pub pids_max: u32,
    /// File-descriptor cap. Default 256.
    pub fd_max: u32,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            cpu_millicores: 1000,
            memory_mb: 512,
            wall_clock_seconds: 30,
            pids_max: 64,
            fd_max: 256,
        }
    }
}

/// Top-level runtime configuration. The defaults
/// implement the safety floor in `SAFETY.md`; the
/// operator can relax individual properties by
/// constructing a non-default config.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeConfig {
    /// Network policy. Default [`NetworkPolicy::Disabled`].
    pub network: NetworkPolicy,
    /// Storage policy. Default [`StoragePolicy::Ephemeral`].
    pub storage: StoragePolicy,
    /// Optional bind-mount source (only consulted when
    /// `storage = BindMount`). Read-only by default.
    pub bind_mount: Option<PathBuf>,
    /// Resource caps. Default [`ResourceLimits::default`].
    pub limits: ResourceLimits,
    /// Whether the audit log is required. Default
    /// `true` (per `SAFETY.md`).
    pub audit_log: bool,
    /// Path to the audit log directory. The runtime
    /// creates it on first use. Default
    /// `bicera-runtime/audit/`.
    pub audit_log_dir: PathBuf,
    /// Optional override for the directory where the
    /// runtime finds the Firecracker kernel + rootfs
    /// assets. When `None`, the runtime uses
    /// `$XDG_CACHE_HOME/bicera/firecracker-assets/`.
    /// Has no effect on the safety floor (assets are a
    /// runtime concern, not a security boundary).
    #[serde(default)]
    pub assets_dir: Option<PathBuf>,
    /// When `true`, the swarm coordinator marks a
    /// defender tool as **quarantined** (and skips the
    /// `Tool` emission) if the runtime reports
    /// `hit_resource_cap = true` or `exit_code != 0`
    /// for any command in the plan. Default `false` —
    /// the symbolic verdict is the per-round result,
    /// matching the v0.1 contract. Opt-in policy; not
    /// part of `meets_safety_floor()`.
    #[serde(default)]
    pub quarantine_on_runtime_cap: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            network: NetworkPolicy::Disabled,
            storage: StoragePolicy::Ephemeral,
            bind_mount: None,
            limits: ResourceLimits::default(),
            audit_log: true,
            audit_log_dir: PathBuf::from("bicera-runtime/audit"),
            assets_dir: None,
            quarantine_on_runtime_cap: false,
        }
    }
}

impl RuntimeConfig {
    /// `true` iff the config satisfies the safety
    /// floor in `SAFETY.md`:
    /// * Network: `Disabled` (the only network policy
    ///   that satisfies "no network").
    /// * Storage: `Ephemeral` (the only storage
    ///   policy that satisfies "no persistent
    ///   storage").
    /// * Audit log: enabled.
    /// * Resource caps: positive (the defaults are
    ///   positive; a zeroed config is unsafe).
    pub fn meets_safety_floor(&self) -> bool {
        self.network == NetworkPolicy::Disabled
            && self.storage == StoragePolicy::Ephemeral
            && self.audit_log
            && self.limits.cpu_millicores > 0
            && self.limits.memory_mb > 0
            && self.limits.wall_clock_seconds > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_meets_safety_floor() {
        assert!(RuntimeConfig::default().meets_safety_floor());
    }

    #[test]
    fn loopback_network_violates_safety_floor() {
        let mut c = RuntimeConfig::default();
        c.network = NetworkPolicy::Loopback;
        assert!(!c.meets_safety_floor());
    }

    #[test]
    fn persistent_storage_violates_safety_floor() {
        let mut c = RuntimeConfig::default();
        c.storage = StoragePolicy::Persistent;
        assert!(!c.meets_safety_floor());
    }

    #[test]
    fn disabled_audit_log_violates_safety_floor() {
        let mut c = RuntimeConfig::default();
        c.audit_log = false;
        assert!(!c.meets_safety_floor());
    }

    #[test]
    fn zero_resource_caps_violate_safety_floor() {
        let mut c = RuntimeConfig::default();
        c.limits.cpu_millicores = 0;
        assert!(!c.meets_safety_floor());
        c.limits.cpu_millicores = 1000;
        c.limits.memory_mb = 0;
        assert!(!c.meets_safety_floor());
        c.limits.memory_mb = 512;
        c.limits.wall_clock_seconds = 0;
        assert!(!c.meets_safety_floor());
    }

    #[test]
    fn quarantine_on_runtime_cap_off_by_default() {
        // The opt-in quarantine flag defaults to false —
        // the symbolic verdict remains the per-round
        // result, matching the v0.1 contract.
        assert!(!RuntimeConfig::default().quarantine_on_runtime_cap);
    }

    #[test]
    fn quarantine_on_runtime_cap_does_not_violate_safety_floor() {
        // The flag is *policy*, not safety: toggling it
        // (either way) must not affect meets_safety_floor().
        let mut c = RuntimeConfig::default();
        c.quarantine_on_runtime_cap = true;
        assert!(c.meets_safety_floor());
        c.quarantine_on_runtime_cap = false;
        assert!(c.meets_safety_floor());
    }
}
