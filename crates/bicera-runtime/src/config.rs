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
    /// runtime finds (or downloads) the Firecracker
    /// kernel + rootfs assets. When `None`, the
    /// runtime uses `$XDG_CACHE_HOME/bicera/firecracker-assets/`.
    /// Phase 3.3. Has no effect on the safety floor
    /// (assets are a runtime concern, not a security
    /// boundary).
    #[serde(default)]
    pub assets_dir: Option<PathBuf>,
    /// **v0.2** — Maximum number of [`RuntimePlan`]s the
    /// swarm's runtime pool will execute concurrently per
    /// round. Default `1` (sequential), which matches the
    /// v0.1 behaviour and the safety floor's "no
    /// oversubscription" stance. Operators raising this
    /// should also confirm the host has the vCPU + RAM
    /// headroom for `max_concurrent × (limits.cpu_millicores
    /// / 1000) vCPUs` and `max_concurrent × limits.memory_mb`
    /// of RAM. The pool never exceeds this cap regardless
    /// of how many defender-tool plans a round produces;
    /// excess plans are queued in the pool's internal
    /// bounded queue and dispatched as workers free up.
    #[serde(default = "default_max_concurrent")]
    pub max_concurrent: usize,
    /// v0.3: number of long-lived
    /// `ReusableBackend` workers the
    /// pool should hold. `None` (the
    /// default) means "use the v0.2
    /// oneshot path" — every
    /// `run_plans_concurrent` call
    /// boots a fresh VM (or starts a
    /// fresh container) per plan. `Some(n)`
    /// activates the v0.3 worker
    /// pool: `n` workers are
    /// `prepare`d once at construction
    /// and reused across many calls.
    /// The Firecracker backend's
    /// `run_plan` inner concurrency cap is configured
    /// via `max_concurrent`.
    #[serde(default)]
    pub worker_pool_size: Option<usize>,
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

fn default_max_concurrent() -> usize {
    1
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
            max_concurrent: default_max_concurrent(),
            worker_pool_size: None,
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
    /// * `max_concurrent >= 1` (zero would deadlock the
    ///   pool; we reject it as a v0.2 hardening).
    /// * `worker_pool_size.is_none() ||
    ///   worker_pool_size >= Some(1)`. v0.3:
    ///   `Some(0)` would be a no-op
    ///   pool; the safety floor rejects
    ///   it so a misconfigured server
    ///   fails fast at startup.
    pub fn meets_safety_floor(&self) -> bool {
        self.network == NetworkPolicy::Disabled
            && self.storage == StoragePolicy::Ephemeral
            && self.audit_log
            && self.limits.cpu_millicores > 0
            && self.limits.memory_mb > 0
            && self.limits.wall_clock_seconds > 0
            && self.max_concurrent >= 1
            && self.worker_pool_size.map_or(true, |n| n >= 1)
    }
}

/// A v0.2 resource budget derived from a [`RuntimeConfig`].
///
/// The budget captures the *aggregate* resource footprint
/// the runtime pool will commit to if every slot runs at
/// the per-plan cap simultaneously:
///
/// * **cpu_millicores_total** = `max_concurrent ×
///   limits.cpu_millicores`
/// * **memory_mb_total** = `max_concurrent × limits.memory_mb`
/// * **wall_clock_seconds_per_plan** is unchanged
///   (each plan runs to completion before the next
///   reuses its slot)
///
/// The budget is *advisory* in v0.2 — the pool never
/// over-subscribes itself, but the host may still be
/// unable to honour the budget (e.g. a 4-core box with
/// `max_concurrent = 8` and `cpu_millicores = 1000`
/// asks for 8 vCPUs and only 4 are available). The
/// server's `/api/runtime/plan` endpoint surfaces the
/// budget so the operator can see the implied footprint
/// before launching a swarm.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudget {
    /// The pool's per-round concurrency cap.
    pub max_concurrent: usize,
    /// `max_concurrent × limits.cpu_millicores`. The
    /// aggregate CPU the pool would commit to if every
    /// slot ran at the per-plan cap. Units match
    /// [`ResourceLimits::cpu_millicores`].
    pub cpu_millicores_total: u64,
    /// `max_concurrent × limits.memory_mb`. The
    /// aggregate RAM the pool would commit to if every
    /// slot ran at the per-plan cap. Units match
    /// [`ResourceLimits::memory_mb`].
    pub memory_mb_total: u64,
    /// `limits.wall_clock_seconds`, copied through.
    pub wall_clock_seconds: u32,
}

impl ResourceBudget {
    /// Derive a budget from a [`RuntimeConfig`].
    pub fn from_config(cfg: &RuntimeConfig) -> Self {
        let max_concurrent = cfg.max_concurrent.max(1) as u64;
        Self {
            max_concurrent: cfg.max_concurrent,
            cpu_millicores_total: max_concurrent * cfg.limits.cpu_millicores as u64,
            memory_mb_total: max_concurrent * cfg.limits.memory_mb as u64,
            wall_clock_seconds: cfg.limits.wall_clock_seconds,
        }
    }

    /// `true` iff the config satisfies the v0.2
    /// budget's *internal* invariants (no per-host
    /// check). This is a stricter check than
    /// [`RuntimeConfig::meets_safety_floor`] — it
    /// fails if `max_concurrent * limits.cpu_millicores`
    /// would overflow `u32`, or if the implied vCPU
    /// count is 0.
    pub fn is_well_formed(&self) -> bool {
        self.max_concurrent >= 1
            && self.cpu_millicores_total > 0
            && self.memory_mb_total > 0
            && self.cpu_millicores_total <= u32::MAX as u64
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

    // -- v0.2 tests ---------------------------------------------------------

    #[test]
    fn default_max_concurrent_is_sequential() {
        // v0.1's behaviour was 1-plan-at-a-time. The v0.2
        // default preserves that — operators opt in to
        // concurrency by raising the knob.
        assert_eq!(RuntimeConfig::default().max_concurrent, 1);
    }

    #[test]
    fn max_concurrent_zero_violates_safety_floor() {
        // A 0 would deadlock the pool. Reject as a
        // safety-floor violation.
        let mut c = RuntimeConfig::default();
        c.max_concurrent = 0;
        assert!(!c.meets_safety_floor());
    }

    #[test]
    fn resource_budget_aggregates_per_plan_caps() {
        let mut c = RuntimeConfig::default();
        c.max_concurrent = 4;
        // defaults: cpu=1000 millicores, mem=512 MB
        let b = ResourceBudget::from_config(&c);
        assert_eq!(b.max_concurrent, 4);
        assert_eq!(b.cpu_millicores_total, 4_000);
        assert_eq!(b.memory_mb_total, 2_048);
        assert_eq!(b.wall_clock_seconds, c.limits.wall_clock_seconds);
    }

    #[test]
    fn resource_budget_well_formed_for_defaults() {
        let b = ResourceBudget::from_config(&RuntimeConfig::default());
        assert!(b.is_well_formed());
    }

    #[test]
    fn resource_budget_well_formed_for_large_pool() {
        // 100 concurrent plans with the default per-plan
        // caps. v0.2 doesn't gate this — the operator is
        // trusted to know their host — but `is_well_formed`
        // must still return true so the server surfaces the
        // number rather than dropping the row.
        let mut c = RuntimeConfig::default();
        c.max_concurrent = 100;
        let b = ResourceBudget::from_config(&c);
        assert!(b.is_well_formed());
        assert_eq!(b.cpu_millicores_total, 100_000);
        assert_eq!(b.memory_mb_total, 51_200);
    }

    #[test]
    fn resource_budget_zero_concurrent_is_malformed() {
        // The pool would never dispatch anything. We
        // surface this as `is_well_formed == false` so the
        // UI can flag the config.
        let mut c = RuntimeConfig::default();
        c.max_concurrent = 0;
        let b = ResourceBudget::from_config(&c);
        assert!(!b.is_well_formed());
    }

    #[test]
    fn resource_budget_serialises_through_json() {
        // The `max_concurrent` knob is part of the wire
        // format the swarm's TOML/JSON config files
        // expect to round-trip. A round-trip preserves
        // the value.
        let mut c = RuntimeConfig::default();
        c.max_concurrent = 8;
        let json = serde_json::to_string(&c).expect("serde_json::to_string");
        let back: RuntimeConfig = serde_json::from_str(&json).expect("serde_json::from_str");
        assert_eq!(back.max_concurrent, 8);
        assert_eq!(back.limits.cpu_millicores, c.limits.cpu_millicores);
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
