//! Threat model — the canonical list of threats the
//! runtime is designed to defend against, and the
//! severity the runtime assigns to each.

use serde::{Deserialize, Serialize};

/// Threat severities. The runtime refuses to run a
/// command that would manifest a `Critical` threat;
/// `High` threats require explicit operator opt-in;
/// `Medium` and below are logged but not gated.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreatSeverity {
    /// Cosmetic. The runtime logs the event.
    Low,
    /// Notable. The runtime logs the event with
    /// `tracing::warn!`.
    Medium,
    /// Serious. The runtime aborts the run unless the
    /// operator has explicitly opted in via
    /// `--allow-high-threat`.
    High,
    /// Critical. The runtime refuses to run, full
    /// stop. No opt-in.
    Critical,
}

/// The threats the runtime knows about. New threats
/// are added in new variants; the runtime maps each
/// to a [`ThreatSeverity`] via [`ThreatModel::severity`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreatModel {
    /// Outbound network call (HTTP, DNS, raw socket).
    OutboundNetwork,
    /// Inbound network listener.
    InboundNetwork,
    /// Write to a path outside the sandbox's
    /// ephemeral overlay.
    PersistentWrite,
    /// Attempted privilege escalation (setuid, cap
    /// acquisition, raw socket).
    PrivilegeEscalation,
    /// Process fork beyond `pids_max`.
    ForkBomb,
    /// File-descriptor exhaustion.
    FdExhaustion,
    /// Memory exhaustion (malloc that would exceed
    /// the cap).
    MemoryExhaustion,
    /// Wall-clock timeout.
    WallClockTimeout,
}

impl ThreatModel {
    /// The severity the runtime assigns to this
    /// threat. See [`ThreatSeverity`].
    pub fn severity(&self) -> ThreatSeverity {
        match self {
            ThreatModel::OutboundNetwork => ThreatSeverity::Critical,
            ThreatModel::InboundNetwork => ThreatSeverity::Critical,
            ThreatModel::PersistentWrite => ThreatSeverity::High,
            ThreatModel::PrivilegeEscalation => ThreatSeverity::Critical,
            ThreatModel::ForkBomb => ThreatSeverity::High,
            ThreatModel::FdExhaustion => ThreatSeverity::Medium,
            ThreatModel::MemoryExhaustion => ThreatSeverity::Medium,
            ThreatModel::WallClockTimeout => ThreatSeverity::Low,
        }
    }

    /// `true` iff the runtime should refuse to run
    /// the command (severity = `Critical`).
    pub fn is_fatal(&self) -> bool {
        self.severity() == ThreatSeverity::Critical
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outbound_and_inbound_network_are_critical() {
        assert_eq!(
            ThreatModel::OutboundNetwork.severity(),
            ThreatSeverity::Critical
        );
        assert_eq!(
            ThreatModel::InboundNetwork.severity(),
            ThreatSeverity::Critical
        );
        assert!(ThreatModel::OutboundNetwork.is_fatal());
        assert!(ThreatModel::InboundNetwork.is_fatal());
    }

    #[test]
    fn privilege_escalation_is_critical() {
        assert_eq!(
            ThreatModel::PrivilegeEscalation.severity(),
            ThreatSeverity::Critical
        );
        assert!(ThreatModel::PrivilegeEscalation.is_fatal());
    }

    #[test]
    fn persistent_write_requires_opt_in() {
        assert_eq!(
            ThreatModel::PersistentWrite.severity(),
            ThreatSeverity::High
        );
        assert!(!ThreatModel::PersistentWrite.is_fatal());
    }

    #[test]
    fn resource_exhaustion_is_medium_or_low() {
        assert_eq!(ThreatModel::FdExhaustion.severity(), ThreatSeverity::Medium);
        assert_eq!(
            ThreatModel::MemoryExhaustion.severity(),
            ThreatSeverity::Medium
        );
        assert_eq!(
            ThreatModel::WallClockTimeout.severity(),
            ThreatSeverity::Low
        );
    }
}
