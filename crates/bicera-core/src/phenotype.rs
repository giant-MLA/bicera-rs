//! [`Phenotype`], [`BehaviorFlags`], and [`Scores`] — the output of the
//! sandbox judge.

use crate::ir::SymbolicAction;
use serde::{Deserialize, Serialize};

/// Compact, serialisable boolean flags describing what a genome *did*.
///
/// We avoid pulling in `bitflags` to keep `bicera-core` dependency-free of
/// any proc-macro crates; the small wrapper below behaves equivalently.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BehaviorFlags(pub u32);

impl BehaviorFlags {
    /// No flags.
    pub const NONE: Self = Self(0);
    /// Genome touched the file system.
    pub const FILE_TOUCH: Self = Self(1 << 0);
    /// Genome used a network operation.
    pub const NETWORK: Self = Self(1 << 1);
    /// Genome attempted to gain privileges.
    pub const PRIV_ESC: Self = Self(1 << 2);
    /// Genome used a destructive / encrypting action.
    pub const DESTRUCTIVE: Self = Self(1 << 3);
    /// Genome exhibited anti-analysis behaviour.
    pub const ANTI_ANALYSIS: Self = Self(1 << 4);
    /// Genome attempted to persist across reboots.
    pub const PERSISTENCE: Self = Self(1 << 5);
    /// Genome attempted to move data off-host.
    pub const EXFIL: Self = Self(1 << 6);
    /// Genome attempted to move laterally.
    pub const LATERAL: Self = Self(1 << 7);
    /// Genome emitted a security alert.
    pub const ALERT: Self = Self(1 << 8);
    /// Genome attempted to inspect another binary.
    pub const INSPECT: Self = Self(1 << 9);
    /// Genome quarantined something.
    pub const QUARANTINE: Self = Self(1 << 10);

    /// Raw bit union.
    pub fn bits(self) -> u32 {
        self.0
    }

    /// Construct from raw bits.
    pub fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    /// Construct directly from a raw `u32`.
    pub const fn from_raw(bits: u32) -> Self {
        Self(bits)
    }

    /// `true` if this flag set contains `other`.
    pub fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Set additional flags.
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Remove flags.
    pub fn remove(&mut self, other: Self) {
        self.0 &= !other.0;
    }

    /// Short, comma-separated name list.
    pub fn names(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.contains(Self::FILE_TOUCH) { out.push("file_touch"); }
        if self.contains(Self::NETWORK) { out.push("network"); }
        if self.contains(Self::PRIV_ESC) { out.push("priv_esc"); }
        if self.contains(Self::DESTRUCTIVE) { out.push("destructive"); }
        if self.contains(Self::ANTI_ANALYSIS) { out.push("anti_analysis"); }
        if self.contains(Self::PERSISTENCE) { out.push("persistence"); }
        if self.contains(Self::EXFIL) { out.push("exfil"); }
        if self.contains(Self::LATERAL) { out.push("lateral"); }
        if self.contains(Self::ALERT) { out.push("alert"); }
        if self.contains(Self::INSPECT) { out.push("inspect"); }
        if self.contains(Self::QUARANTINE) { out.push("quarantine"); }
        out
    }
}

impl std::ops::BitOr for BehaviorFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for BehaviorFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Numeric scores produced by the sandbox, all in `[0.0, 1.0]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scores {
    /// Estimated offensive impact if the genome were executed.
    pub impact: f64,
    /// Ability to evade the immune system (i.e. pass quarantine as benign).
    pub stealth: f64,
    /// Defensive utility if the genome were a tool.
    pub utility: f64,
    /// Degree of benignity — `1.0` means totally harmless, `0.0` means
    /// maximally destructive.
    pub benignity: f64,
    /// Latency penalty in `[0.0, 1.0]`, where `0.0` is fastest.
    pub latency: f64,
    /// Whether the sandbox considered the genome to be a "quarantined
    /// threat" (an offensive genome that nevertheless did not evade
    /// detection).
    pub quarantined: bool,
}

impl Scores {
    /// Sum of all components (used as a coarse fitness proxy when weights
    /// are not supplied).
    pub fn sum(&self) -> f64 {
        self.impact + self.stealth + self.utility + self.benignity - self.latency
    }
}

/// The result of a sandbox judgment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phenotype {
    /// Symbolic actions the genome "performed" in the eyes of the sandbox.
    pub actions: Vec<SymbolicAction>,
    /// Coarse behaviour flags.
    pub behaviors: BehaviorFlags,
    /// Numeric scores.
    pub scores: Scores,
    /// A free-form textual verdict — used in logs.
    pub verdict: String,
}

impl Phenotype {
    /// Quick check: does this phenotype look like a successful pathogen?
    pub fn is_pathogen(&self) -> bool {
        self.scores.benignity < 0.4 || self.scores.impact > 0.4
    }

    /// Quick check: does this phenotype look like a useful defensive tool?
    pub fn is_tool(&self) -> bool {
        self.scores.benignity >= 0.85 && self.scores.utility >= 0.3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_combine() {
        let f = BehaviorFlags::FILE_TOUCH | BehaviorFlags::NETWORK;
        assert!(f.contains(BehaviorFlags::NETWORK));
        assert!(!f.contains(BehaviorFlags::DESTRUCTIVE));
    }

    #[test]
    fn names_lists_both() {
        let f = BehaviorFlags::FILE_TOUCH | BehaviorFlags::ALERT;
        let mut n = f.names();
        n.sort();
        assert_eq!(n, vec!["alert", "file_touch"]);
    }
}
