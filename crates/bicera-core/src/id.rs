//! Strongly-typed identifiers used throughout the simulation.

use ahash::AHasher;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::hash::{Hash, Hasher};

/// Generation index inside an evolutionary lineage (starts at 0 for the base
/// population).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Generation(pub u32);

impl Generation {
    /// Next generation.
    pub fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Integer value.
    pub fn value(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Generation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "g{}", self.0)
    }
}

/// Unique identifier for a [`Genome`](crate::Genome) inside the simulation.
///
/// Format: `gen-{short hash}`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GenomeId(pub u64);

impl GenomeId {
    /// Construct a new id from a raw 64-bit value.
    pub fn from_raw(value: u64) -> Self {
        Self(value)
    }

    /// Hash a deterministic seed plus optional tag into a fresh id.
    pub fn from_seed(seed: u64, tag: &str) -> Self {
        let mut hasher = AHasher::default();
        seed.hash(&mut hasher);
        tag.hash(&mut hasher);
        Self(hasher.finish())
    }
}

impl fmt::Display for GenomeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gen-{:016x}", self.0)
    }
}

/// Unique identifier for a [`Tool`](crate::Tool) produced by the defender.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolId(pub u64);

impl ToolId {
    /// Construct from raw value.
    pub fn from_raw(value: u64) -> Self {
        Self(value)
    }
}

impl fmt::Display for ToolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tool-{:016x}", self.0)
    }
}

/// Unique identifier for a single arena match.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatchId(pub u64);

impl fmt::Display for MatchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "match-{:016x}", self.0)
    }
}

/// Unique identifier for a single round within a match.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RoundId {
    /// The enclosing match.
    pub match_id: MatchId,
    /// The round number, starting at 0.
    pub round: u32,
}

impl fmt::Display for RoundId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/r{}", self.match_id, self.round)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_increments() {
        assert_eq!(Generation(0).next(), Generation(1));
    }

    #[test]
    fn genome_id_distinguishes_tags() {
        let a = GenomeId::from_seed(42, "alpha");
        let b = GenomeId::from_seed(42, "beta");
        assert_ne!(a, b);
    }

    #[test]
    fn round_id_display() {
        let r = RoundId {
            match_id: MatchId(0xdead),
            round: 3,
        };
        assert_eq!(format!("{r}"), "match-000000000000dead/r3");
    }
}
