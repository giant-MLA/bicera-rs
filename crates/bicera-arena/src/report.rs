//! Match report — JSON-friendly mirror of `MatchSummary`.

use crate::match_::MatchSummary;
use serde::{Deserialize, Serialize};

/// Top-level match report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchReport {
    /// Match id.
    pub match_id: u64,
    /// Rounds run.
    pub rounds: u32,
    /// Total tools minted.
    pub tools_minted: usize,
    /// Average pathogen fitness.
    pub avg_pathogen_fitness: f64,
    /// Average defender fitness.
    pub avg_defender_fitness: f64,
    /// Pathogen evasion count.
    pub evasions: u32,
    /// Quarantine count.
    pub quarantines: u32,
}

impl From<&MatchSummary> for MatchReport {
    fn from(s: &MatchSummary) -> Self {
        Self {
            match_id: s.match_id.0,
            rounds: s.rounds,
            tools_minted: s.tools_minted,
            avg_pathogen_fitness: s.avg_pathogen_fitness,
            avg_defender_fitness: s.avg_defender_fitness,
            evasions: s.evasions,
            quarantines: s.quarantines,
        }
    }
}

impl MatchReport {
    /// Pretty JSON.
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}
