//! Per-agent telemetry.

use bicera_core::agent::AgentRole;
use bicera_core::AgentId;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// Per-agent statistics accumulated over a swarm run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentStats {
    /// Agent id.
    pub id: AgentId,
    /// Agent role.
    pub role: AgentRole,
    /// Total pathogen fitness accumulated across all rounds.
    pub total_pathogen_fitness: f64,
    /// Total defender fitness accumulated across all rounds.
    pub total_defender_fitness: f64,
    /// Number of times this agent evaded detection.
    pub evasions: u32,
    /// Number of times this agent quarantined a pathogen.
    pub quarantines: u32,
    /// Tools minted by this defender.
    pub tools_minted: u32,
    /// Rounds this agent has played.
    pub rounds_played: u32,
}

impl Default for AgentStats {
    fn default() -> Self {
        Self {
            id: AgentId(0),
            // The role is meaningless on its own; callers are
            // expected to set it via `Leaderboard::ensure`.
            role: AgentRole::Pathogen,
            total_pathogen_fitness: 0.0,
            total_defender_fitness: 0.0,
            evasions: 0,
            quarantines: 0,
            tools_minted: 0,
            rounds_played: 0,
        }
    }
}

impl AgentStats {
    /// Mean pathogen fitness over rounds played.
    pub fn mean_pathogen_fitness(&self) -> f64 {
        if self.rounds_played == 0 {
            0.0
        } else {
            self.total_pathogen_fitness / self.rounds_played as f64
        }
    }

    /// Mean defender fitness over rounds played.
    pub fn mean_defender_fitness(&self) -> f64 {
        if self.rounds_played == 0 {
            0.0
        } else {
            self.total_defender_fitness / self.rounds_played as f64
        }
    }
}

/// Aggregate leaderboard: agent id → stats.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Leaderboard {
    entries: IndexMap<AgentId, AgentStats>,
}

impl Leaderboard {
    /// Empty leaderboard.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of agents tracked.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` iff no agents are tracked.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Ensure an entry exists for `(id, role)`.
    pub fn ensure(&mut self, id: AgentId, role: AgentRole) {
        self.entries
            .entry(id)
            .or_insert_with(|| AgentStats { id, role, ..Default::default() });
    }

    /// Add pathogen fitness for an agent.
    pub fn add_pathogen_round(&mut self, id: AgentId, fitness: f64, evaded: bool) {
        let e = self.entries.entry(id).or_insert(AgentStats {
            id,
            role: AgentRole::Pathogen,
            ..Default::default()
        });
        e.total_pathogen_fitness += fitness;
        e.rounds_played += 1;
        if evaded {
            e.evasions += 1;
        }
    }

    /// Add defender fitness for an agent.
    pub fn add_defender_round(
        &mut self,
        id: AgentId,
        fitness: f64,
        tool_count: u32,
        quarantined: bool,
    ) {
        let e = self.entries.entry(id).or_insert(AgentStats {
            id,
            role: AgentRole::Immune,
            ..Default::default()
        });
        e.total_defender_fitness += fitness;
        e.rounds_played += 1;
        e.tools_minted += tool_count;
        if quarantined {
            e.quarantines += 1;
        }
    }

    /// Borrow an entry by id.
    pub fn get(&self, id: AgentId) -> Option<&AgentStats> {
        self.entries.get(&id)
    }

    /// All entries, sorted by `id`.
    pub fn entries(&self) -> impl Iterator<Item = &AgentStats> {
        self.entries.values()
    }

    /// Top-`k` agents by mean pathogen fitness (descending).
    pub fn top_pathogen(&self, k: usize) -> Vec<&AgentStats> {
        let mut v: Vec<&AgentStats> = self
            .entries
            .values()
            .filter(|e| e.role == AgentRole::Pathogen)
            .collect();
        v.sort_by(|a, b| {
            b.mean_pathogen_fitness()
                .partial_cmp(&a.mean_pathogen_fitness())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v.truncate(k);
        v
    }

    /// Top-`k` agents by mean defender fitness (descending).
    pub fn top_defender(&self, k: usize) -> Vec<&AgentStats> {
        let mut v: Vec<&AgentStats> = self
            .entries
            .values()
            .filter(|e| e.role == AgentRole::Immune)
            .collect();
        v.sort_by(|a, b| {
            b.mean_defender_fitness()
                .partial_cmp(&a.mean_defender_fitness())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        v.truncate(k);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaderboard_aggregates() {
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(AgentId(1), 0.5, false);
        lb.add_pathogen_round(AgentId(1), 0.7, true);
        let e = lb.get(AgentId(1)).unwrap();
        assert_eq!(e.rounds_played, 2);
        assert!((e.mean_pathogen_fitness() - 0.6).abs() < 1e-9);
        assert_eq!(e.evasions, 1);
    }

    #[test]
    fn top_k_filters_by_role() {
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(AgentId(1), 0.5, false);
        lb.add_defender_round(AgentId(2), 0.9, 2, false);
        assert_eq!(lb.top_pathogen(5).len(), 1);
        assert_eq!(lb.top_defender(5).len(), 1);
    }
}
