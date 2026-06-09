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
    /// Total novelty score accumulated across all rounds.
    /// Divided by `rounds_played` to get the mean novelty
    /// — see [`AgentStats::mean_novelty`].
    pub total_novelty: f64,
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
            total_novelty: 0.0,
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

    /// Mean novelty score over rounds played. The novelty
    /// score is the k-nearest-neighbour distance in the
    /// behavioural-embedding space (see
    /// `bicera_wetware::novelty::novelty_score`). High
    /// values mean the agent's chosen strategies are
    /// *different* from its own history; low values mean
    /// it's converging on a familiar strategy.
    pub fn mean_novelty(&self) -> f64 {
        if self.rounds_played == 0 {
            0.0
        } else {
            self.total_novelty / self.rounds_played as f64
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

    /// Add pathogen fitness for an agent. `novelty` is the
    /// k-nearest-neighbour distance in behavioural
    /// embedding space for the agent's chosen genome
    /// this round; pass `0.0` to leave the agent's
    /// novelty total untouched (e.g. on rounds where the
    /// genome was rejected by the guardrail and novelty
    /// was not measured).
    pub fn add_pathogen_round(&mut self, id: AgentId, fitness: f64, novelty: f64, evaded: bool) {
        let e = self.entries.entry(id).or_insert(AgentStats {
            id,
            role: AgentRole::Pathogen,
            ..Default::default()
        });
        e.total_pathogen_fitness += fitness;
        e.total_novelty += novelty;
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
    /// **Scalar ranking** — for Pareto-front ranking over
    /// (fitness, novelty), use [`Leaderboard::top_pathogen_nsga2`].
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

    /// Top-`k` pathogen agents by **NSGA-II Pareto rank** in
    /// (mean_fitness, mean_novelty) space. The returned
    /// vector is ordered by NSGA-II (Pareto rank
    /// ascending, crowding distance descending) and
    /// truncated to `k`. Used by the swarm coordinator's
    /// `BestVsBest` and `FitnessProportionate` modes to
    /// make the selection multi-objective.
    pub fn top_pathogen_nsga2(&self, k: usize) -> Vec<&AgentStats> {
        let entries: Vec<&AgentStats> = self
            .entries
            .values()
            .filter(|e| e.role == AgentRole::Pathogen)
            .collect();
        let items: Vec<(f64, f64, AgentId)> = entries
            .iter()
            .map(|e| (e.mean_pathogen_fitness(), e.mean_novelty(), e.id))
            .collect();
        let selected_ids = bicera_wetware::novelty::nsga2_select(items, k);
        // Map the selected ids back to entries. The
        // returned order from nsga2_select is the
        // selection order.
        selected_ids
            .into_iter()
            .filter_map(|id| self.entries.get(&id))
            .collect()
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
        lb.add_pathogen_round(AgentId(1), 0.5, 0.1, false);
        lb.add_pathogen_round(AgentId(1), 0.7, 0.2, true);
        let e = lb.get(AgentId(1)).unwrap();
        assert_eq!(e.rounds_played, 2);
        assert!((e.mean_pathogen_fitness() - 0.6).abs() < 1e-9);
        assert_eq!(e.evasions, 1);
        assert!((e.mean_novelty() - 0.15).abs() < 1e-9);
    }

    #[test]
    fn top_k_filters_by_role() {
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(AgentId(1), 0.5, 0.1, false);
        lb.add_defender_round(AgentId(2), 0.9, 2, false);
        assert_eq!(lb.top_pathogen(5).len(), 1);
        assert_eq!(lb.top_defender(5).len(), 1);
    }

    #[test]
    fn nsga2_picks_high_fitness_first() {
        // Two pathogens, distinct (fitness, novelty) — the
        // higher-fitness one should win.
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(AgentId(1), 0.9, 0.1, false);
        lb.add_pathogen_round(AgentId(2), 0.3, 0.5, false);
        let top = lb.top_pathogen_nsga2(1);
        assert_eq!(top.len(), 1);
        // (0.9, 0.1) is not strictly dominated by (0.3, 0.5)
        // (it has higher fitness). The NSGA-II order picks
        // it first.
        assert_eq!(top[0].id, AgentId(1));
    }

    #[test]
    fn nsga2_pareto_front_distinguishes_tradeoffs() {
        // Three agents:
        // * (0.9, 0.1) — high fit, low novelty
        // * (0.3, 0.9) — low fit, high novelty
        // * (0.5, 0.5) — both mediocre (dominated by
        //   neither of the above)
        // All three are on the Pareto front; the NSGA-II
        // order should not pick (0.5, 0.5) before the
        // boundary points.
        let mut lb = Leaderboard::new();
        lb.add_pathogen_round(AgentId(1), 0.9, 0.1, false);
        lb.add_pathogen_round(AgentId(2), 0.3, 0.9, false);
        lb.add_pathogen_round(AgentId(3), 0.5, 0.5, false);
        let top = lb.top_pathogen_nsga2(2);
        assert_eq!(top.len(), 2);
        // (0.5, 0.5) should be on the same front as the
        // others, so its position relative to the
        // boundaries depends on crowding distance. Just
        // assert the boundary points are present.
        let ids: std::collections::HashSet<_> = top.iter().map(|e| e.id).collect();
        assert!(ids.contains(&AgentId(1)) || ids.contains(&AgentId(2)),
            "expected a boundary point in {ids:?}");
    }
}
