//! "Social influence" — a lightweight concept where high-fitness
//! observations nudge the policy weights of an agent. Adapted from the
//! MiroFish-style agent simulation pattern: agents share an influence
//! store, and successful genomes pull future policies in their
//! direction.

use ahash::AHasher;
use bicera_core::id::GenomeId;
use bicera_sandbox::Observation;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

/// One influence edge: a *source* genome nudges a *consumer*'s weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InfluenceEdge {
    /// The genome that did the influencing.
    pub source: GenomeId,
    /// The agent role that received the influence.
    pub role: bicera_core::agent::AgentRole,
    /// A small weight in `[-1, 1]`.
    pub delta: f64,
    /// The round in which the influence was emitted.
    pub round: u32,
}

/// Bookkeeping for influence updates.
#[derive(Default, Debug, Clone, Serialize, Deserialize)]
pub struct InfluenceStore {
    edges: Vec<InfluenceEdge>,
    by_source: IndexMap<GenomeId, usize>,
}

impl InfluenceStore {
    /// New empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an influence edge.
    pub fn push(&mut self, edge: InfluenceEdge) {
        if let Some(slot) = self.by_source.get_mut(&edge.source) {
            *slot += 1;
        } else {
            self.by_source.insert(edge.source, 1);
        }
        self.edges.push(edge);
    }

    /// All edges originating at `source`.
    pub fn from_source(&self, source: GenomeId) -> impl Iterator<Item = &InfluenceEdge> {
        self.edges.iter().filter(move |e| e.source == source)
    }

    /// Total mass of influence emitted by `source`.
    pub fn mass_from(&self, source: GenomeId) -> f64 {
        self.edges.iter().filter(|e| e.source == source).map(|e| e.delta.abs()).sum()
    }

    /// A stable hash of the store's contents.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        for e in &self.edges {
            e.source.0.hash(&mut h);
            e.round.hash(&mut h);
            e.delta.to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// Top `k` sources by total mass, descending.
    pub fn top_sources(&self, k: usize) -> Vec<(GenomeId, f64)> {
        let mut by_src: IndexMap<GenomeId, f64> = IndexMap::new();
        for e in &self.edges {
            *by_src.entry(e.source).or_insert(0.0) += e.delta.abs();
        }
        let mut v: Vec<_> = by_src.into_iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(k);
        v
    }
}

/// Helper: a single `Observation`'s worth of influence.
pub fn influence_from(
    obs: &Observation,
    role: bicera_core::agent::AgentRole,
    round: u32,
) -> InfluenceEdge {
    use bicera_core::agent::AgentRole::*;
    let delta = match role {
        Pathogen => 0.6 * obs.impact + 0.4 * obs.stealth - 0.5 * obs.benignity,
        Immune => 0.6 * obs.utility + 0.4 * obs.benignity - 0.5 * obs.impact,
    };
    InfluenceEdge { source: obs.genome_id, role, delta, round }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::agent::AgentRole;
    use bicera_core::ir::BehaviourTag;
    use indexmap::IndexSet;

    fn obs(id: u64, utility: f64, benignity: f64) -> Observation {
        Observation {
            genome_id: GenomeId(id),
            tags: IndexSet::from_iter([BehaviourTag::Discovery]),
            flags: 0,
            benignity,
            impact: 0.5,
            utility,
            stealth: 0.5,
            verdict: "ok".into(),
            quarantined: false,
        }
    }

    #[test]
    fn immune_prefers_high_utility_high_benignity() {
        let o = obs(1, 0.9, 0.95);
        let e = influence_from(&o, AgentRole::Immune, 0);
        assert!(e.delta > 0.0);
    }

    #[test]
    fn pathogen_prefers_low_benignity() {
        let o = obs(2, 0.0, 0.1);
        let e = influence_from(&o, AgentRole::Pathogen, 0);
        assert!(e.delta > 0.0);
    }

    #[test]
    fn fingerprint_changes_with_input() {
        let mut a = InfluenceStore::new();
        let mut b = InfluenceStore::new();
        a.push(influence_from(&obs(1, 0.5, 0.5), AgentRole::Immune, 0));
        b.push(influence_from(&obs(2, 0.5, 0.5), AgentRole::Immune, 0));
        assert_ne!(a.fingerprint(), b.fingerprint());
    }
}
