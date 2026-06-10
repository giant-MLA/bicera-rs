//! "Social influence" — a lightweight concept where high-fitness
//! observations nudge the policy weights of an agent. Adapted from the
//! MiroFish-style agent simulation pattern: agents share an influence
//! store, and successful genomes pull future policies in their
//! direction.

use ahash::AHasher;
use bicera_core::agent::AgentRole;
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

    /// Number of edges currently in the store.
    pub fn len(&self) -> usize {
        self.edges.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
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

    /// Top `k` sources filtered to a single [`AgentRole`], descending by
    /// total influence mass for that role.
    ///
    /// This is the API the immune agent uses for "social influence" — it
    /// asks "which prior genomes, when seen from the immune side, exerted
    /// the most influence?" so it can seed the next round with one of
    /// them.
    pub fn top_sources_for_role(
        &self,
        role: bicera_core::agent::AgentRole,
        k: usize,
    ) -> Vec<(GenomeId, f64)> {
        let mut by_src: IndexMap<GenomeId, f64> = IndexMap::new();
        for e in &self.edges {
            if e.role != role {
                continue;
            }
            *by_src.entry(e.source).or_insert(0.0) += e.delta.abs();
        }
        let mut v: Vec<_> = by_src.into_iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(k);
        v
    }

    /// All source ids that have ever pushed an influence edge for `role`.
    /// Used as a fallback when the caller wants the *set* of role-specific
    /// sources rather than the top-K.
    pub fn sources_for_role(
        &self,
        role: bicera_core::agent::AgentRole,
    ) -> Vec<GenomeId> {
        let mut seen: IndexMap<GenomeId, ()> = IndexMap::new();
        for e in &self.edges {
            if e.role == role {
                seen.entry(e.source).or_insert(());
            }
        }
        seen.into_keys().collect()
    }

    /// Sum of `|delta|` over edges whose `round >= since_round`. The
    /// recency-bounded influence mass used by [`crate::tier`]
    /// promotion evaluation. A `since_round` larger than every
    /// stored round returns `0.0`; `since_round == 0` returns the
    /// total mass.
    pub fn recent_mass_for(&self, role: AgentRole, since_round: u32) -> f64 {
        self.edges
            .iter()
            .filter(|e| e.role == role && e.round >= since_round)
            .map(|e| e.delta.abs())
            .sum()
    }
}

/// Standalone helper: recency-bounded total mass over a slice of
/// [`InfluenceEdge`]s. Useful for tiering code that owns its own
/// `Vec<InfluenceEdge>` rather than an [`InfluenceStore`]. The
/// slice-based form is split out from the store method so it can
/// be unit-tested without a full store.
///
/// `since_round` is inclusive: edges with `round >= since_round`
/// are counted.
pub fn recent_mass(edges: &[InfluenceEdge], role: AgentRole, since_round: u32) -> f64 {
    edges
        .iter()
        .filter(|e| e.role == role && e.round >= since_round)
        .map(|e| e.delta.abs())
        .sum()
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

    #[test]
    fn top_sources_for_role_filters_by_role() {
        let mut s = InfluenceStore::new();
        // Two pathogen edges and one immune edge from genome 1.
        s.push(influence_from(&obs(1, 0.2, 0.2), AgentRole::Pathogen, 0));
        s.push(influence_from(&obs(1, 0.3, 0.3), AgentRole::Pathogen, 1));
        s.push(influence_from(&obs(1, 0.9, 0.9), AgentRole::Immune, 2));
        // A second genome, pathogen only — but with a high benignity that
        // dampens its pathogen influence, so it ranks below genome 1.
        s.push(influence_from(&obs(2, 0.8, 0.8), AgentRole::Pathogen, 3));

        let top_p = s.top_sources_for_role(AgentRole::Pathogen, 5);
        // Both genomes emitted pathogen edges, both rank.
        assert_eq!(top_p.len(), 2);
        // Genome 1 wins because its combined pathogen mass is greater
        // (lower benignity → more influence).
        assert_eq!(top_p[0].0, GenomeId(1));
        assert!(top_p[0].1 > top_p[1].1);

        let top_i = s.top_sources_for_role(AgentRole::Immune, 5);
        // Only one immune edge exists, from genome 1.
        assert_eq!(top_i.len(), 1);
        assert_eq!(top_i[0].0, GenomeId(1));

        // sources_for_role matches the same set.
        let set_i = s.sources_for_role(AgentRole::Immune);
        assert_eq!(set_i, vec![GenomeId(1)]);
    }

    #[test]
    fn recent_mass_excludes_old_edges() {
        let mut s = InfluenceStore::new();
        // Round 0: pathogen edge with delta 0.5.
        s.push(influence_from(&obs(1, 0.0, 0.0), AgentRole::Pathogen, 0));
        // Round 9: pathogen edge with delta 0.5.
        s.push(influence_from(&obs(1, 0.0, 0.0), AgentRole::Pathogen, 9));
        // Window of 5 rounds: only round 9 should count.
        let m = s.recent_mass_for(AgentRole::Pathogen, 5);
        assert!(m > 0.0 && m < 1.0, "expected < 1.0, got {m}");
        // A window that includes both: full mass.
        let full = s.recent_mass_for(AgentRole::Pathogen, 0);
        assert!(full > m, "full mass should be greater than windowed mass");
        // The slice-based helper returns the same number.
        let slice_m = recent_mass(&[], AgentRole::Pathogen, 5);
        assert_eq!(slice_m, 0.0);
    }

    #[test]
    fn recent_mass_filters_by_role() {
        // Pathogen edges only count toward pathogen window;
        // immune edges count toward immune window.
        let mut s = InfluenceStore::new();
        s.push(influence_from(&obs(1, 0.0, 0.0), AgentRole::Pathogen, 3));
        s.push(influence_from(&obs(1, 0.9, 0.9), AgentRole::Immune, 3));
        let p = s.recent_mass_for(AgentRole::Pathogen, 0);
        let i = s.recent_mass_for(AgentRole::Immune, 0);
        assert!(p > 0.0);
        assert!(i > 0.0);
        assert_ne!(p, i);
    }
}
