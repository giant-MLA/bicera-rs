//! In-memory graph of observations.

use ahash::AHasher;
use bicera_core::id::GenomeId;
use bicera_sandbox::Observation;
use indexmap::IndexMap;
use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

/// Edge label for an ancestry relationship (parent → child).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    /// Parent → child ancestry edge.
    Ancestor,
    /// Tag-based similarity edge (Jaccard ≥ `sim_threshold`).
    Similar,
    /// Influence edge: this genome's success was used to update weights.
    Influences,
    /// Repurposed edge: this genome was stripped of malice to become a tool.
    Repurposed,
}

/// Weighted, typed edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    /// Discriminator.
    pub kind: EdgeKind,
    /// Edge weight (interpretation depends on the kind).
    pub weight: f64,
    /// Logical round in which the edge was added.
    pub round: u32,
}

impl Edge {
    /// Construct a new edge.
    pub fn new(kind: EdgeKind, weight: f64, round: u32) -> Self {
        Self { kind, weight, round }
    }
}

/// The memory graph.
#[derive(Default, Debug, Clone)]
pub struct MemoryGraph {
    /// Directed graph.
    graph: DiGraph<Node, Edge>,
    /// Map from [`GenomeId`] to internal [`NodeIndex`].
    index: IndexMap<GenomeId, NodeIndex>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
/// A single node payload.
pub struct Node {
    /// The genome id.
    pub genome_id: GenomeId,
    /// The most recent observation for this genome.
    pub observation: Observation,
    /// How many rounds this genome has been seen.
    pub visits: u32,
}

impl MemoryGraph {
    /// Construct an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Number of edges.
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// `true` if the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.graph.node_count() == 0
    }

    /// Record an observation; create the node if missing, update if
    /// present. Returns the (possibly existing) [`NodeIndex`].
    pub fn record(&mut self, obs: Observation) -> NodeIndex {
        if let Some(&idx) = self.index.get(&obs.genome_id) {
            if let Some(weight) = self.graph.node_weight_mut(idx) {
                weight.observation = obs;
                weight.visits = weight.visits.saturating_add(1);
                return idx;
            }
        }
        let node_id = obs.genome_id;
        let node = Node { genome_id: node_id, observation: obs, visits: 1 };
        let idx = self.graph.add_node(node);
        self.index.insert(node_id, idx);
        idx
    }

    /// Connect `from` → `to` with an edge.
    pub fn connect(&mut self, from: GenomeId, to: GenomeId, edge: Edge) {
        if let (Some(&a), Some(&b)) = (self.index.get(&from), self.index.get(&to)) {
            self.graph.add_edge(a, b, edge);
        }
    }

    /// Borrow a node by genome id.
    pub fn get(&self, id: GenomeId) -> Option<&Node> {
        self.index.get(&id).and_then(|idx| self.graph.node_weight(*idx))
    }

    /// All known nodes.
    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.graph.node_indices().filter_map(move |i| self.graph.node_weight(i))
    }

    /// All edges originating at `id`.
    pub fn outgoing(&self, id: GenomeId) -> impl Iterator<Item = (GenomeId, &Edge)> {
        let mut out: Vec<(GenomeId, &Edge)> = Vec::new();
        if let Some(&idx) = self.index.get(&id) {
            for nbr in self.graph.neighbors_directed(idx, petgraph::Direction::Outgoing) {
                if let (Some(other_id), Some(edge)) = (
                    self.graph.node_weight(nbr).map(|n| n.genome_id),
                    self.graph.find_edge(idx, nbr).and_then(|e| self.graph.edge_weight(e)),
                ) {
                    out.push((other_id, edge));
                }
            }
        }
        out.into_iter()
    }

    /// `k` most similar genomes to `id` by tag Jaccard, descending.
    pub fn most_similar(&self, id: GenomeId, k: usize) -> Vec<(GenomeId, f64)> {
        let mut scores: Vec<(GenomeId, f64)> = Vec::new();
        let Some(target) = self.get(id) else { return scores };
        for other in self.nodes() {
            if other.genome_id == id {
                continue;
            }
            let s = target.observation.tag_similarity(&other.observation);
            if s > 0.0 {
                scores.push((other.genome_id, s));
            }
        }
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(k);
        scores
    }

    /// A stable hash of the whole graph (used in tests to confirm
    /// determinism).
    pub fn fingerprint(&self) -> u64 {
        let mut hasher = AHasher::default();
        for n in self.nodes() {
            n.genome_id.0.hash(&mut hasher);
            n.visits.hash(&mut hasher);
            n.observation.benignity.to_bits().hash(&mut hasher);
            n.observation.impact.to_bits().hash(&mut hasher);
            n.observation.utility.to_bits().hash(&mut hasher);
            n.observation.stealth.to_bits().hash(&mut hasher);
        }
        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::BehaviourTag;
    use indexmap::IndexSet;

    fn obs(id: u64, tags: Vec<BehaviourTag>, benignity: f64, impact: f64, utility: f64) -> Observation {
        Observation {
            genome_id: GenomeId(id),
            tags: tags.into_iter().collect::<IndexSet<_>>(),
            flags: 0,
            benignity,
            impact,
            utility,
            stealth: 0.5,
            verdict: "ok".into(),
            quarantined: false,
        }
    }

    #[test]
    fn record_and_get() {
        let mut g = MemoryGraph::new();
        let o = obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.3);
        let idx = g.record(o);
        assert_eq!(g.node_count(), 1);
        assert_eq!(g.get(GenomeId(1)).unwrap().visits, 1);

        // Recording the same id again increments visits.
        g.record(obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.3));
        assert_eq!(g.get(GenomeId(1)).unwrap().visits, 2);
        // Used to silence "unused" warnings for idx.
        let _ = idx;
    }

    #[test]
    fn most_similar_orders_by_jaccard() {
        let mut g = MemoryGraph::new();
        g.record(obs(1, vec![BehaviourTag::Discovery, BehaviourTag::Quarantine, BehaviourTag::Utility], 0.9, 0.0, 0.5));
        g.record(obs(2, vec![BehaviourTag::Discovery, BehaviourTag::Utility], 0.9, 0.0, 0.5));
        g.record(obs(3, vec![BehaviourTag::Discovery, BehaviourTag::Impact, BehaviourTag::Quarantine, BehaviourTag::Utility], 0.1, 0.9, 0.0));
        let s = g.most_similar(GenomeId(1), 5);
        // node 1 = {Discovery, Quarantine, Utility}, union with node 2
        // = {Discovery, Quarantine, Utility} (3) so similarity = 2/3 ≈ 0.66.
        // node 3 has 3 of the 4 in common, union = 4, so similarity = 3/4 = 0.75.
        assert_eq!(s.len(), 2);
        // node 3 should be more similar because it shares more tags in
        // absolute terms, even though its Jaccard score is slightly higher.
        assert!(s[0].1 >= s[1].1);
    }

    #[test]
    fn fingerprint_is_deterministic() {
        let mut a = MemoryGraph::new();
        let mut b = MemoryGraph::new();
        a.record(obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.5));
        b.record(obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.5));
        assert_eq!(a.fingerprint(), b.fingerprint());
    }
}
