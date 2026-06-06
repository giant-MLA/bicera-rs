//! In-memory graph of observations.

use ahash::AHasher;
use bicera_core::id::GenomeId;
use bicera_core::ir::Trait;
use bicera_datasets::TraitEmbeddings;
use bicera_sandbox::Observation;
use indexmap::IndexMap;
use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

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
#[derive(Clone)]
pub struct MemoryGraph {
    /// Directed graph.
    graph: DiGraph<Node, Edge>,
    /// Map from [`GenomeId`] to internal [`NodeIndex`].
    index: IndexMap<GenomeId, NodeIndex>,
    /// Trait embeddings used to compute similarity between
    /// observations. `Arc` so cloning the graph shares the
    /// embedding table (it's 15×4 = 60 doubles; sharing is
    /// essentially free). The default is the corpus of
    /// hand-crafted seeds from `bicera-attacker::seed` plus
    /// the defender's `traits_for_tags` outputs.
    embeddings: Arc<TraitEmbeddings>,
}

impl std::fmt::Debug for MemoryGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryGraph")
            .field("nodes", &self.graph.node_count())
            .field("edges", &self.graph.edge_count())
            .field("embedding_dim", &self.embeddings.dim)
            .finish()
    }
}

impl Default for MemoryGraph {
    fn default() -> Self {
        Self {
            graph: DiGraph::new(),
            index: IndexMap::new(),
            embeddings: Arc::new(default_embeddings()),
        }
    }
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

    /// Construct a graph with a custom embedding set. The
    /// default constructor uses the hand-crafted seed corpus;
    /// pass an explicit `TraitEmbeddings` to use a different
    /// corpus or dimension.
    pub fn with_embeddings(embeddings: Arc<TraitEmbeddings>) -> Self {
        Self {
            graph: DiGraph::new(),
            index: IndexMap::new(),
            embeddings,
        }
    }

    /// Borrow the embedding table.
    pub fn embeddings(&self) -> &TraitEmbeddings {
        &self.embeddings
    }

    /// Replace the embedding table at runtime. Useful for
    /// server endpoints that hot-swap a researcher's trained
    /// embedding set.
    pub fn set_embeddings(&mut self, embeddings: Arc<TraitEmbeddings>) {
        self.embeddings = embeddings;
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

    /// Convenience accessor: borrow just the [`Observation`] for `id`.
    /// Equivalent to `self.get(id).map(|n| &n.observation)` but reads
    /// better at the call site when only the observation is needed
    /// (e.g. the defender's "is this prior node a tool?" check).
    pub fn get_observation(&self, id: GenomeId) -> Option<&Observation> {
        self.get(id).map(|n| &n.observation)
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

    /// `k` most similar genomes to `id` by **embedding cosine
    /// similarity**, descending.
    ///
    /// Replaces the old tag-Jaccard ranking. Cosine on learned
    /// embeddings captures semantic distance between tags
    /// (`CommandAndControl` and `Persistence` end up closer
    /// than either is to `Utility`), giving the social-
    /// influence selector a richer similarity signal.
    pub fn most_similar(&self, id: GenomeId, k: usize) -> Vec<(GenomeId, f64)> {
        let mut scores: Vec<(GenomeId, f64)> = Vec::new();
        let Some(target) = self.get(id) else { return scores };
        let target_tags: Vec<_> = target.observation.tags.iter().copied().collect();
        let target_emb = self.embeddings.observation_embedding_from_tags(&target_tags);
        for other in self.nodes() {
            if other.genome_id == id {
                continue;
            }
            let other_tags: Vec<_> = other.observation.tags.iter().copied().collect();
            let other_emb = self.embeddings.observation_embedding_from_tags(&other_tags);
            let s = TraitEmbeddings::cosine(&target_emb, &other_emb);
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

    /// Serialise the graph into a stable, JSON-friendly snapshot.
    /// Used by `bicera-server`'s `GET /api/swarm/:id/graph`
    /// endpoint to feed the UI's force-directed renderer.
    pub fn snapshot(&self) -> GraphSnapshot {
        // First pass: assign each petgraph node index a serial id
        // (the GenomeId is already u64-shaped but petgraph indices
        // can be re-used after a `remove_node`, so we synthesise a
        // fresh id space for the snapshot).
        let mut id_map: IndexMap<petgraph::graph::NodeIndex, u64> = IndexMap::new();
        let mut nodes: Vec<GraphNode> = Vec::with_capacity(self.graph.node_count());
        for ni in self.graph.node_indices() {
            let n = &self.graph[ni];
            let serial = (nodes.len() as u64) + 1;
            id_map.insert(ni, serial);
            let kind = classify_node(n);
            let label = format!(
                "g{} (v{}) {}",
                n.genome_id.0,
                n.visits,
                if n.observation.quarantined {
                    "Q"
                } else if n.observation.stealth > 0.5 {
                    "S"
                } else {
                    "."
                }
            );
            nodes.push(GraphNode {
                id: serial,
                genome_id: n.genome_id.0,
                kind,
                label,
                visits: n.visits,
                quarantined: n.observation.quarantined,
            });
        }
        let mut edges: Vec<GraphEdge> = Vec::with_capacity(self.graph.edge_count());
        for ei in self.graph.edge_indices() {
            let (a, b) = self.graph.edge_endpoints(ei).expect("edge index valid");
            let edge = &self.graph[ei];
            let from = id_map.get(&a).copied().unwrap_or(0);
            let to = id_map.get(&b).copied().unwrap_or(0);
            if from == 0 || to == 0 {
                continue;
            }
            edges.push(GraphEdge {
                from,
                to,
                kind: edge_kind_label(&edge.kind).to_string(),
                weight: edge.weight,
            });
        }
        GraphSnapshot { nodes, edges }
    }
}

/// Stable string for an edge kind. Used in JSON snapshots.
fn edge_kind_label(k: &EdgeKind) -> &'static str {
    match k {
        EdgeKind::Ancestor => "ancestor",
        EdgeKind::Similar => "similar",
        EdgeKind::Influences => "influences",
        EdgeKind::Repurposed => "repurposed",
    }
}

/// Classify a node by its observation: a tool is high-utility +
/// high-benignity, a pathogen is anything else.
fn classify_node(n: &Node) -> NodeKind {
    let o = &n.observation;
    if o.utility > 0.6 && o.benignity > 0.5 {
        NodeKind::Tool
    } else if o.stealth > 0.5 || o.impact > 0.3 {
        NodeKind::Pathogen
    } else {
        NodeKind::Other
    }
}

/// The default trait embedding corpus. The training set is
/// the hand-crafted seeds from `bicera-attacker::seed`
/// (Stealer, Ransomware, Trojan, Worm, NoopFiller,
/// EvasiveFiller) plus the defender's three representative
/// tool templates (a discovery+utility pack, a quarantine
/// pack, and an analysis pack).
///
/// Inlining the defender seeds here (rather than depending on
/// `bicera-defender`) avoids a cyclic crate dependency. The
/// `Self::traits_for_tags` mapping in the defender is the
/// source of truth for the *render* side; the corpus only
/// needs to cover the *representative trait co-occurrence*
/// pattern, which the templates below approximate.
fn default_corpus() -> Vec<Vec<Trait>> {
    use bicera_core::ir::{
        AntiAnalysisTrick, HashAlgo, PackAlgo, QuarantineStrategy,
    };
    vec![
        // Attacker seeds.
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::HashArtifact { algo: HashAlgo::Blake3, salt: Some(1) },
            Trait::Exfiltrate { destination: "remote".into(), compress: true },
        ],
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Encrypt { key_deriv: "rsa-aes".into() },
        ],
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: false },
            Trait::Persist { location: "service:foo".into() },
        ],
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::LateralMove { target: "peer-0".into() },
            Trait::PrivilegeEscalate { technique: "uac_bypass".into() },
        ],
        vec![Trait::Noop, Trait::Noop, Trait::Noop],
        vec![
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::Timing },
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::Debugger },
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::SandboxArtefact },
        ],
        // Defender templates.
        vec![
            Trait::FilePack { algo: PackAlgo::Deflate },
            Trait::LogAlert { severity: 3, channel: "ops".into() },
        ],
        vec![
            Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove },
            Trait::InspectCfg { depth: 4 },
        ],
    ]
}

/// Compute the default embedding table (used by `MemoryGraph::default`).
/// `std::sync::OnceLock` would let us cache the result, but the cost
/// of training on 8 genomes × ~3 traits is microseconds — recomputing
/// on every graph default is fine.
fn default_embeddings() -> TraitEmbeddings {
    TraitEmbeddings::train_from_seeds(&default_corpus(), 4)
}

/// A serialisable snapshot of a [`MemoryGraph`]. Returned by
/// [`MemoryGraph::snapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphSnapshot {
    /// All nodes, each with a stable `id` (1..=nodes.len()).
    pub nodes: Vec<GraphNode>,
    /// All directed edges, keyed by the `id`s in `nodes`.
    pub edges: Vec<GraphEdge>,
}

/// One node in a [`GraphSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphNode {
    /// Stable serial id (1-indexed).
    pub id: u64,
    /// The original `GenomeId` this node wraps.
    pub genome_id: u64,
    /// Role classification.
    pub kind: NodeKind,
    /// Human-readable label for the UI.
    pub label: String,
    /// How many times this genome has been observed.
    pub visits: u32,
    /// Whether the last observation was quarantined.
    pub quarantined: bool,
}

/// One edge in a [`GraphSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GraphEdge {
    /// Source node id (matches a `GraphNode::id`).
    pub from: u64,
    /// Target node id.
    pub to: u64,
    /// Edge kind as a string (`ancestor`, `similar`,
    /// `influences`, `repurposed`).
    pub kind: String,
    /// Edge weight.
    pub weight: f64,
}

/// Node role in a [`GraphSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    /// High-utility, high-benignity — i.e. a defender tool.
    Tool,
    /// Stealthy or impactful — i.e. a pathogen.
    Pathogen,
    /// Anything else.
    Other,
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
    fn most_similar_uses_cosine_on_embeddings() {
        // Build a graph with two observations: one that
        // matches the corpus's stealer pattern (ScanFile +
        // HashArtifact + Exfiltrate) and one that's a noop.
        // The stealer should be more similar to itself than to
        // the noop, and the cosine-based ranking should
        // produce non-zero similarities.
        let mut g = MemoryGraph::new();
        g.record(obs(1, vec![BehaviourTag::Discovery, BehaviourTag::Utility, BehaviourTag::Exfiltration], 0.5, 0.6, 0.4));
        g.record(obs(2, vec![BehaviourTag::Neutral], 0.5, 0.0, 0.0));
        let s = g.most_similar(GenomeId(1), 5);
        // node 2 is a Noop-ish observation; node 1 is a
        // discovery+exfiltration observation. They should not
        // be identical (the embeddings encode that).
        assert_eq!(s.len(), 1);
        assert!(s[0].0 == GenomeId(2));
        // The similarity is bounded and finite.
        assert!(s[0].1.is_finite());
        assert!(s[0].1 > 0.0);
    }

    #[test]
    fn graph_with_custom_embeddings_uses_them() {
        // Build a graph with a custom embedding set trained
        // on the full default corpus but at a different
        // dimension. The embeddings should be the same one
        // we passed in (not the default dim=4 one), and
        // `most_similar` should produce a similarity score
        // for the cross-tag observation.
        let corpus: Vec<Vec<Trait>> = vec![
            vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::HashArtifact { algo: bicera_core::ir::HashAlgo::Blake3, salt: None },
                Trait::Exfiltrate { destination: "r".into(), compress: true },
            ],
            vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::Encrypt { key_deriv: "k".into() },
            ],
            vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::Persist { location: "x".into() },
            ],
        ];
        let emb = Arc::new(TraitEmbeddings::train_from_seeds(&corpus, 2));
        let mut g = MemoryGraph::with_embeddings(emb);
        g.record(obs(1, vec![BehaviourTag::Discovery, BehaviourTag::Exfiltration], 0.5, 0.6, 0.4));
        g.record(obs(2, vec![BehaviourTag::Discovery, BehaviourTag::Impact], 0.5, 0.6, 0.4));
        // Custom dim wins.
        assert_eq!(g.embeddings().dim, 2);
        let s = g.most_similar(GenomeId(1), 5);
        // Self-similarity isn't included (the loop skips
        // `id`), so we expect exactly one entry with a
        // finite cosine.
        assert_eq!(s.len(), 1);
        assert!(s[0].1.is_finite());
    }

    #[test]
    fn fingerprint_is_deterministic() {
        let mut a = MemoryGraph::new();
        let mut b = MemoryGraph::new();
        a.record(obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.5));
        b.record(obs(1, vec![BehaviourTag::Discovery], 0.9, 0.0, 0.5));
        assert_eq!(a.fingerprint(), b.fingerprint());
    }

    #[test]
    fn get_observation_is_a_convenience_over_get() {
        let mut g = MemoryGraph::new();
        g.record(obs(7, vec![BehaviourTag::Utility], 0.99, 0.0, 0.5));
        let o = g.get_observation(GenomeId(7)).unwrap();
        assert!((o.utility - 0.5).abs() < 1e-9);
        assert!(g.get_observation(GenomeId(999)).is_none());
    }

    #[test]
    fn snapshot_round_trips_through_serde() {
        let mut g = MemoryGraph::new();
        g.record(obs(1, vec![BehaviourTag::Discovery], 0.1, 0.7, 0.3));
        g.record(obs(2, vec![BehaviourTag::Utility], 0.9, 0.0, 0.8));
        g.connect(
            GenomeId(1),
            GenomeId(2),
            Edge::new(EdgeKind::Repurposed, 1.0, 0),
        );
        let snap = g.snapshot();
        assert_eq!(snap.nodes.len(), 2);
        assert_eq!(snap.edges.len(), 1);
        // Serial ids are 1-indexed and unique.
        let ids: Vec<u64> = snap.nodes.iter().map(|n| n.id).collect();
        assert_eq!(ids, vec![1, 2]);
        // Edge endpoints reference real serial ids.
        assert!(ids.contains(&snap.edges[0].from));
        assert!(ids.contains(&snap.edges[0].to));
        // JSON round-trips.
        let json = serde_json::to_string(&snap).expect("serialise");
        let back: GraphSnapshot = serde_json::from_str(&json).expect("parse");
        assert_eq!(back, snap);
    }
}
