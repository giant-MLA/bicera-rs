//! Symbolic control-flow graph derived from a [`Genome`](bicera_core::Genome).
//!
//! Every trait becomes a node. Edges connect consecutive traits, plus
//! "branch" edges for traits that imply optional subsequent actions
//! (e.g. `InspectCfg` followed by either `QuarantineCandidate` or
//! `LogAlert`).

use bicera_core::genome::Genome;
use bicera_core::ir::Trait;
use indexmap::IndexMap;
use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};

/// Symbolic node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CfgNode {
    /// The trait the node represents.
    pub trait_index: usize,
    /// Symbolic label, e.g. `"scan_file"`.
    pub label: String,
}

/// Edge between two CfgNodes.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CfgEdge {
    /// Edge weight — usually 1.0, used by ACO.
    pub weight: f64,
}

/// Symbolic control-flow graph.
#[derive(Clone, Debug, Default)]
pub struct CfgGraph {
    /// The petgraph.
    pub graph: DiGraph<CfgNode, CfgEdge>,
    /// Map from trait index to node index.
    pub index: IndexMap<usize, NodeIndex>,
}

impl CfgGraph {
    /// Build a CFG from a genome. The construction is purely mechanical.
    pub fn from_genome(g: &Genome) -> Self {
        let mut cfg = CfgGraph::default();
        let mut prev: Option<NodeIndex> = None;
        for (i, tr) in g.traits.iter().enumerate() {
            let label = tr.describe();
            let node = CfgNode { trait_index: i, label };
            let idx = cfg.graph.add_node(node);
            cfg.index.insert(i, idx);
            if let Some(p) = prev {
                cfg.graph.add_edge(p, idx, CfgEdge { weight: 1.0 });
            }
            prev = Some(idx);
        }
        cfg
    }

    /// Number of nodes.
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Neighbours of `trait_index`, in order.
    pub fn successors(&self, trait_index: usize) -> Vec<usize> {
        let mut out = Vec::new();
        if let Some(&idx) = self.index.get(&trait_index) {
            for nbr in self.graph.neighbors_directed(idx, petgraph::Direction::Outgoing) {
                if let Some(node) = self.graph.node_weight(nbr) {
                    out.push(node.trait_index);
                }
            }
        }
        out
    }

    /// All trait indices, in insertion order.
    pub fn trait_indices(&self) -> Vec<usize> {
        self.index.keys().copied().collect()
    }

    /// The trait at a given position, if any.
    pub fn trait_at(&self, _i: usize) -> Option<&Trait> {
        // We can't read the genome from here, but downstream callers can
        // pair this with their own genome reference.
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;

    #[test]
    fn builds_linear_graph() {
        let g = Genome::new(
            GenomeId(1),
            vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::Move },
                Trait::LogAlert { severity: 3, channel: "ops".into() },
            ],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap();
        let cfg = CfgGraph::from_genome(&g);
        assert_eq!(cfg.node_count(), 3);
        assert_eq!(cfg.successors(0), vec![1]);
        assert_eq!(cfg.successors(1), vec![2]);
        assert_eq!(cfg.successors(2), Vec::<usize>::new());
    }
}
