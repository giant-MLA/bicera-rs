//! Ant-colony optimisation over a [`CfgGraph`](crate::cfg::CfgGraph).
//!
//! The immune agent uses ACO to "sniff" a pathogen's CFG. Each ant
//! walks the graph; the path with the most `analysis`-tagged nodes
//! receives a pheromone boost. After a few iterations, the highest-
//! pheromone edges form a "sketch" of where the defender should
//! intervene.

use crate::cfg::CfgGraph;
use ahash::AHasher;
use bicera_core::ir::BehaviourTag;
use petgraph::graph::NodeIndex;
use rand::seq::IteratorRandom;
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

/// A pheromone-weighted edge in the CFG.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PheromoneEdge {
    /// Pheromone level, in `[0, +inf)`.
    pub tau: f64,
    /// Static heuristic, in `[0, 1]`. Higher is more attractive.
    pub eta: f64,
}

impl Default for PheromoneEdge {
    fn default() -> Self {
        Self { tau: 1.0, eta: 0.5 }
    }
}

/// ACO state.
#[derive(Clone, Debug)]
pub struct AntColony {
    /// Pheromone per CFG edge, indexed by `(u, v)` in petgraph order.
    pub pheromone: Vec<PheromoneEdge>,
    /// How strongly pheromone decays per iteration.
    pub rho: f64,
    /// Pheromone deposited per ant on the best path.
    pub q: f64,
}

impl Default for AntColony {
    fn default() -> Self {
        Self::new(0.1, 1.0)
    }
}

impl AntColony {
    /// Construct a colony with the given evaporation and deposit
    /// parameters. Pheromone values default to 1.0 / `eta=0.5`.
    pub fn new(rho: f64, q: f64) -> Self {
        Self { pheromone: Vec::new(), rho, q }
    }

    /// (Re-)initialise the pheromone table from a CFG.
    pub fn reset(&mut self, cfg: &CfgGraph) {
        self.pheromone = Vec::with_capacity(cfg.graph.edge_count());
        for _idx in cfg.graph.edge_indices() {
            self.pheromone.push(PheromoneEdge::default());
        }
    }

    /// Run `iters` ant walks, each of length `max_steps` at most. The
    /// returned vector is a list of pheromone levels in petgraph edge
    /// order.
    pub fn run<R: RngCore>(
        &mut self,
        cfg: &CfgGraph,
        iters: usize,
        max_steps: usize,
        rng: &mut R,
    ) -> Vec<f64> {
        if cfg.graph.edge_count() == 0 {
            return Vec::new();
        }
        // Reset pheromone to 1.0 if this is the first call.
        if self.pheromone.len() != cfg.graph.edge_count() {
            self.reset(cfg);
        }

        for _ in 0..iters {
            // For each ant, walk the graph and pick a path.
            let mut best: Option<(f64, Vec<(usize, usize)>)> = None;
            for _ant in 0..8 {
                let path = self.walk(cfg, max_steps, rng);
                let score = self.score_path(cfg, &path);
                if best.as_ref().map_or(true, |b| score > b.0) {
                    best = Some((score, path));
                }
            }
            if let Some((score, path)) = best {
                self.deposit(&path, score);
            }
            self.evaporate();
        }
        self.pheromone.iter().map(|p| p.tau).collect()
    }

    fn walk<R: RngCore>(
        &self,
        cfg: &CfgGraph,
        max_steps: usize,
        rng: &mut R,
    ) -> Vec<(usize, usize)> {
        let mut path: Vec<(usize, usize)> = Vec::new();
        let node_indices: Vec<NodeIndex> = cfg.graph.node_indices().collect();
        if node_indices.is_empty() {
            return path;
        }
        let mut current = *node_indices.iter().choose(rng).unwrap();
        for _ in 0..max_steps {
            let neighbours: Vec<NodeIndex> = cfg
                .graph
                .neighbors_directed(current, petgraph::Direction::Outgoing)
                .collect();
            if neighbours.is_empty() {
                break;
            }
            // Pick by pheromone × heuristic.
            let total: f64 = neighbours
                .iter()
                .map(|n| {
                    let edge_idx = cfg.graph.find_edge(current, *n).unwrap_or(petgraph::graph::EdgeIndex::new(0));
                    let p = self.pheromone.get(edge_idx.index()).copied().unwrap_or_default();
                    p.tau.max(0.0001) * p.eta.max(0.0001)
                })
                .sum();
            let r: f64 = rng.gen_range(0.0..total.max(0.0001));
            let mut acc = 0.0;
            let mut chosen = neighbours[0];
            for n in &neighbours {
                let edge_idx = cfg.graph.find_edge(current, *n).unwrap_or(petgraph::graph::EdgeIndex::new(0));
                let p = self.pheromone.get(edge_idx.index()).copied().unwrap_or_default();
                acc += p.tau.max(0.0001) * p.eta.max(0.0001);
                if acc >= r {
                    chosen = *n;
                    break;
                }
            }
            let edge_idx = cfg.graph.find_edge(current, chosen).unwrap_or(petgraph::graph::EdgeIndex::new(0));
            path.push((edge_idx.index(), current.index()));
            current = chosen;
        }
        path
    }

    fn score_path(&self, cfg: &CfgGraph, path: &[(usize, usize)]) -> f64 {
        // Reward visiting `analysis`-tagged and `quarantine`-tagged
        // nodes; penalise persistence / impact / exfiltration.
        let mut score = 0.0;
        for (_, n_idx) in path {
            if let Some(node) = cfg.graph.node_weight(NodeIndex::new(*n_idx)) {
                let traits = behaviour_to_score(node);
                score += traits;
            }
        }
        score.max(0.0)
    }

    fn deposit(&mut self, path: &[(usize, usize)], score: f64) {
        for (edge_idx, _) in path {
            if let Some(p) = self.pheromone.get_mut(*edge_idx) {
                p.tau += self.q * score.max(0.0) / (path.len() as f64 + 1.0);
            }
        }
    }

    fn evaporate(&mut self) {
        for p in &mut self.pheromone {
            p.tau *= 1.0 - self.rho;
        }
    }

    /// Hash the pheromone table for tests.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        for p in &self.pheromone {
            p.tau.to_bits().hash(&mut h);
            p.eta.to_bits().hash(&mut h);
        }
        h.finish()
    }
}

fn behaviour_to_score(node: &crate::cfg::CfgNode) -> f64 {
    // Without a direct tag table we use a keyword heuristic on the
    // label. This is good enough for the symbolic IR where labels are
    // stable, well-known strings.
    let label = &node.label;
    if label.starts_with("inspect_cfg")
        || label.starts_with("hash_artifact")
        || label.starts_with("scan_file")
        || label.starts_with("quarantine_candidate")
        || label.starts_with("log_alert")
    {
        1.0
    } else if label.starts_with("anti_analysis") || label.starts_with("log_clear") {
        0.2
    } else {
        -0.2
    }
}

#[allow(dead_code)]
fn _suppress(_: BehaviourTag) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::CfgGraph;
    use bicera_core::genome::{Genome, Lineage};
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    use rand::SeedableRng;

    fn genome(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn pheromone_changes_after_run() {
        let g = genome(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::InspectCfg { depth: 4 },
            Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::Move },
            Trait::LogAlert { severity: 1, channel: "ops".into() },
        ]);
        let cfg = CfgGraph::from_genome(&g);
        let mut colony = AntColony::new(0.1, 1.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let _taus = colony.run(&cfg, 5, 8, &mut rng);
        assert!(!colony.pheromone.is_empty());
        // At least one pheromone level should have moved above the
        // initial value of 1.0.
        assert!(colony.pheromone.iter().any(|p| p.tau > 1.0 + 1e-9));
    }
}
