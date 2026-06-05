//! Lineage tracker — a thin wrapper over [`MemoryGraph`] that maintains
//! parent → child relationships for the duration of a match.

use bicera_core::genome::Lineage;
use bicera_core::id::GenomeId;
use crate::graph::{Edge, EdgeKind, MemoryGraph};

/// Tracks parent → child edges, used by the wetware GA.
#[derive(Default, Debug, Clone)]
pub struct LineageTracker {
    /// Underlying graph.
    pub graph: MemoryGraph,
}

impl LineageTracker {
    /// New empty tracker.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a new genome as a child of its parents. Returns the
    /// internal node index.
    pub fn register_child(
        &mut self,
        child_id: GenomeId,
        lineage: &Lineage,
        observation: bicera_sandbox::Observation,
        round: u32,
    ) {
        self.graph.record(observation);
        for p in &lineage.parents {
            self.graph.connect(
                *p,
                child_id,
                Edge::new(EdgeKind::Ancestor, 1.0, round),
            );
        }
        if let Some(src) = lineage.repurposed_from {
            self.graph.connect(
                src,
                child_id,
                Edge::new(EdgeKind::Repurposed, 1.0, round),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Operator;
    use bicera_core::ir::BehaviourTag;
    use indexmap::IndexSet;

    fn obs(id: u64) -> bicera_sandbox::Observation {
        bicera_sandbox::Observation {
            genome_id: GenomeId(id),
            tags: IndexSet::from_iter([BehaviourTag::Discovery]),
            flags: 0,
            benignity: 0.9,
            impact: 0.0,
            utility: 0.5,
            stealth: 0.5,
            verdict: "ok".into(),
            quarantined: false,
        }
    }

    #[test]
    fn registers_ancestor_edge() {
        let mut t = LineageTracker::new();
        // The parents must be recorded as nodes first, otherwise the
        // graph cannot resolve the edge endpoints.
        t.graph.record(obs(1));
        t.graph.record(obs(2));
        let lineage = Lineage::child(vec![GenomeId(1), GenomeId(2)], Operator::Crossover);
        t.register_child(GenomeId(3), &lineage, obs(3), 1);
        let out: Vec<_> = t.graph.outgoing(GenomeId(1)).map(|(id, _)| id).collect();
        assert!(out.contains(&GenomeId(3)));
    }
}
