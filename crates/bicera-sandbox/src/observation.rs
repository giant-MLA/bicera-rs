//! Side-channel observation produced by the sandbox.

use bicera_core::genome::Genome;
use bicera_core::id::GenomeId;
use bicera_core::ir::BehaviourTag;
use bicera_core::phenotype::Phenotype;
use indexmap::IndexSet;
use serde::{Deserialize, Serialize};

/// A small, flat summary of a sandbox judgment. The memory graph stores
/// these as its primary edge payloads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    /// The id of the genome observed.
    pub genome_id: GenomeId,
    /// Coarse tags.
    pub tags: IndexSet<BehaviourTag>,
    /// Behavioural flags bitfield.
    pub flags: u32,
    /// Benignity score, in `[0, 1]`.
    pub benignity: f64,
    /// Impact score, in `[0, 1]`.
    pub impact: f64,
    /// Utility score, in `[0, 1]`.
    pub utility: f64,
    /// Stealth score, in `[0, 1]`.
    pub stealth: f64,
    /// Verdict string from the sandbox.
    pub verdict: String,
    /// Whether the sandbox considered the genome quarantined.
    pub quarantined: bool,
}

impl Observation {
    /// Build an observation from a genome and its phenotype.
    pub fn from(genome: &Genome, p: &Phenotype) -> Self {
        Self {
            genome_id: genome.id,
            tags: genome.tags(),
            flags: p.behaviors.bits(),
            benignity: p.scores.benignity,
            impact: p.scores.impact,
            utility: p.scores.utility,
            stealth: p.scores.stealth,
            verdict: p.verdict.clone(),
            quarantined: p.scores.quarantined,
        }
    }

    /// True iff this observation looks like a benign tool.
    pub fn is_tool(&self) -> bool {
        self.benignity >= 0.85 && self.utility >= 0.3
    }

    /// True iff this observation looks like a pathogen.
    pub fn is_pathogen(&self) -> bool {
        self.benignity < 0.4 || self.impact > 0.4
    }

    /// Jaccard-style similarity between two observations' tag sets.
    pub fn tag_similarity(&self, other: &Self) -> f64 {
        if self.tags.is_empty() && other.tags.is_empty() {
            return 1.0;
        }
        let intersection = self.tags.intersection(&other.tags).count() as f64;
        let union = self.tags.union(&other.tags).count() as f64;
        if union == 0.0 {
            0.0
        } else {
            intersection / union
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    use bicera_core::phenotype::{BehaviorFlags, Scores};

    fn make(tags: Vec<BehaviourTag>, benignity: f64, impact: f64) -> Observation {
        let g = Genome::new(
            GenomeId(1),
            vec![Trait::Noop],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap();
        let p = Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::NONE,
            scores: Scores { benignity, impact, ..Default::default() },
            verdict: "ok".into(),
        };
        let mut obs = Observation::from(&g, &p);
        obs.tags = tags.into_iter().collect();
        obs
    }

    #[test]
    fn jaccard_similarity() {
        let a = make(vec![BehaviourTag::Discovery, BehaviourTag::Quarantine], 0.9, 0.0);
        let b = make(vec![BehaviourTag::Discovery, BehaviourTag::Utility], 0.9, 0.0);
        // 1 of 3 in common
        let s = a.tag_similarity(&b);
        assert!((s - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn role_classification() {
        let tool = make(
            vec![BehaviourTag::Discovery, BehaviourTag::Quarantine],
            0.95,
            0.0,
        );
        // The observation was constructed with utility=0 (default Scores
        // in `make`). Re-classify with the matching score so we exercise
        // the *role* logic, not the score schema.
        let mut t = tool.clone();
        t.utility = 0.5;
        assert!(t.is_tool());
        let path = make(vec![BehaviourTag::Impact], 0.1, 0.9);
        assert!(path.is_pathogen());
    }
}
