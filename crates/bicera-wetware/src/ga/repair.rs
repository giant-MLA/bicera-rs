//! Repair operators — used by the immune agent to strip harmful traits.

use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::GenomeId;
use bicera_core::ir::Trait;

/// Common interface.
pub trait Repair {
    /// Apply the repair pass and return the (possibly modified) child.
    fn apply(&self, genome: &Genome) -> Genome;
}

/// Strip every trait that is intrinsically harmful, keeping the rest.
/// The lineage gets a [`Operator::StripHarmful`] marker.
pub struct StripHarmful;

impl Repair for StripHarmful {
    fn apply(&self, genome: &Genome) -> Genome {
        let mut kept: Vec<Trait> = genome.traits.iter().filter(|t| !t.is_harmful()).cloned().collect();
        // Always keep at least one trait.
        if kept.is_empty() {
            kept.push(Trait::LogAlert { severity: 1, channel: "ops".into() });
        }
        let id = GenomeId::from_seed(genome.id.0, "strip");
        let mut lineage = Lineage::child(vec![genome.id], Operator::StripHarmful);
        if let Some(src) = genome.lineage.repurposed_from {
            lineage = lineage.with_repurposed(src);
        } else {
            lineage = lineage.with_repurposed(genome.id);
        }
        let gen = genome.generation.next();
        Genome::new(id, kept, gen, lineage, genome.label.clone()).unwrap_or_else(|_| genome.clone())
    }
}

/// No-op repair.
pub struct NoRepair;

impl Repair for NoRepair {
    fn apply(&self, genome: &Genome) -> Genome {
        genome.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn strips_harmful_traits() {
        let parent = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Persist { location: "x".into() },
            Trait::LogAlert { severity: 1, channel: "ops".into() },
        ]);
        let child = StripHarmful.apply(&parent);
        assert_eq!(child.traits.len(), 2);
        assert!(!child.has_harmful_trait());
        assert_eq!(child.lineage.repurposed_from, Some(parent.id));
    }
}
