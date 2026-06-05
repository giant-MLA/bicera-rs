//! [`Genome`] and [`Lineage`].

use crate::id::{Generation, GenomeId};
use crate::ir::Trait;
use crate::Result;
use indexmap::IndexSet;
use serde::{Deserialize, Serialize};

/// A single candidate organism in the simulation.
///
/// Conceptually a small ordered program: a sequence of [`Trait`]s with a
/// recorded ancestry. The order matters because some traits only become
/// malicious *in combination* with later ones (e.g. `ScanFile` followed by
/// `Exfiltrate` looks like a stealer; `ScanFile` followed by
/// `QuarantineCandidate` looks like a defender).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genome {
    /// Unique identifier.
    pub id: GenomeId,
    /// The trait sequence. May not be empty.
    pub traits: Vec<Trait>,
    /// Generation index.
    pub generation: Generation,
    /// Ancestry.
    pub lineage: Lineage,
    /// Free-form tag, e.g. `"attacker.population.0"` or `"defender.derived.42"`.
    /// The arena uses this for filtering but does not interpret it.
    pub label: String,
}

impl Genome {
    /// Construct a new genome, validating basic invariants.
    pub fn new(id: GenomeId, traits: Vec<Trait>, generation: Generation, lineage: Lineage, label: impl Into<String>) -> Result<Self> {
        if traits.is_empty() {
            return Err(crate::error::BiceraError::InvalidGenome(
                "a genome must have at least one trait".into(),
            ));
        }
        Ok(Self { id, traits, generation, lineage, label: label.into() })
    }

    /// Number of traits in the genome.
    pub fn len(&self) -> usize {
        self.traits.len()
    }

    /// Whether the genome has no traits.
    pub fn is_empty(&self) -> bool {
        self.traits.is_empty()
    }

    /// Distinct tags used in the genome.
    pub fn tags(&self) -> IndexSet<crate::ir::BehaviourTag> {
        self.traits.iter().map(|t| t.tag()).collect()
    }

    /// True iff any trait is intrinsically harmful.
    pub fn has_harmful_trait(&self) -> bool {
        self.traits.iter().any(|t| t.is_harmful())
    }

    /// Count of utility traits (defensive-leaning operations).
    pub fn utility_trait_count(&self) -> usize {
        self.traits.iter().filter(|t| t.is_utility()).count()
    }

    /// A short, human-readable summary used in logs.
    pub fn summary(&self) -> String {
        let parts: Vec<String> = self.traits.iter().map(|t| t.describe()).collect();
        format!("{} [{}]", self.label, parts.join(" → "))
    }
}

/// Ancestry of a [`Genome`]. Cycles are not allowed.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lineage {
    /// The two parents, when this genome was produced by crossover. Empty
    /// for seed genomes.
    pub parents: Vec<GenomeId>,
    /// The mutation operators that produced this genome, in the order
    /// they were applied.
    pub operators: Vec<Operator>,
    /// If this genome was repurposed from a pathogen, the source id.
    pub repurposed_from: Option<GenomeId>,
}

impl Lineage {
    /// New empty lineage.
    pub fn new() -> Self {
        Self::default()
    }

    /// A lineage for a seed genome.
    pub fn seed() -> Self {
        Self::new()
    }

    /// A lineage for a child of `parents` produced by `op`.
    pub fn child(parents: Vec<GenomeId>, op: Operator) -> Self {
        Self { parents, operators: vec![op], repurposed_from: None }
    }

    /// Mark as a repurposed derivative of `source`.
    pub fn with_repurposed(mut self, source: GenomeId) -> Self {
        self.repurposed_from = Some(source);
        self
    }

    /// Append an operator (used when a chain of operations produces a
    /// genome from a single source).
    pub fn with_operator(mut self, op: Operator) -> Self {
        self.operators.push(op);
        self
    }
}

/// Operators that can produce a new genome from one or two parents.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operator {
    /// Single-point or uniform crossover.
    Crossover,
    /// Point mutation.
    Mutate,
    /// Insertion of a trait at a random position.
    Insert,
    /// Deletion of a trait.
    Delete,
    /// A repair pass performed by the immune agent.
    Repair,
    /// A quarantine-aware stripping pass.
    StripHarmful,
    /// Replacement of a trait with a benign alternative.
    Replace,
    /// Used for the base population.
    Seed,
    /// Repurposing pass by the immune agent.
    Repurpose,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t_scan() -> Trait {
        Trait::ScanFile { path_pattern: "*.log".into(), recursive: true }
    }
    fn t_alert() -> Trait {
        Trait::LogAlert { severity: 3, channel: "ops".into() }
    }
    fn t_persist() -> Trait {
        Trait::Persist { location: "registry".into() }
    }

    #[test]
    fn empty_genome_is_rejected() {
        let res = Genome::new(GenomeId(1), vec![], Generation(0), Lineage::seed(), "test");
        assert!(res.is_err());
    }

    #[test]
    fn harmful_detection() {
        let g = Genome::new(
            GenomeId(1),
            vec![t_scan(), t_persist()],
            Generation(0),
            Lineage::seed(),
            "x",
        )
        .unwrap();
        assert!(g.has_harmful_trait());
    }

    #[test]
    fn utility_count() {
        let g = Genome::new(
            GenomeId(1),
            vec![t_scan(), t_alert()],
            Generation(0),
            Lineage::seed(),
            "x",
        )
        .unwrap();
        assert_eq!(g.utility_trait_count(), 2);
    }
}
