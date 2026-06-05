//! [`Tool`] — a benign derivative of a genome, with a stated intended use.

use crate::fitness::DefenderFitness;
use crate::genome::Genome;
use crate::id::GenomeId;
use crate::phenotype::Phenotype;
use crate::{BiceraError, Result, ToolId};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The reason a tool exists — populated by the immune agent and used by
/// the arena for telemetry.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IntendedUse {
    /// A short identifier, e.g. `"vuln_scanner"`, `"file_packer"`, `"ids_rule"`.
    pub purpose: String,
    /// A longer human-readable description.
    pub description: String,
}

impl IntendedUse {
    /// Build a new intended use.
    pub fn new(purpose: impl Into<String>, description: impl Into<String>) -> Self {
        Self { purpose: purpose.into(), description: description.into() }
    }
}

impl fmt::Display for IntendedUse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.purpose, self.description)
    }
}

/// A benign tool derived from one or more genomes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    /// Unique id.
    pub id: ToolId,
    /// The benign genome that backs the tool.
    pub genome: Genome,
    /// Phenotype as judged by the sandbox.
    pub phenotype: Phenotype,
    /// Defender fitness at the moment of emission.
    pub fitness: DefenderFitness,
    /// Stated intended use.
    pub intended_use: IntendedUse,
    /// The pathogen genome that was the source of the repurposing.
    pub repurposed_from: Option<GenomeId>,
}

impl Tool {
    /// Construct a new tool, ensuring the phenotype is actually a tool.
    pub fn new(
        id: ToolId,
        genome: Genome,
        phenotype: Phenotype,
        fitness: DefenderFitness,
        intended_use: IntendedUse,
        repurposed_from: Option<GenomeId>,
    ) -> Result<Self> {
        if !phenotype.is_tool() {
            return Err(BiceraError::InvalidGenome(format!(
                "attempt to mint a tool from a non-tool phenotype (benignity={}, utility={})",
                phenotype.scores.benignity, phenotype.scores.utility,
            )));
        }
        Ok(Self { id, genome, phenotype, fitness, intended_use, repurposed_from })
    }

    /// A short display name: `tool-id (purpose)`.
    pub fn display_name(&self) -> String {
        format!("{} ({})", self.id, self.intended_use.purpose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::DefenderFitness;
    use crate::phenotype::{BehaviorFlags, Scores};
    use crate::id::Generation;
    use crate::genome::Lineage;
    use crate::ir::Trait;

    fn dummy_genome() -> Genome {
        Genome::new(
            crate::id::GenomeId(1),
            vec![Trait::LogAlert { severity: 3, channel: "ops".into() }],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap()
    }

    fn tool_phenotype() -> Phenotype {
        Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::ALERT,
            scores: Scores { benignity: 0.99, utility: 0.5, ..Default::default() },
            verdict: "ok".into(),
        }
    }

    #[test]
    fn mints_tools() {
        let g = dummy_genome();
        let p = tool_phenotype();
        let fit = DefenderFitness { utility: 0.5, benignity: 0.99, latency: 0.0, total: 1.49 };
        let t = Tool::new(
            ToolId(1),
            g,
            p,
            fit,
            IntendedUse::new("ids_rule", "rule of thumb"),
            None,
        )
        .unwrap();
        assert!(t.display_name().contains("ids_rule"));
    }

    #[test]
    fn rejects_non_tool_phenotype() {
        let g = dummy_genome();
        let mut p = tool_phenotype();
        p.scores.benignity = 0.1;
        let fit = DefenderFitness { utility: 0.0, benignity: 0.1, latency: 0.0, total: 0.1 };
        assert!(Tool::new(
            ToolId(2),
            g,
            p,
            fit,
            IntendedUse::new("x", "x"),
            None,
        )
        .is_err());
    }
}
