//! The two main agents in the simulation: pathogen (attacker) and immune
//! (defender).

use crate::fitness::{DefenderFitness, PathogenFitness};
use crate::id::GenomeId;
use crate::phenotype::Phenotype;
use crate::tool::Tool;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Identifier of a long-lived agent (pathogen or immune).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AgentId(pub u32);

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "agent-{:04}", self.0)
    }
}

/// Which side of the arms race an agent is on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentRole {
    /// The attacker / pathogen.
    Pathogen,
    /// The defender / immune.
    Immune,
}

impl fmt::Display for AgentRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AgentRole::Pathogen => f.write_str("pathogen"),
            AgentRole::Immune => f.write_str("immune"),
        }
    }
}

/// What the arena learns from a single round.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchOutcome {
    /// Genome the pathogen submitted.
    pub pathogen_genome: GenomeId,
    /// Phenotype the sandbox produced from it.
    pub pathogen_phenotype: Phenotype,
    /// Fitness assigned to the pathogen.
    pub pathogen_fitness: PathogenFitness,

    /// Tools the immune agent produced (zero or more).
    pub tools: Vec<Tool>,
    /// Best defender fitness in the round.
    pub best_defender_fitness: DefenderFitness,

    /// Whether the immune agent successfully quarantined the pathogen.
    pub quarantined: bool,
    /// Whether the immune agent evaded by the pathogen.
    pub evaded: bool,
}

/// A long-lived agent interface. The pathogen and immune agents
/// implement this differently but expose the same high-level shape.
pub trait Agent {
    /// The role of this agent.
    fn role(&self) -> AgentRole;
    /// Stable id.
    fn id(&self) -> AgentId;
    /// Human-readable name (used in telemetry).
    fn name(&self) -> &str;
    /// Number of genomes in the agent's current working population.
    fn population_size(&self) -> usize;
}
