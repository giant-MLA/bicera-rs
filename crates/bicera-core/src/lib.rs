//! # bicera-core
//!
//! Foundational types for the Bio-Digital Co-Evolutionary Repurposing
//! Architecture (BICERA).
//!
//! Everything in this crate is *symbolic*. There are no real executable
//! payloads, exploit primitives, or evasion techniques. Agents in the system
//! manipulate a small, well-typed set of abstract operations — called
//! [`ir::Trait`]s — that mimic the *shape* of cyber behaviour without
//! providing any mechanism to actually carry it out.
//!
//! See the top-level `README.md` and `docs/architecture.md` for the
//! high-level design.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod agent;
pub mod error;
pub mod fitness;
pub mod genome;
pub mod id;
pub mod ir;
pub mod phenotype;
pub mod rng;
pub mod telemetry;
pub mod tool;
pub mod validated;

pub use agent::{Agent, AgentId, AgentRole, MatchOutcome};
pub use error::{BiceraError, Result};
pub use fitness::{DefenderFitness, Fitness, PathogenFitness};
pub use genome::{Genome, Lineage};
pub use id::{Generation, GenomeId, MatchId, RoundId, ToolId};
pub use ir::{HashAlgo, QuarantineStrategy, SymbolicAction, Trait};
pub use phenotype::{BehaviorFlags, Phenotype, Scores};
pub use rng::DeterministicRng;
pub use telemetry::{Event, EventKind, TelemetryLog};
pub use tool::{IntendedUse, Tool};
pub use validated::{validate_batch, GenomeValidator, ValidatedGenome, ValidationFailure};
