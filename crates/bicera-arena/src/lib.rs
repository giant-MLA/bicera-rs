//! The co-evolutionary arena.
//!
//! The arena orchestrates a single match between the pathogen agent and
//! the immune agent. Each round:
//!
//! 1. The pathogen submits a genome.
//! 2. The sandbox judges it into a phenotype.
//! 3. The immune agent analyses the genome, attempts to repurpose it,
//!    and mints zero or more [`Tool`](bicera_core::Tool)s.
//! 4. Both agents update their policies.
//! 5. The arena appends a telemetry event.
//!
//! At the end of the match, the arena emits a [`MatchReport`] and a
//! [`TelemetryLog`] for downstream inspection.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod ethics;
pub mod match_;
pub mod memory_gate;
pub mod report;
pub mod runner;
pub mod tournament;

pub use ethics::{EthicsConfig, EthicsGuardrail, GuardrailVerdict};
pub use match_::{Match, MatchConfig, MatchSummary, RoundSummary};
pub use memory_gate::ForbiddenSetAdapter;
pub use report::MatchReport;
pub use runner::{run_match, RunOutcome};
pub use tournament::{run_tournament, TournamentConfig, TournamentEntry, TournamentResult};
