//! Immune / defender agent.
//!
//! The immune agent inspects a pathogen genome, scores its CFG with
//! [`AntColony`](bicera_wetware::aco::AntColony), strips harmful traits,
//! recombines the rest via the GA, and tunes its fitness weights with
//! [`ParticleSwarm`](bicera_wetware::pso::ParticleSwarm). The output of
//! a defender step is a set of [`Tool`](bicera_core::Tool)s — the
//! successfully repurposed derivatives.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod agent;
pub mod analyzer;
pub mod policy;
pub mod seed;

pub use agent::{DefenderAgent, DefenderConfig, DefenderReport};
pub use analyzer::Analyzer;
pub use policy::DefenderPolicy;
pub use seed::{seed_from_cve, seed_from_mitre, seeds_from_cves, seeds_from_mitres};
