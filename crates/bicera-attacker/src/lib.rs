//! Pathogen / attacker agent.
//!
//! The pathogen keeps a population of genomes, each scored by the
//! sandbox with a [`PathogenFitness`]. The agent evolves the population
//! with a genetic algorithm whose parameters (mutation rate, etc.) are
//! themselves tuned by a [`ParticleSwarm`](bicera_wetware::pso::ParticleSwarm).
//!
//! The agent never sees a real host. Every genome is a list of
//! [`Trait`](bicera_core::ir::Trait)s evaluated by the sandbox.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod agent;
pub mod policy;
pub mod seed;

pub use agent::{PathogenAgent, PathogenConfig, PathogenReport, SocialInfluenceParams};
pub use policy::PathogenPolicy;
pub use seed::{PathogenSeed, SeedKind};
