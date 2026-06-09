//! Wetware: bio-inspired optimisation primitives shared by the agents.
//!
//! Submodules:
//!
//! * [`ga`] — genetic-algorithm operators (selection, crossover, mutation,
//!   repair) operating on [`Genome`](bicera_core::Genome)s.
//! * [`aco`] — ant-colony optimisation used by the immune agent to score
//!   and traverse the symbolic control-flow graph of a pathogen.
//! * [`pso`] — particle-swarm optimisation used to tune the weights of
//!   both agents' fitness functions. Kept for ablation; the agents
//!   themselves use [`cmaes`].
//! * [`cmaes`] — covariance-matrix adaptation evolution strategy
//!   (lite), now the default weight-tuner for the agents. Handles
//!   the multimodal adversarial landscape much better than PSO.
//! * [`diversity`] — seed-population diversity enforcement. Refuses
//!   to admit more than `N` seeds per strategy bucket so the
//!   population doesn't collapse onto a single dominant strategy
//!   early in training. Used by the attacker and defender at
//!   `seed_population` time.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod aco;
pub mod cfg;
pub mod cmaes;
pub mod diversity;
pub mod ga;
pub mod novelty;
pub mod pso;

pub use aco::{AntColony, PheromoneEdge};
pub use cfg::{CfgEdge, CfgGraph, CfgNode};
pub use cmaes::{CmaEs, CmaEsParams};
pub use diversity::{filter_by_bucket, DiversityConfig};
pub use ga::{
    crossover::Crossover, mutation::Mutation, repair::Repair, selection::Selection, GaParams, GeneticOperator,
};
pub use novelty::{
    behavioural_embedding, cosine_distance, nsga2_select, novelty_score, DEFAULT_NOVELTY_K, EMBEDDING_DIM,
};
pub use pso::{Particle, ParticleSwarm, SwarmParams};
