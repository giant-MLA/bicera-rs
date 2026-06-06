//! Long-term memory graph.
//!
//! BICERA's agents share a [`MemoryGraph`] — a directed multigraph keyed
//! by [`GenomeId`](bicera_core::GenomeId). Each node carries a single
//! [`Observation`](bicera_sandbox::Observation), and edges describe
//! ancestry, similarity, and "social influence" — a lightweight
//! concept adapted from MiroFish-style agent simulation that lets the
//! pathogen "see" what worked for previous pathogens and the immune
//! agent "see" what worked for previous defenders.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod graph;
pub mod influence;
pub mod lineage;

pub use graph::MemoryGraph;
pub use influence::{influence_from, InfluenceEdge, InfluenceStore};
pub use lineage::LineageTracker;
pub use petgraph::graph::NodeIndex;
