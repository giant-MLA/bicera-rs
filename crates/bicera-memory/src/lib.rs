//! Long-term memory graph.
//!
//! BICERA's agents share a [`MemoryGraph`] — a directed multigraph keyed
//! by [`GenomeId`](bicera_core::GenomeId). Each node carries a single
//! [`Observation`](bicera_sandbox::Observation), and edges describe
//! ancestry, similarity, and "social influence" — a lightweight
//! concept adapted from MiroFish-style agent simulation that lets the
//! pathogen "see" what worked for previous pathogens and the immune
//! agent "see" what worked for previous defenders.
//!
//! ## Tiered memory (Chapter 3)
//!
//! The flat graph is augmented by [`tier::TieredMemory`], which
//! classifies each node by **tier** — `ShortTerm` → `Episodic` →
//! `Semantic` → `Restricted` → `Expired`. Promotion between tiers
//! is gated by a pure function ([`tier::evaluate_promotion`]) over
//! the observation, the node's current tier, the per-node
//! frequency, and the recency-bounded influence mass. The
//! [`heuristic::HeuristicGate`] trait is the same gate that
//! `EthicsGuardrail` uses at genome admission — keeping a single
//! rule source across "the genome passes" and "the memory of this
//! genome may be promoted".
//!
//! v1 keeps the tiers in-memory; the Expired tier is the only
//! cold-storage path and the agent's flag-only opt-in (no
//! automatic GC) preserves the audit trail.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod graph;
pub mod heuristic;
pub mod influence;
pub mod lineage;
pub mod tier;

pub use graph::MemoryGraph;
pub use heuristic::{ForbiddenTagGate, GateFailure, HeuristicGate};
pub use influence::{influence_from, recent_mass, InfluenceEdge, InfluenceStore};
pub use lineage::LineageTracker;
pub use tier::{evaluate_promotion, PromotionDecision, ReviewerKind, Tier, TierConfig, TieredMemory};
pub use petgraph::graph::NodeIndex;
