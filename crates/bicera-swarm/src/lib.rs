//! N×M swarm coordination: many parallel attackers vs many parallel
//! defenders, all sharing a memory graph and a federated
//! influence store.
//!
//! The core type is [`coordinator::SwarmCoordinator`], which holds N
//! pathogens and M defenders plus the shared memory and
//! influence stores. Each round the coordinator pairs them
//! (round-robin by default, fitness-weighted as an option), runs a
//! single `Match` per pair through the arena, and emits a
//! per-agent leaderboard entry.
//!
//! Federated averaging is exposed as [`aggregator::federated_average_policies`]
//! and is the right hook to call from the server when broadcasting
//! the "best" policy of the swarm back to all members.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod aggregator;
pub mod coordinator;
pub mod leaderboard;
pub mod pairing;

pub use coordinator::{SwarmConfig, SwarmCoordinator, SwarmOutcome};
pub use leaderboard::{AgentStats, Leaderboard};
pub use pairing::{PairingMode, SwarmPair};
