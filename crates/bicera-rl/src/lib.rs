//! Reinforcement-learning trainers for BICERA.
//!
//! The crate ships a from-scratch implementation of Proximal Policy
//! Optimisation (PPO) that operates on a tiny two-layer MLP
//! ([`net::DensePolicyNet`]). The [`net::PolicyNet`] trait abstracts
//! the network so a Burn or candle backend can be swapped in later
//! without touching the trainer.
//!
//! Why pure-Rust and not Burn? At the time of writing the Burn 0.13
//! ecosystem had a bincode compatibility break with the latest
//! `bincode` crate release (see the locked `Cargo.toml`). Pure-Rust
//! keeps the build deterministic and avoids dragging in a
//! multi-minute Burn compile. The trait surface is deliberately
//! chosen to match Burn's `Module` shape so a future swap is a
//! single file.
//!
//! See `docs/training.md` for a deeper write-up.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod checkpoint;
pub mod env;
pub mod net;
pub mod ppo;
pub mod replay;
pub mod train;

pub use checkpoint::{load_policy, save_policy, PolicyCheckpoint};
pub use env::{AnyBiceraEnv, BiceraEnv, GenomeAssemblyEnv, StepOutcome, TraitSelectionEnv};
pub use net::{DensePolicyNet, NetConfig, PolicyNet};
pub use ppo::{PpoConfig, PpoStats, PpoTrainer};
pub use train::{train_attacker, train_defender, TrainConfig, TrainOutcome, TrainRole};
