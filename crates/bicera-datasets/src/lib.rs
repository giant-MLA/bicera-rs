//! Bundled MITRE ATT&CK and D3FEND technique corpora mapped to BICERA
//! [`Trait`](bicera_core::ir::Trait) fingerprints.
//!
//! The crate is the **bootstrap** of the RL training pipeline: a
//! `TraitBag` says "what an agent would emit if it tried to manifest
//! this real-world technique", and training the agents to reproduce the
//! distribution of these bags gives them a meaningful prior.
//!
//! For the prototype the mappings are hand-curated (see
//! `data/attack.json` and `data/defend.json`). The upgrade path is
//! straightforward: replace the JSON files with a STIX bundle parsed at
//! build time, or derive embeddings from the technique descriptions with
//! a small text model.
//!
//! No network I/O happens at runtime — the JSON is parsed once at
//! library load by [`loader`].

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod attack;
pub mod defend;
pub mod embeddings;
pub mod fingerprint;
pub mod loader;

pub use attack::AttackTechnique;
pub use defend::DefensiveTechnique;
pub use embeddings::{TraitEmbeddings, NUM_TRAITS};
pub use fingerprint::{FingerprintError, TraitBag, TraitWeight};
pub use loader::{load_attack_techniques, load_defensive_techniques, AttackDataset, DefendDataset};
