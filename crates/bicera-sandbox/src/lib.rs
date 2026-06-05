//! Deterministic symbolic sandbox judge.
//!
//! The sandbox is the *only* place in the system that turns a [`Genome`]
//! into a [`Phenotype`]. It does so by walking the trait sequence in
//! order, applying per-trait scoring rules and combination modifiers, and
//! producing a structured verdict.
//!
//! The sandbox has no side effects, no I/O, and no concept of a real
//! host. It is intentionally simple to verify, and a good target for
//! property-based tests.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod judge;
pub mod observation;
pub mod policy;

pub use judge::{Sandbox, SandboxConfig, SymbolicSandbox};
pub use observation::Observation;
pub use policy::{CombinationRules, Policy};
