//! Crate-wide error type.

use thiserror::Error;

/// Convenient `Result` alias for BICERA fallible operations.
pub type Result<T> = std::result::Result<T, BiceraError>;

/// All errors that can surface from `bicera-core` and (by re-export) the rest
/// of the workspace.
#[derive(Debug, Error)]
pub enum BiceraError {
    /// A genome violated an invariant — for example, an empty trait list
    /// where the surrounding algorithm requires at least one trait.
    #[error("invalid genome: {0}")]
    InvalidGenome(String),

    /// A fitness function was asked to score something outside its domain.
    #[error("invalid fitness input: {0}")]
    InvalidFitness(String),

    /// A trait combination the sandbox refuses to evaluate — usually because
    /// it would imply generating executable offensive code. The arena
    /// converts these refusals into ethics-guardrail violations.
    #[error("forbidden trait combination: {0}")]
    ForbiddenTrait(String),

    /// A request exceeded a configured safety limit.
    #[error("safety limit exceeded: {0}")]
    SafetyLimit(String),

    /// An agent produced output that does not type-check.
    #[error("agent output malformed: {0}")]
    MalformedAgentOutput(String),

    /// Catch-all for unexpected I/O problems when serialising telemetry.
    #[error("serialisation error: {0}")]
    Serde(#[from] serde_json::Error),

    /// Fallback variant.
    #[error("internal error: {0}")]
    Internal(String),
}
