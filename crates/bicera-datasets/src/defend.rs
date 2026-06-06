//! MITRE D3FEND techniques mapped to BICERA fingerprints.

use crate::fingerprint::TraitBag;
use serde::{Deserialize, Serialize};

/// A single MITRE D3FEND technique described in terms of BICERA traits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefensiveTechnique {
    /// Stable technique identifier (e.g. `D3-PSA`).
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// D3FEND category (e.g. `["Detect", "Analyze"]`).
    pub categories: Vec<String>,
    /// A short prose description of what the technique does.
    pub description: String,
    /// The trait fingerprint representing this technique.
    pub fingerprint: TraitBag,
}

impl DefensiveTechnique {
    /// A short one-line summary useful for logs.
    pub fn summary(&self) -> String {
        format!("[{}] {}", self.id, self.name)
    }
}
