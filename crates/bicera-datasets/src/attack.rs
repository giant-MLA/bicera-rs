//! MITRE ATT&CK techniques mapped to BICERA fingerprints.

use crate::fingerprint::TraitBag;
use serde::{Deserialize, Serialize};

/// A single MITRE ATT&CK technique described in terms of BICERA traits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttackTechnique {
    /// Stable technique identifier (e.g. `T1486`).
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// ATT&CK kill-chain phases (e.g. `["impact"]`).
    pub kill_chain_phases: Vec<String>,
    /// A short prose description of what the technique does.
    pub description: String,
    /// The trait fingerprint representing this technique.
    pub fingerprint: TraitBag,
    /// Optional Tactic / parent grouping.
    #[serde(default)]
    pub tactic: Option<String>,
}

impl AttackTechnique {
    /// A short one-line summary useful for logs.
    pub fn summary(&self) -> String {
        format!("[{}] {} (tactic={})", self.id, self.name,
            self.tactic.as_deref().unwrap_or("?"))
    }
}
