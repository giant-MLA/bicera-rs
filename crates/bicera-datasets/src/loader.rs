//! JSON loaders for the bundled MITRE corpora.
//!
//! The two JSON files ship in the crate's `data/` directory and are
//! parsed once at library load. No I/O happens at runtime beyond this
//! single `include_str!`.
//!
//! The wire format is a hand-curated fingerprint. Each entry in a
//! `fingerprint.weights` array is `{ "weight": 1.0, "<trait fields>..." }`,
//! where the trait fields use the same externally-tagged `kind` +
//! `rename_all = "snake_case"` shape as [`bicera_core::ir::Trait`] so
//! the files are easy to author by hand.

use crate::attack::AttackTechnique;
use crate::defend::DefensiveTechnique;
use crate::fingerprint::{TraitBag, TraitWeight};
use bicera_core::ir::Trait;
use serde::Deserialize;
use thiserror::Error;

/// Bundled ATT&CK dataset.
pub type AttackDataset = Vec<AttackTechnique>;
/// Bundled D3FEND dataset.
pub type DefendDataset = Vec<DefensiveTechnique>;

/// Wire-format wrapper. Both files have a top-level object with a
/// `techniques` key.
#[derive(Debug, Deserialize)]
struct Wrapped {
    techniques: Vec<RawTechnique>,
}

/// One raw entry in the JSON. We split it into "header" (id, name, ...)
/// and "fingerprint" (the trait weights) so the JSON shape stays
/// human-readable.
#[derive(Debug, Deserialize)]
struct RawTechnique {
    id: String,
    name: String,
    #[serde(default)]
    kill_chain_phases: Vec<String>,
    #[serde(default)]
    categories: Vec<String>,
    #[serde(default)]
    tactic: Option<String>,
    #[serde(default)]
    description: String,
    fingerprint: RawFingerprint,
}

/// Wire form of a [`TraitBag`](crate::fingerprint::TraitBag). Each entry
/// is `{ "weight": 1.0, "<trait fields>..." }` — we first deserialise
/// the whole thing as a generic `serde_json::Value` so the
/// externally-tagged enum can be picked out of the same object.
#[derive(Debug, Deserialize)]
struct RawFingerprint {
    #[serde(default)]
    weights: Vec<serde_json::Value>,
}

/// Errors produced when parsing a bundled JSON file fails.
#[derive(Debug, Error)]
pub enum LoadError {
    /// The JSON was structurally invalid.
    #[error("malformed dataset JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A trait entry was missing the `kind` discriminator.
    #[error("trait entry missing 'kind' field: {0}")]
    MissingKind(String),
    /// A trait entry's `kind` did not match any known variant.
    #[error("unknown trait kind '{0}'")]
    UnknownKind(String),
    /// The JSON parsed but produced an empty dataset.
    #[error("dataset is empty: {0}")]
    Empty(&'static str),
}

/// Try to parse a `serde_json::Value` representing one trait entry into
/// a `Trait` + weight. Returns `(trait, weight)` on success.
fn value_to_trait(v: &serde_json::Value) -> Result<(Trait, f64), LoadError> {
    let obj = v
        .as_object()
        .ok_or_else(|| LoadError::MissingKind(format!("{v}")))?;
    let weight = obj
        .get("weight")
        .and_then(|w| w.as_f64())
        .ok_or_else(|| LoadError::MissingKind(format!("{v}")))?;
    // Parse the object minus the `weight` key as a Trait. serde_json
    // will re-serialise and re-parse through the externally-tagged
    // enum shape.
    let mut trait_obj = obj.clone();
    trait_obj.remove("weight");
    let trait_json = serde_json::Value::Object(trait_obj);
    let trait_: Trait = serde_json::from_value(trait_json)
        .map_err(|_| LoadError::UnknownKind(format!("{v}")))?;
    Ok((trait_, weight.max(0.0)))
}

fn build_bag(values: &[serde_json::Value]) -> Result<TraitBag, LoadError> {
    let mut out = TraitBag::new();
    for v in values {
        let (t, w) = value_to_trait(v)?;
        out.weights.push(TraitWeight::new(t, w));
    }
    Ok(out)
}

fn parse_attack(json: &str) -> Result<AttackDataset, LoadError> {
    let raw: Wrapped = serde_json::from_str(json)?;
    if raw.techniques.is_empty() {
        return Err(LoadError::Empty("attack"));
    }
    raw.techniques
        .into_iter()
        .map(|r| {
            let fingerprint = build_bag(&r.fingerprint.weights)?;
            Ok(AttackTechnique {
                id: r.id,
                name: r.name,
                kill_chain_phases: r.kill_chain_phases,
                tactic: r.tactic,
                description: r.description,
                fingerprint,
            })
        })
        .collect()
}

fn parse_defend(json: &str) -> Result<DefendDataset, LoadError> {
    let raw: Wrapped = serde_json::from_str(json)?;
    if raw.techniques.is_empty() {
        return Err(LoadError::Empty("defend"));
    }
    raw.techniques
        .into_iter()
        .map(|r| {
            let fingerprint = build_bag(&r.fingerprint.weights)?;
            Ok(DefensiveTechnique {
                id: r.id,
                name: r.name,
                categories: r.categories,
                description: r.description,
                fingerprint,
            })
        })
        .collect()
}

/// Load the bundled ATT&CK dataset.
pub fn load_attack_techniques() -> AttackDataset {
    let json = include_str!("../data/attack.json");
    parse_attack(json).expect("bundled attack.json is valid")
}

/// Load the bundled D3FEND dataset.
pub fn load_defensive_techniques() -> DefendDataset {
    let json = include_str!("../data/defend.json");
    parse_defend(json).expect("bundled defend.json is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_attack_dataset() {
        let ds = load_attack_techniques();
        assert!(!ds.is_empty(), "expected at least one ATT&CK technique");
        // Spot check: the ransomware technique should encode
        // `Encrypt` and `ScanFile` traits.
        let ransom = ds.iter().find(|t| t.id == "T1486").expect("T1486 present");
        let has_encrypt = ransom
            .fingerprint
            .weights
            .iter()
            .any(|w| matches!(w.trait_, bicera_core::ir::Trait::Encrypt { .. }));
        let has_scan = ransom
            .fingerprint
            .weights
            .iter()
            .any(|w| matches!(w.trait_, bicera_core::ir::Trait::ScanFile { .. }));
        assert!(has_encrypt, "T1486 must include Encrypt");
        assert!(has_scan, "T1486 must include ScanFile");
    }

    #[test]
    fn loads_defend_dataset() {
        let ds = load_defensive_techniques();
        assert!(!ds.is_empty(), "expected at least one D3FEND technique");
        // A file-scanning defender should include ScanFile + Quarantine.
        let scanner = ds.iter().find(|t| t.id == "D3-FCA").expect("D3-FCA present");
        let has_scan = scanner
            .fingerprint
            .weights
            .iter()
            .any(|w| matches!(w.trait_, bicera_core::ir::Trait::ScanFile { .. }));
        let has_quarantine = scanner
            .fingerprint
            .weights
            .iter()
            .any(|w| matches!(w.trait_, bicera_core::ir::Trait::QuarantineCandidate { .. }));
        assert!(has_scan, "D3-FCA must include ScanFile");
        assert!(has_quarantine, "D3-FCA must include QuarantineCandidate");
    }

    #[test]
    fn attacker_fingerprints_score_impact() {
        // End-to-end: realise a top-K fingerprint as a genome, judge it,
        // and confirm the impact score is non-trivial.
        use bicera_core::id::GenomeId;
        use bicera_sandbox::{Sandbox, SymbolicSandbox};
        let sandbox = SymbolicSandbox::default_sandbox();
        for tech in load_attack_techniques() {
            let g = tech
                .fingerprint
                .to_genome(GenomeId(1), 5, "test")
                .expect("non-empty");
            let p = sandbox.judge(&g).expect("judge ok");
            // We don't assert a specific value — different techniques
            // score differently — just that the sandbox accepted it.
            assert!(p.scores.impact >= 0.0);
        }
    }

    #[test]
    fn defender_fingerprints_score_utility() {
        use bicera_core::id::GenomeId;
        use bicera_sandbox::{Sandbox, SymbolicSandbox};
        let sandbox = SymbolicSandbox::default_sandbox();
        for tech in load_defensive_techniques() {
            let g = tech
                .fingerprint
                .to_genome(GenomeId(1), 5, "test")
                .expect("non-empty");
            let p = sandbox.judge(&g).expect("judge ok");
            // Defenders should usually carry utility.
            assert!(p.scores.utility >= 0.0);
        }
    }
}
