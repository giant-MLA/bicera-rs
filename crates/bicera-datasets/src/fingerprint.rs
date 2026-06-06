//! A weighted bag of [`Trait`](bicera_core::ir::Trait)s representing the
//! "shape" of a real-world technique.

use bicera_core::genome::{Genome, Lineage};
use bicera_core::id::GenomeId;
use bicera_core::ir::Trait;
use indexmap::IndexMap;
use rand::Rng;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A single weighted trait in a [`TraitBag`].
///
/// A weight is a non-negative score; the higher, the more "characteristic"
/// the trait is of the technique being modelled. Weights are interpreted
/// as probabilities *relative* to other weights in the same bag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraitWeight {
    /// The trait this weight applies to.
    pub trait_: Trait,
    /// The weight, in `[0, +∞)`. Interpreted as a *relative* probability.
    pub weight: f64,
}

impl TraitWeight {
    /// Construct a new weight, asserting it's non-negative.
    pub fn new(trait_: Trait, weight: f64) -> Self {
        Self { trait_, weight: weight.max(0.0) }
    }
}

/// A bag of weighted traits, the canonical "fingerprint" of a technique.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TraitBag {
    /// The weighted traits.
    pub weights: Vec<TraitWeight>,
}

impl TraitBag {
    /// Empty bag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a trait with the given weight. Returns `self` for chaining.
    pub fn with(mut self, trait_: Trait, weight: f64) -> Self {
        self.weights.push(TraitWeight::new(trait_, weight));
        self
    }

    /// Total weight of the bag.
    pub fn total_weight(&self) -> f64 {
        self.weights.iter().map(|w| w.weight).sum()
    }

    /// `true` if the bag has no entries.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// The number of distinct traits in the bag.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Sample `n` traits from the bag *with replacement*, weighted by
    /// `weight`. The returned `Vec` is guaranteed to have exactly `n`
    /// entries (falling back to `Trait::Noop` if the bag is empty so
    /// callers don't violate `Genome::new`'s non-empty invariant when
    /// they slice the result down to 1).
    pub fn sample(&self, n: usize, rng: &mut impl Rng) -> Vec<Trait> {
        if self.weights.is_empty() {
            return vec![Trait::Noop; n.max(1)];
        }
        let total = self.total_weight().max(1e-9);
        // Build a CDF once.
        let mut cdf: Vec<(Trait, f64)> = Vec::with_capacity(self.weights.len());
        let mut acc = 0.0;
        for w in &self.weights {
            acc += w.weight / total;
            cdf.push((w.trait_.clone(), acc));
        }
        let mut out: Vec<Trait> = Vec::with_capacity(n);
        for _ in 0..n {
            let r: f64 = rng.gen();
            // Find the first cdf entry with cumulative ≥ r.
            let pick = cdf
                .iter()
                .find(|(_, c)| r <= *c)
                .map(|(t, _)| t.clone())
                .unwrap_or_else(|| cdf.last().unwrap().0.clone());
            out.push(pick);
        }
        out
    }

    /// Deterministic realisation: take the `top_k` traits by weight,
    /// drop duplicates while preserving order.
    pub fn realise_top_k(&self, k: usize) -> Vec<Trait> {
        let mut sorted: Vec<TraitWeight> = self.weights.clone();
        sorted.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
        let mut seen: IndexMap<String, ()> = IndexMap::new();
        let mut out: Vec<Trait> = Vec::with_capacity(k);
        for w in sorted.into_iter().take(k) {
            let key = w.trait_.describe();
            if seen.insert(key, ()).is_none() {
                out.push(w.trait_);
            }
        }
        if out.is_empty() {
            out.push(Trait::Noop);
        }
        out
    }

    /// Build a [`Genome`] whose traits are a deterministic top-K
    /// realisation of this bag. Useful for tests and for "manifesting"
    /// a fingerprint during RL bootstrapping.
    pub fn to_genome(&self, id: GenomeId, k: usize, label: impl Into<String>) -> Result<Genome, FingerprintError> {
        let traits = self.realise_top_k(k);
        Genome::new(id, traits, bicera_core::id::Generation(0), Lineage::seed(), label)
            .map_err(|e| FingerprintError::InvalidGenome(e.to_string()))
    }

    /// `true` if the bag contains *any* variant of the given
    /// [`Trait`](bicera_core::ir::Trait).
    pub fn contains(&self, t: &Trait) -> bool {
        self.weights.iter().any(|w| &w.trait_ == t)
    }

    /// All distinct tags covered by the bag.
    pub fn tags(&self) -> indexmap::IndexSet<bicera_core::ir::BehaviourTag> {
        self.weights.iter().map(|w| w.trait_.tag()).collect()
    }
}

/// Errors produced when materialising a fingerprint.
#[derive(Debug, Error)]
pub enum FingerprintError {
    /// The bag produced an empty trait list (only happens with an empty
    /// bag and `realise_top_k` returning nothing — currently
    /// unreachable since `realise_top_k` always returns at least a
    /// `Noop`).
    #[error("empty fingerprint: {0}")]
    InvalidGenome(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::{BehaviourTag, HashAlgo};
    use rand::SeedableRng;

    #[test]
    fn sample_falls_back_to_noop_when_empty() {
        let bag = TraitBag::new();
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let s = bag.sample(3, &mut rng);
        assert_eq!(s, vec![Trait::Noop, Trait::Noop, Trait::Noop]);
    }

    #[test]
    fn sample_is_weighted() {
        // Skew the bag so one trait dominates; the sampler should pick
        // it ~always.
        let bag = TraitBag::new()
            .with(Trait::ScanFile { path_pattern: "*".into(), recursive: true }, 100.0)
            .with(Trait::Noop, 1.0);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let s = bag.sample(50, &mut rng);
        let scan_count = s
            .iter()
            .filter(|t| matches!(t, Trait::ScanFile { .. }))
            .count();
        assert!(scan_count >= 40, "expected ~50 scans, got {scan_count}");
    }

    #[test]
    fn realise_top_k_deduplicates() {
        let bag = TraitBag::new()
            .with(Trait::HashArtifact { algo: HashAlgo::Blake3, salt: None }, 0.5)
            .with(Trait::HashArtifact { algo: HashAlgo::Sha256, salt: None }, 0.4)
            .with(Trait::ScanFile { path_pattern: "*".into(), recursive: true }, 0.3);
        let r = bag.realise_top_k(5);
        // Two different `HashArtifact` variants have different `describe()`
        // keys so they are *not* deduped by key. Verify at least 2 entries.
        assert!(r.len() >= 2);
    }

    #[test]
    fn tags_cover_all_behaviours() {
        let bag = TraitBag::new()
            .with(Trait::ScanFile { path_pattern: "*".into(), recursive: true }, 1.0)
            .with(Trait::QuarantineCandidate {
                strategy: bicera_core::ir::QuarantineStrategy::Move,
            }, 1.0);
        let tags = bag.tags();
        assert!(tags.contains(&BehaviourTag::Discovery));
        assert!(tags.contains(&BehaviourTag::Quarantine));
    }

    #[test]
    fn to_genome_is_non_empty() {
        let bag = TraitBag::new().with(
            Trait::ScanFile { path_pattern: "*.log".into(), recursive: false },
            1.0,
        );
        let g = bag
            .to_genome(GenomeId(1), 3, "test")
            .expect("non-empty genome");
        assert!(!g.traits.is_empty());
    }
}
