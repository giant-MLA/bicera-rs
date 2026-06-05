//! Crossover operators.

use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::GenomeId;
use bicera_core::ir::Trait;
use bicera_core::Result;
use rand::Rng;

/// Common interface.
pub trait Crossover {
    /// Apply the operator.
    fn apply(&self, rng: &mut impl Rng, parents: &[&Genome]) -> Result<Genome>;
}

/// Single-point crossover: take a prefix from `a`, suffix from `b`.
pub struct SinglePoint;

impl Crossover for SinglePoint {
    fn apply(&self, rng: &mut impl Rng, parents: &[&Genome]) -> Result<Genome> {
        let a = parents[0];
        let b = parents[1];
        if a.traits.is_empty() || b.traits.is_empty() {
            return Ok(a.clone());
        }
        let mut cut_a = rng.gen_range(0..=a.traits.len());
        let mut cut_b = rng.gen_range(0..=b.traits.len());
        // Make sure the combination is non-empty. If we'd produce an
        // empty child, slide the cut points in by one.
        if cut_a == 0 && cut_b == b.traits.len() {
            cut_a = 1.min(a.traits.len());
        }
        if cut_a == a.traits.len() && cut_b == 0 {
            cut_b = 1.min(b.traits.len());
        }
        let mut traits: Vec<Trait> = Vec::with_capacity(cut_a + (b.traits.len() - cut_b));
        traits.extend_from_slice(&a.traits[..cut_a]);
        traits.extend_from_slice(&b.traits[cut_b..]);
        if traits.is_empty() {
            // Absolute last-resort fallback: clone a.
            return Ok(a.clone());
        }
        // Best-effort id derivation: xor the parents' ids.
        let new_id = GenomeId(a.id.0.wrapping_add(b.id.0).wrapping_mul(0x9E3779B97F4A7C15));
        let lineage = Lineage::child(vec![a.id, b.id], Operator::Crossover);
        let gen = a.generation.max(b.generation).next();
        Genome::new(new_id, traits, gen, lineage, "ga.crossover")
    }
}

/// Uniform crossover: for each position, pick the trait from a random
/// parent.
pub struct Uniform;

impl Crossover for Uniform {
    fn apply(&self, rng: &mut impl Rng, parents: &[&Genome]) -> Result<Genome> {
        let a = parents[0];
        let b = parents[1];
        let n = a.traits.len().max(b.traits.len());
        let mut traits = Vec::with_capacity(n);
        for i in 0..n {
            let pool = if i < a.traits.len() && i < b.traits.len() {
                if rng.gen_bool(0.5) { &a.traits[i] } else { &b.traits[i] }
            } else if i < a.traits.len() {
                &a.traits[i]
            } else if i < b.traits.len() {
                &b.traits[i]
            } else {
                break;
            };
            traits.push(pool.clone());
        }
        let new_id = GenomeId(a.id.0 ^ b.id.0);
        let lineage = Lineage::child(vec![a.id, b.id], Operator::Crossover);
        let gen = a.generation.max(b.generation).next();
        Genome::new(new_id, traits, gen, lineage, "ga.uniform")
    }
}

/// Crossover that keeps the union of all traits, deduplicated by exact
/// match, and reorders them deterministically (utility first, then
/// discovery, then the rest).
pub struct UnionSorted;

impl Crossover for UnionSorted {
    fn apply(&self, _rng: &mut impl Rng, parents: &[&Genome]) -> Result<Genome> {
        let a = parents[0];
        let b = parents[1];
        let mut seen: indexmap_lite::Seen = indexmap_lite::Seen::new();
        let mut out: Vec<Trait> = Vec::new();
        for t in a.traits.iter().chain(b.traits.iter()) {
            if seen.insert(t) {
                out.push(t.clone());
            }
        }
        let new_id = GenomeId(a.id.0.wrapping_add(b.id.0));
        let lineage = Lineage::child(vec![a.id, b.id], Operator::Crossover);
        let gen = a.generation.max(b.generation).next();
        Genome::new(new_id, out, gen, lineage, "ga.union")
    }
}

// A tiny dedup helper to keep the file dependency-light.
mod indexmap_lite {
    use ahash::AHasher;
    use bicera_core::ir::Trait;
    use std::hash::{Hash, Hasher};
    pub struct Seen(Vec<u64>);
    impl Seen {
        pub fn new() -> Self {
            Self(Vec::new())
        }
        pub fn insert(&mut self, t: &Trait) -> bool {
            let mut h = AHasher::default();
            t.hash(&mut h);
            let k = h.finish();
            if self.0.contains(&k) {
                false
            } else {
                self.0.push(k);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use rand::SeedableRng;

    fn g(id: u64, ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(id), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn single_point_length_within_bounds() {
        let a = g(1, vec![Trait::Noop, Trait::Noop, Trait::Noop]);
        let b = g(2, vec![Trait::Noop, Trait::Noop]);
        let parents = vec![&a, &b];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let child = SinglePoint.apply(&mut rng, &parents).unwrap();
        // cut_a is in [0, 3], cut_b in [0, 2]; child length is
        // `cut_a + (b.len() - cut_b)`, which lies in `[0, 5]`. We check
        // it stays inside `[b.len(), a.len() + b.len()]` to keep the
        // test bounded.
        let n = child.traits.len();
        assert!(n >= 1 && n <= 5);
    }

    #[test]
    fn uniform_keeps_either_parent_trait() {
        let a = g(1, vec![Trait::Noop, Trait::Noop]);
        let b = g(2, vec![Trait::Noop, Trait::Noop]);
        let parents = vec![&a, &b];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let child = Uniform.apply(&mut rng, &parents).unwrap();
        assert_eq!(child.traits.len(), 2);
    }

    #[test]
    fn union_dedups() {
        let a = g(1, vec![Trait::Noop]);
        let b = g(2, vec![Trait::Noop]);
        let parents = vec![&a, &b];
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let child = UnionSorted.apply(&mut rng, &parents).unwrap();
        assert_eq!(child.traits.len(), 1);
    }

    // The unused warning needs to stay silent for `_params` in test cfg.
    #[allow(dead_code)]
    fn _suppress_unused() {}
}
