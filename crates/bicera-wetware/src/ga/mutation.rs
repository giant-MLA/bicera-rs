//! Mutation operators.

use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::GenomeId;
use bicera_core::Result;
use rand::Rng;
use serde::{Deserialize, Serialize};

use super::random_trait;

/// Common interface.
pub trait Mutation {
    /// Replace one trait with a randomly generated one.
    fn apply_point(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>>;
    /// Insert a new random trait at a random position.
    fn apply_insert(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>>;
    /// Delete a trait at a random position.
    fn apply_delete(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>>;
}

/// Default mutation strategy.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PointMutation;

impl Mutation for PointMutation {
    fn apply_point(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>> {
        if parent.traits.is_empty() {
            return Ok(None);
        }
        let mut traits = parent.traits.clone();
        let pos = rng.gen_range(0..traits.len());
        traits[pos] = random_trait(rng);
        let id = GenomeId::from_seed(parent.id.0, "mut");
        let lineage = Lineage::child(vec![parent.id], Operator::Mutate);
        let gen = parent.generation.next();
        Ok(Some(Genome::new(id, traits, gen, lineage, parent.label.clone())?))
    }

    fn apply_insert(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>> {
        let mut traits = parent.traits.clone();
        let pos = rng.gen_range(0..=traits.len());
        traits.insert(pos, random_trait(rng));
        let id = GenomeId::from_seed(parent.id.0, "ins");
        let lineage = Lineage::child(vec![parent.id], Operator::Insert);
        let gen = parent.generation.next();
        Ok(Some(Genome::new(id, traits, gen, lineage, parent.label.clone())?))
    }

    fn apply_delete(&self, rng: &mut impl Rng, parent: &Genome) -> Result<Option<Genome>> {
        if parent.traits.is_empty() {
            return Ok(None);
        }
        let mut traits = parent.traits.clone();
        let pos = rng.gen_range(0..traits.len());
        traits.remove(pos);
        if traits.is_empty() {
            // Cannot produce a valid genome with zero traits.
            return Ok(None);
        }
        let id = GenomeId::from_seed(parent.id.0, "del");
        let lineage = Lineage::child(vec![parent.id], Operator::Delete);
        let gen = parent.generation.next();
        Ok(Some(Genome::new(id, traits, gen, lineage, parent.label.clone())?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    use rand::SeedableRng;

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn insert_keeps_parent_in_lineage() {
        let parent = g(vec![Trait::Noop, Trait::Noop]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let m = PointMutation.apply_insert(&mut rng, &parent).unwrap().unwrap();
        assert_eq!(m.lineage.parents, vec![parent.id]);
        assert_eq!(m.traits.len(), 3);
    }

    #[test]
    fn delete_shrinks_genome() {
        let parent = g(vec![Trait::Noop, Trait::Noop, Trait::Noop]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let m = PointMutation.apply_delete(&mut rng, &parent).unwrap().unwrap();
        assert_eq!(m.traits.len(), 2);
    }

    #[test]
    fn single_element_parent_cannot_be_deleted() {
        // With only one trait, deletion would leave the genome empty;
        // the operator must decline.
        let parent = g(vec![Trait::Noop]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let m = PointMutation.apply_delete(&mut rng, &parent).unwrap();
        assert!(m.is_none());
    }

    // The unused warning needs to stay silent for `_params` in test cfg.
    #[allow(dead_code)]
    fn _suppress_unused() {}
}
