//! Selection operators.

use bicera_core::fitness::Fitness;
use bicera_core::genome::Genome;
use rand::seq::SliceRandom;
use rand::Rng;

use super::GaParams;

/// Common interface.
pub trait Selection {
    /// Pick a parent from `population`.
    fn pick<'a, F: Fitness, R: Rng + ?Sized>(
        &self,
        params: &GaParams,
        rng: &mut R,
        population: &'a [Genome],
        fitness: &'a [F],
    ) -> &'a Genome;
}

/// Tournament selection — pick the best of `tournament_size` random
/// candidates.
pub struct Tournament;

impl Selection for Tournament {
    fn pick<'a, F: Fitness, R: Rng + ?Sized>(
        &self,
        params: &GaParams,
        rng: &mut R,
        population: &'a [Genome],
        fitness: &'a [F],
    ) -> &'a Genome {
        debug_assert_eq!(population.len(), fitness.len(), "population/fitness length mismatch");
        let k = params.tournament_size.max(1).min(population.len());
        let mut best_idx: Option<usize> = None;
        let mut best_fit = f64::NEG_INFINITY;
        let mut indices: Vec<usize> = (0..population.len()).collect();
        indices.shuffle(rng);
        for &i in indices.iter().take(k) {
            let f = fitness[i].total();
            if best_idx.is_none() || f > best_fit {
                best_fit = f;
                best_idx = Some(i);
            }
        }
        &population[best_idx.unwrap_or(0)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::fitness::DefenderFitness;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    use rand::SeedableRng;

    fn g(id: u64) -> Genome {
        Genome::new(
            GenomeId(id),
            vec![Trait::ScanFile { path_pattern: "*".into(), recursive: false }],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap()
    }

    fn fit(total: f64) -> DefenderFitness {
        DefenderFitness { utility: 0.0, benignity: 0.0, latency: 0.0, total }
    }

    #[test]
    fn tournament_prefers_best() {
        let pop = vec![g(1), g(2), g(3), g(4)];
        let fit = vec![fit(0.1), fit(0.9), fit(0.4), fit(0.2)];
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let params = GaParams { tournament_size: 4, ..Default::default() };
        let chosen = Tournament.pick(&params, &mut rng, &pop, &fit);
        // With a tournament of size = population, we always pick the best.
        assert_eq!(chosen.id, GenomeId(2));
    }
}
