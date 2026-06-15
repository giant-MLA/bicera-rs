//! CFG analyser built on top of the wetware ACO.

use bicera_core::genome::Genome;
use bicera_core::id::GenomeId;
use bicera_sandbox::Sandbox;
use bicera_wetware::aco::AntColony;
use bicera_wetware::cfg::CfgGraph;

/// Result of analysing a pathogen's genome.
#[derive(Clone, Debug)]
pub struct Analysis {
    /// The pathogen genome id.
    pub pathogen: GenomeId,
    /// The constructed CFG.
    pub cfg: CfgGraph,
    /// Final pheromone table.
    pub pheromone: Vec<f64>,
    /// Indices into the trait list that the analyser recommends stripping.
    pub strip_indices: Vec<usize>,
    /// Indices into the trait list that the analyser recommends keeping.
    pub keep_indices: Vec<usize>,
}

/// The CFG analyser.
#[derive(Default, Debug, Clone)]
pub struct Analyzer {
    /// ACO colony, persisted across calls.
    pub colony: AntColony,
}

impl Analyzer {
    /// Build a new analyser with default ACO parameters.
    pub fn new() -> Self {
        Self { colony: AntColony::new(0.1, 1.0) }
    }

    /// Analyse a pathogen.
    pub fn analyse<S: Sandbox + ?Sized>(
        &mut self,
        sandbox: &S,
        genome: &Genome,
        iters: usize,
        max_steps: usize,
    ) -> Analysis {
        let cfg = CfgGraph::from_genome(genome);
        let mut rng = rand::thread_rng();
        let pheromone = self.colony.run(&cfg, iters, max_steps, &mut rng);
        let _ = sandbox.observe(genome); // also produce an observation for memory

        // Heuristic: traits whose behavioural tag is offensive are
        // candidates for stripping. Combined with the pheromone signal
        // (higher pheromone = more "interesting" to the defender), we
        // form a final keep/strip set.
        let mut keep_indices = Vec::new();
        let mut strip_indices = Vec::new();
        for (i, t) in genome.traits.iter().enumerate() {
            if t.is_harmful() {
                strip_indices.push(i);
            } else {
                keep_indices.push(i);
            }
        }
        // If pheromone is non-empty, drop a keep if its edge is the
        // weakest in the genome. This is intentionally a small tweak
        // — most of the work is done by the `is_harmful` filter.
        if !pheromone.is_empty() {
            let min_tau = pheromone
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min);
            keep_indices.retain(|&i| {
                let edge_idx = if i == 0 { 0 } else { i - 1 };
                pheromone.get(edge_idx).copied().unwrap_or(1.0) >= min_tau
            });
        }

        Analysis {
            pathogen: genome.id,
            cfg,
            pheromone,
            strip_indices,
            keep_indices,
        }
    }

    /// A stripped version of `genome` containing only the indices the
    /// analyser chose to keep.
    pub fn stripped(&self, _genome: &Genome, analysis: &Analysis) -> Vec<usize> {
        analysis.keep_indices.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    use bicera_sandbox::SymbolicSandbox;

    #[test]
    fn strips_harmful_traits() {
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut analyzer = Analyzer::new();
        let genome = Genome::new(
            GenomeId(1),
            vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::Persist { location: "service:foo".into() },
                Trait::LogAlert { severity: 1, channel: "ops".into() },
            ],
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap();
        let analysis = analyzer.analyse(&sandbox, &genome, 4, 4);
        assert!(analysis.strip_indices.contains(&1));
        assert!(analysis.keep_indices.contains(&0));
    }
}
