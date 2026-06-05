//! Pathogen-side policy parameters and learning state.

use bicera_core::fitness::{PathogenFitness, PathogenWeights};
use serde::{Deserialize, Serialize};

/// Tunable policy parameters and tracked learning state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenPolicy {
    /// Per-trait scoring weights.
    pub weights: PathogenWeights,
    /// Current mutation rate.
    pub mutation_rate: f64,
    /// Current crossover rate.
    pub crossover_rate: f64,
    /// Smoothing factor for updates.
    pub alpha: f64,
}

impl Default for PathogenPolicy {
    fn default() -> Self {
        Self {
            weights: PathogenWeights::default(),
            mutation_rate: 0.05,
            crossover_rate: 0.7,
            alpha: 0.1,
        }
    }
}

impl PathogenPolicy {
    /// Update weights from a fresh observation using exponential
    /// smoothing. Higher fitness pulls the weights toward this run's
    /// phenotype components.
    pub fn update(&mut self, f: &PathogenFitness) {
        let w = &mut self.weights;
        w.stealth = (1.0 - self.alpha) * w.stealth + self.alpha * f.stealth;
        w.impact = (1.0 - self.alpha) * w.impact + self.alpha * f.impact;
        w.malice = (1.0 - self.alpha) * w.malice + self.alpha * f.malice;
    }

    /// Update mutation/crossover rates using the same scheme.
    pub fn update_rates(&mut self, signal: f64) {
        // `signal` is in `[0, 1]`. Higher signal ⇒ pathogen doing well,
        // we should reduce mutation to exploit. Lower signal ⇒ more
        // exploration.
        let target_mutation = 0.02 + (1.0 - signal) * 0.10;
        let target_crossover = 0.6 + signal * 0.2;
        self.mutation_rate = (1.0 - self.alpha) * self.mutation_rate + self.alpha * target_mutation;
        self.crossover_rate = (1.0 - self.alpha) * self.crossover_rate + self.alpha * target_crossover;
    }
}
