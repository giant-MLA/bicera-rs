//! Defender-side policy parameters and learning state.

use bicera_core::fitness::{DefenderFitness, DefenderWeights};
use serde::{Deserialize, Serialize};

/// Defender policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenderPolicy {
    /// Per-trait scoring weights.
    pub weights: DefenderWeights,
    /// Population size.
    pub population_size: usize,
    /// Crossover rate.
    pub crossover_rate: f64,
    /// Mutation rate.
    pub mutation_rate: f64,
    /// Smoothing factor.
    pub alpha: f64,
}

impl Default for DefenderPolicy {
    fn default() -> Self {
        Self {
            weights: DefenderWeights::default(),
            population_size: 12,
            crossover_rate: 0.7,
            mutation_rate: 0.10,
            alpha: 0.15,
        }
    }
}

impl DefenderPolicy {
    /// Update weights from a fresh observation.
    pub fn update(&mut self, f: &DefenderFitness) {
        let w = &mut self.weights;
        w.utility = (1.0 - self.alpha) * w.utility + self.alpha * f.utility;
        w.benignity = (1.0 - self.alpha) * w.benignity + self.alpha * f.benignity;
        w.latency = (1.0 - self.alpha) * w.latency + self.alpha * f.latency;
    }
}
