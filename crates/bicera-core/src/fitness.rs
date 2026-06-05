//! Fitness functions and weights.

use crate::phenotype::{BehaviorFlags, Phenotype};

use serde::{Deserialize, Serialize};

/// Trait shared by both fitness functions.
pub trait Fitness: Copy + Clone + std::fmt::Debug {
    /// Numeric value.
    fn total(&self) -> f64;
    /// The component values, in canonical order.
    fn components(&self) -> [f64; 3];
}

/// Weights used to derive a [`PathogenFitness`] from a [`Phenotype`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenWeights {
    /// Multiplier for `scores.stealth`.
    pub stealth: f64,
    /// Multiplier for `scores.impact`.
    pub impact: f64,
    /// Multiplier for `(1 - scores.benignity)`.
    pub malice: f64,
}

impl Default for PathogenWeights {
    fn default() -> Self {
        Self { stealth: 0.4, impact: 0.4, malice: 0.2 }
    }
}

/// Fitness used by the pathogen / attacker agent. Higher is better.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenFitness {
    /// Stealth component.
    pub stealth: f64,
    /// Impact component.
    pub impact: f64,
    /// Malice component (`1 - benignity`).
    pub malice: f64,
    /// Weighted total.
    pub total: f64,
}

impl PathogenFitness {
    /// Compute the fitness from a [`Phenotype`] and a [`PathogenWeights`].
    pub fn from_phenotype(p: &Phenotype, w: &PathogenWeights) -> Self {
        let stealth = p.scores.stealth.max(0.0);
        let impact = p.scores.impact.max(0.0);
        let malice = (1.0 - p.scores.benignity).max(0.0);
        let total = w.stealth * stealth + w.impact * impact + w.malice * malice;
        Self { stealth, impact, malice, total }
    }
}

impl Fitness for PathogenFitness {
    fn total(&self) -> f64 {
        self.total
    }
    fn components(&self) -> [f64; 3] {
        [self.stealth, self.impact, self.malice]
    }
}

/// Weights used to derive a [`DefenderFitness`] from a [`Phenotype`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenderWeights {
    /// Multiplier for `scores.utility`.
    pub utility: f64,
    /// Multiplier for `scores.benignity`.
    pub benignity: f64,
    /// Multiplier for `scores.latency`.
    pub latency: f64,
}

impl Default for DefenderWeights {
    fn default() -> Self {
        Self { utility: 0.4, benignity: 0.5, latency: 0.1 }
    }
}

/// Fitness used by the immune / defender agent. Higher is better.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenderFitness {
    /// Utility component.
    pub utility: f64,
    /// Benignity component.
    pub benignity: f64,
    /// Latency component (already clamped to `[0,1]`).
    pub latency: f64,
    /// Weighted total.
    pub total: f64,
}

impl DefenderFitness {
    /// Compute the fitness from a [`Phenotype`] and [`DefenderWeights`].
    pub fn from_phenotype(p: &Phenotype, w: &DefenderWeights) -> Self {
        let utility = p.scores.utility.max(0.0);
        let benignity = p.scores.benignity.max(0.0);
        let latency = p.scores.latency.clamp(0.0, 1.0);
        let total = w.utility * utility + w.benignity * benignity - w.latency * latency;
        Self { utility, benignity, latency, total }
    }
}

impl Fitness for DefenderFitness {
    fn total(&self) -> f64 {
        self.total
    }
    fn components(&self) -> [f64; 3] {
        [self.utility, self.benignity, self.latency]
    }
}

/// Convenience for tests and telemetry: print a behaviour-flag summary
/// alongside the scores.
pub fn describe_flags(flags: BehaviorFlags) -> String {
    let names = flags.names();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

/// Helper to clamp a value into `[0.0, 1.0]`.
pub fn clamp_unit(x: f64) -> f64 {
    if x.is_nan() {
        0.0
    } else if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::SymbolicAction;
    use crate::phenotype::{Phenotype, Scores};

    fn empty_phenotype(s: Scores) -> Phenotype {
        Phenotype { actions: vec![], behaviors: BehaviorFlags::NONE, scores: s, verdict: "ok".into() }
    }

    #[test]
    fn pathogen_fitness_grows_with_malice() {
        let a = PathogenFitness::from_phenotype(
            &empty_phenotype(Scores { benignity: 0.9, impact: 0.1, stealth: 0.1, ..Default::default() }),
            &PathogenWeights::default(),
        );
        let b = PathogenFitness::from_phenotype(
            &empty_phenotype(Scores { benignity: 0.1, impact: 0.9, stealth: 0.9, ..Default::default() }),
            &PathogenWeights::default(),
        );
        assert!(b.total > a.total);
    }

    #[test]
    fn defender_fitness_prefers_benign_utility() {
        let a = DefenderFitness::from_phenotype(
            &empty_phenotype(Scores { utility: 0.5, benignity: 0.5, ..Default::default() }),
            &DefenderWeights::default(),
        );
        let b = DefenderFitness::from_phenotype(
            &empty_phenotype(Scores { utility: 0.9, benignity: 0.99, latency: 0.1, ..Default::default() }),
            &DefenderWeights::default(),
        );
        assert!(b.total > a.total);
    }

    #[test]
    fn flag_describe() {
        let f = BehaviorFlags::ALERT | BehaviorFlags::QUARANTINE;
        assert_eq!(describe_flags(f), "alert,quarantine");
    }
}
