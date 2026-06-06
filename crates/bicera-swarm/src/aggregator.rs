//! Federated averaging of policies across the swarm.
//!
//! For the prototype, "policy" means the [`PathogenPolicy`] /
//! [`DefenderPolicy`] structs in `bicera-attacker` /
//! `bicera-defender`. We compute the element-wise weighted mean of
//! weights and rates across the swarm and return a single
//! "averaged" policy that callers can broadcast back to each
//! member.
//!
//! ## Why weighted (and not plain mean)?
//!
//! A naive arithmetic mean of N policies that have all diverged
//! from each other produces a point in policy space that no agent
//! actually occupies — the "mean of diverged policies" is
//! mathematically meaningless. A fitness-weighted mean (weights
//! taken from the leaderboard's per-agent mean fitness) keeps the
//! aggregate near the actually-good agents. The simple uniform
//! mean is still available for ablation comparisons.
//!
//! ## Momentum
//!
//! A pure weighted mean recomputed every aggregation interval can
//! thrash when fitness rankings flip round-over-round. The
//! momentum update `θ_new = α * θ_old + (1-α) * θ_target` smooths
//! the trajectory. Defaults from the original design notes:
//! `α = 0.7`.
//!
//! For Burn-backed policies (a future addition), the averaging
//! would be a tensor mean across `ParameterStore`s. The interface
//! here deliberately mirrors the natural mean-of-tensors shape.

use bicera_attacker::PathogenPolicy;
use bicera_defender::DefenderPolicy;
use serde::{Deserialize, Serialize};

/// Default momentum coefficient. `θ_new = α * θ_old + (1-α) * θ_target`.
/// `0.7` keeps most of the previous aggregate but lets new
/// information contribute ~30% per interval, which empirically
/// smooths single-round fitness flips without making the aggregate
/// lag too much.
pub const DEFAULT_MOMENTUM: f64 = 0.7;

/// Outcome of a federated averaging pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FederatedAverage {
    /// Number of policies that contributed (per side).
    pub n: usize,
    /// The averaged pathogen policy.
    pub pathogen: PathogenPolicy,
    /// The averaged defender policy.
    pub defender: DefenderPolicy,
}

/// Average a slice of pathogen policies. Returns `None` if the
/// slice is empty. Each call uses element-wise arithmetic mean for
/// the rate/weight fields; the smoothing `alpha` is preserved as
/// the mean across inputs.
pub fn average_pathogen(policies: &[PathogenPolicy]) -> Option<PathogenPolicy> {
    if policies.is_empty() {
        return None;
    }
    let n = policies.len() as f64;
    let mut w_stealth = 0.0;
    let mut w_impact = 0.0;
    let mut w_malice = 0.0;
    let mut mutation = 0.0;
    let mut crossover = 0.0;
    let mut alpha = 0.0;
    for p in policies {
        w_stealth += p.weights.stealth;
        w_impact += p.weights.impact;
        w_malice += p.weights.malice;
        mutation += p.mutation_rate;
        crossover += p.crossover_rate;
        alpha += p.alpha;
    }
    Some(PathogenPolicy {
        weights: bicera_core::fitness::PathogenWeights {
            stealth: w_stealth / n,
            impact: w_impact / n,
            malice: w_malice / n,
        },
        mutation_rate: mutation / n,
        crossover_rate: crossover / n,
        alpha: alpha / n,
    })
}

/// Average a slice of defender policies. Returns `None` if empty.
pub fn average_defender(policies: &[DefenderPolicy]) -> Option<DefenderPolicy> {
    if policies.is_empty() {
        return None;
    }
    let n = policies.len() as f64;
    let mut w_utility = 0.0;
    let mut w_benignity = 0.0;
    let mut w_latency = 0.0;
    let mut pop_size: f64 = 0.0;
    let mut mutation = 0.0;
    let mut crossover = 0.0;
    let mut alpha = 0.0;
    for p in policies {
        w_utility += p.weights.utility;
        w_benignity += p.weights.benignity;
        w_latency += p.weights.latency;
        pop_size += p.population_size as f64;
        mutation += p.mutation_rate;
        crossover += p.crossover_rate;
        alpha += p.alpha;
    }
    Some(DefenderPolicy {
        weights: bicera_core::fitness::DefenderWeights {
            utility: w_utility / n,
            benignity: w_benignity / n,
            latency: w_latency / n,
        },
        population_size: (pop_size / n).round() as usize,
        mutation_rate: mutation / n,
        crossover_rate: crossover / n,
        alpha: alpha / n,
    })
}

/// Federated averaging over both sides (uniform weights, no
/// momentum). Equivalent to the original API; kept for backwards
/// compatibility and ablation.
pub fn federated_average_policies(
    pathogens: &[PathogenPolicy],
    defenders: &[DefenderPolicy],
) -> Option<FederatedAverage> {
    let p = average_pathogen(pathogens)?;
    let d = average_defender(defenders)?;
    Some(FederatedAverage {
        n: pathogens.len() + defenders.len(),
        pathogen: p,
        defender: d,
    })
}

/// Fitness-weighted average of pathogen policies. Each `(policy,
/// weight)` pair contributes `weight * policy` to the element-wise
/// mean. Negative weights are clipped to 0; if all weights are
/// zero (or the slice is empty), the call returns `None`. The
/// caller is expected to pass per-agent mean fitness from the
/// leaderboard as the weight.
///
/// Falls back to a uniform mean when all weights sum to zero so
/// the aggregator still produces *something* — refusing to emit an
/// aggregate would freeze the policy store.
pub fn weighted_average_pathogen(
    policies_weights: &[(PathogenPolicy, f64)],
) -> Option<PathogenPolicy> {
    if policies_weights.is_empty() {
        return None;
    }
    let mut w_sum = 0.0;
    let mut w_stealth = 0.0;
    let mut w_impact = 0.0;
    let mut w_malice = 0.0;
    let mut mutation = 0.0;
    let mut crossover = 0.0;
    let mut alpha = 0.0;
    for (p, w) in policies_weights {
        let w = w.max(0.0);
        w_sum += w;
        w_stealth += w * p.weights.stealth;
        w_impact += w * p.weights.impact;
        w_malice += w * p.weights.malice;
        mutation += w * p.mutation_rate;
        crossover += w * p.crossover_rate;
        alpha += w * p.alpha;
    }
    if w_sum > 0.0 {
        Some(PathogenPolicy {
            weights: bicera_core::fitness::PathogenWeights {
                stealth: w_stealth / w_sum,
                impact: w_impact / w_sum,
                malice: w_malice / w_sum,
            },
            mutation_rate: mutation / w_sum,
            crossover_rate: crossover / w_sum,
            alpha: alpha / w_sum,
        })
    } else {
        // All weights are zero — fall back to a uniform mean so
        // we still emit an aggregate rather than freezing the
        // store.
        let policies: Vec<PathogenPolicy> =
            policies_weights.iter().map(|(p, _)| p.clone()).collect();
        average_pathogen(&policies)
    }
}

/// Fitness-weighted average of defender policies. Same semantics
/// as [`weighted_average_pathogen`]: negative weights are clipped
/// to 0; if all weights are zero, falls back to a uniform mean.
pub fn weighted_average_defender(
    policies_weights: &[(DefenderPolicy, f64)],
) -> Option<DefenderPolicy> {
    if policies_weights.is_empty() {
        return None;
    }
    let mut w_sum = 0.0;
    let mut w_utility = 0.0;
    let mut w_benignity = 0.0;
    let mut w_latency = 0.0;
    let mut pop_size: f64 = 0.0;
    let mut mutation = 0.0;
    let mut crossover = 0.0;
    let mut alpha = 0.0;
    for (p, w) in policies_weights {
        let w = w.max(0.0);
        w_sum += w;
        w_utility += w * p.weights.utility;
        w_benignity += w * p.weights.benignity;
        w_latency += w * p.weights.latency;
        pop_size += w * p.population_size as f64;
        mutation += w * p.mutation_rate;
        crossover += w * p.crossover_rate;
        alpha += w * p.alpha;
    }
    if w_sum > 0.0 {
        Some(DefenderPolicy {
            weights: bicera_core::fitness::DefenderWeights {
                utility: w_utility / w_sum,
                benignity: w_benignity / w_sum,
                latency: w_latency / w_sum,
            },
            population_size: (pop_size / w_sum).round() as usize,
            mutation_rate: mutation / w_sum,
            crossover_rate: crossover / w_sum,
            alpha: alpha / w_sum,
        })
    } else {
        // All weights are zero — fall back to a uniform mean so we
        // still emit an aggregate rather than freezing the store.
        let policies: Vec<DefenderPolicy> = policies_weights.iter().map(|(p, _)| p.clone()).collect();
        average_defender(&policies)
    }
}

/// Momentum blend: `θ_new = α * θ_old + (1-α) * θ_target`. Used to
/// smooth successive fitness-weighted averages so single-round
/// ranking flips don't cause the aggregate policy to thrash.
pub fn momentum_pathogen(
    prev: &PathogenPolicy,
    target: &PathogenPolicy,
    alpha: f64,
) -> PathogenPolicy {
    PathogenPolicy {
        weights: bicera_core::fitness::PathogenWeights {
            stealth: alpha * prev.weights.stealth + (1.0 - alpha) * target.weights.stealth,
            impact: alpha * prev.weights.impact + (1.0 - alpha) * target.weights.impact,
            malice: alpha * prev.weights.malice + (1.0 - alpha) * target.weights.malice,
        },
        mutation_rate: alpha * prev.mutation_rate + (1.0 - alpha) * target.mutation_rate,
        crossover_rate: alpha * prev.crossover_rate + (1.0 - alpha) * target.crossover_rate,
        alpha: alpha * prev.alpha + (1.0 - alpha) * target.alpha,
    }
}

/// Momentum blend for a defender policy.
pub fn momentum_defender(
    prev: &DefenderPolicy,
    target: &DefenderPolicy,
    alpha: f64,
) -> DefenderPolicy {
    // Population size is discrete; blend on a float and round at
    // the end so the result is deterministic.
    let pop_blend = alpha * prev.population_size as f64
        + (1.0 - alpha) * target.population_size as f64;
    DefenderPolicy {
        weights: bicera_core::fitness::DefenderWeights {
            utility: alpha * prev.weights.utility + (1.0 - alpha) * target.weights.utility,
            benignity: alpha * prev.weights.benignity + (1.0 - alpha) * target.weights.benignity,
            latency: alpha * prev.weights.latency + (1.0 - alpha) * target.weights.latency,
        },
        population_size: pop_blend.round() as usize,
        mutation_rate: alpha * prev.mutation_rate + (1.0 - alpha) * target.mutation_rate,
        crossover_rate: alpha * prev.crossover_rate + (1.0 - alpha) * target.crossover_rate,
        alpha: alpha * prev.alpha + (1.0 - alpha) * target.alpha,
    }
}

/// Federated averaging with fitness weights and momentum.
///
/// `prev` is the previous aggregate (or `None` on the first call
/// — no momentum is applied; the new aggregate is just the
/// weighted mean). `pathogen_weights` and `defender_weights` are
/// `(policy, weight)` slices, where the weight is typically the
/// agent's mean fitness from the leaderboard. `alpha` is the
/// momentum coefficient (see [`DEFAULT_MOMENTUM`]).
///
/// Returns `None` only if both input slices are empty.
pub fn federated_average_weighted(
    prev: Option<&FederatedAverage>,
    pathogen_weights: &[(PathogenPolicy, f64)],
    defender_weights: &[(DefenderPolicy, f64)],
    alpha: f64,
) -> Option<FederatedAverage> {
    let target_p = weighted_average_pathogen(pathogen_weights)?;
    let target_d = weighted_average_defender(defender_weights)?;
    let (p, d) = match prev {
        Some(prev) => (
            momentum_pathogen(&prev.pathogen, &target_p, alpha),
            momentum_defender(&prev.defender, &target_d, alpha),
        ),
        None => (target_p, target_d),
    };
    Some(FederatedAverage {
        n: pathogen_weights.len() + defender_weights.len(),
        pathogen: p,
        defender: d,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_pathogen_two() {
        let a = PathogenPolicy::default();
        let mut b = PathogenPolicy::default();
        b.weights.stealth = 0.8;
        b.weights.impact = 0.2;
        let avg = average_pathogen(&[a, b]).unwrap();
        // Mean of (default 0.4, 0.8) = 0.6, etc.
        assert!((avg.weights.stealth - 0.6).abs() < 1e-9);
        assert!((avg.weights.impact - 0.3).abs() < 1e-9);
    }

    #[test]
    fn empty_input_returns_none() {
        assert!(average_pathogen(&[]).is_none());
        assert!(average_defender(&[]).is_none());
        assert!(federated_average_policies(&[], &[]).is_none());
        assert!(federated_average_weighted(None, &[], &[], DEFAULT_MOMENTUM).is_none());
    }

    #[test]
    fn average_defender_preserves_population_size() {
        let a = DefenderPolicy::default();
        let mut b = DefenderPolicy::default();
        b.population_size = 20;
        let avg = average_defender(&[a, b]).unwrap();
        // Mean of 12 and 20 = 16, rounded to nearest usize.
        assert_eq!(avg.population_size, 16);
    }

    #[test]
    fn weighted_average_uses_fitness_weights() {
        let a = PathogenPolicy::default();
        let mut b = PathogenPolicy::default();
        b.weights.stealth = 0.8;
        // Weight `a` 1.0 and `b` 3.0 -> b dominates 3:1.
        let avg = weighted_average_pathogen(&[(a, 1.0), (b, 3.0)]).unwrap();
        let expected_stealth = (1.0 * 0.4 + 3.0 * 0.8) / 4.0;
        assert!((avg.weights.stealth - expected_stealth).abs() < 1e-9);
    }

    #[test]
    fn weighted_average_clamps_negative_weights() {
        let a = PathogenPolicy::default();
        let mut b = PathogenPolicy::default();
        b.weights.stealth = 0.8;
        // Negative weight on `a` should be treated as 0, so the
        // weighted mean is just `b`'s value.
        let avg = weighted_average_pathogen(&[(a, -1.0), (b, 2.0)]).unwrap();
        assert!((avg.weights.stealth - 0.8).abs() < 1e-9);
    }

    #[test]
    fn weighted_average_falls_back_to_uniform_when_all_zero() {
        let a = PathogenPolicy::default();
        let mut b = PathogenPolicy::default();
        b.weights.stealth = 0.8;
        // All weights zero -> uniform mean (0.4 + 0.8) / 2.
        let avg = weighted_average_pathogen(&[(a, 0.0), (b, 0.0)]).unwrap();
        assert!((avg.weights.stealth - 0.6).abs() < 1e-9);
    }

    #[test]
    fn momentum_pathogen_blends() {
        let prev = PathogenPolicy::default();
        let mut target = PathogenPolicy::default();
        target.weights.stealth = 1.0;
        let alpha = DEFAULT_MOMENTUM;
        let blended = momentum_pathogen(&prev, &target, alpha);
        // 0.7 * 0.4 + 0.3 * 1.0 = 0.58
        assert!((blended.weights.stealth - (alpha * 0.4 + (1.0 - alpha) * 1.0)).abs() < 1e-9);
    }

    #[test]
    fn federated_average_weighted_uses_prev_for_momentum() {
        let a = PathogenPolicy::default();
        let b = PathogenPolicy::default();
        let x = DefenderPolicy::default();
        let y = DefenderPolicy::default();
        // First call: no prev, no momentum — the output is just
        // the weighted mean (and defaults are uniform so it's the
        // same as plain mean).
        let first = federated_average_weighted(None, &[(a.clone(), 1.0), (b.clone(), 1.0)], &[(x.clone(), 1.0), (y.clone(), 1.0)], DEFAULT_MOMENTUM).unwrap();
        // Second call with the first as prev, same inputs, full
        // weight on the first: the new aggregate is dominated by
        // `first`. With α=0.7 and a target that equals the
        // previous aggregate (same defaults), the new aggregate
        // should equal the target exactly.
        let second = federated_average_weighted(Some(&first), &[(a, 1.0), (b, 1.0)], &[(x, 1.0), (y, 1.0)], DEFAULT_MOMENTUM).unwrap();
        assert!((second.pathogen.weights.stealth - first.pathogen.weights.stealth).abs() < 1e-9);
    }
}
