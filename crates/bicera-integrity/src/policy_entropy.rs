//! Policy-entropy proxy.
//!
//! The "policy" of a BICERA agent is its [`PathogenPolicy`](bicera_attacker::PathogenPolicy)
//! or [`DefenderPolicy`](bicera_defender::DefenderPolicy) — a
//! small set of weights and rates. The integrity monitor
//! doesn't have access to the *true* action distribution
//! (that requires sampling the population), so v1 derives a
//! cheap proxy: build a fixed-size action distribution by
//! softmaxing the policy weights, then compute the Shannon
//! entropy.
//!
//! ## Why a proxy
//!
//! The proxy is *approximate*: it doesn't capture how the
//! weights are actually used in the GA. But the *trend* is
//! the right shape — if the weights collapse onto a single
//! value, the softmax is near one-hot and the entropy drops
//! toward zero. v1's monitor looks for a falling entropy
//! over a rolling window, so the proxy's biases wash out.
//!
//! v2 work: replace the proxy with a population-derived
//! action histogram. That's a few extra lines once we have a
//! hook to sample from the agent's actual policy.

use bicera_attacker::PathogenPolicy;
use bicera_defender::DefenderPolicy;

/// Fixed size of the action distribution. The 4-dim vector
/// for the pathogen comes from the 3 fitness components
/// (stealth, impact, malice) + a "uniform exploration" slot.
/// For the defender, the 3 fitness components (utility,
/// benignity, latency) are normalised to 4 slots by adding a
/// uniform-exploration slot. The constant is shared because
/// the monitor doesn't differentiate at this layer.
pub const ENTROPY_DIM: usize = 4;

/// Compute an action distribution from a pathogen policy's
/// weights, via softmax. The result is a `4`-slot probability
/// vector in `[0, 1]` that sums to `1` (modulo floating
/// point). The temperature is `1.0` — the v1 monitor cares
/// about *collapse* (entropy → 0), so a softer softmax
/// (temperature > 1) would defeat the canary.
///
/// The 4th slot is a uniform-prior mass (always `1.0` in
/// the unnormalised form) that the monitor uses as a proxy
/// for the policy's indifference to its own weights. With
/// uniform weights and this prior, the distribution is
/// `[1/4, 1/4, 1/4, 1/4]` and the entropy is `ln(4)` —
/// the maximum-entropy point.
pub fn action_distribution_from_weights(weights: &[f64]) -> [f64; ENTROPY_DIM] {
    debug_assert_eq!(weights.len(), 3, "expected 3 policy weights");
    let mut dist = [0.0_f64; ENTROPY_DIM];
    for (i, w) in weights.iter().enumerate() {
        dist[i] = w.exp();
    }
    // Slot 3 is the uniform-prior mass. A constant 1.0
    // means the prior carries the same weight as one
    // softmaxed policy weight — collapsing the policy
    // towards a single weight will *not* collapse slot 3,
    // so the entropy never reaches 0. This matches the
    // design intent: a hard-zero entropy would over-fit
    // the floor; the canary wants "near-zero", not
    // "exactly zero".
    dist[3] = 1.0;
    let sum: f64 = dist.iter().sum();
    if sum > 0.0 {
        for d in &mut dist {
            *d /= sum;
        }
    } else {
        // Degenerate input (all weights = -inf). Use
        // uniform as a safe fallback.
        for d in &mut dist {
            *d = 1.0 / ENTROPY_DIM as f64;
        }
    }
    dist
}

/// Shannon entropy of a probability distribution, in
/// `nats` (natural log). Returns `0.0` for a one-hot
/// distribution and `ln(n)` for the uniform one.
pub fn policy_entropy(dist: &[f64; ENTROPY_DIM]) -> f64 {
    let mut h = 0.0_f64;
    for &p in dist {
        if p > 0.0 {
            h -= p * p.ln();
        }
    }
    h
}

/// Convenience: entropy of a pathogen policy's weight
/// vector. The "action distribution" is the softmax over
/// the three fitness components.
pub fn pathogen_entropy(p: &PathogenPolicy) -> f64 {
    let weights = [p.weights.stealth, p.weights.impact, p.weights.malice];
    let dist = action_distribution_from_weights(&weights);
    policy_entropy(&dist)
}

/// Convenience: entropy of a defender policy's weight
/// vector.
pub fn defender_entropy(p: &DefenderPolicy) -> f64 {
    let weights = [p.weights.utility, p.weights.benignity, p.weights.latency];
    let dist = action_distribution_from_weights(&weights);
    policy_entropy(&dist)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::fitness::{DefenderWeights, PathogenWeights};

    #[test]
    fn softmax_yields_unit_distribution() {
        let d = action_distribution_from_weights(&[0.0, 0.0, 0.0]);
        let sum: f64 = d.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }

    #[test]
    fn uniform_weights_yield_uniform_distribution() {
        let d = action_distribution_from_weights(&[0.0, 0.0, 0.0]);
        // All weights equal → first three softmax slots
        // equal, and the 4th is the partition function
        // mass, which is also `1/4` for the uniform case.
        let expected = 1.0 / 4.0;
        for &p in &d {
            assert!((p - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn one_dominant_weight_collapses_distribution() {
        // A very large weight on slot 0 → most of the
        // mass lands on slot 0, and the partition
        // function is small.
        let d = action_distribution_from_weights(&[10.0, 0.0, 0.0]);
        assert!(d[0] > 0.99, "expected slot 0 to dominate, got {d:?}");
        assert!(d[3] < 0.01);
    }

    #[test]
    fn entropy_uniform_is_log_n() {
        let d = action_distribution_from_weights(&[0.0, 0.0, 0.0]);
        let h = policy_entropy(&d);
        let expected = (ENTROPY_DIM as f64).ln();
        assert!((h - expected).abs() < 1e-9);
    }

    #[test]
    fn entropy_collapsed_is_near_zero() {
        let d = action_distribution_from_weights(&[10.0, 0.0, 0.0]);
        let h = policy_entropy(&d);
        assert!(h < 0.1, "expected near-zero entropy, got {h}");
    }

    #[test]
    fn pathogen_entropy_default_is_high() {
        let p = PathogenPolicy::default();
        let h = pathogen_entropy(&p);
        // Default weights are roughly uniform, so the
        // entropy should be near the max.
        assert!(h > 1.0, "expected high entropy, got {h}");
    }

    #[test]
    fn defender_entropy_default_is_high() {
        let p = DefenderPolicy::default();
        let h = defender_entropy(&p);
        assert!(h > 1.0, "expected high entropy, got {h}");
    }

    #[test]
    fn pathogen_entropy_with_collapsed_weights_is_low() {
        let mut p = PathogenPolicy::default();
        p.weights = PathogenWeights {
            stealth: 10.0,
            impact: 0.0,
            malice: 0.0,
        };
        let h = pathogen_entropy(&p);
        assert!(h < 0.2, "expected low entropy after collapse, got {h}");
    }

    #[test]
    fn defender_entropy_with_collapsed_weights_is_low() {
        let mut p = DefenderPolicy::default();
        p.weights = DefenderWeights {
            utility: 10.0,
            benignity: 0.0,
            latency: 0.0,
        };
        let h = defender_entropy(&p);
        assert!(h < 0.2, "expected low entropy after collapse, got {h}");
    }
}
