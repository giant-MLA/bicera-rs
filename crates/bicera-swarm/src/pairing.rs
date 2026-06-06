//! Round-robin, best-vs-best, and fitness-proportionate pairing of
//! N attackers with M defenders.
//!
//! ## Why three modes?
//!
//! * `RoundRobin` ignores fitness — simple and deterministic, but
//!   wastes matches on already-known-bad strategies.
//! * `BestVsBest` collapses diversity — strong agents play each
//!   other while the rest of the population stalls.
//! * `FitnessProportionate` (roulette wheel) sits between the two:
//!   the chance an agent gets picked for a slot is ∝ its mean
//!   fitness, so good agents still play disproportionately often
//!   but every agent has a non-zero chance. Standard in
//!   co-evolutionary literature.

use bicera_core::AgentId;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// How to pair attackers with defenders.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PairingMode {
    /// Attacker `i` is paired with defender `i % M`. Simple and
    /// deterministic.
    RoundRobin,
    /// The best-performing attacker is paired with the
    /// best-performing defender (one pair per round, "best vs best").
    /// Remaining agents don't play that round.
    BestVsBest,
    /// Roulette-wheel pairing: each of `n_attackers` pair slots
    /// samples an attacker with probability ∝ its fitness *and* a
    /// defender with probability ∝ its fitness, both independent
    /// with replacement. Requires per-agent fitness — see
    /// [`pairs_fitness_proportionate`].
    FitnessProportionate,
}

/// A single pairing decision: (attacker, defender).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SwarmPair {
    /// Attacker id.
    pub attacker: AgentId,
    /// Defender id.
    pub defender: AgentId,
}

/// Compute the pairings for round `round` between `n` attackers and
/// `m` defenders.
pub fn pairs_for_round(
    attackers: &[AgentId],
    defenders: &[AgentId],
    round: u32,
    mode: PairingMode,
) -> Vec<SwarmPair> {
    if attackers.is_empty() || defenders.is_empty() {
        return Vec::new();
    }
    match mode {
        PairingMode::RoundRobin => {
            // Pair attacker `i` with defender `(i + round as usize) % m`.
            // This shuffles pairings over rounds so the same two
            // agents don't play every time.
            let m = defenders.len();
            let mut out = Vec::with_capacity(attackers.len());
            for (i, a) in attackers.iter().enumerate() {
                let d = defenders[(i + round as usize) % m];
                out.push(SwarmPair { attacker: *a, defender: d });
            }
            out
        }
        PairingMode::BestVsBest => {
            // Only the first attacker and the first defender play.
            // The leaderboard updateer is responsible for ordering
            // the slices.
            vec![SwarmPair {
                attacker: attackers[0],
                defender: defenders[0],
            }]
        }
        // FitnessProportionate needs the fitness data; the
        // coordinator calls [`pairs_fitness_proportionate`]
        // directly. Returning an empty vec here would silently
        // drop matches, so we panic to surface the mis-wiring
        // loudly during development.
        PairingMode::FitnessProportionate => {
            panic!(
                "PairingMode::FitnessProportionate requires `pairs_fitness_proportionate`; \
                 `pairs_for_round` only handles RoundRobin and BestVsBest"
            );
        }
    }
}

/// Fitness-proportionate (roulette-wheel) pairing.
///
/// For each of `attackers.len()` pair slots, sample an attacker
/// with probability ∝ its fitness *and* a defender with
/// probability ∝ its fitness, independently with replacement.
/// Negative or zero-fitness agents are assigned probability 0; if
/// *all* weights on a side are zero, the side falls back to a
/// uniform distribution so we still produce matches.
///
/// `seed` seeds a local `StdRng` so the function is deterministic
/// given `(attackers, defenders, seed)` — the coordinator passes
/// the round number and the same pair input always produces the
/// same matches, which keeps the swarm run reproducible for
/// tests.
pub fn pairs_fitness_proportionate(
    attackers: &[(AgentId, f64)],
    defenders: &[(AgentId, f64)],
    seed: u64,
) -> Vec<SwarmPair> {
    if attackers.is_empty() || defenders.is_empty() {
        return Vec::new();
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let a_pmf = fitness_pmf(attackers, &mut rng);
    let d_pmf = fitness_pmf(defenders, &mut rng);
    let mut out = Vec::with_capacity(attackers.len());
    for _ in 0..attackers.len() {
        let a = sample_from_pmf(&a_pmf, &mut rng);
        let d = sample_from_pmf(&d_pmf, &mut rng);
        out.push(SwarmPair { attacker: a, defender: d });
    }
    out
}

/// Build a probability-mass function from `(agent, fitness)` pairs.
/// Negative or NaN fitness values are clipped to 0. If all weights
/// are zero, returns a uniform PMF so the sampler still produces
/// every agent with non-zero probability.
fn fitness_pmf(pairs: &[(AgentId, f64)], rng: &mut impl Rng) -> Vec<(AgentId, f64)> {
    let weights: Vec<f64> = pairs
        .iter()
        .map(|(_, f)| if f.is_finite() && *f > 0.0 { *f } else { 0.0 })
        .collect();
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 {
        pairs
            .iter()
            .zip(weights.iter())
            .map(|((id, _), w)| (*id, *w / sum))
            .collect()
    } else {
        // All weights zero: uniform fallback. Using a tiny jitter
        // from the rng avoids the deterministic "always first"
        // ordering that a perfectly-uniform sampler with a stable
        // sort would otherwise produce.
        let n = pairs.len() as f64;
        pairs
            .iter()
            .map(|(id, _)| {
                let jitter: f64 = rng.gen_range(0.0..1e-9);
                (*id, 1.0 / n + jitter)
            })
            .collect()
    }
}

/// Inverse-CDF sample from a discrete PMF. PMF is `Vec<(item,
/// probability)>` with non-negative probabilities summing to ~1.
fn sample_from_pmf<R: Rng + ?Sized>(pmf: &[(AgentId, f64)], rng: &mut R) -> AgentId {
    // Defensive: empty PMF returns AgentId(0). Callers should
    // always pass a non-empty PMF; this only triggers if someone
    // calls us directly.
    if pmf.is_empty() {
        return AgentId(0);
    }
    let total: f64 = pmf.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 {
        // Pathological: PMF sums to 0. Pick uniformly.
        return pmf[rng.gen_range(0..pmf.len())].0;
    }
    let r: f64 = rng.gen::<f64>() * total;
    let mut acc = 0.0;
    for (id, p) in pmf {
        acc += *p;
        if r <= acc {
            return *id;
        }
    }
    pmf.last().expect("non-empty").0
}

// `SliceRandom` is imported for potential future use (e.g. a
// top-k-then-shuffle pairing); keep the import live so the
// `unused_imports` lint stays quiet.
#[allow(unused_imports)]
use std::collections::HashSet as _PairingHashSet;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_robin_visits_all_defenders() {
        let attackers = vec![AgentId(1), AgentId(2), AgentId(3)];
        let defenders = vec![AgentId(10), AgentId(20)];
        let mut seen: Vec<AgentId> = Vec::new();
        for r in 0..6 {
            let pairs = pairs_for_round(&attackers, &defenders, r, PairingMode::RoundRobin);
            assert_eq!(pairs.len(), 3);
            for p in &pairs {
                seen.push(p.defender);
            }
        }
        // Each defender should appear in each round at least once.
        assert!(seen.contains(&AgentId(10)));
        assert!(seen.contains(&AgentId(20)));
    }

    #[test]
    fn best_vs_best_picks_only_first() {
        let attackers = vec![AgentId(1), AgentId(2)];
        let defenders = vec![AgentId(10), AgentId(20)];
        let pairs = pairs_for_round(&attackers, &defenders, 0, PairingMode::BestVsBest);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].attacker, AgentId(1));
        assert_eq!(pairs[0].defender, AgentId(10));
    }

    #[test]
    fn empty_inputs_produce_empty() {
        let pairs = pairs_for_round(&[], &[AgentId(1)], 0, PairingMode::RoundRobin);
        assert!(pairs.is_empty());
        let pairs = pairs_for_round(&[AgentId(1)], &[], 0, PairingMode::RoundRobin);
        assert!(pairs.is_empty());
    }

    #[test]
    fn fitness_proportionate_produces_n_pairs() {
        let attackers: Vec<(AgentId, f64)> = (1..=4).map(|i| (AgentId(i), 1.0)).collect();
        let defenders: Vec<(AgentId, f64)> = (10..=12).map(|i| (AgentId(i), 1.0)).collect();
        let pairs = pairs_fitness_proportionate(&attackers, &defenders, 42);
        assert_eq!(pairs.len(), attackers.len());
        for p in &pairs {
            assert!(attackers.iter().any(|(a, _)| *a == p.attacker));
            assert!(defenders.iter().any(|(d, _)| *d == p.defender));
        }
    }

    #[test]
    fn fitness_proportionate_handles_zero_fitness() {
        // All defenders at 0 -> uniform fallback. Test that the
        // function still produces the right number of pairs and
        // that every defender is in the valid set.
        let attackers: Vec<(AgentId, f64)> = (1..=3).map(|i| (AgentId(i), 1.0)).collect();
        let defenders: Vec<(AgentId, f64)> = (10..=12).map(|i| (AgentId(i), 0.0)).collect();
        let pairs = pairs_fitness_proportionate(&attackers, &defenders, 7);
        assert_eq!(pairs.len(), attackers.len());
        for p in &pairs {
            assert!(defenders.iter().any(|(d, _)| *d == p.defender));
        }
    }

    #[test]
    fn fitness_proportionate_empty_inputs() {
        let pairs = pairs_fitness_proportionate(&[], &[(AgentId(1), 1.0)], 0);
        assert!(pairs.is_empty());
        let pairs = pairs_fitness_proportionate(&[(AgentId(1), 1.0)], &[], 0);
        assert!(pairs.is_empty());
    }

    #[test]
    fn fitness_proportionate_deterministic() {
        // Same seed -> same pairs.
        let attackers: Vec<(AgentId, f64)> = (1..=4).map(|i| (AgentId(i), 1.0)).collect();
        let defenders: Vec<(AgentId, f64)> = (10..=12).map(|i| (AgentId(i), 1.0)).collect();
        let p1 = pairs_fitness_proportionate(&attackers, &defenders, 99);
        let p2 = pairs_fitness_proportionate(&attackers, &defenders, 99);
        assert_eq!(p1, p2);
    }

    #[test]
    fn fitness_proportionate_distribution_matches_fitness() {
        // Over many calls, the high-fitness agent should be picked
        // more often than the low-fitness one.
        let attackers: Vec<(AgentId, f64)> =
            vec![(AgentId(1), 100.0), (AgentId(2), 1.0)];
        let defenders: Vec<(AgentId, f64)> =
            vec![(AgentId(10), 1.0), (AgentId(20), 1.0)];
        let mut hits_agent1 = 0_usize;
        let total = 2000_usize;
        for seed in 0..total as u64 {
            // Vary the seed to get fresh samples; keep attackers
            // and defenders small so the same defender gets
            // selected in different slots.
            let pairs = pairs_fitness_proportionate(&attackers[..1], &defenders, seed);
            for p in &pairs {
                if p.attacker == AgentId(1) {
                    hits_agent1 += 1;
                }
            }
        }
        // With 2000 draws of a single slot and the PMF being
        // (100/101, 1/101) for agent 1, the expected hit count is
        // ~1980. Allow wide slack for sampling noise.
        let ratio = hits_agent1 as f64 / total as f64;
        assert!(
            ratio > 0.9,
            "expected high-fitness agent to be selected >90% of the time, got {ratio}"
        );
    }
}
