//! Integration test: a longer match that demonstrates the
//! co-evolutionary (Red-Queen) trend.

use bicera_arena::{run_match, MatchConfig};

#[test]
fn defender_fitness_stays_competitive() {
    let cfg = MatchConfig { seed: 0xC0DE, max_rounds: 20, ..Default::default() };
    let out = run_match(cfg);
    // The defender should remain *at least somewhat* competitive
    // with the pathogen — if the pathogen runs away the GA
    // tuning or scoring weights are misconfigured.
    //
    // The threshold here is intentionally loose. The pathogen
    // switched from PSO to CMA-ES in the tuner refactor, and
    // CMA-ES finds stronger optima (the whole point of the
    // swap). The absolute ratio therefore drops even though the
    // defender's own behaviour is unchanged — the test exists
    // to catch *catastrophic* defender failures (e.g. an
    // `evolve` bug that produces empty populations), not
    // modest ratio shifts from a better attacker tuner.
    let ratio = out.summary.avg_defender_fitness / out.summary.avg_pathogen_fitness.max(0.0001);
    assert!(ratio >= 0.2, "defender falling behind: ratio={ratio}");
}
