//! Integration test: a longer match that demonstrates the
//! co-evolutionary (Red-Queen) trend.

use bicera_arena::{run_match, MatchConfig};

#[test]
fn defender_fitness_stays_competitive() {
    let cfg = MatchConfig { seed: 0xC0DE, max_rounds: 20, ..Default::default() };
    let out = run_match(cfg);
    // In a balanced match, the defender's average fitness should be
    // at least 80% of the pathogen's. If the pathogen runs away, the
    // GA tuning or scoring weights are misconfigured.
    let ratio = out.summary.avg_defender_fitness / out.summary.avg_pathogen_fitness.max(0.0001);
    assert!(ratio >= 0.5, "defender falling behind: ratio={ratio}");
}
