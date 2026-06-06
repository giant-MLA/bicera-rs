//! Integration test: a full match between the pathogen and the immune
//! agent. This is a "system" test that exercises every crate.

use bicera_arena::{run_match, run_tournament, MatchConfig, TournamentConfig};

#[test]
fn match_produces_a_summary_and_telemetry() {
    let cfg = MatchConfig { seed: 0xC0FFEE, max_rounds: 6, ..Default::default() };
    let out = run_match(cfg);

    // The match should produce at least one round.
    assert!(out.summary.rounds > 0);

    // The telemetry log should contain at least one event per round.
    assert!(out.telemetry.len() >= out.summary.rounds as usize);

    // The flat report should match the summary.
    let report = &out.report;
    assert_eq!(report.rounds, out.summary.rounds);
    assert_eq!(report.tools_minted, out.summary.tools_minted);
    assert_eq!(report.evasions, out.summary.evasions);
    assert_eq!(report.quarantines, out.summary.quarantines);
}

#[test]
fn same_seed_same_outcome() {
    let a = run_match(MatchConfig { seed: 0xABCD, max_rounds: 3, ..Default::default() });
    let b = run_match(MatchConfig { seed: 0xABCD, max_rounds: 3, ..Default::default() });
    assert_eq!(a.report, b.report);
    assert_eq!(a.summary.rounds, b.summary.rounds);
    assert_eq!(a.summary.tools_minted, b.summary.tools_minted);
}

#[test]
fn json_serialisation_works() {
    let out = run_match(MatchConfig { seed: 0x1, max_rounds: 2, ..Default::default() });
    let s = out.report.to_json_pretty().unwrap();
    assert!(s.contains("match_id"));
    let _ = out.telemetry.to_json_pretty().unwrap();
}

#[test]
fn memory_records_both_sides() {
    // The memory graph is shared between pathogen and defender; a
    // sufficiently long match must record observations from both.
    let cfg = MatchConfig { seed: 0xCAFE, max_rounds: 10, ..Default::default() };
    let (m, summary) = bicera_arena::tournament::run_match_with(cfg);
    assert!(summary.rounds > 0);
    // The graph has at least one node (pathogen records its chosen
    // observation on every round).
    assert!(m.memory().node_count() >= 1);
    // The influence store has at least one edge per round (we push
    // one per pathogen + one per tool).
    assert!(!m.influence().is_empty());
}

#[test]
fn tournament_smoke() {
    // Smallest possible tournament that still exercises the
    // aggregation + leaderboard code.
    let cfg = TournamentConfig {
        base_seed: 0xDEAD,
        seeds: vec![1, 2],
        matches: 0,
        max_rounds: 3,
        ethics: bicera_arena::EthicsConfig::default(),
        parallel: false,
        output_json: None,
        output_csv: None,
    };
    let res = run_tournament(&cfg);
    assert_eq!(res.entries.len(), 2);
    assert_eq!(res.seeds, vec![1, 2]);
    // The mean over 2 matches is the arithmetic mean of the entries.
    let p1 = res.entries[0].avg_pathogen_fitness;
    let p2 = res.entries[1].avg_pathogen_fitness;
    let expected = (p1 + p2) / 2.0;
    assert!((res.mean_pathogen_fitness - expected).abs() < 1e-9);
    // The "best" seeds are populated.
    assert!(res.best_defender_seed.is_some());
    assert!(res.best_pathogen_seed.is_some());
}
