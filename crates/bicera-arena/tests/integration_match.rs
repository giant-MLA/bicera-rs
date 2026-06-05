//! Integration test: a full match between the pathogen and the immune
//! agent. This is a "system" test that exercises every crate.

use bicera_arena::{run_match, MatchConfig};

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
