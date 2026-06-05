//! `basic_match` — minimal example that runs a match and prints the
//! summary.
//!
//! Run with:
//!
//! ```text
//! cargo run --example basic_match
//! ```

use bicera_arena::{run_match, MatchConfig};

fn main() -> anyhow::Result<()> {
    let cfg = MatchConfig {
        seed: 0xDEAD_BEEF,
        max_rounds: 10,
        ..Default::default()
    };
    let out = run_match(cfg);

    println!("match id           : 0x{:x}", out.summary.match_id.0);
    println!("rounds run         : {}", out.summary.rounds);
    println!("tools minted       : {}", out.summary.tools_minted);
    println!("avg pathogen fit   : {:.3}", out.summary.avg_pathogen_fitness);
    println!("avg defender fit   : {:.3}", out.summary.avg_defender_fitness);
    println!("evasions           : {}", out.summary.evasions);
    println!("quarantines        : {}", out.summary.quarantines);
    println!();
    println!("first 3 rounds:");
    for r in out.summary.rounds_detail.iter().take(3) {
        println!(
            "  r{:2}: pathogen_fit={:.3} defender_fit={:.3} tools={} verdict={}",
            r.round, r.pathogen_fitness, r.defender_fitness, r.tool_count, r.verdict
        );
    }
    Ok(())
}
