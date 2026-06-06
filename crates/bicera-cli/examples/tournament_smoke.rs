//! `tournament_smoke` — run a small BICERA tournament and print the
//! leaderboard summary.
//!
//! Run with:
//!
//! ```text
//! cargo run --example tournament_smoke
//! ```

use bicera_arena::{run_tournament, TournamentConfig};

fn main() -> anyhow::Result<()> {
    let cfg = TournamentConfig {
        base_seed: 0xBEEF_C0DE,
        seeds: vec![1, 2, 3, 4, 5],
        matches: 0,
        max_rounds: 10,
        ethics: bicera_arena::EthicsConfig::default(),
        parallel: true,
        output_json: None,
        output_csv: None,
    };
    let res = run_tournament(&cfg);
    println!("tournament: {} matches", res.entries.len());
    println!("mean pathogen fit  : {:.3}", res.mean_pathogen_fitness);
    println!("mean defender fit  : {:.3}", res.mean_defender_fitness);
    println!("mean evasions      : {:.2}", res.mean_evasions);
    println!("mean tools / match : {:.2}", res.mean_tools);
    if let Some(s) = res.best_defender_seed {
        println!("best defender seed : 0x{s:x}");
    }
    if let Some(s) = res.best_pathogen_seed {
        println!("best pathogen seed : 0x{s:x}");
    }
    Ok(())
}
