//! `coevolution_trend` — runs a longer match and prints the per-round
//! fitness trend for both sides, illustrating the Red-Queen dynamic.

use bicera_arena::{run_match, MatchConfig};

fn main() -> anyhow::Result<()> {
    let cfg = MatchConfig {
        seed: 0xCAFE_F00D,
        max_rounds: 30,
        ..Default::default()
    };
    let out = run_match(cfg);

    println!("round | pathogen_fit | defender_fit | tools");
    println!("------+--------------+--------------+------");
    for r in &out.summary.rounds_detail {
        println!(
            "  {:3} |     {:>7.3}  |     {:>7.3}  |  {:>3}",
            r.round, r.pathogen_fitness, r.defender_fitness, r.tool_count
        );
    }
    println!();
    println!(
        "averages: pathogen={:.3} defender={:.3}",
        out.summary.avg_pathogen_fitness, out.summary.avg_defender_fitness
    );
    Ok(())
}
