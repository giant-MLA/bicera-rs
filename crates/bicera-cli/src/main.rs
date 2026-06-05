//! `bicera` — the command-line interface.

use anyhow::{Context, Result};
use bicera_arena::{run_match, MatchConfig};
use bicera_attacker::{PathogenAgent, PathogenConfig};
use bicera_defender::{DefenderAgent, DefenderConfig};
use bicera_sandbox::{Sandbox, SymbolicSandbox};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(name = "bicera", version, about = "Bio-Digital Co-Evolutionary Repurposing Architecture")]
struct Cli {
    /// Subcommand.
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Run a single match and print a summary.
    Run {
        /// RNG seed.
        #[arg(long, default_value_t = 0xBEEF_C0DE)]
        seed: u64,
        /// Number of rounds.
        #[arg(long, default_value_t = 25)]
        rounds: u32,
        /// Write a JSON telemetry log to this path.
        #[arg(long)]
        telemetry: Option<PathBuf>,
    },
    /// Run a quick demo with sane defaults.
    Demo,
    /// Inspect a specific trait / genome / score computation.
    Inspect,
    /// Print the version and exit.
    Version,
}

fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run { seed, rounds, telemetry } => {
            let cfg = MatchConfig { seed, max_rounds: rounds, ..Default::default() };
            let out = run_match(cfg);
            println!("match summary: {:#?}", out.summary);
            println!("flat report: {}", out.report.to_json_pretty().unwrap_or_default());
            if let Some(path) = telemetry {
                let json = out.telemetry.to_json_pretty().context("telemetry serialization")?;
                std::fs::write(&path, json).with_context(|| format!("write {}", path.display()))?;
                println!("telemetry written to {}", path.display());
            }
        }
        Cmd::Demo => {
            let cfg = MatchConfig { seed: 0xA5A5, max_rounds: 12, ..Default::default() };
            let out = run_match(cfg);
            println!("rounds run      : {}", out.summary.rounds);
            println!("tools minted    : {}", out.summary.tools_minted);
            println!("avg pathogen fit: {:.3}", out.summary.avg_pathogen_fitness);
            println!("avg defender fit: {:.3}", out.summary.avg_defender_fitness);
            println!("evasions        : {}", out.summary.evasions);
            println!("quarantines     : {}", out.summary.quarantines);
            println!();
            println!("first three rounds:");
            for r in out.summary.rounds_detail.iter().take(3) {
                println!("  round {:2}: pathogen_fit={:.3} defender_fit={:.3} tools={} verdict={}",
                    r.round, r.pathogen_fitness, r.defender_fitness, r.tool_count, r.verdict);
            }
        }
        Cmd::Inspect => {
            inspect();
        }
        Cmd::Version => {
            println!("bicera {}", env!("CARGO_PKG_VERSION"));
        }
    }
    Ok(())
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let _ = fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")))
        .with_target(false)
        .try_init();
}

fn inspect() {
    // Build a tiny genome and judge it.
    use bicera_core::genome::{Genome, Lineage};
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;
    let g = Genome::new(
        GenomeId(1),
        vec![
            Trait::ScanFile { path_pattern: "*.log".into(), recursive: true },
            Trait::HashArtifact { algo: bicera_core::ir::HashAlgo::Blake3, salt: None },
            Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::HashLogMove },
            Trait::LogAlert { severity: 4, channel: "ops".into() },
        ],
        Generation(0),
        Lineage::seed(),
        "demo",
    )
    .unwrap();
    let sandbox = SymbolicSandbox::default_sandbox();
    let p = sandbox.judge(&g).unwrap();
    println!("genome:  {}", g.summary());
    println!("benignity: {:.3}", p.scores.benignity);
    println!("impact:    {:.3}", p.scores.impact);
    println!("utility:   {:.3}", p.scores.utility);
    println!("stealth:   {:.3}", p.scores.stealth);
    println!("verdict:   {}", p.verdict);
    println!("flags:     {}", bicera_core::fitness::describe_flags(p.behaviors));
}

#[allow(dead_code)]
fn _suppress(_: PathogenConfig, _: DefenderConfig, _: PathogenAgent, _: DefenderAgent) {}
