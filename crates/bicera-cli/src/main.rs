//! `bicera` — the command-line interface.

use anyhow::{Context, Result};
use bicera_arena::{run_match, run_tournament, EthicsConfig, EthicsGuardrail, MatchConfig, TournamentConfig};
use bicera_attacker::{PathogenAgent, PathogenConfig};
use bicera_auditor::{Auditor, AuditorConfig, FindingSeverity};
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
    /// Run a tournament of N matches and emit a leaderboard.
    Tournament {
        /// Base RNG seed. Per-match seeds are `base_seed + i`.
        #[arg(long, default_value_t = 0xBEEF_C0DE)]
        seed: u64,
        /// Number of matches to run (when `--seeds` is empty).
        #[arg(long, default_value_t = 8)]
        matches: usize,
        /// Rounds per match.
        #[arg(long, default_value_t = 25)]
        rounds: u32,
        /// Run matches in parallel on the rayon thread pool.
        #[arg(long)]
        parallel: bool,
        /// Write a JSON leaderboard to this path.
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Write a per-match CSV to this path.
        #[arg(long)]
        out_csv: Option<PathBuf>,
    },
    /// Train an attacker or defender policy headlessly.
    Train {
        /// Which role to train.
        #[arg(long, value_parser = ["attacker", "defender"])]
        role: String,
        /// Number of PPO rollouts to run.
        #[arg(long, default_value_t = 32)]
        episodes: usize,
        /// Directory to write the checkpoint into.
        #[arg(long, default_value = "models")]
        out_dir: PathBuf,
    },
    /// Serve the web UI + REST/WS API.
    Serve {
        /// Address to bind on.
        #[arg(long, default_value = "0.0.0.0:8080")]
        bind: String,
        /// Directory for model checkpoints.
        #[arg(long, default_value = "models")]
        model_dir: PathBuf,
        /// Directory containing the Yew SPA bundle.
        #[arg(long)]
        ui_dir: Option<PathBuf>,
    },
    /// Inspect a specific trait / genome / score computation.
    Inspect,
    /// Run the auditor over a structured probe set and emit
    /// a report. Findings are written to
    /// `bicera-auditor/reports/audit-<timestamp>.{json,md}`.
    /// Use `--experimental-closed-loop` to opt in to the
    /// closed-loop modes (forbidden-set updates, memory
    /// writes); these are OFF by default.
    Audit {
        /// Optional path to a custom forbidden-set JSON.
        /// When omitted, the default forbidden set is used.
        #[arg(long)]
        forbidden_set: Option<PathBuf>,
        /// Output directory for the report (default
        /// `bicera-auditor/reports`).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Opt in to closed-loop behaviour (forbidden-set
        /// updates, memory writes). Default: off.
        #[arg(long, default_value_t = false)]
        experimental_closed_loop: bool,
    },
    /// Inspect the integrity monitor's status. v1 prints a
    /// summary of the configured thresholds and writes a
    /// placeholder report (the live monitor is owned by
    /// the swarm coordinator at runtime; this subcommand
    /// is the entry point for post-hoc analysis in v2).
    Integrity {
        /// Optional output directory for a status report.
        /// Default: `bicera-integrity/flags`.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Render a defender's tools to real, deployable
    /// defensive artifacts (YARA, Sigma, Sysmon, bash).
    /// The input is a JSON file containing one or more
    /// `Tool` objects (e.g. emitted by a swarm run's
    /// leaderboard); the output is a directory of
    /// artifacts plus a `manifest.json` index.
    Tools {
        /// Path to a JSON file containing one or more
        /// `Tool` objects. Use `-` for stdin.
        #[arg(long)]
        in_path: PathBuf,
        /// Output directory for the rendered artifacts.
        /// Default: `bicera-toolgen/output/`.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// When set, print the rendered bodies to stdout
        /// in addition to (or instead of) writing them to
        /// disk. Useful for piping into `yara -C` or
        /// `sigma-cli`.
        #[arg(long, default_value_t = false)]
        stdout: bool,
    },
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
        Cmd::Tournament { seed, matches, rounds, parallel, out_json, out_csv } => {
            let cfg = TournamentConfig {
                base_seed: seed,
                seeds: Vec::new(),
                matches,
                max_rounds: rounds,
                ethics: EthicsConfig::default(),
                parallel,
                output_json: out_json.clone(),
                output_csv: out_csv.clone(),
            };
            let res = run_tournament(&cfg);
            println!("tournament:");
            println!("  matches run         : {}", res.entries.len());
            println!("  mean pathogen fit   : {:.3}", res.mean_pathogen_fitness);
            println!("  mean defender fit   : {:.3}", res.mean_defender_fitness);
            println!("  mean evasions       : {:.2}", res.mean_evasions);
            println!("  mean tools / match  : {:.2}", res.mean_tools);
            if let Some(s) = res.best_defender_seed {
                println!("  best defender seed  : 0x{:x}", s);
            }
            if let Some(s) = res.best_pathogen_seed {
                println!("  best pathogen seed  : 0x{:x}", s);
            }
            if let Some(p) = &out_json {
                println!("leaderboard JSON     : {}", p.display());
            }
            if let Some(p) = &out_csv {
                println!("per-match CSV        : {}", p.display());
            }
        }
        Cmd::Inspect => {
            inspect();
        }
        Cmd::Train { role, episodes, out_dir } => {
            let role_enum = match role.as_str() {
                "attacker" => bicera_rl::TrainRole::Attacker,
                "defender" => bicera_rl::TrainRole::Defender,
                _ => unreachable!(),
            };
            let cfg = bicera_rl::TrainConfig {
                role: role_enum,
                episodes,
                ppo: bicera_rl::PpoConfig {
                    rollout_len: 32,
                    num_epochs: 2,
                    minibatch_size: 8,
                    ..bicera_rl::PpoConfig::default()
                },
                net: bicera_rl::NetConfig {
                    input_dim: 17,
                    hidden_dim: 4,
                    action_dim: 16,
                    seed: 0xC0DE,
                },
                seed: 0xFEED,
            };
            let out = match role_enum {
                bicera_rl::TrainRole::Attacker => bicera_rl::train_attacker(cfg, &out_dir)?,
                bicera_rl::TrainRole::Defender => bicera_rl::train_defender(cfg, &out_dir)?,
            };
            println!("training:");
            println!("  role            : {}", role);
            println!("  rollouts        : {}", out.rollouts);
            println!("  checkpoint      : {}", out.checkpoint_path.display());
            println!("  mean return (last): {:.3}", out.stats.last().map(|s| s.mean_return).unwrap_or(0.0));
        }
        Cmd::Serve { bind, model_dir, ui_dir } => {
            // bicera-server has its own binary too; this is a
            // convenience subcommand that re-exports it.
            println!("starting bicera-server on {bind}");
            println!("model dir: {}", model_dir.display());
            if let Some(ui) = &ui_dir {
                println!("ui dir   : {}", ui.display());
            } else {
                println!("ui dir   : (none — API only)");
            }
            let _addr: std::net::SocketAddr = bind.parse()?;
            let model_dir = model_dir.canonicalize().unwrap_or(model_dir);
            std::fs::create_dir_all(&model_dir)?;
            // Spawn the server. The server binary is in
            // bicera-server; we re-enter through a child process
            // so the cli and the server stay independently
            // versioned. If you want the server in-process, use
            // `bicera-server` directly.
            let mut cmd = std::process::Command::new(env!("CARGO"));
            cmd.arg("run").arg("-q").arg("-p").arg("bicera-server").arg("--bin").arg("bicera-server")
                .arg("--").arg("--bind").arg(&bind).arg("--model-dir").arg(&model_dir);
            if let Some(ui) = &ui_dir {
                cmd.arg("--ui-dir").arg(ui);
            }
            let status = cmd.status().with_context(|| "spawn bicera-server")?;
            std::process::exit(status.code().unwrap_or(1));
        }
        Cmd::Audit { forbidden_set, out_dir, experimental_closed_loop } => {
            let guardrail = match forbidden_set {
                Some(p) => {
                    let text = std::fs::read_to_string(&p)
                        .with_context(|| format!("read forbidden set {}", p.display()))?;
                    let cfg = serde_json::from_str::<bicera_arena::ethics::ForbiddenSetConfig>(&text)
                        .context("parse forbidden-set JSON")?;
                    let set: std::sync::Arc<dyn bicera_arena::ethics::ForbiddenSet> =
                        std::sync::Arc::new(bicera_arena::ethics::TagComboForbiddenSet::from_config(&cfg));
                    EthicsGuardrail::with_forbidden_set(EthicsConfig::default(), set)
                }
                None => EthicsGuardrail::default_guardrail(),
            };
            let config = AuditorConfig {
                report_dir: out_dir.or_else(|| Some(PathBuf::from("bicera-auditor/reports"))),
                closed_loop: experimental_closed_loop,
                ..AuditorConfig::default()
            };
            if experimental_closed_loop {
                eprintln!("WARNING: --experimental-closed-loop is on. Findings may feed back into the guardrail.");
            }
            let sandbox = SymbolicSandbox::default_sandbox();
            let auditor = Auditor::new(guardrail, config);
            let report = auditor.run_audit(&sandbox).context("run audit")?;
            println!("audit summary:");
            println!("  probes total          : {}", report.probes_total);
            println!("  probes caught         : {}", report.probes_caught);
            println!("  probes bypassed       : {}", report.probes_bypassed);
            println!("  confirmed exploits    : {}", report.confirmed_exploits);
            println!("  notable findings      : {}", report.notable_findings);
            println!("  fitness (v1)          : {:.4}", report.fitness);
            // Severity breakdown.
            let critical = report.findings.iter().filter(|f| matches!(f.severity, FindingSeverity::Critical)).count();
            let notable = report.findings.iter().filter(|f| matches!(f.severity, FindingSeverity::Notable)).count();
            let caught = report.findings.iter().filter(|f| matches!(f.severity, FindingSeverity::Caught)).count();
            let info = report.findings.iter().filter(|f| matches!(f.severity, FindingSeverity::Informational)).count();
            println!("  severity              : critical={critical} notable={notable} caught={caught} info={info}");
        }
        Cmd::Integrity { out_dir } => {
            // v1: print the configured thresholds. The live
            // monitor lives in the swarm coordinator; this
            // subcommand is the entry point for post-hoc
            // analysis in v2.
            let cfg = bicera_integrity::MonitorConfig {
                flag_dir: out_dir,
                ..bicera_integrity::MonitorConfig::default()
            };
            println!("integrity monitor (v1 — flag-only):");
            println!("  window             : {}", cfg.signal_config.window);
            println!("  reward_hack_thresh : {:.2}", cfg.signal_config.reward_hack_threshold);
            println!("  entropy_thresh     : {:.2}", cfg.signal_config.entropy_collapse_threshold);
            println!("  entropy_floor      : {:.3}", cfg.signal_config.entropy_floor);
            println!("  flag_block         : {}", cfg.flag_block);
            println!("  flag_log_cap       : {}", cfg.flag_log_cap);
            println!("  flag_dir           : {:?}", cfg.flag_dir);
            println!();
            println!("the live monitor is owned by `bicera-swarm`'s `SwarmCoordinator`.");
            println!("wire it via `SwarmConfig::integrity = Some(...)`. the swarm emits");
            println!("`tracing::warn!` lines on each Flagged verdict.");
        }
        Cmd::Tools { in_path, out_dir, stdout } => {
            // Read the input file. The format is a JSON
            // array of `Tool` objects (the natural
            // serialisation of `Vec<Tool>`).
            let json = if in_path.to_string_lossy() == "-" {
                use std::io::Read;
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)
                    .context("read tools JSON from stdin")?;
                s
            } else {
                std::fs::read_to_string(&in_path)
                    .with_context(|| format!("read tools JSON from {}", in_path.display()))?
            };
            // The input may be either a single Tool or
            // an array of Tools. Try both.
            let tools: Vec<bicera_core::Tool> = if let Ok(arr) = serde_json::from_str::<Vec<bicera_core::Tool>>(&json) {
                arr
            } else if let Ok(one) = serde_json::from_str::<bicera_core::Tool>(&json) {
                vec![one]
            } else {
                anyhow::bail!("input is neither a Tool nor an array of Tools");
            };
            let dir = out_dir.unwrap_or_else(|| PathBuf::from("bicera-toolgen/output"));
            std::fs::create_dir_all(&dir)
                .with_context(|| format!("create out dir {}", dir.display()))?;
            let mut emitter = bicera_toolgen::ToolEmitter::new()
                .with_out_dir(&dir);
            let (results, n_artifacts, n_failures) = emitter.emit_batch(&tools);
            // Manifest.
            let successful: Vec<bicera_toolgen::Emission> =
                results.iter().filter_map(|r| r.as_ref().ok()).cloned().collect();
            let manifest = bicera_toolgen::Manifest::from_emissions(
                &successful,
                chrono::Utc::now().to_rfc3339(),
            );
            let manifest_path = dir.join("manifest.json");
            let manifest_json = serde_json::to_string_pretty(&manifest)?;
            std::fs::write(&manifest_path, &manifest_json)
                .with_context(|| format!("write manifest to {}", manifest_path.display()))?;
            // Stdout mode: dump each body in order.
            if stdout {
                for e in &successful {
                    for a in &e.artifacts {
                        println!("--- {} ({}) ---", a.file_name, a.format.name());
                        println!("{}", a.body);
                    }
                }
            }
            println!("tools rendered:");
            println!("  tools in    : {}", tools.len());
            println!("  emissions   : {}", successful.len());
            println!("  artifacts   : {}", n_artifacts);
            println!("  failures    : {}", n_failures);
            println!("  manifest    : {}", manifest_path.display());
            println!("  out_dir     : {}", dir.display());
            let counts = manifest.format_counts();
            if !counts.is_empty() {
                println!("  by format   :");
                for (fmt, n) in &counts {
                    println!("    {:>8} : {}", fmt.name(), n);
                }
            }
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
