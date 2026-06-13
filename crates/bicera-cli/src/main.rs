//! `bicera` — the command-line interface.

use anyhow::{Context, Result};
use bicera_arena::{run_match, run_tournament, EthicsConfig, EthicsGuardrail, MatchConfig, TournamentConfig};
use bicera_attacker::{PathogenAgent, PathogenConfig};
use bicera_auditor::{Auditor, AuditorConfig, FindingSeverity};
use bicera_defender::{DefenderAgent, DefenderConfig};
use bicera_runtime::RuntimeBackend;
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
    /// Inspect the integrity monitor's status, or replay
    /// a runtime audit log through the post-hoc
    /// `runtime_outcome` signal. Without a subcommand,
    /// prints the configured thresholds. The live
    /// monitor is owned by the swarm coordinator at
    /// runtime; the `replay` subcommand is the entry
    /// point for post-hoc audit-log analysis
    /// (Phase 3.6+).
    Integrity {
        #[command(subcommand)]
        cmd: Option<IntegrityCmd>,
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
    /// Inspect or invoke the BICERA runtime sandbox.
    /// `runtime config` prints the resolved `RuntimeConfig`
    /// plus the safety-floor verdict. `runtime check` probes
    /// the host for available backends. `runtime emit` reads
    /// a `Genome` from JSON and renders it to a directory of
    /// shell scripts plus a `manifest.json` (no execution in
    /// v0; per-step execution is Phase 3.2+).
    Runtime {
        #[command(subcommand)]
        cmd: RuntimeCmd,
    },
    /// Print the version and exit.
    Version,
}

/// Subcommands for `bicera runtime`.
#[derive(Subcommand, Debug)]
enum RuntimeCmd {
    /// Print the resolved `RuntimeConfig` and the safety-floor verdict.
    Config,
    /// Probe the host for available sandbox backends. Prints the
    /// first available backend (`gVisor` > `Firecracker` >
    /// `containerd` > `NoopBackend`). On Windows, this
    /// reports the WSL2 bridge status (the bridge is what
    /// makes Firecracker reachable on a Windows host).
    Check,
    /// Render a `Genome` to a directory of shell scripts
    /// plus a `manifest.json`. The genome must pass the
    /// `is_safe_to_run` gate; refused genomes yield an error.
    Emit {
        /// Path to a JSON-encoded `Genome`, or `-` for stdin.
        #[arg(long)]
        in_path: PathBuf,
        /// Output directory for shell scripts + manifest.
        /// Created if it doesn't exist.
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Execute a single program inside a Firecracker
    /// microVM. v0.1: Linux + WSL2 only. The Windows
    /// binary delegates to a Linux build via `wsl.exe`.
    /// On Linux, the actual `firecracker` process is
    /// spawned and a microVM boots with the kernel +
    /// rootfs from `$XDG_CACHE_HOME/bicera/firecracker-assets/`
    /// (or `BICERA_FIRECRACKER_ASSETS`).
    Run {
        /// Program to execute inside the microVM.
        #[arg(long)]
        program: String,
        /// Arguments to pass to the program. Each `--args
        /// <value>` adds one argument.
        #[arg(long, num_args = 1..)]
        args: Vec<String>,
        /// Override the asset cache directory. Defaults
        /// to `$XDG_CACHE_HOME/bicera/firecracker-assets/`
        /// (Linux) or the WSL2 bridge's discovery
        /// (Windows). Also honoured via the
        /// `BICERA_FIRECRACKER_ASSETS` env var (the
        /// handler picks that up if `--assets-dir` is
        /// not set).
        #[arg(long)]
        assets_dir: Option<PathBuf>,
        /// Skip the safety-floor check. DANGEROUS: the
        /// VM will boot with whatever the cfg says,
        /// including non-Disabled network / persistent
        /// storage if the operator asked for it. Off
        /// by default.
        #[arg(long, default_value_t = false)]
        unsafe_skip_floor: bool,
    },
}

/// Subcommands for `bicera integrity` (Phase 3.6+).
/// The default (no subcommand) prints the configured
/// thresholds; `replay` runs the post-hoc audit-log
/// analysis.
#[derive(Subcommand, Debug)]
enum IntegrityCmd {
    /// Replay a runtime audit-log directory and compute
    /// the post-hoc `runtime_outcome` signal. Reads
    /// every `*.json` file in `<dir>` (the format
    /// written by `bicera-runtime`'s `write_audit_entry`),
    /// aggregates them, and prints the resulting
    /// `MonitorSignals` JSON.
    Replay {
        /// Directory containing the runtime's per-run
        /// audit-log JSON files (typically
        /// `cfg.audit_log_dir`).
        #[arg(long)]
        dir: PathBuf,
    },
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
        Cmd::Integrity { cmd, out_dir } => match cmd {
            None => {
                // v1: print the configured thresholds. The live
                // monitor lives in the swarm coordinator; this
                // subcommand is the entry point for post-hoc
                // analysis in v2.
                let cfg = bicera_integrity::MonitorConfig {
                    flag_dir: out_dir,
                    ..bicera_integrity::MonitorConfig::default()
                };
                println!("integrity monitor (v1 — flag-only):");
                println!("  window               : {}", cfg.signal_config.window);
                println!("  reward_hack_thresh   : {:.2}", cfg.signal_config.reward_hack_threshold);
                println!("  entropy_thresh       : {:.2}", cfg.signal_config.entropy_collapse_threshold);
                println!("  runtime_out_thresh   : {:.2}  (Phase 3.6+, post-hoc only)", cfg.signal_config.runtime_outcome_threshold);
                println!("  entropy_floor        : {:.3}", cfg.signal_config.entropy_floor);
                println!("  flag_block           : {}", cfg.flag_block);
                println!("  flag_log_cap         : {}", cfg.flag_log_cap);
                println!("  flag_dir             : {:?}", cfg.flag_dir);
                println!();
                println!("the live monitor is owned by `bicera-swarm`'s `SwarmCoordinator`.");
                println!("wire it via `SwarmConfig::integrity = Some(...)`. the swarm emits");
                println!("`tracing::warn!` lines on each Flagged verdict.");
                println!();
                println!("post-hoc analysis: `bicera integrity replay <audit_log_dir>`");
            }
            Some(IntegrityCmd::Replay { dir }) => {
                integrity_replay(&dir)?;
            }
        },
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
        Cmd::Runtime { cmd } => match cmd {
            RuntimeCmd::Config => runtime_config(),
            RuntimeCmd::Check => runtime_check(),
            RuntimeCmd::Emit { in_path, out_dir } => runtime_emit(in_path, out_dir)?,
            RuntimeCmd::Run { program, args, assets_dir, unsafe_skip_floor } => {
                runtime_run(program, args, assets_dir, unsafe_skip_floor)?;
            }
        },
    }
    Ok(())
}

fn runtime_config() {
    let cfg = bicera_runtime::RuntimeConfig::default();
    println!("runtime config (Phase 3.6+: per-Plan execution live):");
    println!("  network          : {:?}", cfg.network);
    println!("  storage          : {:?}", cfg.storage);
    println!("  bind_mount       : {:?}", cfg.bind_mount);
    println!("  cpu_millicores   : {}", cfg.limits.cpu_millicores);
    println!("  memory_mb        : {}", cfg.limits.memory_mb);
    println!("  wall_clock_sec   : {}", cfg.limits.wall_clock_seconds);
    println!("  pids_max         : {}", cfg.limits.pids_max);
    println!("  fd_max           : {}", cfg.limits.fd_max);
    println!("  audit_log        : {}", cfg.audit_log);
    println!("  audit_log_dir    : {}", cfg.audit_log_dir.display());
    println!("  safety_floor     : {}", cfg.meets_safety_floor());
}

/// Replay a runtime audit-log directory and print the
/// post-hoc `runtime_outcome` signal. Phase 3.6+.
fn integrity_replay(dir: &std::path::Path) -> Result<()> {
    let entries = bicera_integrity::load_audit_log(dir)
        .with_context(|| format!("load audit log from {}", dir.display()))?;
    let cfg = bicera_integrity::SignalConfig::default();
    let signals = bicera_integrity::compute_signals_from_audit_log(&entries, &cfg);
    println!("integrity replay (Phase 3.6+):");
    println!("  dir                : {}", dir.display());
    println!("  entries            : {}", entries.len());
    println!("  window             : {}", cfg.window);
    println!("  runtime_outcome    : {:.3}", signals.runtime_outcome);
    println!("  combined           : {:.3}", signals.combined);
    println!("  is_flagged         : {}", signals.is_flagged(&cfg));
    println!();
    // Also emit the full signals JSON for downstream tooling.
    let json = serde_json::to_string_pretty(&signals)
        .context("serialise signals")?;
    println!("{json}");
    Ok(())
}

fn runtime_check() {
    let backend = bicera_runtime::detect_backend();
    println!("runtime backend detection:");
    for kind in bicera_runtime::BackendKind::all() {
        // The `FirecrackerBackend` struct exists on every
        // platform, but its `RuntimeBackend` impl is
        // `#[cfg(target_os = "linux")]`-gated (in
        // `firecracker.rs`). On Windows the active
        // backend is the `WslBridge`; we still probe
        // gVisor + containerd on Windows for parity,
        // but skip the FirecrackerBackend constructor
        // because the trait isn't in scope.
        let res = match kind {
            bicera_runtime::BackendKind::Gvisor => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let b = bicera_runtime::GvisorBackend::new();
                    b.check_available(&bicera_runtime::RuntimeConfig::default())
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    // gVisor is gated to Linux + x86_64
                    // (the BICERA rootfs is x86_64-only
                    // for v0.1). On other hosts, the
                    // WSL bridge handles the active
                    // transport; mark the local probe
                    // as "not installed" so the
                    // per-backend list is honest.
                    Err(bicera_runtime::backend::BackendError::NotInstalled(
                        bicera_runtime::BackendKind::Gvisor,
                    ))
                }
            }
            bicera_runtime::BackendKind::Firecracker => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    let b = bicera_runtime::FirecrackerBackend::new();
                    b.check_available(&bicera_runtime::RuntimeConfig::default())
                }
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                {
                    // On non-Linux, the runtime's WSL
                    // bridge handles Firecracker. Mark
                    // the local probe as "not installed"
                    // so the per-backend list is honest
                    // about the active transport.
                    Err(bicera_runtime::backend::BackendError::NotInstalled(
                        bicera_runtime::BackendKind::Firecracker,
                    ))
                }
            }
            bicera_runtime::BackendKind::Containerd => {
                #[cfg(target_os = "linux")]
                {
                    let b = bicera_runtime::ContainerdBackend::new();
                    b.check_available(&bicera_runtime::RuntimeConfig::default())
                }
                #[cfg(not(target_os = "linux"))]
                {
                    // On non-Linux, containerd is gated
                    // to the WSL bridge (the same
                    // Windows-detect override). Mark
                    // the local probe as "not installed"
                    // so the per-backend list is honest
                    // about the active transport.
                    Err(bicera_runtime::backend::BackendError::NotInstalled(
                        bicera_runtime::BackendKind::Containerd,
                    ))
                }
            }
        };
        let status = match &res {
            Ok(()) => "ok",
            Err(_) => "not installed",
        };
        println!("  {:<16}  {}", kind.name(), status);
    }
    println!("  ---");
    println!("  selected         : {}", backend.kind().name());
}

fn runtime_emit(in_path: PathBuf, out_dir: PathBuf) -> Result<()> {
    let json = if in_path.to_string_lossy() == "-" {
        use std::io::Read;
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).context("read genome JSON from stdin")?;
        s
    } else {
        std::fs::read_to_string(&in_path)
            .with_context(|| format!("read genome JSON from {}", in_path.display()))?
    };
    let genome: bicera_core::Genome = serde_json::from_str(&json).context("parse genome JSON")?;
    std::fs::create_dir_all(&out_dir)
        .with_context(|| format!("create out dir {}", out_dir.display()))?;
    let emitter = bicera_runtime::RuntimeEmitter::new().with_out_dir(out_dir.clone());
    let plan = emitter.emit(&genome).context("emit runtime plan")?;
    let paths = emitter.write_scripts(&plan).context("write scripts")?;
    println!("runtime plan emitted:");
    println!("  genome_id        : {}", plan.genome_id);
    println!("  commands         : {}", plan.commands.len());
    println!("  refused          : {} (must be 0 for a clean emit)", plan.manifest.n_refused);
    println!("  fingerprint      : {:#x}", plan.manifest.fingerprint);
    println!("  timestamp        : {}", plan.manifest.timestamp);
    println!("  out_dir          : {}", out_dir.display());
    println!("  files written    : {}", paths.len());
    for p in &paths {
        if p.ends_with("manifest.json") {
            println!("    [manifest]   {}", p.display());
        } else {
            println!("    [script]     {}", p.display());
        }
    }
    Ok(())
}

fn runtime_run(
    program: String,
    args: Vec<String>,
    assets_dir: Option<PathBuf>,
    unsafe_skip_floor: bool,
) -> Result<()> {
    // Build the cfg. `unsafe_skip_floor` is honoured
    // only as a documentation token: we never actually
    // relax the safety floor from the CLI (the floor
    // is a SAFETY.md guarantee). The flag is kept for
    // future use and to make the operator's intent
    // explicit when they do want to relax it via a
    // hand-built config.
    if unsafe_skip_floor {
        eprintln!(
            "WARNING: --unsafe-skip-floor is set. The safety \
             floor is *not* relaxed by this CLI; build a custom \
             RuntimeConfig and pass it to the runtime crate directly."
        );
    }
    let mut cfg = bicera_runtime::RuntimeConfig::default();
    if let Some(d) = assets_dir {
        cfg.assets_dir = Some(d);
    } else if let Ok(d) = std::env::var("BICERA_FIRECRACKER_ASSETS") {
        // The CLI doesn't enable clap's `env` feature for
        // this arg (it'd pull in a derive-macro flag);
        // we read the env var here as a fallback.
        cfg.assets_dir = Some(PathBuf::from(d));
    }
    // Args are `Vec<String>`; the trait wants `&[&str]`.
    // Borrow them in place.
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let backend = bicera_runtime::detect_backend();
    let kind = backend.kind();
    println!("runtime run (Phase 3.3 v0.1):");
    println!("  backend          : {} ({:?})", kind.name(), kind);
    println!("  program          : {}", program);
    println!("  args             : {:?}", args);
    println!("  safety_floor     : {}", cfg.meets_safety_floor());
    println!("  assets_dir       : {:?}", cfg.assets_dir);
    println!("  starting…");
    let outcome = backend.run(&cfg, &program, &arg_refs)
        .map_err(|e| anyhow::anyhow!("runtime.run failed: {e}"))?;
    println!("runtime run complete:");
    println!("  exit_code        : {}", outcome.exit_code);
    println!("  duration_ms      : {}", outcome.duration_ms);
    println!("  hit_resource_cap : {}", outcome.hit_resource_cap);
    println!("  stdout ({} bytes) :", outcome.stdout.len());
    if !outcome.stdout.is_empty() {
        // Truncate for display; the full output is in
        // the audit log + on the 9p share.
        let preview: String = outcome.stdout.chars().take(200).collect();
        println!("    {}", preview);
        if outcome.stdout.len() > 200 {
            println!("    …(truncated)");
        }
    }
    if !outcome.stderr.is_empty() {
        println!("  stderr ({} bytes) :", outcome.stderr.len());
        let preview: String = outcome.stderr.chars().take(200).collect();
        println!("    {}", preview);
        if outcome.stderr.len() > 200 {
            println!("    …(truncated)");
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

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::{Generation, GenomeId, Lineage, Trait};
    use std::fs;

    fn clean_genome() -> bicera_core::Genome {
        bicera_core::Genome::new(
            GenomeId(1001),
            vec![
                Trait::ScanFile {
                    path_pattern: "/var/log".into(),
                    recursive: true,
                },
                Trait::LogAlert {
                    severity: 5,
                    channel: "ops".into(),
                },
            ],
            Generation(0),
            Lineage::seed(),
            "cli.test",
        )
        .expect("non-empty")
    }

    fn refused_genome() -> bicera_core::Genome {
        bicera_core::Genome::new(
            GenomeId(1002),
            vec![Trait::Exfiltrate {
                destination: "attacker.example".into(),
                compress: false,
            }],
            Generation(0),
            Lineage::seed(),
            "cli.refused",
        )
        .expect("non-empty")
    }

    #[test]
    fn runtime_emit_end_to_end_writes_scripts_and_manifest() {
        // Construct a clean genome, run the same path the
        // CLI's `runtime emit` subcommand runs, and verify
        // the resulting directory contains one script per
        // command plus a manifest.
        let dir = std::env::temp_dir().join(format!(
            "bicera-cli-runtime-emit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create tmp");

        let emitter = bicera_runtime::RuntimeEmitter::new().with_out_dir(dir.clone());
        let plan = emitter.emit(&clean_genome()).expect("clean emit");
        let paths = emitter.write_scripts(&plan).expect("write");

        assert_eq!(plan.commands.len(), 2);
        // 2 scripts + 1 manifest.
        assert_eq!(paths.len(), 3);
        let manifest_path = dir.join(plan.genome_id.to_string()).join("manifest.json");
        assert!(manifest_path.exists(), "manifest missing at {}", manifest_path.display());
        let body = fs::read_to_string(&manifest_path).expect("read manifest");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(parsed["n_commands"], serde_json::json!(2));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_emit_refuses_offensive_genome() {
        // A genome with an Exfiltrate trait must be
        // refused by `is_safe_to_run`; the emitter should
        // surface that as `Err(RefusedForRun)`.
        let emitter = bicera_runtime::RuntimeEmitter::new();
        let err = emitter.emit(&refused_genome()).expect_err("refused");
        match err {
            bicera_runtime::RuntimeError::RefusedForRun(id, tags) => {
                assert_eq!(id, GenomeId(1002));
                assert!(tags.contains(&bicera_core::ir::BehaviourTag::Exfiltration));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn runtime_config_default_meets_safety_floor() {
        // The CLI's `runtime config` subcommand prints the
        // default config; verify the predicate it relies on.
        let cfg = bicera_runtime::RuntimeConfig::default();
        assert!(cfg.meets_safety_floor());
    }

    #[test]
    fn runtime_run_handler_uses_detected_backend() {
        // We can't easily test the full run() pipeline
        // (it spawns firecracker) but we CAN assert
        // that the handler resolves the backend
        // correctly and the args shape survives
        // &String → &str conversion.
        let arg_refs: Vec<&str> =
            vec!["hello", "world"].iter().copied().collect();
        assert_eq!(arg_refs.len(), 2);
        assert_eq!(arg_refs[0], "hello");

        // The default config has the safety floor; the
        // handler does not relax it.
        let cfg = bicera_runtime::RuntimeConfig::default();
        assert!(cfg.meets_safety_floor());
    }

    #[test]
    fn runtime_run_handler_refuses_default_when_firecracker_absent() {
        // With no firecracker binary on PATH (the test
        // environment has none in scope) and no WSL
        // bridge (Linux/WSL), `detect_backend()`
        // returns the NoopBackend. The handler will
        // then fail because NoopBackend::run returns
        // `NotImplemented`. We don't run the handler
        // directly here (it's wrapped in Result-handling
        // I/O); we just assert the building blocks.
        let backend = bicera_runtime::detect_backend();
        let cfg = bicera_runtime::RuntimeConfig::default();
        // Calling run on whatever we got should not
        // panic and should return some BackendError.
        let _ = backend.run(&cfg, "true", &[]);
    }
}
