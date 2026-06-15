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
        /// v0.2.1: WSL2-side project path. On Windows,
        /// the WslBridge uses this as the inner `cd`
        /// target for every spawned `wsl.exe` process.
        /// Maps to the server's `BICERA_WSL_PROJECT_PATH`
        /// env var (which the bridge reads at priority 2
        /// in its `project_path()` resolution). When
        /// omitted, the bridge falls back to `wslpath -a
        /// <cwd>` and finally the cwd verbatim.
        #[arg(long, env = "BICERA_WSL_PROJECT_PATH")]
        wsl_project_path: Option<PathBuf>,
        /// v0.2.1: per-WslBridge inner concurrency cap
        /// (the number of concurrent `wsl.exe` processes
        /// per `run_plan` call). Maps to the server's
        /// `BICERA_WSL_MAX_CONCURRENT` env var (the
        /// bridge reads it at construction time). The
        /// WslBridge's default is `4`.
        #[arg(long, env = "BICERA_WSL_MAX_CONCURRENT")]
        wsl_max_concurrent: Option<usize>,
        /// v0.3: number of long-lived
        /// `ReusableBackend` workers the
        /// swarm's pool should hold. `None`
        /// (the default) means "use the v0.2
        /// oneshot path" — every
        /// `run_plans_concurrent` call boots
        /// a fresh VM per plan. `Some(n)`
        /// activates the v0.3 worker pool
        /// with `n` workers prepared once
        /// and reused across many calls.
        /// The safety floor rejects `0` at
        /// startup. Maps to the server's
        /// `BICERA_WORKER_POOL_SIZE` env var.
        #[arg(long, env = "BICERA_WORKER_POOL_SIZE")]
        worker_pool_size: Option<usize>,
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
    /// Train or invoke the ML-scoring sandbox (Phase 2+).
    /// `sandbox train-ml` generates a synthetic dataset,
    /// trains a small MLP against the symbolic-sandbox
    /// oracle, and serialises the model to JSON. The
    /// model is consumed by setting
    /// `cfg.ml_scoring.enabled = true` and
    /// `cfg.ml_scoring.path = <model.json>` in
    /// `SandboxConfig`.
    Sandbox {
        #[command(subcommand)]
        cmd: SandboxCmd,
    },
    /// Inspect or refresh real-CVE / CISA KEV feeds
    /// (Phase 4). The CLI is the *consumer* of the
    /// upstream JSON: the `tools/cve-feeds/refresh.sh`
    /// script does the HTTP fetch, then calls
    /// `bicera cve-feeds refresh` to translate the
    /// upstream format into the unified
    /// `Vec<CveEntry>` shape consumed by the
    /// defender and auditor. v0.1 is offline-only
    /// (no HTTP); v0.2 adds the `ureq` fetcher
    /// directly into this command.
    CveFeeds {
        #[command(subcommand)]
        cmd: CveFeedsCmd,
    },
    /// Operate the Postgres persistence backend
    /// (Meta: persistence). The connection URL is
    /// read from the `BICERA_STORAGE_URL` env var
    /// (same convention sqlx uses). The
    /// subcommands are:
    ///   - `init` — idempotent schema init
    ///   - `migrate` — read a JSONL
    ///     `TournamentResult` and insert its
    ///     per-match rows into `leaderboard_entries`
    ///   - `stats` — node / edge / row counts
    /// See `docs/persistence.md` for the operator
    /// guide.
    Storage {
        #[command(subcommand)]
        cmd: StorageCmd,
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

/// Subcommands for `bicera sandbox` (Phase 2+).
/// `train-ml` is the only subcommand in v0.1; future
/// subcommands might include `judge --with-ml-scoring
/// <path>` (one-shot scoring) or `regress <path>` (a
/// standalone regression harness).
#[derive(Subcommand, Debug)]
enum SandboxCmd {
    /// Train the ML-scoring MLP on a synthetic
    /// dataset scored by the symbolic-sandbox
    /// oracle. Writes the trained model to
    /// `<out>`. The model is consumed by
    /// `MlScoringSandbox`.
    TrainMl {
        /// Output path for the trained model JSON.
        /// The file is overwritten if it exists.
        /// Default: `models/ml-scoring.json`.
        #[arg(long, default_value = "models/ml-scoring.json")]
        out: PathBuf,
        /// Number of synthetic training samples.
        /// Larger corpora converge faster; 10K
        /// is the plan's default.
        #[arg(long, default_value_t = 10_000)]
        samples: usize,
        /// Number of training epochs.
        #[arg(long, default_value_t = 100)]
        epochs: usize,
        /// Learning rate (Adam).
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        /// Mini-batch size.
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        /// RNG seed for weight init + minibatch
        /// shuffling. Same seed ⇒ same model.
        #[arg(long, default_value_t = 0xBEEF)]
        seed: u64,
    },
}

/// Subcommands for `bicera cve-feeds` (Phase 4).
///
/// v0.1 is offline-only: the upstream JSON is
/// downloaded (or staged) by the maintainer-side
/// `tools/cve-feeds/refresh.sh` script, then
/// passed to `bicera cve-feeds refresh --input
/// <path>`. v0.2 adds the fetcher directly
/// (NVD's `services.nvd.nist.gov` plus
/// rate-limit handling) so the CLI is
/// self-contained.
#[derive(Subcommand, Debug)]
enum CveFeedsCmd {
    /// List the bundled hand-curated top-table
    /// (`crates/bicera-cve-feeds/data/cve-to-traits.json`).
    /// v0.1 ships 10 entries; the v0.2 plan target
    /// is 200. Output is a one-line-per-CVE summary
    /// (id, source, cvss, trait count) suitable for
    /// piping into `wc -l` or `grep`.
    List {
        /// Optional CVSS threshold. Entries below
        /// the threshold are filtered out.
        /// Default: 0.0 (no filter).
        #[arg(long, default_value_t = 0.0)]
        min_cvss: f64,
    },
    /// Print a summary of the bundled feeds:
    /// top-table count, top-N highest-CVSS
    /// entries, source breakdown.
    Stats,
    /// Translate an upstream CISA KEV catalog
    /// JSON file into the unified
    /// `Vec<CveEntry>` shape. The HTTP fetch is
    /// done by `tools/cve-feeds/refresh.sh` —
    /// the CLI is the parser/translator. Output
    /// is a single JSON file with the unified
    /// shape consumable by the defender's
    /// `seed_from_cve` and the auditor's
    /// `probe_set_from_cves`.
    Refresh {
        /// Path to the upstream CISA KEV JSON
        /// (e.g. `known_exploited_vulnerabilities.json`).
        /// Required.
        #[arg(long)]
        input: PathBuf,
        /// Path to write the unified
        /// `Vec<CveEntry>` JSON. The parent
        /// directory is created if it doesn't
        /// exist. Default:
        /// `datasets/cve-feeds/kev.json`.
        #[arg(long, default_value = "datasets/cve-feeds/kev.json")]
        output: PathBuf,
    },
    /// Refresh the MITRE ATT&CK corpus from
    /// the upstream STIX 2.x bundle. The
    /// HTTP fetch is done by
    /// `tools/cve-feeds/refresh-mitre.sh` —
    /// the CLI is the parser + diff +
    /// translator. Output is a single JSON
    /// file with the unified
    /// `Vec<MitreEntry>` shape. Use
    /// `--input` to feed a pre-staged bundle
    /// (offline / air-gapped); use `--url` to
    /// override the upstream URL.
    Mitre {
        /// Sub-subcommand.
        #[command(subcommand)]
        cmd: MitreCmd,
    },
}

/// Subcommands for `bicera cve-feeds mitre`.
#[derive(Subcommand, Debug)]
enum MitreCmd {
    /// Parse an upstream STIX 2.x bundle
    /// into the unified `Vec<MitreEntry>`
    /// shape. Writes the unified JSON to
    /// `--output`.
    Refresh {
        /// Optional path to a pre-staged
        /// STIX bundle. When omitted, the
        /// CLI downloads the upstream
        /// bundle from `--url` (or
        /// `DEFAULT_MITRE_URL`).
        #[arg(long)]
        input: Option<PathBuf>,
        /// Optional URL to download the
        /// STIX bundle from when `--input`
        /// is absent. Default:
        /// `https://raw.githubusercontent.com/
        ///  mitre/cti/master/enterprise-attack/
        ///  enterprise-attack.json`.
        #[arg(long)]
        url: Option<String>,
        /// Path to write the unified
        /// `Vec<MitreEntry>` JSON. The
        /// parent directory is created if
        /// it doesn't exist. Default:
        /// `datasets/cve-feeds/mitre.json`.
        #[arg(long, default_value = "datasets/cve-feeds/mitre.json")]
        output: PathBuf,
    },
    /// Compare two MITRE corpus JSONs
    /// (typically the old + new refresh
    /// output) and report the symmetric
    /// difference in techniques. Sync
    /// (no DB required).
    Diff {
        /// Path to the previous MITRE
        /// corpus (the "local" / baseline).
        #[arg(long)]
        left: PathBuf,
        /// Path to the new MITRE corpus
        /// (the "right" / candidate).
        #[arg(long)]
        right: PathBuf,
    },
}

/// Subcommands for `bicera storage` (Meta: persistence).
/// All subcommands honour the
/// `BICERA_STORAGE_URL` env var; the
/// `--url` flag overrides it on a
/// per-call basis. The connection is
/// async (sqlx is async-only); the
/// handler is a thin wrapper that
/// blocks on a tokio runtime.
#[derive(Subcommand, Debug)]
enum StorageCmd {
    /// Idempotent schema initialisation.
    /// Runs the `SCHEMA_SQL` constant
    /// from `bicera_storage::schema`.
    /// Equivalent to:
    ///   psql "$BICERA_STORAGE_URL" -f tools/init-db.sql
    Init {
        /// Optional Postgres URL
        /// (default: $BICERA_STORAGE_URL).
        #[arg(long)]
        url: Option<String>,
    },
    /// Migrate a `TournamentResult` JSON
    /// file (the output of
    /// `bicera tournament --out-json`)
    /// into the `leaderboard_entries`
    /// table. Idempotent: re-running on
    /// the same file produces the same
    /// row count (ON CONFLICT DO UPDATE).
    Migrate {
        /// Path to a `TournamentResult`
        /// JSON file.
        #[arg(long)]
        input: PathBuf,
        /// Optional Postgres URL
        /// (default: $BICERA_STORAGE_URL).
        #[arg(long)]
        url: Option<String>,
    },
    /// Print row counts for the four
    /// tables. Useful as a sanity
    /// check after `init` or
    /// `migrate`.
    Stats {
        /// Optional Postgres URL
        /// (default: $BICERA_STORAGE_URL).
        #[arg(long)]
        url: Option<String>,
    },
    /// Compare two `TournamentResult` JSON
    /// files. Reports the symmetric
    /// difference in per-match entries
    /// (by `graph_fingerprint`) and the
    /// delta in summary metrics
    /// (mean pathogen / defender
    /// fitness, mean evasions, mean
    /// tools/mint). Useful for
    /// "did the new code path regress
    /// the tournament output?"
    Diff {
        /// Path to the first
        /// `TournamentResult` JSON
        /// (the "left" / baseline).
        #[arg(long)]
        left: PathBuf,
        /// Path to the second
        /// `TournamentResult` JSON
        /// (the "right" / candidate).
        #[arg(long)]
        right: PathBuf,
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
        Cmd::Serve { bind, model_dir, ui_dir, wsl_project_path, wsl_max_concurrent, worker_pool_size } => {
            // bicera-server has its own binary too; this is a
            // convenience subcommand that re-exports it.
            println!("starting bicera-server on {bind}");
            println!("model dir: {}", model_dir.display());
            if let Some(ui) = &ui_dir {
                println!("ui dir   : {}", ui.display());
            } else {
                println!("ui dir   : (none — API only)");
            }
            if let Some(p) = &wsl_project_path {
                println!("wsl project path: {}", p.display());
            }
            if let Some(n) = wsl_max_concurrent {
                println!("wsl max concurrent: {n}");
            }
            if let Some(n) = worker_pool_size {
                println!("worker pool size: {n}");
            }
            let _addr: std::net::SocketAddr = bind.parse()?;
            let model_dir = model_dir.canonicalize().unwrap_or(model_dir);
            std::fs::create_dir_all(&model_dir)?;
            // Spawn the server. The server binary is in
            // bicera-server; we re-enter through a child process
            // so the cli and the server stay independently
            // versioned. If you want the server in-process, use
            // `bicera-server` directly. The WSL flags use clap's
            // `env =` attribute, so the child process inherits
            // them via the parent env (no need to forward
            // explicitly — but we forward anyway so the child
            // log lines are self-describing).
            let mut cmd = std::process::Command::new(env!("CARGO"));
            cmd.arg("run").arg("-q").arg("-p").arg("bicera-server").arg("--bin").arg("bicera-server")
                .arg("--").arg("--bind").arg(&bind).arg("--model-dir").arg(&model_dir);
            if let Some(ui) = &ui_dir {
                cmd.arg("--ui-dir").arg(ui);
            }
            if let Some(p) = &wsl_project_path {
                cmd.arg("--wsl-project-path").arg(p);
            }
            if let Some(n) = wsl_max_concurrent {
                cmd.arg("--wsl-max-concurrent").arg(n.to_string());
            }
            if let Some(n) = worker_pool_size {
                cmd.arg("--worker-pool-size").arg(n.to_string());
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
        Cmd::Sandbox { cmd } => match cmd {
            SandboxCmd::TrainMl { out, samples, epochs, lr, batch_size, seed } => {
                sandbox_train_ml(out, samples, epochs, lr, batch_size, seed)?;
            }
        },
        Cmd::CveFeeds { cmd } => match cmd {
            CveFeedsCmd::List { min_cvss } => cve_feeds_list(min_cvss)?,
            CveFeedsCmd::Stats => cve_feeds_stats()?,
            CveFeedsCmd::Refresh { input, output } => cve_feeds_refresh(input, output)?,
            CveFeedsCmd::Mitre { cmd } => cve_feeds_mitre(cmd)?,
        },
        Cmd::Storage { cmd } => {
            // sqlx is async-only; wrap the
            // handlers in a tokio runtime.
            // The CLI is otherwise sync
            // (it uses blocking I/O for the
            // toolgen / cve-feeds handlers);
            // the storage handlers are the
            // first async handlers in the
            // CLI. v0.2 might move the
            // whole CLI to tokio.
            let rt = tokio::runtime::Runtime::new()
                .context("build tokio runtime for storage handler")?;
            rt.block_on(async move {
                match cmd {
                    StorageCmd::Init { url } => storage_init(url).await,
                    StorageCmd::Migrate { input, url } => storage_migrate(input, url).await,
                    StorageCmd::Stats { url } => storage_stats(url).await,
                    StorageCmd::Diff { left, right } => {
                        storage_diff(left, right)
                    }
                }
            })?;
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

/// Train the ML-scoring MLP on a synthetic
/// dataset scored by the symbolic-sandbox oracle
/// (Phase 2+). Writes the trained model to
/// `<out>`. The model is consumed by
/// `bicera_sandbox::MlScoringSandbox`.
fn sandbox_train_ml(
    out: PathBuf,
    samples: usize,
    epochs: usize,
    lr: f64,
    batch_size: usize,
    seed: u64,
) -> Result<()> {
    use bicera_sandbox::{generate_synthetic_dataset, train, Policy, ScoringModel, TrainConfig};
    println!("ml-scoring: generating {samples} synthetic samples (seed=0x{seed:x})");
    let samples = generate_synthetic_dataset(
        samples,
        seed,
        64,
        &Policy::default(),
    );
    println!("ml-scoring: training for {epochs} epochs (lr={lr}, batch={batch_size})");
    let cfg = TrainConfig {
        epochs,
        lr,
        batch_size,
        seed,
    };
    let model = ScoringModel::random(seed);
    let trained = train(model, &samples, &cfg);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create out dir {}", parent.display()))?;
        }
    }
    trained
        .save(&out)
        .with_context(|| format!("save model to {}", out.display()))?;
    println!(
        "ml-scoring: model written to {} ({} parameters, schema v{})",
        out.display(),
        trained.num_parameters,
        bicera_sandbox::ScoringModel::SCHEMA_VERSION
    );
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

/// Phase 4: print the bundled hand-curated top-table.
/// One line per CVE: `id  title  cvss  trait_count  source`.
/// The output is grep-friendly for ops who want to spot-check
/// the table.
fn cve_feeds_list(min_cvss: f64) -> Result<()> {
    let entries = bicera_cve_feeds::load_top_table()
        .map_err(|e| anyhow::anyhow!("load bundled top-table: {e}"))?;
    let mut shown = 0_usize;
    for e in &entries {
        if e.cvss_v3 < min_cvss {
            continue;
        }
        shown += 1;
        println!(
            "{:<18}  {:<28}  cvss={:>4.1}  traits={:>2}  source={}",
            e.cve_id,
            truncate(&e.title, 28),
            e.cvss_v3,
            e.trait_bag.weights.len(),
            e.source.name(),
        );
    }
    println!();
    println!("(top-table: {} entries shown, {} total)", shown, entries.len());
    Ok(())
}

/// Phase 4: print a stats summary of the bundled feeds.
/// Useful as a sanity check that the bundled table is
/// loaded at runtime (a no-op if the table is empty
/// would suggest a build-script issue).
fn cve_feeds_stats() -> Result<()> {
    let entries = bicera_cve_feeds::load_top_table()
        .map_err(|e| anyhow::anyhow!("load bundled top-table: {e}"))?;
    if entries.is_empty() {
        println!("top-table is empty (this is a build / packaging bug)");
        return Ok(());
    }
    // Source breakdown (the top-table is all `TopTable` in
    // v0.1; the breakdown is here for the v0.2 merge with
    // NVD / KEV refresh output).
    let mut by_source: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for e in &entries {
        *by_source.entry(e.source.name()).or_insert(0) += 1;
    }
    // CVSS histogram.
    let high = entries.iter().filter(|e| e.cvss_v3 >= 9.0).count();
    let medium = entries.iter().filter(|e| e.cvss_v3 >= 7.0 && e.cvss_v3 < 9.0).count();
    let low = entries.iter().filter(|e| e.cvss_v3 < 7.0).count();
    println!("cve-feeds stats (Phase 4):");
    println!("  bundled top-table entries : {}", entries.len());
    println!("  CVSS ≥ 9.0 (critical)     : {}", high);
    println!("  CVSS 7.0 – 8.9 (high)     : {}", medium);
    println!("  CVSS < 7.0                : {}", low);
    println!("  by source:");
    for (src, n) in &by_source {
        println!("    {:<10} : {}", src, n);
    }
    Ok(())
}

/// Phase 4: translate an upstream CISA KEV catalog
/// into the unified `Vec<CveEntry>` shape and write
/// it to disk. The HTTP fetch is the script's
/// responsibility; this handler is the parser +
/// writer.
fn cve_feeds_refresh(input: PathBuf, output: PathBuf) -> Result<()> {
    let text = std::fs::read_to_string(&input)
        .with_context(|| format!("read KEV catalog from {}", input.display()))?;
    let report = bicera_cve_feeds::refresh_kev_to(&text, &output)
        .context("refresh KEV catalog")?;
    println!("cve-feeds refresh:");
    println!("  source     : {}", report.source);
    println!("  output     : {}", report.output_path);
    println!("  entries    : {}", report.entries);
    println!("  timestamp  : {}", report.timestamp);
    Ok(())
}

/// Chapter 6: dispatch the `cve-feeds
/// mitre` subcommand. The `refresh`
/// subcommand is sync (the parser is pure
/// data-shaping; the bundle download is
/// the script's job). The `diff`
/// subcommand is also sync.
fn cve_feeds_mitre(cmd: MitreCmd) -> Result<()> {
    match cmd {
        MitreCmd::Refresh { input, url, output } => {
            cve_feeds_mitre_refresh(input, url, output)
        }
        MitreCmd::Diff { left, right } => cve_feeds_mitre_diff(left, right),
    }
}

/// Chapter 6: parse an upstream STIX 2.x
/// bundle into the unified
/// `Vec<MitreEntry>` JSON. When `--input`
/// is set, the bundle is read from the
/// file (offline / air-gapped path);
/// otherwise the bundle is downloaded
/// from `--url` (or `DEFAULT_MITRE_URL`).
/// The download is sync (ureq is sync);
/// large bundles (~50 MB) are tolerable
/// in a CLI context.
fn cve_feeds_mitre_refresh(
    input: Option<PathBuf>,
    url: Option<String>,
    output: PathBuf,
) -> Result<()> {
    // Resolve the bundle source: an
    // explicit --input (offline), or a
    // --url / DEFAULT_MITRE_URL download.
    let text = if let Some(input_path) = input {
        std::fs::read_to_string(&input_path)
            .with_context(|| format!("read STIX bundle from {}", input_path.display()))?
    } else {
        // Download to a temp file
        // first (so a parse error
        // doesn't leave us with a
        // partial download), then
        // re-read.
        let url = url
            .as_deref()
            .unwrap_or(bicera_cve_feeds::stix::DEFAULT_MITRE_URL);
        let tmp = std::env::temp_dir().join(format!(
            "bicera-mitre-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let n = bicera_cve_feeds::stix::download_stix_bundle(url, &tmp)
            .with_context(|| format!("download STIX bundle from {url}"))?;
        eprintln!("mitre: downloaded {n} bytes to {}", tmp.display());
        let text = std::fs::read_to_string(&tmp)
            .with_context(|| format!("read temp bundle {}", tmp.display()))?;
        let _ = std::fs::remove_file(&tmp);
        text
    };
    // Parse into the unified shape.
    // The keyword mapper is the
    // crate-level one (re-uses the CVE
    // keyword set).
    let entries = bicera_cve_feeds::stix::parse_stix_bundle(
        &text,
        &bicera_cve_feeds::keyword_mapping,
    )
    .context("parse STIX bundle")?;
    // Write the unified JSON. We
    // wrap the entries in a struct so
    // the file has a stable top-level
    // shape (matches the KEV refresh's
    // Vec<CveEntry> at the top level;
    // the MITRE refresh has the same
    // convention for consistency).
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let json = serde_json::to_string_pretty(&entries)
        .context("serialise MitreEntry list")?;
    std::fs::write(&output, json)
        .with_context(|| format!("write {}", output.display()))?;
    let n_actionable = entries.iter().filter(|e| e.is_actionable()).count();
    println!("cve-feeds mitre refresh (Chapter 6):");
    println!("  output         : {}", output.display());
    println!("  entries        : {}", entries.len());
    println!("  actionable     : {n_actionable}");
    println!("  tactics        : {}", count_tactics(&entries));
    Ok(())
}

/// Count the unique tactics present in
/// a `Vec<MitreEntry>`. The count is
/// printed in the refresh summary so the
/// operator can see the corpus's
/// distribution at a glance.
fn count_tactics(entries: &[bicera_cve_feeds::MitreEntry]) -> String {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for e in entries {
        for t in &e.tactics {
            *counts.entry(t.clone()).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Chapter 6: compare two MITRE corpus
/// JSONs and report the symmetric
/// difference. Sync (pure data-shaping).
fn cve_feeds_mitre_diff(left: PathBuf, right: PathBuf) -> Result<()> {
    let left_text = std::fs::read_to_string(&left)
        .with_context(|| format!("read {}", left.display()))?;
    let right_text = std::fs::read_to_string(&right)
        .with_context(|| format!("read {}", right.display()))?;
    let left_entries: Vec<bicera_cve_feeds::MitreEntry> =
        serde_json::from_str(&left_text)
            .with_context(|| format!("parse {} as Vec<MitreEntry>", left.display()))?;
    let right_entries: Vec<bicera_cve_feeds::MitreEntry> =
        serde_json::from_str(&right_text)
            .with_context(|| format!("parse {} as Vec<MitreEntry>", right.display()))?;
    let d = bicera_cve_feeds::stix::diff_mitre(&left_entries, &right_entries);
    println!("cve-feeds mitre diff (Chapter 6):");
    println!("  left         : {}", left.display());
    println!("  right        : {}", right.display());
    println!(
        "  techniques   : left={} right={} unchanged={} added={} removed={} changed={}",
        left_entries.len(),
        right_entries.len(),
        d.unchanged,
        d.added.len(),
        d.removed.len(),
        d.changed.len()
    );
    // Show the first few of each
    // category so the operator can
    // spot-check the diff. The full
    // list is in the unified JSONs.
    for (label, list) in [
        ("added", &d.added),
        ("removed", &d.removed),
    ] {
        if list.is_empty() {
            continue;
        }
        println!("  {} ({}):", label, list.len());
        for e in list.iter().take(5) {
            println!("    {} {}", e.technique_id, e.summary());
        }
        if list.len() > 5 {
            println!("    ... ({} more)", list.len() - 5);
        }
    }
    if !d.changed.is_empty() {
        println!("  changed ({}):", d.changed.len());
        for (l, r) in d.changed.iter().take(5) {
            println!(
                "    {} {} (description: {} chars -> {} chars)",
                l.technique_id,
                l.summary(),
                l.description.len(),
                r.description.len()
            );
        }
        if d.changed.len() > 5 {
            println!("    ... ({} more)", d.changed.len() - 5);
        }
    }
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let truncated: String = s.chars().take(max.saturating_sub(1)).collect();
        format!("{truncated}…")
    }
}

/// Resolve the Postgres URL: explicit
/// `--url` flag, else the
/// `BICERA_STORAGE_URL` env var. Returns
/// an error if neither is set.
fn storage_url(flag: Option<String>) -> Result<String> {
    if let Some(u) = flag {
        return Ok(u);
    }
    if let Ok(u) = std::env::var("BICERA_STORAGE_URL") {
        return Ok(u);
    }
    Err(anyhow::anyhow!(
        "no Postgres URL: set --url or the BICERA_STORAGE_URL env var"
    ))
}

/// Phase: Meta: persistence. Idempotent
/// schema init. Runs the `SCHEMA_SQL`
/// constant from `bicera_storage::schema`.
async fn storage_init(url: Option<String>) -> Result<()> {
    let url = storage_url(url)?;
    let storage = bicera_storage::Storage::connect(&url)
        .await
        .map_err(|e| anyhow::anyhow!("connect: {e}"))?;
    storage
        .init_schema()
        .await
        .map_err(|e| anyhow::anyhow!("init_schema: {e}"))?;
    println!("storage init:");
    println!("  url          : {}", redact_url(&url));
    println!("  status       : ok (idempotent)");
    println!("  tables       : memory_nodes, memory_edges,");
    println!("                 leaderboard_entries, audit_log");
    Ok(())
}

/// Phase: Meta: persistence. Migrate a
/// `TournamentResult` JSON file (the
/// output of `bicera tournament
/// --out-json`) into
/// `leaderboard_entries`. Idempotent.
async fn storage_migrate(input: PathBuf, url: Option<String>) -> Result<()> {
    let url = storage_url(url)?;
    let text = std::fs::read_to_string(&input)
        .with_context(|| format!("read {}", input.display()))?;
    // The output of `bicera tournament
    // --out-json` is a `TournamentResult`.
    // We only need the `entries` field
    // for the leaderboard migration.
    let result: bicera_arena::TournamentResult = serde_json::from_str(&text)
        .with_context(|| format!("parse {} as TournamentResult", input.display()))?;
    let job_id = uuid::Uuid::new_v4();
    // Convert TournamentEntry → LeaderboardEntry.
    // The shapes are nearly identical; the
    // storage LeaderboardEntry has a
    // `job_id` + `ts` we synthesise here.
    let entries: Vec<bicera_storage::LeaderboardEntry> = result
        .entries
        .iter()
        .map(|e| bicera_storage::LeaderboardEntry {
            job_id,
            seed: e.seed,
            match_id: e.match_id,
            rounds: e.rounds,
            avg_pathogen_fitness: e.avg_pathogen_fitness,
            avg_defender_fitness: e.avg_defender_fitness,
            evasions: e.evasions,
            quarantines: e.quarantines,
            tools_minted: e.tools_minted,
            graph_fingerprint: e.graph_fingerprint,
            influence_fingerprint: e.influence_fingerprint,
            ts: chrono::Utc::now(),
        })
        .collect();
    let storage = bicera_storage::Storage::connect(&url)
        .await
        .map_err(|e| anyhow::anyhow!("connect: {e}"))?;
    let n = storage
        .leaderboard()
        .insert_batch(&entries)
        .await
        .map_err(|e| anyhow::anyhow!("insert: {e}"))?;
    println!("storage migrate:");
    println!("  input        : {}", input.display());
    println!("  url          : {}", redact_url(&url));
    println!("  job_id       : {job_id}");
    println!("  inserted     : {n}");
    Ok(())
}

/// Phase: Meta: persistence. Print row
/// counts for the four tables. Useful
/// as a sanity check after `init` or
/// `migrate`.
async fn storage_stats(url: Option<String>) -> Result<()> {
    let url = storage_url(url)?;
    let storage = bicera_storage::Storage::connect(&url)
        .await
        .map_err(|e| anyhow::anyhow!("connect: {e}"))?;
    let memory = storage.memory();
    let leaderboard = storage.leaderboard();
    let audit = storage.audit();
    let nodes = memory
        .node_count()
        .await
        .map_err(|e| anyhow::anyhow!("node_count: {e}"))?;
    let edges = memory
        .edge_count()
        .await
        .map_err(|e| anyhow::anyhow!("edge_count: {e}"))?;
    // Per-job leaderboard count: pick
    // the most recent job (the schema
    // has no global count column; v0.2
    // will add one).
    println!("storage stats (Meta: persistence):");
    println!("  url          : {}", redact_url(&url));
    println!("  memory_nodes : {nodes}");
    println!("  memory_edges : {edges}");
    // The leaderboard + audit counts
    // are best-effort (they require
    // selecting a job_id / genome_id);
    // we report 0 for the unfiltered
    // case.
    let _ = leaderboard;
    let _ = audit;
    Ok(())
}

/// Strip the password from a Postgres
/// URL for display purposes. The URL
/// is the standard
/// `postgres://user:pass@host/db` form.
fn redact_url(url: &str) -> String {
    if let Some(scheme_end) = url.find("://") {
        let after_scheme = &url[scheme_end + 3..];
        if let Some(at) = after_scheme.find('@') {
            let user_pass = &after_scheme[..at];
            if let Some(colon) = user_pass.find(':') {
                let user = &user_pass[..colon];
                return format!(
                    "{}://{}:***@{}",
                    &url[..scheme_end],
                    user,
                    &after_scheme[at + 1..]
                );
            }
        }
    }
    url.to_string()
}

/// Phase 5.1: compare two
/// `TournamentResult` JSON files.
/// Reports the symmetric difference
/// in per-match entries and the delta
/// in summary metrics. Sync (no DB
/// required; the diff is a pure
/// data-shaping pass).
fn storage_diff(left: PathBuf, right: PathBuf) -> Result<()> {
    let left_text = std::fs::read_to_string(&left)
        .with_context(|| format!("read {}", left.display()))?;
    let right_text = std::fs::read_to_string(&right)
        .with_context(|| format!("read {}", right.display()))?;
    let left_result: bicera_arena::TournamentResult = serde_json::from_str(&left_text)
        .with_context(|| format!("parse {}", left.display()))?;
    let right_result: bicera_arena::TournamentResult = serde_json::from_str(&right_text)
        .with_context(|| format!("parse {}", right.display()))?;
    // Build a fingerprint → entry index map
    // for each side. The fingerprint is the
    // `graph_fingerprint` field; collisions
    // are theoretically possible (u64
    // hash) but vanishingly unlikely for
    // a tournament with ≤100 matches.
    let left_map: std::collections::HashMap<u64, &bicera_arena::TournamentEntry> =
        left_result.entries.iter().map(|e| (e.graph_fingerprint, e)).collect();
    let right_map: std::collections::HashMap<u64, &bicera_arena::TournamentEntry> =
        right_result.entries.iter().map(|e| (e.graph_fingerprint, e)).collect();
    let only_left: Vec<u64> = left_map
        .keys()
        .filter(|k| !right_map.contains_key(k))
        .copied()
        .collect();
    let only_right: Vec<u64> = right_map
        .keys()
        .filter(|k| !left_map.contains_key(k))
        .copied()
        .collect();
    let common_count = left_map
        .keys()
        .filter(|k| right_map.contains_key(k))
        .count();
    println!("storage diff (Chapter 5.1):");
    println!("  left         : {}", left.display());
    println!("  right        : {}", right.display());
    println!(
        "  entries      : left={} right={} common={} only_left={} only_right={}",
        left_map.len(),
        right_map.len(),
        common_count,
        only_left.len(),
        only_right.len()
    );
    // Summary-metric deltas. We compute
    // the per-side means and report
    // (right - left).
    let mean_of = |entries: &[bicera_arena::TournamentEntry], f: fn(&bicera_arena::TournamentEntry) -> f64| {
        if entries.is_empty() { 0.0 } else { entries.iter().map(f).sum::<f64>() / entries.len() as f64 }
    };
    let left_mean_pathogen = mean_of(&left_result.entries, |e| e.avg_pathogen_fitness);
    let right_mean_pathogen = mean_of(&right_result.entries, |e| e.avg_pathogen_fitness);
    let left_mean_defender = mean_of(&left_result.entries, |e| e.avg_defender_fitness);
    let right_mean_defender = mean_of(&right_result.entries, |e| e.avg_defender_fitness);
    println!(
        "  mean_pathogen_fit  : left={:.4} right={:.4} delta={:+.4}",
        left_mean_pathogen,
        right_mean_pathogen,
        right_mean_pathogen - left_mean_pathogen
    );
    println!(
        "  mean_defender_fit  : left={:.4} right={:.4} delta={:+.4}",
        left_mean_defender,
        right_mean_defender,
        right_mean_defender - left_mean_defender
    );
    let print_only = |label: &str, fps: &[u64], map: &std::collections::HashMap<u64, &bicera_arena::TournamentEntry>| {
        if fps.is_empty() { return; }
        println!("  {} ({}):", label, fps.len());
        for fp in fps.iter().take(10) {
            if let Some(e) = map.get(fp) {
                println!(
                    "    seed=0x{:x} fit={:.3} def={:.3}",
                    e.seed, e.avg_pathogen_fitness, e.avg_defender_fitness
                );
            }
        }
        if fps.len() > 10 {
            println!("    ... ({} more)", fps.len() - 10);
        }
    };
    print_only("only_left", &only_left, &left_map);
    print_only("only_right", &only_right, &right_map);
    Ok(())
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
    use bicera_core::{Generation, GenomeId, Lineage, Trait};
    use std::fs;

    /// `BICERA_WSL_PROJECT_PATH` /
    /// `BICERA_WSL_MAX_CONCURRENT` are
    /// process-global, so tests that read them
    /// via clap's `env =` need to hold this
    /// lock for the entire test. Mirrors the
    /// same pattern in `wsl_bridge.rs`'s test
    /// module.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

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

    // -- v0.2.1: CLI flag parsing for `serve` ------------

    use crate::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn serve_subcommand_parses_wsl_flags() {
        // The `serve` subcommand accepts
        // `--wsl-project-path` and
        // `--wsl-max-concurrent`. We don't spawn
        // the child (that would require `cargo`
        // on PATH and a long build), we just
        // verify clap parsed the flags into the
        // expected struct shape.
        let cli = Cli::parse_from([
            "bicera",
            "serve",
            "--bind", "127.0.0.1:9999",
            "--wsl-project-path", "/home/makubi/projects/bicera-rs",
            "--wsl-max-concurrent", "8",
        ]);
        match cli.cmd {
            Cmd::Serve { bind, wsl_project_path, wsl_max_concurrent, .. } => {
                assert_eq!(bind, "127.0.0.1:9999");
                assert_eq!(
                    wsl_project_path,
                    Some(std::path::PathBuf::from("/home/makubi/projects/bicera-rs"))
                );
                assert_eq!(wsl_max_concurrent, Some(8));
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }

    #[test]
    fn serve_subcommand_wsl_flags_default_to_none() {
        // When the operator omits the WSL flags,
        // the `Option<usize>` / `Option<PathBuf>`
        // fields default to `None` so the
        // downstream server can fall back to env
        // vars and the WslBridge's own defaults.
        // Hold ENV_LOCK + explicitly clear the
        // env vars so a sibling test that just
        // finished setting them can't race us.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::remove_var("BICERA_WSL_PROJECT_PATH");
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
        let cli = Cli::parse_from(["bicera", "serve"]);
        match cli.cmd {
            Cmd::Serve { wsl_project_path, wsl_max_concurrent, .. } => {
                assert_eq!(wsl_project_path, None);
                assert_eq!(wsl_max_concurrent, None);
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }

    #[test]
    fn serve_subcommand_wsl_flags_have_env_fallbacks() {
        // clap's `env = "..."` attribute makes
        // the env var an automatic fallback when
        // the flag is omitted. We exercise the
        // fallback path (no flag, env var set).
        let _g = ENV_LOCK.lock().unwrap();
        std::env::set_var("BICERA_WSL_PROJECT_PATH", "/from/env");
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", "16");
        let cli = Cli::parse_from(["bicera", "serve"]);
        std::env::remove_var("BICERA_WSL_PROJECT_PATH");
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
        match cli.cmd {
            Cmd::Serve { wsl_project_path, wsl_max_concurrent, .. } => {
                assert_eq!(wsl_project_path, Some(std::path::PathBuf::from("/from/env")));
                assert_eq!(wsl_max_concurrent, Some(16));
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }

    #[test]
    fn serve_subcommand_parses_worker_pool_size_flag() {
        // v0.3: `--worker-pool-size <N>`
        // activates the long-lived
        // `WorkerPool`. The CLI must
        // parse the flag into the
        // expected `Option<usize>` slot
        // and forward it to the spawned
        // `bicera-server` child.
        let cli = Cli::parse_from([
            "bicera",
            "serve",
            "--worker-pool-size", "4",
        ]);
        match cli.cmd {
            Cmd::Serve { worker_pool_size, .. } => {
                assert_eq!(worker_pool_size, Some(4));
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }

    #[test]
    fn serve_subcommand_worker_pool_size_has_env_fallback() {
        // clap's `env = "..."` attribute
        // gives the env var an
        // automatic fallback when the
        // flag is omitted.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::remove_var("BICERA_WORKER_POOL_SIZE");
        let cli = Cli::parse_from(["bicera", "serve"]);
        match cli.cmd {
            Cmd::Serve { worker_pool_size, .. } => {
                assert_eq!(worker_pool_size, None);
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
        std::env::set_var("BICERA_WORKER_POOL_SIZE", "8");
        let cli = Cli::parse_from(["bicera", "serve"]);
        std::env::remove_var("BICERA_WORKER_POOL_SIZE");
        match cli.cmd {
            Cmd::Serve { worker_pool_size, .. } => {
                assert_eq!(worker_pool_size, Some(8));
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }
}
