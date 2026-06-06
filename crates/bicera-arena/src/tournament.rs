//! Tournament runner — runs N matches in parallel (or serially) and
//! aggregates the results into a leaderboard.
//!
//! The tournament is the research workflow that turns BICERA from "a
//! single demo match" into a benchmark you can sweep over seeds and
//! parameters. It writes two artifacts:
//!
//! * a **leaderboard JSON** — the full [`TournamentResult`], suitable
//!   for downstream tools;
//! * a **results CSV** — one row per match, suitable for spreadsheet
//!   inspection and quick plotting.
//!
//! The runner is *deterministic given the same seeds*: every match
//! constructs its own `PathogenAgent` / `DefenderAgent` / `MemoryGraph`
//! and the only stochasticity is the agents' internal RNG streams, all
//! of which are seeded from the match seed. This means parallel and
//! serial runs produce identical per-seed entries.

use crate::ethics::EthicsConfig;
use crate::match_::{Match, MatchConfig, MatchSummary};
use ahash::AHasher;
use bicera_attacker::PathogenAgent;
use bicera_core::agent::AgentId;
use bicera_defender::DefenderAgent;
use bicera_sandbox::SymbolicSandbox;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::PathBuf;

/// Configuration for a tournament run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TournamentConfig {
    /// Base seed. Individual match seeds are derived deterministically
    /// as `base_seed.wrapping_add(i as u64)` unless `seeds` is
    /// non-empty.
    pub base_seed: u64,
    /// Explicit list of seeds. If non-empty, this overrides the
    /// "base_seed + N matches" derivation.
    pub seeds: Vec<u64>,
    /// Number of matches to run when `seeds` is empty. Ignored
    /// otherwise.
    pub matches: usize,
    /// Rounds per match.
    pub max_rounds: u32,
    /// Ethics config applied to every match.
    pub ethics: EthicsConfig,
    /// When `true`, matches run on the rayon thread pool; when `false`,
    /// they run serially. Defaults to `false` so the integration
    /// tests are deterministic. The CLI sets this via `--parallel`.
    pub parallel: bool,
    /// Where to write the leaderboard JSON. `None` ⇒ stdout summary
    /// only.
    pub output_json: Option<PathBuf>,
    /// Where to write the per-match CSV. `None` ⇒ no CSV.
    pub output_csv: Option<PathBuf>,
}

impl Default for TournamentConfig {
    fn default() -> Self {
        Self {
            base_seed: 0xBEEF_C0DE,
            seeds: Vec::new(),
            matches: 8,
            max_rounds: 25,
            ethics: EthicsConfig::default(),
            parallel: false,
            output_json: None,
            output_csv: None,
        }
    }
}

impl TournamentConfig {
    /// Resolve the effective list of seeds. Either `seeds` (if
    /// non-empty) or `0..matches` derived from `base_seed`.
    pub fn effective_seeds(&self) -> Vec<u64> {
        if !self.seeds.is_empty() {
            self.seeds.clone()
        } else {
            (0..self.matches).map(|i| self.base_seed.wrapping_add(i as u64)).collect()
        }
    }
}

/// One row of the leaderboard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TournamentEntry {
    /// The seed used for this match.
    pub seed: u64,
    /// The match id (currently `seed`).
    pub match_id: u64,
    /// Rounds actually run.
    pub rounds: u32,
    /// Average pathogen fitness.
    pub avg_pathogen_fitness: f64,
    /// Average defender fitness.
    pub avg_defender_fitness: f64,
    /// Evasions.
    pub evasions: u32,
    /// Quarantines.
    pub quarantines: u32,
    /// Tools minted.
    pub tools_minted: usize,
    /// Fingerprint of the final memory graph (for diffing).
    pub graph_fingerprint: u64,
    /// Fingerprint of the final influence store.
    pub influence_fingerprint: u64,
}

impl TournamentEntry {
    /// Build an entry from a directly-constructed `Match` so the
    /// caller can capture the memory / influence fingerprints that
    /// are not exposed through `RunOutcome`.
    fn from_match(m: &Match, summary: &MatchSummary) -> Self {
        Self {
            seed: summary.match_id.0,
            match_id: summary.match_id.0,
            rounds: summary.rounds,
            avg_pathogen_fitness: summary.avg_pathogen_fitness,
            avg_defender_fitness: summary.avg_defender_fitness,
            evasions: summary.evasions,
            quarantines: summary.quarantines,
            tools_minted: summary.tools_minted,
            graph_fingerprint: m.memory().fingerprint(),
            influence_fingerprint: m.influence().fingerprint(),
        }
    }

    /// Stable hash covering every public field. Used by the
    /// `tournament_serial_vs_parallel_fingerprints_match` CI
    /// test to compare a serial run against a parallel run
    /// field-by-field-independent of the entry struct's
    /// internal layout. If a refactor introduces shared
    /// mutable state (e.g. a global RNG), this hash will
    /// diverge even if individual field comparisons still
    /// pass by coincidence.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        self.seed.hash(&mut h);
        self.match_id.hash(&mut h);
        self.rounds.hash(&mut h);
        self.avg_pathogen_fitness.to_bits().hash(&mut h);
        self.avg_defender_fitness.to_bits().hash(&mut h);
        self.evasions.hash(&mut h);
        self.quarantines.hash(&mut h);
        self.tools_minted.hash(&mut h);
        self.graph_fingerprint.hash(&mut h);
        self.influence_fingerprint.hash(&mut h);
        h.finish()
    }
}

/// Aggregated tournament result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TournamentResult {
    /// Effective seeds used.
    pub seeds: Vec<u64>,
    /// Per-match entries.
    pub entries: Vec<TournamentEntry>,
    /// Mean pathogen fitness across all matches.
    pub mean_pathogen_fitness: f64,
    /// Mean defender fitness across all matches.
    pub mean_defender_fitness: f64,
    /// Mean evasions per match.
    pub mean_evasions: f64,
    /// Mean tools per match.
    pub mean_tools: f64,
    /// Seed of the match with the highest average defender fitness.
    pub best_defender_seed: Option<u64>,
    /// Seed of the match with the highest average pathogen fitness.
    pub best_pathogen_seed: Option<u64>,
}

impl TournamentResult {
    /// Pretty JSON.
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

/// Run a tournament according to `cfg`. Returns the aggregated
/// [`TournamentResult`]. If `cfg.output_json` is `Some`, the result is
/// also written to that path as pretty JSON. If `cfg.output_csv` is
/// `Some`, a per-match CSV is also written.
pub fn run_tournament(cfg: &TournamentConfig) -> TournamentResult {
    let seeds = cfg.effective_seeds();
    let ethics = cfg.ethics;
    let max_rounds = cfg.max_rounds;

    // We need both the `RunOutcome` (for the summary fields) *and* the
    // underlying `Match` (for the memory/influence fingerprints). The
    // `run_match_with` helper exposes that.
    let entries: Vec<TournamentEntry> = if cfg.parallel {
        seeds
            .par_iter()
            .map(|&seed| {
                let mcfg = MatchConfig { seed, max_rounds, ethics };
                let (m, summary) = run_match_with(mcfg);
                TournamentEntry::from_match(&m, &summary)
            })
            .collect()
    } else {
        seeds
            .iter()
            .map(|&seed| {
                let mcfg = MatchConfig { seed, max_rounds, ethics };
                let (m, summary) = run_match_with(mcfg);
                TournamentEntry::from_match(&m, &summary)
            })
            .collect()
    };

    // Aggregate. We use plain sums then divide; with `entries.len()` of
    // zero we report zeros rather than NaN.
    let n = entries.len().max(1) as f64;
    let mean_pathogen = entries.iter().map(|e| e.avg_pathogen_fitness).sum::<f64>() / n;
    let mean_defender = entries.iter().map(|e| e.avg_defender_fitness).sum::<f64>() / n;
    let mean_evasions = entries.iter().map(|e| e.evasions as f64).sum::<f64>() / n;
    let mean_tools = entries.iter().map(|e| e.tools_minted as f64).sum::<f64>() / n;
    let best_defender_seed = entries
        .iter()
        .max_by(|a, b| a.avg_defender_fitness.partial_cmp(&b.avg_defender_fitness).unwrap_or(std::cmp::Ordering::Equal))
        .map(|e| e.seed);
    let best_pathogen_seed = entries
        .iter()
        .max_by(|a, b| a.avg_pathogen_fitness.partial_cmp(&b.avg_pathogen_fitness).unwrap_or(std::cmp::Ordering::Equal))
        .map(|e| e.seed);

    let result = TournamentResult {
        seeds,
        entries,
        mean_pathogen_fitness: mean_pathogen,
        mean_defender_fitness: mean_defender,
        mean_evasions,
        mean_tools,
        best_defender_seed,
        best_pathogen_seed,
    };

    if let Some(path) = &cfg.output_json {
        if let Ok(s) = result.to_json_pretty() {
            let _ = fs::write(path, s);
        }
    }
    if let Some(path) = &cfg.output_csv {
        let _ = write_csv(path, &result);
    }
    result
}

fn write_csv(path: &PathBuf, result: &TournamentResult) -> std::io::Result<()> {
    let mut f = fs::File::create(path)?;
    writeln!(f, "seed,match_id,rounds,avg_pathogen,avg_defender,evasions,quarantines,tools,graph_fp,influence_fp")?;
    for e in &result.entries {
        writeln!(
            f,
            "{},{},{},{:.6},{:.6},{},{},{},{},{}",
            e.seed,
            e.match_id,
            e.rounds,
            e.avg_pathogen_fitness,
            e.avg_defender_fitness,
            e.evasions,
            e.quarantines,
            e.tools_minted,
            e.graph_fingerprint,
            e.influence_fingerprint,
        )?;
    }
    Ok(())
}

/// Build a default `Match` for `cfg` and run it, returning both the
/// `Match` (so callers can inspect `memory()` / `influence()`) and the
/// [`MatchSummary`].
///
/// This is the helper the tournament uses to recover the per-match
/// `Match` and the `MatchSummary` in one call. `run_match` in
/// `runner.rs` is the public, all-defaults wrapper; this is what the
/// tournament actually needs.
pub fn run_match_with(cfg: MatchConfig) -> (Match, MatchSummary) {
    let sandbox = SymbolicSandbox::demo();
    let pathogen = PathogenAgent::new(bicera_attacker::PathogenConfig {
        id: AgentId(1),
        name: "pathogen".into(),
        seed: cfg.seed ^ 0x01,
        ..bicera_attacker::PathogenConfig::default()
    });
    let immune = DefenderAgent::new(bicera_defender::DefenderConfig {
        id: AgentId(2),
        name: "immune".into(),
        seed: cfg.seed ^ 0x02,
        ..bicera_defender::DefenderConfig::default()
    });
    let mut m = Match::new(cfg, Box::new(sandbox), pathogen, immune);
    let (summary, _log) = m.run_in_place();
    (m, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg(seeds: Vec<u64>) -> TournamentConfig {
        TournamentConfig {
            base_seed: 0xBEEF,
            seeds,
            matches: 0,
            max_rounds: 4,
            ethics: EthicsConfig::default(),
            parallel: false,
            output_json: None,
            output_csv: None,
        }
    }

    #[test]
    fn effective_seeds_uses_explicit_list_when_present() {
        let cfg = small_cfg(vec![1, 2, 3]);
        assert_eq!(cfg.effective_seeds(), vec![1, 2, 3]);
        let mut cfg2 = small_cfg(vec![]);
        cfg2.matches = 4;
        cfg2.base_seed = 100;
        assert_eq!(cfg2.effective_seeds(), vec![100, 101, 102, 103]);
    }

    #[test]
    fn tournament_serial_is_deterministic() {
        let cfg = small_cfg(vec![0xC0DE, 0xC0FFEE]);
        let a = run_tournament(&cfg);
        let b = run_tournament(&cfg);
        assert_eq!(a.entries.len(), 2);
        assert_eq!(a.entries, b.entries, "serial run must be deterministic");
        // Means must match.
        assert!((a.mean_pathogen_fitness - b.mean_pathogen_fitness).abs() < 1e-9);
        assert!((a.mean_defender_fitness - b.mean_defender_fitness).abs() < 1e-9);
    }

    #[test]
    fn tournament_parallel_matches_serial() {
        let mut cfg = small_cfg(vec![11, 22, 33, 44]);
        cfg.parallel = false;
        let serial = run_tournament(&cfg);
        let mut cfg_p = cfg.clone();
        cfg_p.parallel = true;
        let par = run_tournament(&cfg_p);
        // Per-seed entries should be byte-identical because matches
        // are deterministic given a seed.
        assert_eq!(serial.entries.len(), par.entries.len());
        for (a, b) in serial.entries.iter().zip(par.entries.iter()) {
            assert_eq!(a.seed, b.seed);
            assert_eq!(a.rounds, b.rounds);
            assert_eq!(a.tools_minted, b.tools_minted);
            assert_eq!(a.evasions, b.evasions);
            assert_eq!(a.graph_fingerprint, b.graph_fingerprint);
        }
    }

    /// **CI determinism check.** Runs the same tournament
    /// twice — once serially, once on the rayon thread pool
    /// — and asserts that the per-match `TournamentEntry`
    /// fingerprints are byte-identical.
    ///
    /// Run this as a CI step (e.g. `cargo test -p bicera-arena
    /// tournament_serial_vs_parallel_fingerprints_match`) so
    /// any refactor that introduces shared mutable state in
    /// the rayon path is caught immediately, rather than
    /// silently producing non-reproducible tournament
    /// results.
    #[test]
    fn tournament_serial_vs_parallel_fingerprints_match() {
        // A small but non-trivial tournament: 4 matches, 6
        // rounds each. Enough surface area to exercise both
        // the GA evolve and the social-influence paths.
        let cfg = TournamentConfig {
            base_seed: 0xC0DE_FACE,
            seeds: vec![11, 22, 33, 44],
            matches: 0,
            max_rounds: 6,
            ethics: EthicsConfig::default(),
            parallel: false,
            output_json: None,
            output_csv: None,
        };
        let mut cfg_par = cfg.clone();
        cfg_par.parallel = true;

        // Run twice on each path to make sure even the
        // serial run is itself deterministic.
        let serial_a = run_tournament(&cfg);
        let serial_b = run_tournament(&cfg);
        let parallel_a = run_tournament(&cfg_par);
        let parallel_b = run_tournament(&cfg_par);

        // Build (seed, fingerprint) pairs so the comparison
        // is order-insensitive (rayon doesn't guarantee the
        // collection order even though our seed list is).
        let mut serial_a_fp: Vec<(u64, u64)> = serial_a
            .entries
            .iter()
            .map(|e| (e.seed, e.fingerprint()))
            .collect();
        let mut serial_b_fp: Vec<(u64, u64)> = serial_b
            .entries
            .iter()
            .map(|e| (e.seed, e.fingerprint()))
            .collect();
        let mut parallel_a_fp: Vec<(u64, u64)> = parallel_a
            .entries
            .iter()
            .map(|e| (e.seed, e.fingerprint()))
            .collect();
        let mut parallel_b_fp: Vec<(u64, u64)> = parallel_b
            .entries
            .iter()
            .map(|e| (e.seed, e.fingerprint()))
            .collect();
        for v in [&mut serial_a_fp, &mut serial_b_fp, &mut parallel_a_fp, &mut parallel_b_fp] {
            v.sort_by_key(|(s, _)| *s);
        }
        // Serial run is reproducible against itself.
        assert_eq!(serial_a_fp, serial_b_fp, "serial run must be deterministic");
        // Parallel run is reproducible against itself.
        assert_eq!(parallel_a_fp, parallel_b_fp, "parallel run must be deterministic");
        // Serial and parallel match the same seeds.
        assert_eq!(serial_a_fp, parallel_a_fp, "serial and parallel runs must agree on per-seed fingerprints");
    }

    #[test]
    fn tournament_writes_files() {
        let dir = std::env::temp_dir().join(format!(
            "bicera_tournament_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let json_path = dir.join("leaderboard.json");
        let csv_path = dir.join("results.csv");
        let cfg = TournamentConfig {
            base_seed: 0xBEEF,
            seeds: vec![1, 2, 3],
            matches: 0,
            max_rounds: 3,
            ethics: EthicsConfig::default(),
            parallel: false,
            output_json: Some(json_path.clone()),
            output_csv: Some(csv_path.clone()),
        };
        let result = run_tournament(&cfg);

        // JSON file exists and parses.
        let json = std::fs::read_to_string(&json_path).expect("json file");
        let parsed: TournamentResult = serde_json::from_str(&json).expect("parse json");
        assert_eq!(parsed.entries.len(), 3);

        // CSV file exists and has header + 3 rows.
        let csv = std::fs::read_to_string(&csv_path).expect("csv file");
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 4, "expected 1 header + 3 data rows");
        assert!(lines[0].starts_with("seed,match_id,rounds,"));
        // Each data row must start with the seed as a number.
        assert!(lines[1].starts_with("1,"));
        assert!(lines[2].starts_with("2,"));
        assert!(lines[3].starts_with("3,"));

        // Best-seed fields are populated.
        assert!(result.best_defender_seed.is_some());
        assert!(result.best_pathogen_seed.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
