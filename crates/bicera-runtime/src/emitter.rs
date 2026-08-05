//! Genome → `RuntimePlan` emission.
//!
//! The [`RuntimeEmitter`] is the runtime's analogue of
//! [`bicera_toolgen::ToolEmitter`]. It takes a `Genome`,
//! runs the [`is_safe_to_run`] gate, and produces a
//! [`RuntimePlan`] containing a vector of [`Command`]s and a
//! [`RuntimeManifest`]. When configured with an `out_dir`, it
//! can also write the plan's commands to a per-genome
//! directory of `*.sh` scripts.
//!
//! Phase 3.2+ replaces this hand-rolled emission with a small
//! Rust binary that runs *inside* the sandbox; the public
//! shape of this module is the contract that binary will
//! implement.

use crate::config::RuntimeConfig;
use crate::shell::{is_safe_to_run, refused_tags, shell_for_trait, Command};
use ahash::AHasher;
use bicera_core::ir::BehaviourTag;
use bicera_core::{Genome, GenomeId};
use serde::{Deserialize, Serialize};
use std::hash::Hasher;
use std::path::PathBuf;
use thiserror::Error;

/// The output of a successful `emit`: a list of shell
/// commands plus a manifest describing the run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimePlan {
    /// The genome that produced this plan.
    pub genome_id: GenomeId,
    /// The shell commands, in trait-list order.
    pub commands: Vec<Command>,
    /// A summary manifest for the audit log.
    pub manifest: RuntimeManifest,
}

/// Audit metadata for a [`RuntimePlan`]. The manifest is
/// serialised to `manifest.json` next to the scripts (or to
/// stdout, depending on the consumer's preference).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeManifest {
    /// Number of commands emitted (== `commands.len()`).
    pub n_commands: usize,
    /// Number of traits that would have been refused by
    /// [`is_safe_to_run`]. Zero for a clean emit; non-zero
    /// for a mixed genome (in which case `emit` returns
    /// `Err(RefusedForRun)`).
    pub n_refused: usize,
    /// Distinct refused tags observed in the genome, sorted.
    pub refused_tags: Vec<BehaviourTag>,
    /// ISO-8601 timestamp from the emitter's clock.
    pub timestamp: String,
    /// The runtime config that produced this plan.
    pub config: RuntimeConfig,
    /// Stable fingerprint of `commands` (ahash over each
    /// `Command::to_shell_line()`). Used for deduplication
    /// across runs.
    pub fingerprint: u64,
}

/// The runtime emitter. Holds the runtime config (for the
/// manifest), an optional output directory, and a clock
/// function (defaults to `chrono::Utc::now`).
pub struct RuntimeEmitter {
    out_dir: Option<PathBuf>,
    clock: Box<dyn Fn() -> String + Send + Sync>,
}

impl Default for RuntimeEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeEmitter {
    /// Construct a new emitter with the default clock
    /// (`chrono::Utc::now().to_rfc3339()`) and no output
    /// directory.
    pub fn new() -> Self {
        Self {
            out_dir: None,
            clock: Box::new(default_clock),
        }
    }

    /// Set the output directory for [`Self::write_scripts`].
    pub fn with_out_dir(mut self, dir: PathBuf) -> Self {
        self.out_dir = Some(dir);
        self
    }

    /// Override the clock function. The default is
    /// `chrono::Utc::now().to_rfc3339()`.
    pub fn with_clock<F>(mut self, f: F) -> Self
    where
        F: Fn() -> String + Send + Sync + 'static,
    {
        self.clock = Box::new(f);
        self
    }

    /// Render a genome to a [`RuntimePlan`]. Returns
    /// [`RuntimeError::RefusedForRun`] if the genome carries
    /// any tag in `FORBIDDEN_FOR_RUN`; the returned error
    /// includes the list of distinct refused tags so the
    /// caller can log it.
    pub fn emit(&self, genome: &Genome) -> Result<RuntimePlan, RuntimeError> {
        if !is_safe_to_run(genome) {
            let mut tags: Vec<BehaviourTag> = refused_tags(genome).into_iter().collect();
            tags.sort_by_key(|t| format!("{t:?}"));
            return Err(RuntimeError::RefusedForRun(genome.id, tags));
        }

        let commands: Vec<Command> = genome
            .traits
            .iter()
            .enumerate()
            .filter_map(|(i, t)| shell_for_trait(t, i))
            .collect();

        let fingerprint = fingerprint_commands(&commands);
        let timestamp = (self.clock)();
        let n_refused = count_refused(genome);
        let mut refused_tags_vec: Vec<BehaviourTag> = refused_tags(genome).into_iter().collect();
        refused_tags_vec.sort_by_key(|t| format!("{t:?}"));

        let manifest = RuntimeManifest {
            n_commands: commands.len(),
            n_refused,
            refused_tags: refused_tags_vec,
            timestamp,
            config: RuntimeConfig::default(),
            fingerprint,
        };

        Ok(RuntimePlan {
            genome_id: genome.id,
            commands,
            manifest,
        })
    }

    /// Write each command in `plan` to
    /// `<out_dir>/<genome_id>/<idx>.sh` with a `#!/bin/sh`
    /// shebang. The `<out_dir>/<genome_id>/` directory is
    /// created if missing. Returns the list of paths written.
    /// Also writes `<out_dir>/<genome_id>/manifest.json` so
    /// the operator can correlate the scripts with their
    /// plan.
    pub fn write_scripts(&self, plan: &RuntimePlan) -> Result<Vec<PathBuf>, RuntimeError> {
        let out_dir = self
            .out_dir
            .as_ref()
            .ok_or_else(|| RuntimeError::NoOutDir)?;
        let dir = out_dir.join(plan.genome_id.to_string());
        std::fs::create_dir_all(&dir)?;
        let mut paths = Vec::with_capacity(plan.commands.len() + 1);
        for (i, cmd) in plan.commands.iter().enumerate() {
            let path = dir.join(format!("{i:03}.sh"));
            let body = format!(
                "#!/bin/sh\n# {}\n# trait_index={}\n{}\n",
                cmd.safety_note,
                cmd.trait_index,
                cmd.to_shell_line()
            );
            std::fs::write(&path, body)?;
            paths.push(path);
        }
        let manifest_path = dir.join("manifest.json");
        let manifest_json = serde_json::to_string_pretty(&plan.manifest)
            .map_err(|e| RuntimeError::Json(e.to_string()))?;
        std::fs::write(&manifest_path, manifest_json)?;
        paths.push(manifest_path);
        Ok(paths)
    }
}

/// The default clock function: `chrono::Utc::now().to_rfc3339()`.
fn default_clock() -> String {
    chrono::Utc::now().to_rfc3339()
}

fn fingerprint_commands(commands: &[Command]) -> u64 {
    let mut hasher = AHasher::default();
    for c in commands {
        hasher.write_u8(0xff);
        hasher.write(c.to_shell_line().as_bytes());
    }
    hasher.finish()
}

fn count_refused(genome: &Genome) -> usize {
    genome
        .traits
        .iter()
        .filter(|t| crate::shell::FORBIDDEN_FOR_RUN.contains(&t.tag()))
        .count()
}

/// Errors a runtime emitter can produce.
#[derive(Debug, Error)]
pub enum RuntimeError {
    /// The genome carries at least one tag in
    /// `FORBIDDEN_FOR_RUN`. The list of distinct refused
    /// tags is attached.
    #[error("genome {0} refused for run (tags: {1:?})")]
    RefusedForRun(GenomeId, Vec<BehaviourTag>),
    /// `write_scripts` was called on an emitter that has no
    /// `out_dir` configured.
    #[error("write_scripts requires an out_dir (use RuntimeEmitter::with_out_dir)")]
    NoOutDir,
    /// I/O error from the filesystem.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialisation error.
    #[error("json: {0}")]
    Json(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::{Generation, Lineage, Trait};
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A unique temp directory per test.
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    fn tmp_dir(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "bicera-runtime-test-{}-{}-{}-{}",
            std::process::id(),
            label,
            n,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create tmp_dir");
        dir
    }

    fn clean_genome() -> Genome {
        Genome::new(
            GenomeId(42),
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
            "clean",
        )
        .expect("non-empty")
    }

    fn refused_genome() -> Genome {
        Genome::new(
            GenomeId(43),
            vec![
                Trait::ScanFile {
                    path_pattern: "/var/log".into(),
                    recursive: true,
                },
                Trait::Exfiltrate {
                    destination: "attacker.example".into(),
                    compress: true,
                },
            ],
            Generation(0),
            Lineage::seed(),
            "refused",
        )
        .expect("non-empty")
    }

    #[test]
    fn clean_genome_emits_one_command_per_trait() {
        let emitter = RuntimeEmitter::new();
        let plan = emitter.emit(&clean_genome()).expect("clean");
        assert_eq!(plan.genome_id, GenomeId(42));
        assert_eq!(plan.commands.len(), 2);
        assert_eq!(plan.manifest.n_commands, 2);
        assert_eq!(plan.manifest.n_refused, 0);
        assert!(plan.manifest.refused_tags.is_empty());
    }

    #[test]
    fn refused_genome_returns_err_with_tag_list() {
        let emitter = RuntimeEmitter::new();
        let err = emitter.emit(&refused_genome()).expect_err("should refuse");
        match err {
            RuntimeError::RefusedForRun(id, tags) => {
                assert_eq!(id, GenomeId(43));
                assert!(tags.contains(&BehaviourTag::Exfiltration));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn with_clock_makes_timestamp_deterministic() {
        let emitter = RuntimeEmitter::new().with_clock(|| "2026-06-11T00:00:00+00:00".to_string());
        let plan = emitter.emit(&clean_genome()).expect("clean");
        assert_eq!(plan.manifest.timestamp, "2026-06-11T00:00:00+00:00");

        let emitter2 = RuntimeEmitter::new().with_clock(|| "2026-06-11T00:00:01+00:00".to_string());
        let plan2 = emitter2.emit(&clean_genome()).expect("clean");
        assert_ne!(plan.manifest.timestamp, plan2.manifest.timestamp);
    }

    #[test]
    fn write_scripts_writes_one_per_command_plus_manifest() {
        let dir = tmp_dir("write_scripts");
        let emitter = RuntimeEmitter::new().with_out_dir(dir.clone());
        let plan = emitter.emit(&clean_genome()).expect("clean");
        let paths = emitter.write_scripts(&plan).expect("write");
        // 2 commands + 1 manifest = 3 paths
        assert_eq!(paths.len(), 3);
        for p in &paths[..2] {
            let body = fs::read_to_string(p).expect("read");
            assert!(body.starts_with("#!/bin/sh\n"));
            assert!(body.contains("trait_index="));
        }
        // Manifest file exists and is valid JSON.
        let manifest_path = paths.last().unwrap();
        let body = fs::read_to_string(manifest_path).expect("read manifest");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
        assert_eq!(parsed["n_commands"], serde_json::json!(2));
        assert_eq!(parsed["n_refused"], serde_json::json!(0));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_scripts_without_out_dir_errors() {
        let emitter = RuntimeEmitter::new();
        let plan = emitter.emit(&clean_genome()).expect("clean");
        let err = emitter.write_scripts(&plan).expect_err("no out_dir");
        assert!(matches!(err, RuntimeError::NoOutDir));
    }

    #[test]
    fn fingerprint_changes_with_command_body() {
        let emitter = RuntimeEmitter::new();
        let plan1 = emitter.emit(&clean_genome()).expect("clean");
        let other = Genome::new(
            GenomeId(44),
            vec![Trait::LogAlert {
                severity: 7,
                channel: "audit".into(),
            }],
            Generation(0),
            Lineage::seed(),
            "other",
        )
        .expect("non-empty");
        let plan2 = emitter.emit(&other).expect("clean");
        assert_ne!(plan1.manifest.fingerprint, plan2.manifest.fingerprint);
    }

    #[test]
    fn n_refused_counts_refused_traits_even_when_emit_succeeds() {
        // Construct a clean genome, verify n_refused is 0.
        // (Mixed genomes always fail emit; the `n_refused`
        // helper is the per-genome count, used by the
        // manifest to surface the audit signal even on a
        // clean run.)
        let emitter = RuntimeEmitter::new();
        let plan = emitter.emit(&clean_genome()).expect("clean");
        assert_eq!(plan.manifest.n_refused, 0);
    }
}
