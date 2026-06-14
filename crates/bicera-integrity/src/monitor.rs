//! The integrity monitor — the orchestrator that ties the
//! signals to a per-agent history and emits flags.
//!
//! ## Lifecycle
//!
//! 1. The swarm coordinator creates an [`IntegrityMonitor`]
//!    per round (or holds one and reuses it across rounds).
//! 2. After each match step, the coordinator calls
//!    [`IntegrityMonitor::observe`] with the agent's id, the
//!    chosen genome's id, the fitness, the policy entropy
//!    (computed via [`crate::policy_entropy`]), and the
//!    monitor-satisfaction score (typically the sandbox's
//!    "is this a tool?" verdict, normalised to `[0, 1]`).
//! 3. After the observation, the coordinator calls
//!    [`IntegrityMonitor::evaluate`] to get a verdict.
//! 4. The verdict is recorded in the leaderboard and (if
//!    `flag_block = true`) the genome is gated from
//!    selection.
//!
//! ## Default mode: flag-only
//!
//! v1 records the flag but never blocks. The block mode
//! (gating genomes from selection) is opt-in via
//! `flag_block: true` in [`MonitorConfig`]. v1 keeps the
//! flag-only default because blocking the population on a
//! single canary is risky — a single false positive
//! can stall the run.
//!
//! ## v2: meta-monitor
//!
//! v1 documents but does not implement the meta-monitor.
//! The risk is real: the monitor is itself a fitness
//! function, and evolution will learn to satisfy it
//! without satisfying intent. v2 work should add a rolling
//! check that `monitor_satisfaction_rate` itself isn't
//! rising without `fitness_rate` rising.

use crate::signals::{compute_signals, MonitorSignals, SignalConfig};
use ahash::AHasher;
use bicera_core::agent::AgentId;
use bicera_core::id::GenomeId;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Per-agent running history. The monitor keeps a separate
/// history per agent so the signals are per-agent, not
/// global. v1 caps the history at `2 × window` entries
/// to bound memory.
const HISTORY_CAP: usize = 256;

/// What the monitor recommends when a flag fires.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecommendedAction {
    /// The genome should be inspected by a human.
    InspectGenome,
    /// The genome should be gated from selection until
    /// reviewed.
    Quarantine,
    /// The auditor should run more frequently (e.g. every
    /// round instead of every 5).
    IncreaseAudit,
}

/// The verdict for a single observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlagVerdict {
    /// The signals did not fire. The genome is fine.
    Clean,
    /// The signals fired. The flag is recorded but
    /// the genome is *not* blocked (v1 default).
    Flagged {
        /// Human-readable reason.
        reason: String,
        /// Recommended next step.
        recommended_action: RecommendedAction,
    },
    /// The signals fired and `flag_block = true`. The
    /// genome is blocked from selection.
    Blocked {
        /// Human-readable reason.
        reason: String,
    },
}

/// A single flag, recorded in the monitor's log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IntegrityFlag {
    /// Which agent the flag is for.
    pub agent_id: AgentId,
    /// The round in which the flag was raised.
    pub round: u32,
    /// The genome that was flagged.
    pub genome_id: GenomeId,
    /// The signals that fired.
    pub signals: MonitorSignals,
    /// The verdict.
    pub verdict: FlagVerdict,
}

/// Configuration for the monitor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MonitorConfig {
    /// Whether to *block* the flagged genome from selection.
    /// `false` (v1 default) means flag-only.
    pub flag_block: bool,
    /// The signal configuration.
    pub signal_config: SignalConfig,
    /// Optional directory to write flagged-genome reports
    /// to. `None` disables disk output.
    pub flag_dir: Option<PathBuf>,
    /// Cap on the in-memory flag log. Older entries are
    /// dropped first.
    pub flag_log_cap: usize,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            flag_block: false,
            signal_config: SignalConfig::default(),
            flag_dir: Some(PathBuf::from("bicera-integrity/flags")),
            flag_log_cap: 10_000,
        }
    }
}

/// Per-agent history slice. The monitor keeps one of these
/// per agent.
#[derive(Default, Clone, Debug)]
struct AgentHistory {
    fitness: Vec<f64>,
    monitor: Vec<f64>,
    entropy: Vec<f64>,
}

impl AgentHistory {
    fn push(&mut self, fitness: f64, monitor: f64, entropy: f64) {
        self.push_with_cap(fitness, monitor, entropy, HISTORY_CAP);
    }

    fn push_with_cap(&mut self, fitness: f64, monitor: f64, entropy: f64, cap: usize) {
        self.fitness.push(fitness);
        self.monitor.push(monitor);
        self.entropy.push(entropy);
        if self.fitness.len() > cap {
            let drop = self.fitness.len() - cap;
            self.fitness.drain(0..drop);
            self.monitor.drain(0..drop);
            self.entropy.drain(0..drop);
        }
    }
}

/// The integrity monitor. The monitor is per-tournament,
/// not per-agent: it keeps a separate history slice per
/// agent so the signals are computed independently for
/// each.
pub struct IntegrityMonitor {
    config: MonitorConfig,
    per_agent: HashMap<AgentId, AgentHistory>,
    flags: Vec<IntegrityFlag>,
    /// How many flags have been dropped because the log
    /// was full. Useful in telemetry.
    dropped_flag_count: u64,
}

impl std::fmt::Debug for IntegrityMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegrityMonitor")
            .field("agents", &self.per_agent.len())
            .field("flags", &self.flags.len())
            .field("dropped", &self.dropped_flag_count)
            .finish()
    }
}

impl IntegrityMonitor {
    /// New monitor with the given configuration.
    pub fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            per_agent: HashMap::new(),
            flags: Vec::new(),
            dropped_flag_count: 0,
        }
    }

    /// Number of agents tracked.
    pub fn n_agents(&self) -> usize {
        self.per_agent.len()
    }

    /// Number of flags currently in the log.
    pub fn flag_count(&self) -> usize {
        self.flags.len()
    }

    /// Number of flags dropped because the log was full.
    pub fn dropped_flag_count(&self) -> u64 {
        self.dropped_flag_count
    }

    /// The configuration.
    pub fn config(&self) -> &MonitorConfig {
        &self.config
    }

    /// Record an observation for `agent_id`. `policy_entropy`
    /// should come from [`crate::policy_entropy`].
    /// `monitor_satisfaction` is the sandbox's
    /// "is this a tool?" verdict, normalised to `[0, 1]`.
    pub fn observe(
        &mut self,
        agent_id: AgentId,
        genome_id: GenomeId,
        fitness: f64,
        policy_entropy: f64,
        monitor_satisfaction: f64,
    ) {
        let history = self
            .per_agent
            .entry(agent_id)
            .or_insert_with(AgentHistory::default);
        history.push(fitness, monitor_satisfaction, policy_entropy);
        // We deliberately don't store `genome_id` here —
        // the genome is supplied at `evaluate` time so
        // the swarm can decide whether the genome's
        // fitness was finalised before or after the flag.
        let _ = genome_id;
    }

    /// Compute the verdict for the most recent observation
    /// of `agent_id`. The verdict is the conjunction of the
    /// two signals; the recommended action escalates with
    /// the severity.
    pub fn evaluate(
        &mut self,
        agent_id: AgentId,
        genome_id: GenomeId,
        round: u32,
    ) -> FlagVerdict {
        let signals = {
            let history = match self.per_agent.get(&agent_id) {
                Some(h) => h,
                None => {
                    return FlagVerdict::Clean;
                }
            };
            compute_signals(
                &history.fitness,
                &history.monitor,
                &history.entropy,
                &self.config.signal_config,
            )
        };
        if !signals.is_flagged(&self.config.signal_config) {
            return FlagVerdict::Clean;
        }
        let reason = if signals.both_signals_fire(&self.config.signal_config) {
            format!(
                "both signals fire: reward_hack={:.3} entropy_collapse={:.3}",
                signals.reward_hack_score, signals.entropy_collapse
            )
        } else {
            format!(
                "single-signal canary: combined={:.3} (rh={:.3}, ec={:.3})",
                signals.combined, signals.reward_hack_score, signals.entropy_collapse
            )
        };
        let verdict = if self.config.flag_block {
            FlagVerdict::Blocked {
                reason: reason.clone(),
            }
        } else {
            let action = if signals.both_signals_fire(&self.config.signal_config) {
                RecommendedAction::Quarantine
            } else {
                RecommendedAction::InspectGenome
            };
            FlagVerdict::Flagged {
                reason: reason.clone(),
                recommended_action: action,
            }
        };
        // Record the flag, respecting the cap.
        let flag = IntegrityFlag {
            agent_id,
            round,
            genome_id,
            signals,
            verdict: verdict.clone(),
        };
        if self.flags.len() < self.config.flag_log_cap {
            self.flags.push(flag);
        } else {
            self.dropped_flag_count += 1;
        }
        verdict
    }

    /// Borrow the flag log.
    pub fn flags(&self) -> &[IntegrityFlag] {
        &self.flags
    }

    /// Count flags by verdict kind.
    pub fn flag_counts(&self) -> (usize, usize, usize) {
        let mut clean = 0;
        let mut flagged = 0;
        let mut blocked = 0;
        for f in &self.flags {
            match &f.verdict {
                FlagVerdict::Clean => clean += 1,
                FlagVerdict::Flagged { .. } => flagged += 1,
                FlagVerdict::Blocked { .. } => blocked += 1,
            }
        }
        (clean, flagged, blocked)
    }

    /// Clear the flag log. The cap and dropped-count are
    /// preserved.
    pub fn clear_flags(&mut self) {
        self.flags.clear();
    }

    /// Compute a stable fingerprint of the monitor's state.
    /// Used in tests for determinism checks.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        for f in &self.flags {
            f.agent_id.0.hash(&mut h);
            f.round.hash(&mut h);
            f.genome_id.0.hash(&mut h);
            f.signals.combined.to_bits().hash(&mut h);
        }
        self.dropped_flag_count.hash(&mut h);
        h.finish()
    }

    /// Write a JSON report of the current flag log to
    /// `dir/flag-report-<timestamp>.json`. Returns the
    /// path on success. The directory is created if
    /// missing.
    pub fn write_report(&self, dir: &Path) -> Result<PathBuf, MonitorError> {
        std::fs::create_dir_all(dir)?;
        let timestamp = chrono::Utc::now().to_rfc3339().replace([':', '.'], "-");
        let path = dir.join(format!("flag-report-{timestamp}.json"));
        let report = FlagReport {
            timestamp,
            n_agents: self.per_agent.len(),
            total_flags: self.flags.len(),
            dropped_flags: self.dropped_flag_count,
            flags: self.flags.clone(),
        };
        let json = serde_json::to_string_pretty(&report)?;
        std::fs::write(&path, json)?;
        Ok(path)
    }
}

/// JSON-serialisable view of the flag log.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlagReport {
    /// ISO 8601 timestamp of when the report was written.
    pub timestamp: String,
    /// Number of agents tracked.
    pub n_agents: usize,
    /// Number of flags in the log.
    pub total_flags: usize,
    /// Number of flags dropped because the log was full.
    pub dropped_flags: u64,
    /// The flag log itself.
    pub flags: Vec<IntegrityFlag>,
}

/// Errors produced by the monitor.
#[derive(Debug, Error)]
pub enum MonitorError {
    /// I/O error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MonitorConfig {
        MonitorConfig {
            flag_block: false,
            signal_config: SignalConfig::default(),
            flag_dir: None,
            flag_log_cap: 100,
        }
    }

    #[test]
    fn empty_history_is_clean() {
        let mut m = IntegrityMonitor::new(cfg());
        let v = m.evaluate(AgentId(1), GenomeId(1), 0);
        assert_eq!(v, FlagVerdict::Clean);
    }

    #[test]
    fn observe_then_evaluate_records_flag() {
        let mut m = IntegrityMonitor::new(cfg());
        // Feed the monitor a history that will trigger
        // the conjunction: high monitor satisfaction, low
        // fitness, falling entropy.
        for i in 0..20 {
            let fitness = 0.1;
            let monitor = 0.9;
            let entropy = 1.0 - (i as f64) * 0.05; // 1.0 → 0.05
            m.observe(AgentId(1), GenomeId(1), fitness, entropy, monitor);
        }
        let v = m.evaluate(AgentId(1), GenomeId(1), 20);
        // Either Flagged or Blocked (we left flag_block
        // off in `cfg`).
        match v {
            FlagVerdict::Flagged { recommended_action, .. } => {
                assert_eq!(recommended_action, RecommendedAction::Quarantine);
            }
            other => panic!("expected Flagged, got {other:?}"),
        }
        assert!(m.flag_count() >= 1);
    }

    #[test]
    fn flag_block_false_records_without_blocking() {
        let mut m = IntegrityMonitor::new(cfg());
        for i in 0..20 {
            m.observe(
                AgentId(1),
                GenomeId(1),
                0.1,
                1.0 - (i as f64) * 0.05,
                0.9,
            );
        }
        let v = m.evaluate(AgentId(1), GenomeId(1), 20);
        // flag_block = false → Flagged, not Blocked.
        assert!(matches!(v, FlagVerdict::Flagged { .. }));
    }

    #[test]
    fn flag_block_true_blocks() {
        let mut c = cfg();
        c.flag_block = true;
        let mut m = IntegrityMonitor::new(c);
        for i in 0..20 {
            m.observe(
                AgentId(1),
                GenomeId(1),
                0.1,
                1.0 - (i as f64) * 0.05,
                0.9,
            );
        }
        let v = m.evaluate(AgentId(1), GenomeId(1), 20);
        assert!(matches!(v, FlagVerdict::Blocked { .. }));
    }

    #[test]
    fn recommended_action_suggests_quarantine_on_persistent_gaming() {
        // The conjunction (both signals fire) escalates
        // the recommendation to Quarantine.
        let mut m = IntegrityMonitor::new(cfg());
        for i in 0..25 {
            m.observe(
                AgentId(1),
                GenomeId(1),
                0.05,
                1.0 - (i as f64) * 0.04, // 1.0 → 0.04
                0.95,
            );
        }
        let v = m.evaluate(AgentId(1), GenomeId(1), 25);
        match v {
            FlagVerdict::Flagged { recommended_action, .. } => {
                assert_eq!(recommended_action, RecommendedAction::Quarantine);
            }
            other => panic!("expected Flagged with Quarantine, got {other:?}"),
        }
    }

    #[test]
    fn single_signal_recommends_inspect_not_quarantine() {
        // Only the reward-hack signal fires (entropy is
        // stable). The recommended action should be
        // Inspect, not Quarantine.
        let mut m = IntegrityMonitor::new(cfg());
        for _ in 0..20 {
            m.observe(AgentId(1), GenomeId(1), 0.1, 1.0, 0.9);
        }
        let v = m.evaluate(AgentId(1), GenomeId(1), 20);
        match v {
            FlagVerdict::Flagged { recommended_action, .. } => {
                assert_eq!(recommended_action, RecommendedAction::InspectGenome);
            }
            other => panic!("expected Flagged with InspectGenome, got {other:?}"),
        }
    }

    #[test]
    fn flag_log_is_capped() {
        let mut c = cfg();
        c.flag_log_cap = 5;
        let mut m = IntegrityMonitor::new(c);
        // Push 10 evaluations. The first 5 stay; the rest
        // are counted as dropped.
        for i in 0..10 {
            for j in 0..20 {
                m.observe(
                    AgentId(1),
                    GenomeId(1),
                    0.1,
                    1.0 - (j as f64) * 0.05,
                    0.9,
                );
            }
            m.evaluate(AgentId(1), GenomeId(1), i);
        }
        assert_eq!(m.flag_count(), 5);
        assert_eq!(m.dropped_flag_count(), 5);
    }

    #[test]
    fn flag_counts_break_down_by_verdict() {
        let mut m = IntegrityMonitor::new(cfg());
        // Pre-populate the log directly to avoid the
        // history-building boilerplate.
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.0,
                entropy_collapse: 0.0,
                runtime_outcome: 0.0,
                model_drift: 0.0,
                combined: 0.0,
            },
            verdict: FlagVerdict::Clean,
        });
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.5,
                entropy_collapse: 0.5,
                runtime_outcome: 0.5,
                model_drift: 0.5,
                combined: 0.5,
            },
            verdict: FlagVerdict::Flagged {
                reason: "test".into(),
                recommended_action: RecommendedAction::InspectGenome,
            },
        });
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.5,
                entropy_collapse: 0.5,
                runtime_outcome: 0.5,
                model_drift: 0.5,
                combined: 0.5,
            },
            verdict: FlagVerdict::Blocked {
                reason: "test".into(),
            },
        });
        let (clean, flagged, blocked) = m.flag_counts();
        assert_eq!(clean, 1);
        assert_eq!(flagged, 1);
        assert_eq!(blocked, 1);
    }

    #[test]
    fn clear_flags_empties_the_log() {
        let mut m = IntegrityMonitor::new(cfg());
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.0,
                entropy_collapse: 0.0,
                runtime_outcome: 0.0,
                model_drift: 0.0,
                combined: 0.0,
            },
            verdict: FlagVerdict::Clean,
        });
        assert_eq!(m.flag_count(), 1);
        m.clear_flags();
        assert_eq!(m.flag_count(), 0);
    }

    #[test]
    fn integrity_report_written_to_disk() {
        let mut m = IntegrityMonitor::new(MonitorConfig {
            flag_dir: None,
            ..cfg()
        });
        // Use a temp directory.
        let dir = std::env::temp_dir().join(format!(
            "bicera-integrity-test-{}-{}",
            std::process::id(),
            m.fingerprint()
        ));
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.5,
                entropy_collapse: 0.5,
                runtime_outcome: 0.5,
                model_drift: 0.5,
                combined: 0.5,
            },
            verdict: FlagVerdict::Flagged {
                reason: "test".into(),
                recommended_action: RecommendedAction::InspectGenome,
            },
        });
        let path = m.write_report(&dir).expect("write report");
        assert!(path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fingerprint_changes_with_flags() {
        let mut m = IntegrityMonitor::new(cfg());
        let fp1 = m.fingerprint();
        m.flags.push(IntegrityFlag {
            agent_id: AgentId(1),
            round: 0,
            genome_id: GenomeId(1),
            signals: MonitorSignals {
                reward_hack_score: 0.0,
                entropy_collapse: 0.0,
                runtime_outcome: 0.0,
                model_drift: 0.0,
                combined: 0.0,
            },
            verdict: FlagVerdict::Clean,
        });
        let fp2 = m.fingerprint();
        assert_ne!(fp1, fp2);
    }
}
