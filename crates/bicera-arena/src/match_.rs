//! The match itself.

use crate::ethics::{EthicsConfig, EthicsGuardrail, GuardrailVerdict};
use bicera_attacker::PathogenAgent;
use bicera_core::agent::AgentRole;
use bicera_core::id::MatchId;
use bicera_core::telemetry::{Event, EventKind, TelemetryLog};
use bicera_defender::DefenderAgent;
use bicera_memory::graph::{Edge, EdgeKind};
use bicera_memory::{influence_from, InfluenceStore, MemoryGraph};
use bicera_sandbox::Sandbox;
use serde::{Deserialize, Serialize};

/// Configuration for a single match.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchConfig {
    /// Number of rounds.
    pub max_rounds: u32,
    /// RNG seed.
    pub seed: u64,
    /// Ethics configuration.
    pub ethics: EthicsConfig,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            max_rounds: 25,
            seed: 0xBEEF_C0DE,
            ethics: EthicsConfig::default(),
        }
    }
}

/// Per-round summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoundSummary {
    /// Round index.
    pub round: u32,
    /// Pathogen genome id.
    pub pathogen_genome_id: bicera_core::id::GenomeId,
    /// Whether the immune agent produced any tools.
    pub tool_count: usize,
    /// Pathogen fitness.
    pub pathogen_fitness: f64,
    /// Best defender fitness.
    pub defender_fitness: f64,
    /// Whether the immune agent caught the pathogen.
    pub quarantined: bool,
    /// Whether the pathogen evaded detection.
    pub evaded: bool,
    /// The sandbox verdict string.
    pub verdict: String,
}

/// Per-match summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatchSummary {
    /// Match id.
    pub match_id: MatchId,
    /// Number of rounds actually run.
    pub rounds: u32,
    /// Total tools minted.
    pub tools_minted: usize,
    /// Average pathogen fitness.
    pub avg_pathogen_fitness: f64,
    /// Average defender fitness.
    pub avg_defender_fitness: f64,
    /// Number of times the pathogen evaded detection.
    pub evasions: u32,
    /// Number of times the immune agent caught the pathogen.
    pub quarantines: u32,
    /// Per-round breakdown.
    pub rounds_detail: Vec<RoundSummary>,
}

/// The match.
pub struct Match {
    cfg: MatchConfig,
    match_id: MatchId,
    sandbox: Box<dyn Sandbox>,
    pathogen: PathogenAgent,
    immune: DefenderAgent,
    guardrail: EthicsGuardrail,
    log: TelemetryLog,
    #[allow(dead_code)]
    rounds: Vec<RoundSummary>,
    tools_minted: usize,
    evasions: u32,
    quarantines: u32,
    consecutive_failures: u32,
    round_idx: u32,
    /// Long-term graph shared between both agents. The arena owns it
    /// and threads `&mut` / `&` to the agent `step()` calls.
    memory: MemoryGraph,
    /// Long-term influence book-keeping. The arena writes to it; the
    /// defender reads from it.
    influence: InfluenceStore,
}

impl Match {
    /// Build a new match.
    pub fn new(
        cfg: MatchConfig,
        sandbox: Box<dyn Sandbox>,
        pathogen: PathogenAgent,
        immune: DefenderAgent,
    ) -> Self {
        let match_id = MatchId(cfg.seed);
        Self {
            cfg,
            match_id,
            sandbox,
            pathogen,
            immune,
            guardrail: EthicsGuardrail::new(cfg.ethics),
            log: TelemetryLog::new(),
            rounds: Vec::new(),
            tools_minted: 0,
            evasions: 0,
            quarantines: 0,
            consecutive_failures: 0,
            round_idx: 0,
            memory: MemoryGraph::new(),
            influence: InfluenceStore::new(),
        }
    }

    /// Borrow the in-flight telemetry log.
    pub fn log(&self) -> &TelemetryLog {
        &self.log
    }

    /// Borrow the long-term memory graph.
    pub fn memory(&self) -> &MemoryGraph {
        &self.memory
    }

    /// Borrow the influence store.
    pub fn influence(&self) -> &InfluenceStore {
        &self.influence
    }

    /// Run a single round; returns the per-round summary.
    pub fn step(&mut self) -> Option<RoundSummary> {
        if self.round_idx >= self.cfg.max_rounds {
            return None;
        }
        // Emit a "match started" event the first time we step.
        if self.round_idx == 0 {
            self.log.push(Event {
                step: 0,
                body: EventKind::MatchStarted { match_id: self.match_id, seed: self.cfg.seed },
            });
        }

        // 1. Pathogen step. The returned report's `genome` is a
        //    `ValidatedGenome` — the agent re-validated it through
        //    its configured validator before producing the
        //    report. The guardrail check below is now
        //    defence-in-depth: it catches any future change that
        //    weakens the gate (e.g. a forgotten `set_validator`
        //    call by a downstream caller).
        let report = match self.pathogen.step(self.sandbox.as_ref(), &mut self.memory) {
            Ok(r) => r,
            Err(e) => {
                self.log.push(Event {
                    step: self.round_idx as u64,
                    body: EventKind::Note { message: format!("pathogen error: {e}") },
                });
                return None;
            }
        };

        // 2. Guardrail check. The genome is `ValidatedGenome`; we
        //    pass `.inner()` to the existing guardrail API. The
        //    check is expected to be Allow in normal operation
        //    (the agent already validated) but a Deny here is a
        //    real safety signal and gets logged.
        if let GuardrailVerdict::Deny { code, reason } = self.guardrail.check_genome(report.genome.inner()) {
            self.log.push(Event {
                step: self.round_idx as u64,
                body: EventKind::GuardrailTriggered {
                    round: bicera_core::id::RoundId { match_id: self.match_id, round: self.round_idx },
                    reason: format!("code={code} {reason}"),
                },
            });
            self.consecutive_failures += 1;
            if self.consecutive_failures >= self.cfg.ethics.max_consecutive_failures {
                return None;
            }
            self.round_idx += 1;
            return Some(RoundSummary {
                round: self.round_idx - 1,
                pathogen_genome_id: report.genome.inner().id,
                tool_count: 0,
                pathogen_fitness: report.fitness.total,
                defender_fitness: 0.0,
                quarantined: false,
                evaded: false,
                verdict: format!("DENIED: {reason}"),
            });
        }
        self.consecutive_failures = 0;

        // 3. Immune step. The defender takes `&Genome`; the
        //    report's genome is a `ValidatedGenome` so we pass
        //    `.inner()`.
        let def_report = match self.immune.step(
            self.sandbox.as_ref(),
            report.genome.inner(),
            &self.memory,
            &self.influence,
        ) {
            Ok(r) => r,
            Err(e) => {
                self.log.push(Event {
                    step: self.round_idx as u64,
                    body: EventKind::Note { message: format!("immune error: {e}") },
                });
                return None;
            }
        };
        let tool_count = def_report.tools.len();
        if let GuardrailVerdict::Deny { code, reason } = self.guardrail.check_tool_count(tool_count) {
            self.log.push(Event {
                step: self.round_idx as u64,
                body: EventKind::GuardrailTriggered {
                    round: bicera_core::id::RoundId { match_id: self.match_id, round: self.round_idx },
                    reason: format!("code={code} {reason}"),
                },
            });
        }

        // 4. Determine evaded / quarantined.
        let quarantined = report.phenotype.scores.quarantined;
        let evaded = !quarantined && report.phenotype.scores.stealth > 0.5 && report.phenotype.scores.impact > 0.3;
        if evaded { self.evasions += 1; }
        if quarantined { self.quarantines += 1; }
        self.tools_minted += tool_count;

        // 5. Round summary.
        let round = RoundSummary {
            round: self.round_idx,
            pathogen_genome_id: report.genome.inner().id,
            tool_count,
            pathogen_fitness: report.fitness.total,
            defender_fitness: def_report.best_fitness.total,
            quarantined,
            evaded,
            verdict: report.phenotype.verdict.clone(),
        };

        // 6. Telemetry event.
        self.log.push(Event {
            step: self.round_idx as u64,
            body: EventKind::RoundCompleted {
                round: bicera_core::id::RoundId { match_id: self.match_id, round: self.round_idx },
                pathogen_phenotype: report.phenotype,
                tools: def_report.tools.clone(),
            },
        });

        // 7. Record this round's observations in the shared memory
        //    graph. The pathogen records its own chosen obs internally
        //    (so it can query it next round for social influence), but
        //    the defender's tools are recorded here. We also push one
        //    influence edge per observation so the defender can find
        //    the most successful past tool in future rounds.
        for tool in &def_report.tools {
            let tool_obs = self.sandbox.observe(&tool.genome);
            self.memory.record(tool_obs.clone());
            self.influence.push(influence_from(&tool_obs, AgentRole::Immune, self.round_idx));
            self.memory.connect(
                report.genome.inner().id,
                tool.genome.id,
                Edge::new(EdgeKind::Repurposed, 1.0, self.round_idx),
            );
        }
        // The pathogen-side influence edge is also pushed here so the
        // totals are complete. (The pathogen records its own obs in
        // `step()` so it can do similarity lookups; we mirror the
        // influence here for symmetry / telemetry consumers.)
        let pathogen_obs = self.sandbox.observe(report.genome.inner());
        self.influence.push(influence_from(&pathogen_obs, AgentRole::Pathogen, self.round_idx));

        self.round_idx += 1;
        Some(round)
    }

    /// Run the match to completion and return a summary.
    pub fn run(mut self) -> (MatchSummary, TelemetryLog) {
        let (summary, log) = self.run_in_place();
        (summary, log)
    }

    /// Run the match to completion, leaving the `Match` (and its
    /// memory + influence stores) intact so callers can inspect the
    /// final state. Returns the same `(MatchSummary, TelemetryLog)` as
    /// [`Match::run`].
    pub fn run_in_place(&mut self) -> (MatchSummary, TelemetryLog) {
        let mut rounds_detail = Vec::new();
        while let Some(s) = self.step() {
            rounds_detail.push(s);
        }
        let rounds = rounds_detail.len() as u32;
        let avg_pathogen = if rounds == 0 {
            0.0
        } else {
            rounds_detail.iter().map(|r| r.pathogen_fitness).sum::<f64>() / rounds as f64
        };
        let avg_defender = if rounds == 0 {
            0.0
        } else {
            rounds_detail.iter().map(|r| r.defender_fitness).sum::<f64>() / rounds as f64
        };
        let summary = MatchSummary {
            match_id: self.match_id,
            rounds,
            tools_minted: self.tools_minted,
            avg_pathogen_fitness: avg_pathogen,
            avg_defender_fitness: avg_defender,
            evasions: self.evasions,
            quarantines: self.quarantines,
            rounds_detail,
        };
        // Final event.
        self.log.push(Event {
            step: rounds as u64,
            body: EventKind::MatchEnded {
                match_id: self.match_id,
                summary: format!(
                    "rounds={rounds} tools={} ev={} q={}",
                    summary.tools_minted, summary.evasions, summary.quarantines
                ),
            },
        });
        (summary, std::mem::take(&mut self.log))
    }
}
