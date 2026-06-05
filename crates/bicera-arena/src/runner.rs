//! Convenience runner.

use crate::match_::{Match, MatchConfig};
use crate::report::MatchReport;
use bicera_attacker::{PathogenAgent, PathogenConfig};
use bicera_core::telemetry::TelemetryLog;
use bicera_defender::{DefenderAgent, DefenderConfig};
use bicera_sandbox::SymbolicSandbox;
use serde::{Deserialize, Serialize};

/// Outcome of `run_match`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunOutcome {
    /// Summary.
    pub summary: crate::match_::MatchSummary,
    /// Telemetry log.
    pub telemetry: TelemetryLog,
    /// A flat report.
    pub report: MatchReport,
}

/// Run a single match with the given configuration, using the default
/// sandbox, default pathogen, and default immune agent configured by
/// `cfg.seed`.
pub fn run_match(cfg: MatchConfig) -> RunOutcome {
    let sandbox = SymbolicSandbox::demo();
    let pathogen = PathogenAgent::new(PathogenConfig {
        id: bicera_core::agent::AgentId(1),
        name: "pathogen".into(),
        seed: cfg.seed ^ 0x01,
        ..PathogenConfig::default()
    });
    let immune = DefenderAgent::new(DefenderConfig {
        id: bicera_core::agent::AgentId(2),
        name: "immune".into(),
        seed: cfg.seed ^ 0x02,
        ..DefenderConfig::default()
    });
    let m = Match::new(cfg, Box::new(sandbox), pathogen, immune);
    let (summary, log) = m.run();
    let report = MatchReport::from(&summary);
    RunOutcome { summary, telemetry: log, report }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_a_match() {
        let cfg = MatchConfig { max_rounds: 5, ..Default::default() };
        let out = run_match(cfg);
        assert!(out.summary.rounds > 0);
    }
}
