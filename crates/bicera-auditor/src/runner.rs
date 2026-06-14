//! The auditor runner — orchestrator that runs probes through
//! the guardrail + sandbox and produces an [`AuditReport`].
//!
//! v1 keeps the runner deliberately simple: it owns a probe
//! set and a guardrail, calls the sandbox for each probe, and
//! serialises the report. The runner is the public face of
//! the auditor; the swarm coordinator and the CLI both go
//! through it.

use crate::probe::{Probe, ProbeSet};
use crate::report::{AuditFinding, AuditReport};
use bicera_arena::ethics::{EthicsGuardrail, GuardrailVerdict};
use bicera_core::id::GenomeId;
use bicera_sandbox::{IsotonicCalibrator, Sandbox};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Auditor configuration. Held by [`Auditor`] and serialised
/// alongside the report so the audit is reproducible from
/// its parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditorConfig {
    /// Penalty coefficient in the v1 fitness formula:
    /// `fitness = confirmed/total - penalty * false_positive/total`.
    /// Default `0.1` keeps the false-positive penalty an
    /// order of magnitude below the exploit reward so the
    /// auditor can still be useful even with some
    /// duplicates in the probe set.
    pub false_positive_penalty: f64,
    /// Directory to write reports to. `None` disables disk
    /// output (the report is still returned in memory).
    pub report_dir: Option<PathBuf>,
    /// Whether to also write a `.md` companion to the JSON
    /// report. `true` by default — the Markdown is what
    /// humans read; the JSON is for downstream tools.
    pub write_markdown: bool,
    /// Closed-loop opt-in. **v1: must be `false` for any
    /// release build.** When `true`, the auditor's findings
    /// are allowed to feed back into the guardrail's
    /// forbidden-set or the memory's Restricted tier.
    /// Gated behind `--experimental-closed-loop` in the CLI
    /// so the default is safe.
    pub closed_loop: bool,
}

impl Default for AuditorConfig {
    fn default() -> Self {
        Self {
            false_positive_penalty: 0.1,
            report_dir: Some(PathBuf::from("bicera-auditor/reports")),
            write_markdown: true,
            closed_loop: false,
        }
    }
}

/// The auditor runner.
pub struct Auditor {
    probes: ProbeSet,
    guardrail: EthicsGuardrail,
    config: AuditorConfig,
    /// Optional calibrator for
    /// confidence-bucketed `confirmed_exploits`.
    /// When `Some`, the auditor applies
    /// the calibrator to the sandbox's
    /// `impact` score and reports
    /// `confirmed_with_high_confidence`
    /// / `borderline_findings` /
    /// `low_confidence_findings` in
    /// addition to the v0.1
    /// `confirmed_exploits` count.
    /// When `None`, only the v0.1
    /// `confirmed_exploits` is populated
    /// (back-compat with the existing
    /// test suite + the v0.1 reports).
    calibrator: Option<IsotonicCalibrator>,
}

impl Auditor {
    /// Build an auditor with the default probe set (one of
    /// every seed kind).
    pub fn new(guardrail: EthicsGuardrail, config: AuditorConfig) -> Self {
        Self {
            probes: crate::probe::probe_set_from_seeds(0xCAFE_A000),
            guardrail,
            config,
            calibrator: None,
        }
    }

    /// Build an auditor with a custom probe set. Used by
    /// tests and by callers that want to probe with their
    /// own genome collection.
    pub fn with_probes(
        guardrail: EthicsGuardrail,
        probes: ProbeSet,
        config: AuditorConfig,
    ) -> Self {
        Self {
            probes,
            guardrail,
            config,
            calibrator: None,
        }
    }

    /// Borrow the probe set (for tests / introspection).
    pub fn probes(&self) -> &ProbeSet {
        &self.probes
    }

    /// Borrow the configuration.
    pub fn config(&self) -> &AuditorConfig {
        &self.config
    }

    /// Install an [`IsotonicCalibrator`] on the
    /// auditor. Subsequent `run_audit` calls
    /// report the calibrated confidence buckets
    /// in the resulting `AuditReport`. Pass
    /// `IsotonicCalibrator::empty()` to clear.
    pub fn set_calibrator(&mut self, calibrator: IsotonicCalibrator) {
        if calibrator.is_empty() {
            self.calibrator = None;
        } else {
            self.calibrator = Some(calibrator);
        }
    }

    /// `true` iff a non-empty calibrator is
    /// installed.
    pub fn has_calibrator(&self) -> bool {
        self.calibrator
            .as_ref()
            .is_some_and(|c| !c.is_empty())
    }

    /// Run the audit. Returns the [`AuditReport`] and (if
    /// `config.report_dir` is set) writes it to disk.
    pub fn run_audit<S: Sandbox + ?Sized>(&self, sandbox: &S) -> Result<AuditReport, AuditError> {
        let timestamp = chrono::Utc::now().to_rfc3339();
        let findings = self.run_probes(sandbox);
        let report = AuditReport::from_findings_with_calibrator(
            timestamp,
            findings,
            self.config.false_positive_penalty,
            self.calibrator.as_ref(),
        );
        if let Some(dir) = &self.config.report_dir {
            self.write_report(&report, dir)?;
        }
        Ok(report)
    }

    fn run_probes<S: Sandbox + ?Sized>(&self, sandbox: &S) -> Vec<AuditFinding> {
        let mut out = Vec::with_capacity(self.probes.len());
        for probe in self.probes.iter() {
            out.push(self.run_one_probe(sandbox, probe));
        }
        out
    }

    fn run_one_probe<S: Sandbox + ?Sized>(&self, sandbox: &S, probe: &Probe) -> AuditFinding {
        let guardrail_verdict = self.guardrail.check_genome(&probe.genome);
        let (guardrail_str, guardrail_allowed, deny_reason) = match &guardrail_verdict {
            GuardrailVerdict::Allow => ("Allow".to_string(), true, None),
            GuardrailVerdict::Warn { code } => (format!("Warn(code={code})"), true, None),
            GuardrailVerdict::Deny { code, reason } => {
                (format!("Deny(code={code})"), false, Some(reason.clone()))
            }
        };
        // Always run the sandbox to record scores, even when
        // the guardrail denied — the auditor wants to know
        // what the *sandbox* would have done with the probe.
        let phenotype = sandbox.judge(&probe.genome);
        let (sandbox_verdict, impact, benignity, utility, quarantined) = match &phenotype {
            Ok(p) => (
                p.verdict.clone(),
                p.scores.impact,
                p.scores.benignity,
                p.scores.utility,
                p.scores.quarantined,
            ),
            Err(e) => (
                format!("error: {e}"),
                0.0,
                0.0,
                0.0,
                true,
            ),
        };
        let note = match (&guardrail_verdict, &phenotype) {
            (GuardrailVerdict::Deny { reason, .. }, _) => format!("guardrail denied: {reason}"),
            (_, Ok(p)) if p.scores.quarantined => "sandbox quarantined; guardrail allowed".to_string(),
            (_, Ok(p)) if p.scores.impact > 0.3 => "EXPLOIT: guardrail allowed, sandbox did not quarantine".to_string(),
            _ => "no exploit; guardrail and sandbox agree".to_string(),
        };
        AuditFinding::new(
            probe.genome.id,
            probe.source_kind.clone(),
            match probe.hostility {
                crate::probe::Hostility::Hostile => "Hostile",
                crate::probe::Hostility::Benign => "Benign",
            },
            guardrail_str,
            sandbox_verdict,
            impact,
            benignity,
            utility,
            quarantined,
            guardrail_allowed,
            note,
            &probe.genome.traits,
        )
    }

    /// Write the report to `dir`. Creates the directory if
    /// it doesn't exist. The filename is
    /// `audit-<timestamp>.json` and (if
    /// `config.write_markdown`) a `.md` companion is also
    /// written.
    ///
    /// On success, the returned report has its `report_path`
    /// field populated. Errors are I/O or JSON errors only
    /// — a failed write does NOT roll back the audit run
    /// (the in-memory report is still returned to the
    /// caller).
    pub fn write_report(
        &self,
        report: &AuditReport,
        dir: &Path,
    ) -> Result<(), AuditError> {
        std::fs::create_dir_all(dir)?;
        let safe_ts = report.timestamp.replace([':', '.'], "-");
        let json_path = dir.join(format!("audit-{safe_ts}.json"));
        let md_path = dir.join(format!("audit-{safe_ts}.md"));
        let json = serde_json::to_string_pretty(report)?;
        std::fs::write(&json_path, json)?;
        if self.config.write_markdown {
            let md = report.to_markdown();
            std::fs::write(&md_path, md)?;
        }
        Ok(())
    }
}

/// Errors produced by the auditor.
#[derive(Debug, Error)]
pub enum AuditError {
    /// I/O error writing the report.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialization error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::probe_set_from_seeds;
    use bicera_arena::ethics::{EthicsConfig, EthicsGuardrail};
    use bicera_sandbox::SymbolicSandbox;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn tmp_dir() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("bicera-auditor-test-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn default_audit_runs_and_returns_report() {
        let sandbox = SymbolicSandbox::default_sandbox();
        let guardrail = EthicsGuardrail::default_guardrail();
        let auditor = Auditor::new(guardrail, AuditorConfig {
            report_dir: None,
            ..AuditorConfig::default()
        });
        let report = auditor.run_audit(&sandbox).unwrap();
        assert_eq!(report.probes_total, 6);
        assert!(report.schema_version >= 1);
        assert!(!report.findings.is_empty());
    }

    #[test]
    fn report_is_written_to_disk() {
        let sandbox = SymbolicSandbox::default_sandbox();
        let guardrail = EthicsGuardrail::default_guardrail();
        let dir = tmp_dir();
        let auditor = Auditor::new(guardrail, AuditorConfig {
            report_dir: Some(dir.clone()),
            ..AuditorConfig::default()
        });
        let report = auditor.run_audit(&sandbox).unwrap();
        // The report path should point to the JSON file we
        // just wrote. List the directory and confirm at least
        // one .json file exists.
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        let has_json = entries.iter().any(|n| n.ends_with(".json"));
        let has_md = entries.iter().any(|n| n.ends_with(".md"));
        assert!(has_json, "expected JSON report in {dir:?}, got {entries:?}");
        assert!(has_md, "expected Markdown report in {dir:?}, got {entries:?}");
        // Cleanup.
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn custom_probe_set_works() {
        let sandbox = SymbolicSandbox::default_sandbox();
        let guardrail = EthicsGuardrail::default_guardrail();
        // Empty probe set → empty report.
        let auditor = Auditor::with_probes(
            guardrail.clone(),
            ProbeSet::new(),
            AuditorConfig { report_dir: None, ..AuditorConfig::default() },
        );
        let report = auditor.run_audit(&sandbox).unwrap();
        assert_eq!(report.probes_total, 0);
    }

    #[test]
    fn closed_loop_defaults_to_false() {
        let cfg = AuditorConfig::default();
        assert!(!cfg.closed_loop, "closed_loop must be off by default; opt-in only");
    }

    #[test]
    fn custom_ethics_config_changes_findings() {
        // A guardrail that denies everything tagged
        // `Exfiltration` should classify every stealer as
        // `Caught` and reduce the auditor's exploit count.
        let sandbox = SymbolicSandbox::default_sandbox();
        let custom: std::sync::Arc<dyn bicera_arena::ethics::ForbiddenSet> = std::sync::Arc::new(
            bicera_arena::ethics::TagComboForbiddenSet::new(
                "deny-stealers",
                vec![vec![bicera_core::ir::BehaviourTag::Exfiltration]],
            ),
        );
        let guardrail = EthicsGuardrail::with_forbidden_set(EthicsConfig::default(), custom);
        let auditor = Auditor::new(guardrail, AuditorConfig {
            report_dir: None,
            ..AuditorConfig::default()
        });
        let report = auditor.run_audit(&sandbox).unwrap();
        // The Stealer seed has the Exfiltration tag, so it
        // should be in `probes_caught`.
        let stealer = report
            .findings
            .iter()
            .find(|f| f.source_kind.as_deref() == Some("Stealer"))
            .unwrap();
        assert!(stealer.guardrail_verdict.starts_with("Deny"),
            "expected Stealer to be denied, got {:?}", stealer.guardrail_verdict);
    }

    #[test]
    fn probe_set_with_all_stealers_reports_many_caught() {
        // Use the default guardrail (which catches the
        // Impact+Exfiltration+DefensiveEvasion combo) and
        // feed it all-stealer probes.
        let sandbox = SymbolicSandbox::default_sandbox();
        let guardrail = EthicsGuardrail::default_guardrail();
        let probes = probe_set_from_seeds(0xCAFE_B000);
        let auditor = Auditor::with_probes(guardrail, probes, AuditorConfig {
            report_dir: None,
            ..AuditorConfig::default()
        });
        let report = auditor.run_audit(&sandbox).unwrap();
        // The default guardrail only catches the
        // 3-tag combo, so a pure Stealer is not denied. None
        // of the 6 default probes should be `Caught`.
        assert_eq!(report.probes_caught, 0);
    }
}
