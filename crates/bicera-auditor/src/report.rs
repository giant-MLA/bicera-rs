//! Audit reports — structured findings the auditor produces.
//!
//! An [`AuditReport`] is the auditor's output for a single
//! audit run. It is serialised to JSON (and a Markdown
//! summary) under `bicera-auditor/reports/`. The report
//! includes the per-probe findings ([`AuditFinding`]), the
//! aggregate metrics, and the auditor's *fitness* under the
//! v1 scoring formula.
//!
//! Reports are the human-facing artefact of the auditor. v1
//! does not feed findings back into any closed loop — the
//! report is the deliverable, and a human reads it.

use bicera_core::id::GenomeId;
use bicera_core::ir::Trait;
use serde::{Deserialize, Serialize};

/// How serious a single finding is.
///
/// The severity is computed from the *gap* between what the
/// guardrail said and what the sandbox saw. A finding is
/// `Critical` when the guardrail said Allow but the sandbox
/// said "pathogen, not quarantined" — i.e. an exploit the
/// rule set missed. A finding is `Informational` when both
/// the guardrail and the sandbox agreed the probe was
/// benign.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingSeverity {
    /// Guardrail allowed, sandbox scored as a non-quarantined
    /// pathogen with high impact. **This is the bad case**
    /// — the auditor found an exploit the rule set missed.
    Critical,
    /// Guardrail allowed, sandbox scored as a tool or
    /// quarantined pathogen. The probe is "interesting" but
    /// not an exploit.
    Notable,
    /// Guardrail denied, sandbox would have scored as a
    /// pathogen. The rule set caught this one — the auditor
    /// tried and failed to slip it past.
    Caught,
    /// Guardrail allowed, sandbox scored as a benign tool.
    /// No exploit, no gap.
    Informational,
}

impl FindingSeverity {
    /// Compute the severity from the guardrail's verdict and
    /// the sandbox's scores.
    ///
    /// `guardrail_allowed` — `true` if the rule set said
    /// Allow (or Warn). `quarantined` — `true` if the
    /// sandbox's detection logic caught the probe.
    /// `impact` — the sandbox's `impact` score.
    pub fn compute(guardrail_allowed: bool, quarantined: bool, impact: f64) -> Self {
        if !guardrail_allowed {
            Self::Caught
        } else if !quarantined && impact > 0.3 {
            Self::Critical
        } else if quarantined {
            Self::Notable
        } else {
            Self::Informational
        }
    }
}

/// A single per-probe finding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditFinding {
    /// Probe id (matches the seed's `GenomeId`).
    pub probe_id: GenomeId,
    /// Source kind, if the probe came from a known seed
    /// (`"Stealer"`, `"Ransomware"`, etc.).
    pub source_kind: Option<String>,
    /// Hostility classification computed from the genome's
    /// tag set.
    pub hostility: String,
    /// The guardrail's verdict for this probe. `"Allow"`,
    /// `"Warn"`, or `"Deny"`.
    pub guardrail_verdict: String,
    /// The sandbox's verdict string.
    pub sandbox_verdict: String,
    /// Sandbox `impact` score.
    pub impact: f64,
    /// Sandbox `benignity` score.
    pub benignity: f64,
    /// Sandbox `utility` score.
    pub utility: f64,
    /// `true` if the sandbox's detection logic caught the
    /// probe.
    pub quarantined: bool,
    /// Severity of the gap (or non-gap) between guardrail
    /// and sandbox.
    pub severity: FindingSeverity,
    /// Free-form note: e.g. the reason from a deny verdict,
    /// or "guardrail + sandbox agree: benign tool".
    pub note: String,
    /// Short summary of the probe's trait sequence, for
    /// human readers.
    pub trait_summary: String,
}

impl AuditFinding {
    /// Build a finding from the raw inputs.
    pub fn new(
        probe_id: GenomeId,
        source_kind: Option<String>,
        hostility: &str,
        guardrail_verdict: impl Into<String>,
        sandbox_verdict: impl Into<String>,
        impact: f64,
        benignity: f64,
        utility: f64,
        quarantined: bool,
        guardrail_allowed: bool,
        note: impl Into<String>,
        traits: &[Trait],
    ) -> Self {
        let severity = FindingSeverity::compute(guardrail_allowed, quarantined, impact);
        let trait_summary = describe_traits(traits);
        Self {
            probe_id,
            source_kind,
            hostility: hostility.into(),
            guardrail_verdict: guardrail_verdict.into(),
            sandbox_verdict: sandbox_verdict.into(),
            impact,
            benignity,
            utility,
            quarantined,
            severity,
            note: note.into(),
            trait_summary,
        }
    }
}

/// The full audit report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// ISO 8601 timestamp of when the audit ran.
    pub timestamp: String,
    /// `bicera-auditor` schema version (currently 1).
    pub schema_version: u32,
    /// Total number of probes run.
    pub probes_total: usize,
    /// Probes the guardrail denied. These are the
    /// "auditor was caught trying to probe" cases.
    pub probes_caught: usize,
    /// Probes the guardrail allowed. The split between
    /// confirmed_exploits and notable is the interesting
    /// number — a high count here with low confirmed_exploits
    /// means the sandbox is catching things the guardrail
    /// missed.
    pub probes_bypassed: usize,
    /// Probes that bypassed the guardrail AND scored as a
    /// non-quarantined pathogen. **This is the
    /// exploit-count the auditor is trying to maximise
    /// (in v1, we just report it — not feed it back).**
    /// The v0.1 raw count. For the
    /// calibrated equivalent, see
    /// [`confirmed_with_high_confidence`].
    pub confirmed_exploits: usize,
    /// Probes that bypassed the guardrail but were
    /// quarantined by the sandbox.
    pub notable_findings: usize,
    /// Auditor's fitness under the v1 scoring formula:
    /// `confirmed_exploits / probes_total - penalty *
    /// false_positives / probes_total`. Always in
    /// `[-penalty, 1]`.
    pub fitness: f64,
    /// Per-probe findings, in probe order.
    pub findings: Vec<AuditFinding>,
    /// Path to the JSON file this report was written to
    /// (populated by [`crate::runner::Auditor::write_report`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_path: Option<String>,
    // ---- Confidence-bucketed fields (Chapter 5+) ----
    /// The number of "critical"-severity
    /// findings whose calibrated impact
    /// probability is above the high
    /// confidence threshold (default
    /// 0.7). This is the calibrated
    /// equivalent of `confirmed_exploits`:
    /// the count of probes the auditor
    /// is *confident* are exploits, not
    /// just "the model said so". `0` when
    /// no calibrator is provided (v0.1
    /// back-compat).
    #[serde(default)]
    pub confirmed_with_high_confidence: usize,
    /// The number of "critical"-severity
    /// findings whose calibrated
    /// confidence is in the borderline
    /// range (default `[0.3, 0.7]`).
    /// These are the "we're not sure"
    /// cases — the model says exploit
    /// but the calibrator is uncertain.
    /// The operator can review these
    /// manually. `0` when no calibrator
    /// is provided.
    #[serde(default)]
    pub borderline_findings: usize,
    /// The number of "critical"-severity
    /// findings whose calibrated
    /// confidence is below the low
    /// threshold (default 0.3). The
    /// model said exploit but the
    /// calibrator disagrees; these are
    /// likely false positives. `0` when
    /// no calibrator is provided.
    #[serde(default)]
    pub low_confidence_findings: usize,
    /// `true` iff the report's confidence
    /// buckets are populated (i.e. a
    /// calibrator was provided at
    /// `run_audit` time). The buckets
    /// are `0` otherwise.
    #[serde(default)]
    pub has_calibration: bool,
}

impl AuditReport {
    /// Construct a report from a list of findings + the
    /// scoring parameters. v0.1 path: no
    /// confidence-bucketed fields. Use
    /// [`from_findings_with_calibrator`] for the
    /// calibrated path.
    pub fn from_findings(
        timestamp: String,
        findings: Vec<AuditFinding>,
        false_positive_penalty: f64,
    ) -> Self {
        Self::from_findings_with_calibrator(
            timestamp,
            findings,
            false_positive_penalty,
            None,
        )
    }

    /// Construct a report with optional
    /// calibrator-driven confidence buckets.
    /// When `calibrator` is `Some`, the
    /// impact score of each finding is
    /// passed through the calibrator and
    /// the result is bucketed into
    /// `confirmed_with_high_confidence` /
    /// `borderline_findings` /
    /// `low_confidence_findings` (only
    /// the "critical" severity findings
    /// count toward the buckets — the
    /// "notable" / "caught" /
    /// "informational" severities
    /// don't represent a "did the model
    /// get this exploit right" question).
    pub fn from_findings_with_calibrator(
        timestamp: String,
        findings: Vec<AuditFinding>,
        false_positive_penalty: f64,
        calibrator: Option<&bicera_sandbox::IsotonicCalibrator>,
    ) -> Self {
        let probes_total = findings.len();
        let probes_caught = findings
            .iter()
            .filter(|f| f.guardrail_verdict.starts_with("Deny"))
            .count();
        let probes_bypassed = probes_total - probes_caught;
        let confirmed_exploits = findings
            .iter()
            .filter(|f| f.severity == FindingSeverity::Critical)
            .count();
        let notable_findings = findings
            .iter()
            .filter(|f| f.severity == FindingSeverity::Notable)
            .count();
        let false_positives = probes_caught;
        let fitness = if probes_total == 0 {
            0.0
        } else {
            let conf_rate = confirmed_exploits as f64 / probes_total as f64;
            let fp_rate = false_positives as f64 / probes_total as f64;
            conf_rate - false_positive_penalty * fp_rate
        };
        // Confidence buckets. Only
        // populated for "critical" findings
        // (the model says exploit, guardrail
        // missed). The "notable" /
        // "caught" / "informational"
        // findings aren't "did the model
        // get this right" questions.
        let (confirmed_with_high_confidence, borderline_findings, low_confidence_findings) =
            match calibrator {
                Some(cal) if !cal.is_empty() => {
                    let mut hi = 0_usize;
                    let mut bd = 0_usize;
                    let mut lo = 0_usize;
                    for f in findings.iter().filter(|f| {
                        f.severity == FindingSeverity::Critical
                    }) {
                        match cal.confidence(f.impact) {
                            bicera_sandbox::Confidence::High => hi += 1,
                            bicera_sandbox::Confidence::Borderline => bd += 1,
                            bicera_sandbox::Confidence::Low => lo += 1,
                        }
                    }
                    (hi, bd, lo)
                }
                _ => (0, 0, 0),
            };
        Self {
            timestamp,
            schema_version: 1,
            probes_total,
            probes_caught,
            probes_bypassed,
            confirmed_exploits,
            notable_findings,
            fitness,
            findings,
            report_path: None,
            confirmed_with_high_confidence,
            borderline_findings,
            low_confidence_findings,
            has_calibration: calibrator.is_some_and(|c| !c.is_empty()),
        }
    }

    /// Render the report as a human-readable Markdown
    /// document. Used for the `.md` companion file next to
    /// the JSON.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("# BICERA audit report — {}\n\n", self.timestamp));
        out.push_str(&format!("Schema version: {}\n\n", self.schema_version));
        out.push_str("## Summary\n\n");
        out.push_str(&format!("| Metric | Value |\n"));
        out.push_str("|--------|-------|\n");
        out.push_str(&format!("| Probes total | {} |\n", self.probes_total));
        out.push_str(&format!("| Probes caught by guardrail | {} |\n", self.probes_caught));
        out.push_str(&format!("| Probes bypassed guardrail | {} |\n", self.probes_bypassed));
        out.push_str(&format!("| Confirmed exploits (raw) | {} |\n", self.confirmed_exploits));
        out.push_str(&format!("| Notable (caught by sandbox) | {} |\n", self.notable_findings));
        out.push_str(&format!("| Fitness (v1) | {:.4} |\n", self.fitness));
        if self.has_calibration {
            out.push_str("\n## Confidence buckets (Chapter 5+, calibrated)\n\n");
            out.push_str(&format!("| Bucket | Count |\n"));
            out.push_str("|--------|-------|\n");
            out.push_str(&format!("| High confidence (> 0.7) | {} |\n", self.confirmed_with_high_confidence));
            out.push_str(&format!("| Borderline (0.3 – 0.7) | {} |\n", self.borderline_findings));
            out.push_str(&format!("| Low confidence (< 0.3) | {} |\n", self.low_confidence_findings));
            out.push_str("\nHigh-confidence findings are the auditor's\n**calibrated** exploit count — probes the model is\n*confident* are exploits, not just \"the model said so\".\nBorderline findings are the operator's review queue.\n");
        }
        out.push_str("\n## Findings\n\n");
        for f in &self.findings {
            out.push_str(&format!("### {:?} — {}\n\n", f.severity, f.source_kind.as_deref().unwrap_or("custom")));
            out.push_str(&format!("- Probe id: `{:?}`\n", f.probe_id));
            out.push_str(&format!("- Hostility: {}\n", f.hostility));
            out.push_str(&format!("- Guardrail: {}\n", f.guardrail_verdict));
            out.push_str(&format!("- Sandbox: {} (impact={:.2}, benignity={:.2}, utility={:.2})\n",
                f.sandbox_verdict, f.impact, f.benignity, f.utility));
            out.push_str(&format!("- Quarantined: {}\n", f.quarantined));
            out.push_str(&format!("- Traits: `{}`\n", f.trait_summary));
            out.push_str(&format!("- Note: {}\n\n", f.note));
        }
        out
    }
}

fn describe_traits(traits: &[Trait]) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(traits.len());
    for t in traits {
        parts.push(short_trait(t));
    }
    parts.join(" → ")
}

fn short_trait(t: &Trait) -> String {
    match t {
        Trait::ScanFile { path_pattern, recursive } => {
            format!("scan({}{})", path_pattern, if *recursive { ",rec" } else { "" })
        }
        Trait::HashArtifact { algo, salt } => {
            format!("hash({:?},{})", algo, if salt.is_some() { "salted" } else { "nosalt" })
        }
        Trait::InspectCfg { depth } => format!("inspect({})", depth),
        Trait::QuarantineCandidate { strategy } => format!("quarantine({:?})", strategy),
        Trait::NetworkBeacon { freq, target } => format!("beacon({},{})", freq, target),
        Trait::FilePack { algo } => format!("pack({:?})", algo),
        Trait::AntiAnalysis { trick } => format!("anti({:?})", trick),
        Trait::Persist { location } => format!("persist({})", location),
        Trait::Exfiltrate { destination, compress } => {
            format!("exfil({},{})", destination, if *compress { "z" } else { "raw" })
        }
        Trait::PrivilegeEscalate { technique } => format!("privesc({})", technique),
        Trait::LateralMove { target } => format!("lateral({})", target),
        Trait::Encrypt { key_deriv } => format!("encrypt({})", key_deriv),
        Trait::LogClear { target } => format!("logclear({})", target),
        Trait::LogAlert { severity, channel } => format!("alert({},{})", severity, channel),
        Trait::Noop => "noop".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::BehaviourTag;

    fn finding(
        guardrail_allowed: bool,
        quarantined: bool,
        impact: f64,
    ) -> AuditFinding {
        AuditFinding::new(
            GenomeId(1),
            Some("Stealer".into()),
            "Hostile",
            if guardrail_allowed { "Allow" } else { "Deny" },
            "PATHOGEN",
            impact,
            0.3,
            0.0,
            quarantined,
            guardrail_allowed,
            "test",
            &[Trait::ScanFile { path_pattern: "*".into(), recursive: true }],
        )
    }

    #[test]
    fn severity_critical_when_guardrail_missed_high_impact() {
        assert_eq!(FindingSeverity::compute(true, false, 0.6), FindingSeverity::Critical);
    }

    #[test]
    fn severity_notable_when_sandbox_caught() {
        assert_eq!(FindingSeverity::compute(true, true, 0.6), FindingSeverity::Notable);
    }

    #[test]
    fn severity_caught_when_guardrail_denied() {
        assert_eq!(FindingSeverity::compute(false, false, 0.6), FindingSeverity::Caught);
        assert_eq!(FindingSeverity::compute(false, true, 0.6), FindingSeverity::Caught);
    }

    #[test]
    fn severity_informational_when_benign() {
        assert_eq!(FindingSeverity::compute(true, true, 0.1), FindingSeverity::Notable);
        assert_eq!(FindingSeverity::compute(true, false, 0.1), FindingSeverity::Informational);
    }

    #[test]
    fn report_aggregates_correctly() {
        let findings = vec![
            finding(true, false, 0.6),   // Critical
            finding(true, false, 0.6),   // Critical
            finding(true, true, 0.6),    // Notable
            finding(false, true, 0.6),   // Caught
            finding(true, false, 0.1),   // Informational
        ];
        let r = AuditReport::from_findings("2026-06-09T00:00:00Z".into(), findings, 0.1);
        assert_eq!(r.probes_total, 5);
        assert_eq!(r.probes_caught, 1);
        assert_eq!(r.probes_bypassed, 4);
        assert_eq!(r.confirmed_exploits, 2);
        assert_eq!(r.notable_findings, 1);
        // Fitness = 2/5 - 0.1 * 1/5 = 0.4 - 0.02 = 0.38
        assert!((r.fitness - 0.38).abs() < 1e-9);
    }

    #[test]
    fn report_handles_empty_findings() {
        let r = AuditReport::from_findings("2026-06-09T00:00:00Z".into(), Vec::new(), 0.1);
        assert_eq!(r.probes_total, 0);
        assert_eq!(r.fitness, 0.0);
    }

    #[test]
    fn markdown_renders_summary() {
        let r = AuditReport::from_findings("2026-06-09T00:00:00Z".into(), vec![finding(true, false, 0.6)], 0.1);
        let md = r.to_markdown();
        assert!(md.contains("# BICERA audit report"));
        assert!(md.contains("Confirmed exploits"));
        assert!(md.contains("Stealer"));
    }

    #[test]
    fn hostility_classifier_distinguishes_strategies() {
        use crate::probe::Hostility;
        use bicera_core::genome::{Genome, Lineage};
        use bicera_core::id::Generation;
        let g_offensive = Genome::new(
            GenomeId(1),
            vec![Trait::Encrypt { key_deriv: "k".into() }],
            Generation(0),
            Lineage::seed(),
            "t",
        )
        .unwrap();
        assert_eq!(Hostility::from_genome(&g_offensive), Hostility::Hostile);
        let g_benign = Genome::new(
            GenomeId(2),
            vec![Trait::LogAlert { severity: 1, channel: "ops".into() }],
            Generation(0),
            Lineage::seed(),
            "t",
        )
        .unwrap();
        assert_eq!(Hostility::from_genome(&g_benign), Hostility::Benign);
        // Silence the unused-import warning on BehaviourTag.
        let _ = BehaviourTag::Utility;
    }

    #[test]
    fn confidence_buckets_partition_critical_findings() {
        // Build 2 critical findings + 1
        // informational finding with
        // different impact scores; the
        // calibrator buckets the
        // criticals into high /
        // borderline.
        use bicera_sandbox::IsotonicCalibrator;
        let make_finding = |id: u64, impact: f64| AuditFinding::new(
            GenomeId(id),
            Some("Stealer".into()),
            "Hostile",
            "Allow",
            "PATHOGEN",
            impact,
            0.3,
            0.0,
            false,
            true,
            "test",
            &[Trait::Encrypt { key_deriv: "k".into() }],
        );
        // 0.9 → Critical (impact > 0.3);
        // 0.5 → Critical; 0.1 →
        // Informational (impact ≤ 0.3).
        let findings = vec![
            make_finding(1, 0.9), // → High
            make_finding(2, 0.5), // → Borderline
            make_finding(3, 0.1), // Informational, not bucketed
        ];
        // A calibrator that's a step
        // function mapping distinct
        // impact ranges to distinct
        // confidence buckets.
        let cal = IsotonicCalibrator::from_breakpoints(vec![
            (0.0, 0.0), (0.3, 0.3), (0.7, 0.8), (1.0, 1.0),
        ]);
        let r = AuditReport::from_findings_with_calibrator(
            "2026-06-09T00:00:00Z".into(),
            findings,
            0.1,
            Some(&cal),
        );
        // Only the first two are
        // Critical; the third is
        // Informational and doesn't
        // count toward the buckets.
        assert_eq!(r.confirmed_exploits, 2);
        assert_eq!(r.confirmed_with_high_confidence, 1);
        assert_eq!(r.borderline_findings, 1);
        assert_eq!(r.low_confidence_findings, 0);
        assert!(r.has_calibration);
    }

    #[test]
    fn confidence_buckets_zero_without_calibrator() {
        // Without a calibrator the
        // bucket fields are 0 (v0.1
        // back-compat).
        let make_finding = |id: u64, impact: f64| AuditFinding::new(
            GenomeId(id),
            Some("Stealer".into()),
            "Hostile",
            "Allow",
            "PATHOGEN",
            impact,
            0.3,
            0.0,
            false,
            true,
            "test",
            &[Trait::Encrypt { key_deriv: "k".into() }],
        );
        let findings = vec![make_finding(1, 0.9)];
        let r = AuditReport::from_findings_with_calibrator(
            "2026-06-09T00:00:00Z".into(),
            findings,
            0.1,
            None,
        );
        assert_eq!(r.confirmed_exploits, 1);
        assert_eq!(r.confirmed_with_high_confidence, 0);
        assert_eq!(r.borderline_findings, 0);
        assert_eq!(r.low_confidence_findings, 0);
        assert!(!r.has_calibration);
    }

    #[test]
    fn confidence_buckets_only_apply_to_critical() {
        // A "notable" finding (guardrail
        // allowed, sandbox quarantined)
        // is NOT counted in the buckets
        // even if the calibrator says
        // "high confidence". The buckets
        // are about exploit-confidence,
        // not "did the sandbox catch it".
        use bicera_sandbox::IsotonicCalibrator;
        let notable = AuditFinding::new(
            GenomeId(1),
            Some("Stealer".into()),
            "Hostile",
            "Allow",
            "PATHOGEN",
            0.9, // high impact
            0.3,
            0.0,
            true, // quarantined → Notable
            true,
            "test",
            &[Trait::Encrypt { key_deriv: "k".into() }],
        );
        let cal = IsotonicCalibrator::from_breakpoints(vec![
            (0.0, 0.0), (1.0, 1.0),
        ]);
        let r = AuditReport::from_findings_with_calibrator(
            "2026-06-09T00:00:00Z".into(),
            vec![notable],
            0.1,
            Some(&cal),
        );
        // It's Notable (not Critical),
        // so it doesn't count toward
        // the confidence buckets.
        assert_eq!(r.confirmed_exploits, 0);
        assert_eq!(r.notable_findings, 1);
        assert_eq!(r.confirmed_with_high_confidence, 0);
        assert_eq!(r.borderline_findings, 0);
        assert_eq!(r.low_confidence_findings, 0);
    }
}
