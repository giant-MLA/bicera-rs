//! Tool classification — the mapping from a symbolic
//! [`Tool`](bicera_core::Tool) to one or more concrete
//! [`ToolFormat`](crate::ToolFormat)s.
//!
//! ## Two-stage classification
//!
//! 1. **Defensive gate** (`is_defensive`) — refuse to
//!    render a tool whose genome carries the *offensive*
//!    tags. The defender is supposed to strip the
//!    malicious traits before this point; if the genome
//!    still carries `Impact`, `Exfiltration`, etc., the
//!    tool is not a tool. The gate matches the same
//!    forbidden-tag set the [`bicera_arena::EthicsGuardrail`]
//!    uses at genome admission — a single source of
//!    truth.
//!
//! 2. **Format picker** (`classify`) — inspect the
//!    remaining traits + the `intended_use.purpose` and
//!    return the formats that make sense. A `LogAlert`
//!    trait is a Sigma rule + a bash script (the alert
//!    emitter). A `QuarantineCandidate` trait is a bash
//!    script + a Sysmon fragment. A `ScanFile` trait is
//!    a YARA rule + a Sigma rule. The picker returns a
//!    ranked list; the emitter renders the top-N (or
//!    all, in v1).

use bicera_core::genome::Genome;
use bicera_core::ir::{BehaviourTag, Trait};
use bicera_core::tool::Tool;
use crate::ToolFormat;

/// Tags that, if present in a genome, mean the genome
/// is offensive and should not be rendered. Mirrors the
/// default `ForbiddenSet` in `bicera_arena::ethics`.
const FORBIDDEN_FOR_RENDER: &[BehaviourTag] = &[
    BehaviourTag::Exfiltration,
    BehaviourTag::Impact,
    BehaviourTag::Persistence,
    BehaviourTag::PrivilegeEscalation,
    BehaviourTag::LateralMovement,
    BehaviourTag::CommandAndControl,
    // `DefensiveEvasion` (AntiAnalysis + LogClear) is a
    // grey area: log-clearing is *defensive* for a
    // defender, but it's also a hallmark of offensive
    // toolkits. We refuse to render tools whose
    // genome includes `LogClear` — the detection rule
    // for log-clearing is a *Sigma* rule that fires
    // when the defender sees a LogClear, and the
    // template would be a false-positive generator.
    BehaviourTag::DefensiveEvasion,
];

/// `true` iff the genome is *defensive enough* to be
/// rendered. A genome with no offensive tags is a tool;
/// one with `Impact` / `Exfiltration` / etc. is a
/// pathogen and the emitter refuses to render it (see
/// `Emitter::emit` for the actual refusal path).
pub fn is_defensive(genome: &Genome) -> bool {
    let tags: Vec<BehaviourTag> = genome.tags().into_iter().collect();
    !FORBIDDEN_FOR_RENDER.iter().any(|t| tags.contains(t))
}

/// Classify a tool's genome + intended-use into a ranked
/// list of [`ToolFormat`]s. The list is ordered: the
/// first entry is the *primary* format for the tool's
/// stated purpose; subsequent entries are useful
/// supplements.
///
/// The classification is deterministic and pure — same
/// input, same output. v2 work: replace the hand-coded
/// rules with a learned model (Phase 2).
pub fn classify(tool: &Tool) -> Vec<ToolFormat> {
    if !is_defensive(&tool.genome) {
        // Defensive gate: no formats. The emitter
        // records an empty emission and a provenance
        // note; the manifest filters empty emissions.
        return Vec::new();
    }

    // 1. Honour an explicit intended-use prefix when
    //    present. The defender writes things like
    //    "yara:file_packer" or "sigma:ids_rule" to
    //    nudge the classifier.
    let purpose = tool.intended_use.purpose.to_ascii_lowercase();
    let mut out: Vec<ToolFormat> = Vec::new();
    if let Some(rest) = purpose.strip_prefix("yara:") {
        push_unique(&mut out, ToolFormat::Yara);
        // The "yara:..." prefix signals "YARA is
        // primary"; pick the natural companion.
        let _ = rest;
        push_unique(&mut out, ToolFormat::Sigma);
    } else if let Some(rest) = purpose.strip_prefix("sigma:") {
        push_unique(&mut out, ToolFormat::Sigma);
        let _ = rest;
        push_unique(&mut out, ToolFormat::Yara);
    } else if let Some(rest) = purpose.strip_prefix("sysmon:") {
        push_unique(&mut out, ToolFormat::Sysmon);
        let _ = rest;
        push_unique(&mut out, ToolFormat::Sigma);
    } else if let Some(rest) = purpose.strip_prefix("bash:") {
        push_unique(&mut out, ToolFormat::Bash);
        let _ = rest;
        push_unique(&mut out, ToolFormat::Sigma);
    }

    // 2. Trait-driven ranking. The defensive traits
    //    vote for the formats that make sense for
    //    them.
    for t in &tool.genome.traits {
        vote(t, &mut out);
    }

    // 3. Keyword-based ranking on the intended-use
    //    string (defensive gate has already filtered
    //    the offensive ones).
    if purpose.contains("alert") || purpose.contains("ids") {
        push_unique(&mut out, ToolFormat::Sigma);
        push_unique(&mut out, ToolFormat::Bash);
    }
    if purpose.contains("quarantine") || purpose.contains("response") || purpose.contains("ir") {
        push_unique(&mut out, ToolFormat::Bash);
        push_unique(&mut out, ToolFormat::Sysmon);
    }
    if purpose.contains("scan") || purpose.contains("detector") {
        push_unique(&mut out, ToolFormat::Yara);
        push_unique(&mut out, ToolFormat::Sigma);
    }
    if purpose.contains("audit") || purpose.contains("inspect") {
        push_unique(&mut out, ToolFormat::Bash);
    }

    // 4. Always include the format that the genome
    //    votes strongest for, even if it wasn't in
    //    the prefix. (Already covered by the trait
    //    loop above.)
    out
}

fn vote(t: &Trait, out: &mut Vec<ToolFormat>) {
    // `vote` is the trait-to-format table. Each
    // defensive trait votes for the formats that
    // would detect or respond to a *real* instance of
    // that trait on a host.
    match t {
        // Discovery: file scanner. → YARA + Sigma.
        Trait::ScanFile { .. } => {
            push_unique(out, ToolFormat::Yara);
            push_unique(out, ToolFormat::Sigma);
        }
        // Hash + alert: integrity + alert. → bash
        // script (compute hash, alert) + Sigma rule
        // (file integrity event).
        Trait::HashArtifact { .. } => {
            push_unique(out, ToolFormat::Bash);
            push_unique(out, ToolFormat::Sigma);
        }
        // CFG inspector: read system config. → bash
        // script (dump + diff) + Sigma rule.
        Trait::InspectCfg { .. } => {
            push_unique(out, ToolFormat::Bash);
            push_unique(out, ToolFormat::Sigma);
        }
        // Quarantine: move + log. → bash script
        // (quarantine) + Sysmon fragment (file
        // deletion / move event).
        Trait::QuarantineCandidate { .. } => {
            push_unique(out, ToolFormat::Bash);
            push_unique(out, ToolFormat::Sysmon);
        }
        // Network beacon: → Sigma rule (DNS / net
        // event) + Sysmon fragment (NetworkConnect).
        Trait::NetworkBeacon { .. } => {
            push_unique(out, ToolFormat::Sigma);
            push_unique(out, ToolFormat::Sysmon);
        }
        // File pack: archiving. → bash script
        // (decompress / analyse) + YARA rule
        // (detect packed files).
        Trait::FilePack { .. } => {
            push_unique(out, ToolFormat::Bash);
            push_unique(out, ToolFormat::Yara);
        }
        // Anti-analysis: detect sandbox / debugger.
        // → YARA rule (detect strings), Sigma
        // (process behaviour).
        Trait::AntiAnalysis { .. } => {
            push_unique(out, ToolFormat::Yara);
            push_unique(out, ToolFormat::Sigma);
        }
        // Persist: → Sysmon (registry / autorun).
        Trait::Persist { .. } => {
            push_unique(out, ToolFormat::Sysmon);
            push_unique(out, ToolFormat::Sigma);
        }
        // Exfiltrate: → Sigma (network exfil),
        // Sysmon (NetworkConnect + DNS). Note: the
        // defensive gate has already refused genomes
        // carrying this trait, so this branch is
        // effectively dead in v1 (the template
        // wouldn't be a *detection* of itself, it
        // would be a *recipe* for exfiltration). We
        // keep the match arm for symmetry — if the
        // gate ever relaxes for a specific purpose
        // (e.g. "we want to render a Sigma rule that
        // detects Exfiltrate-shaped network
        // activity"), the vote is still here.
        Trait::Exfiltrate { .. } => {
            push_unique(out, ToolFormat::Sigma);
            push_unique(out, ToolFormat::Sysmon);
        }
        // PrivEsc: → Sysmon, Sigma.
        Trait::PrivilegeEscalate { .. } => {
            push_unique(out, ToolFormat::Sysmon);
            push_unique(out, ToolFormat::Sigma);
        }
        // Lateral move: → Sigma, Sysmon.
        Trait::LateralMove { .. } => {
            push_unique(out, ToolFormat::Sigma);
            push_unique(out, ToolFormat::Sysmon);
        }
        // Encrypt: → bash script (ransomware
        // response: snapshot + restore), YARA
        // (detect known ransomware strings).
        Trait::Encrypt { .. } => {
            push_unique(out, ToolFormat::Bash);
            push_unique(out, ToolFormat::Yara);
        }
        // Log clear: detection rule (a tool that
        // clears logs is *offensive*; the defender
        // should detect that, not emit a tool that
        // clears logs). The defensive gate refuses
        // genomes with this trait, but the vote
        // remains for the "Sigma rule that fires on
        // log-clear" use case.
        Trait::LogClear { .. } => {
            push_unique(out, ToolFormat::Sigma);
        }
        // Log alert: → Sigma (alert event) + bash
        // (emit alert).
        Trait::LogAlert { .. } => {
            push_unique(out, ToolFormat::Sigma);
            push_unique(out, ToolFormat::Bash);
        }
        // Noop: no artifact. We don't add anything
        // — a Noop-only tool has no defensible
        // output.
        Trait::Noop => {}
    }
}

fn push_unique(out: &mut Vec<ToolFormat>, f: ToolFormat) {
    if !out.contains(&f) {
        out.push(f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::fitness::DefenderFitness;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId, ToolId};
    use bicera_core::phenotype::{BehaviorFlags, Phenotype, Scores};
    use bicera_core::tool::IntendedUse;

    fn defensive_genome(traits: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), traits, Generation(0), Lineage::seed(), "test").unwrap()
    }

    fn tool(genome: Genome, purpose: &str) -> Tool {
        let p = Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::ALERT,
            scores: Scores { benignity: 0.99, utility: 0.5, ..Default::default() },
            verdict: "ok".into(),
        };
        Tool::new(
            ToolId(1),
            genome,
            p,
            DefenderFitness { utility: 0.5, benignity: 0.99, latency: 0.0, total: 1.49 },
            IntendedUse::new(purpose, "test"),
            None,
        )
        .unwrap()
    }

    #[test]
    fn is_defensive_accepts_clean_genome() {
        let g = defensive_genome(vec![Trait::ScanFile { path_pattern: "*".into(), recursive: false }]);
        assert!(is_defensive(&g));
    }

    #[test]
    fn is_defensive_rejects_exfiltration() {
        let g = defensive_genome(vec![Trait::Exfiltrate { destination: "r".into(), compress: true }]);
        assert!(!is_defensive(&g));
    }

    #[test]
    fn is_defensive_rejects_log_clear() {
        // LogClear carries DefensiveEvasion; the gate
        // refuses it.
        let g = defensive_genome(vec![Trait::LogClear { target: "syslog".into() }]);
        assert!(!is_defensive(&g));
    }

    #[test]
    fn classify_empty_for_offensive_genome() {
        let g = defensive_genome(vec![Trait::Encrypt { key_deriv: "k".into() }]);
        let t = tool(g, "x");
        let fmts = classify(&t);
        assert!(fmts.is_empty(), "offensive genome → no formats, got {fmts:?}");
    }

    #[test]
    fn classify_log_alert_prefers_sigma() {
        let g = defensive_genome(vec![Trait::LogAlert { severity: 3, channel: "ops".into() }]);
        let t = tool(g, "alert");
        let fmts = classify(&t);
        assert!(fmts.contains(&ToolFormat::Sigma));
        assert!(fmts.contains(&ToolFormat::Bash));
    }

    #[test]
    fn classify_scan_prefers_yara_then_sigma() {
        let g = defensive_genome(vec![Trait::ScanFile { path_pattern: "*".into(), recursive: true }]);
        let t = tool(g, "scan");
        let fmts = classify(&t);
        assert!(!fmts.is_empty());
        assert_eq!(fmts[0], ToolFormat::Yara);
    }

    #[test]
    fn classify_quarantine_prefers_bash() {
        let g = defensive_genome(vec![Trait::QuarantineCandidate {
            strategy: bicera_core::ir::QuarantineStrategy::Move,
        }]);
        let t = tool(g, "quarantine");
        let fmts = classify(&t);
        assert!(fmts.contains(&ToolFormat::Bash));
    }

    #[test]
    fn classify_explicit_yara_prefix_puts_yara_first() {
        let g = defensive_genome(vec![Trait::LogAlert { severity: 3, channel: "ops".into() }]);
        let t = tool(g, "yara:file_packer");
        let fmts = classify(&t);
        assert_eq!(fmts[0], ToolFormat::Yara);
    }

    #[test]
    fn classify_noop_only_returns_empty() {
        let g = defensive_genome(vec![Trait::Noop]);
        let t = tool(g, "noop");
        let fmts = classify(&t);
        // Noop votes for nothing. The "noop" purpose
        // doesn't match any keyword. Empty is fine.
        assert!(fmts.is_empty());
    }
}
