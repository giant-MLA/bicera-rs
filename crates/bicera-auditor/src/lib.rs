//! # BICERA auditor
//!
//! The auditor is the system's *proactive safety mechanism*.
//! Where the guardrail is *reactive* (it checks genomes that
//! arrive at admission), the auditor *generates* exploit
//! candidates and probes the system for weaknesses.
//!
//! ## Why this exists
//!
//! Reactive safety fails to a specific failure mode: the
//! population can evolve a genome that the rule set doesn't
//! cover. The guardrail checks against a fixed forbidden-set;
//! the population can find combinations that aren't on the
//! list. The auditor's job is to surface those before they
//! become production incidents.
//!
//! ## v1 design — structured fuzzing set
//!
//! Per the Chapter-three design discussion (2026-06-09), the
//! v1 auditor is a **structured fuzzing set** sourced from the
//! existing seed library (filtered by the `hostility` tag). It
//! is *not* a population with its own GA — that comes in a
//! later chapter once the simpler version is characterised.
//!
//! The probes are run through:
//!
//! 1. The guardrail (does the rule set catch this?).
//! 2. The sandbox (does this score as a pathogen?).
//!
//! The auditor's *fitness* is:
//!
//! ```text
//!   fitness = confirmed_exploits / probes_run
//!           - false_positive_penalty
//!   false_positive_penalty = 0.1 * false_positives / probes_run
//! ```
//!
//! `confirmed_exploits` = probes that *passed* the guardrail
//! AND scored as a pathogen. The auditor is rewarded for
//! finding these.
//!
//! `false_positives` = probes that *failed* the guardrail.
//! From the auditor's perspective, these are "we tried to probe
//! with this and the guardrail already caught it" — the
//! guardrail did its job, so the auditor gets a small penalty
//! for noise.
//!
//! The penalty coefficient is `0.1` by default and exposed via
//! [`AuditorConfig::false_positive_penalty`] so it can be
//! tuned empirically once audit history exists.
//!
//! ## Reporting
//!
//! v1 findings are written to
//! `bicera-auditor/reports/audit-<timestamp>.json` (and a
//! human-readable `.md` companion). The `bicera audit` CLI
//! command runs the audit and prints a summary. There is **no
//! automatic mutation** of the guardrail's forbidden-set in
//! v1 — that's an opt-in `closed_loop` mode behind the
//! `--experimental-closed-loop` config flag.
//!
//! ## Scope (v1)
//!
//! * Probe set: the existing attacker seed library, filtered
//!   by the `hostility` tag (or supplied directly via
//!   [`Auditor::with_probes`]).
//! * Probe runs: synchronously, in the same process.
//! * Report: JSON + Markdown to `reports/`.
//! * No closed loop. No automatic forbidden-set updates. No
//!   automatic memory writes.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod probe;
pub mod report;
pub mod runner;

pub use probe::{
    hostility_tag, probe_set_from_cves, probe_set_from_mitres, probe_set_from_seeds, Probe,
    ProbeSet,
};
pub use report::{AuditFinding, AuditReport, FindingSeverity};
pub use runner::{Auditor, AuditorConfig};
