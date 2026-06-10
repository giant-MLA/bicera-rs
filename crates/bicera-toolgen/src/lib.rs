//! # BICERA tool generator
//!
//! Turns the **symbolic** `Tool` objects the immune agent mints
//! into **real, deployable** defensive artifacts:
//!
//! * **YARA** rules — pattern-matching for files / memory.
//! * **Sigma** rules — vendor-agnostic SIEM detections (YAML).
//! * **Sysmon** configs — Windows event-filtering XML.
//! * **Bash** scripts — live-response / IR playbooks.
//!
//! ## Why this exists (Chapter 4 — making the system real)
//!
//! The pre-Chapter-4 design was deliberately symbolic at
//! every layer: the immune agent's output was an abstract
//! `Tool { intended_use, phenotype, fitness }` with no
//! concrete artifact. The system was a *research simulator*.
//!
//! Chapter 4 (per the four-phase plan: real tool emission →
//! real ML scoring → real execution sandbox → real CVE
//! grounding) lifts the **output** layer out of the
//! abstract: a defender's evolved genome can now be
//! rendered as a real YARA / Sigma / Sysmon / bash
//! artifact that drops into a SIEM / EDR / IR runbook.
//!
//! The genome stays symbolic. The *judgement* (Phase 2)
//! stays symbolic at the trait level. What's real is the
//! **output of the immune agent**.
//!
//! ## Design
//!
//! * `ToolTemplate` — trait that maps `(Genome, Phenotype,
//!   DefenderFitness, IntendedUse)` to a concrete string
//!   artifact + metadata (file extension, MIME-ish format
//!   name, the canonical "where to put this in a SIEM" hint).
//! * `ToolArtifact` — the rendered output. `body: String`,
//!   `format: ToolFormat`, `path_hint: String`,
//!   `provenance: Provenance`.
//! * `ToolEmitter` — picks a `ToolFormat` (or set of
//!   formats) for a given `Tool`. The picker uses
//!   `classify::classify` which inspects the genome's
//!   traits and the tool's `intended_use.purpose`.
//! * `Emission` — the result of rendering one `Tool`: a
//!   `Vec<ToolArtifact>` (one per chosen format).
//! * `Manifest` — JSON manifest that lists every artifact
//!   in a run, the source tool id, and the genome id.
//!   Written alongside the artifacts so a deployment
//!   tool can pick them up.
//!
//! ## Sandbox boundary
//!
//! The artifacts are **defensive** by construction. The
//! templates inspect the genome's traits and emit
//! detection / response rules — they never emit offensive
//! payloads. A genome carrying the `Impact` tag (i.e. a
//! pathogen-derived genome) is not a tool; the defender
//! is supposed to strip the malicious traits before
//! rendering. See `classify::is_defensive` for the
//! gate.
//!
//! ## CLI
//!
//! `bicera tools emit --genome <id> --out-dir <path>` —
//! render a single tool (or set of tools) to disk.
//! `bicera tools render --in <tool.json> --out-dir <path>`
//! — render an already-minted `Tool` (serialised JSON)
//! to disk.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod artifact;
pub mod classify;
pub mod emitter;
pub mod templates;

pub use artifact::{Emission, Manifest, Provenance, ToolArtifact, ToolFormat};
pub use classify::{classify, is_defensive};
pub use emitter::{EmissionError, ToolEmitter};
pub use templates::{
    BashTemplate, SigmaTemplate, SysmonTemplate, TemplateError, ToolTemplate, YaraTemplate,
};
