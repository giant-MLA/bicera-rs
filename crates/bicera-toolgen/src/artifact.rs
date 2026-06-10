//! The rendered artifact — what a [`ToolTemplate`](crate::ToolTemplate)
//! produces from a symbolic [`Tool`](bicera_core::Tool).

use ahash::AHasher;
use bicera_core::id::{GenomeId, ToolId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

/// The output format of a rendered tool artifact.
///
/// The mapping from a tool to a format is the
/// `classify::classify` function's job. A single tool
/// can map to multiple formats (e.g. a YARA rule + a
/// Sigma rule + a bash live-response script) and the
/// `ToolEmitter` will render all of them by default.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolFormat {
    /// YARA rule (`.yar` / `.yara`).
    Yara,
    /// Sigma rule in YAML (`.yml`).
    Sigma,
    /// Sysmon configuration fragment (`.xml`).
    Sysmon,
    /// Bash live-response script (`.sh`).
    Bash,
}

impl ToolFormat {
    /// Canonical file extension (without the dot).
    pub fn extension(&self) -> &'static str {
        match self {
            ToolFormat::Yara => "yar",
            ToolFormat::Sigma => "yml",
            ToolFormat::Sysmon => "xml",
            ToolFormat::Bash => "sh",
        }
    }

    /// Human-readable name for the format.
    pub fn name(&self) -> &'static str {
        match self {
            ToolFormat::Yara => "YARA",
            ToolFormat::Sigma => "Sigma",
            ToolFormat::Sysmon => "Sysmon",
            ToolFormat::Bash => "bash",
        }
    }

    /// Default deploy hint (where in a typical SIEM / EDR
    /// this artifact lands). Used in the manifest so a
    /// deployment tool can route without parsing the body.
    pub fn deploy_hint(&self) -> &'static str {
        match self {
            ToolFormat::Yara => "rules/",
            ToolFormat::Sigma => "rules/sigma/",
            ToolFormat::Sysmon => "config-sysmon/",
            ToolFormat::Bash => "ir-playbooks/",
        }
    }

    /// All four formats. Useful for the emitter's
    /// "render everything" mode.
    pub fn all() -> [ToolFormat; 4] {
        [ToolFormat::Yara, ToolFormat::Sigma, ToolFormat::Sysmon, ToolFormat::Bash]
    }
}

/// Provenance — the lineage from a symbolic `Tool` /
/// `Genome` to a concrete artifact. The manifest is the
/// audit trail: "this YARA rule came from genome g42 via
/// tool t17, fitness 1.49, validator-fp 0xA110_0A11".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// The tool id this artifact was rendered from.
    pub tool_id: ToolId,
    /// The genome id backing the tool.
    pub genome_id: GenomeId,
    /// ISO 8601 timestamp of the render.
    pub timestamp: String,
    /// Optional repurposed_from lineage.
    pub repurposed_from: Option<GenomeId>,
    /// The intended use (purpose + description) of the
    /// source tool.
    pub intended_use_purpose: String,
    /// The intended use description.
    pub intended_use_description: String,
    /// The genome's defence score (benignity, in `[0, 1]`)
    /// at the moment of rendering. Useful for sorting /
    /// prioritising the manifest.
    pub benignity: f64,
    /// The genome's utility score.
    pub utility: f64,
    /// The defender's total fitness at the moment of
    /// rendering.
    pub defender_fitness: f64,
}

/// A single rendered artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolArtifact {
    /// The output format.
    pub format: ToolFormat,
    /// The artifact's body — the full text of the YARA
    /// rule / Sigma YAML / Sysmon XML / bash script.
    pub body: String,
    /// Suggested file name (e.g. `bicera-g42.yar`).
    /// The deployment tool is free to rename; this is
    /// the canonical default.
    pub file_name: String,
    /// Where in a typical SIEM / EDR the artifact lands.
    pub path_hint: String,
    /// The full provenance record.
    pub provenance: Provenance,
    /// Stable fingerprint of the body (used in tests +
    /// dedup). Independent of timestamp.
    pub fingerprint: u64,
}

impl ToolArtifact {
    /// The full path this artifact would be written to
    /// under `out_dir`.
    pub fn path_under(&self, out_dir: &std::path::Path) -> PathBuf {
        out_dir.join(self.provenance.tool_id.to_string()).join(&self.path_hint).join(&self.file_name)
    }
}

/// The result of rendering one `Tool`: zero or more
/// artifacts, one per chosen format. A tool with no
/// defensive traits renders to an empty `Emission` (see
/// `classify::is_defensive`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Emission {
    /// The tool id (matches the `Provenance::tool_id` on
    /// every artifact).
    pub tool_id: ToolId,
    /// The genome id.
    pub genome_id: GenomeId,
    /// The chosen formats, in render order.
    pub formats: Vec<ToolFormat>,
    /// The rendered artifacts, one per format.
    pub artifacts: Vec<ToolArtifact>,
}

impl Emission {
    /// `true` iff the emission produced at least one
    /// artifact.
    pub fn is_empty(&self) -> bool {
        self.artifacts.is_empty()
    }

    /// Stable fingerprint of the emission (independent of
    /// timestamp). Used in tests + manifest cross-checks.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        self.tool_id.0.hash(&mut h);
        self.genome_id.0.hash(&mut h);
        for a in &self.artifacts {
            a.fingerprint.hash(&mut h);
        }
        h.finish()
    }
}

/// A run-wide manifest. The manifest is written as
/// `manifest.json` alongside the artifacts so a deployment
/// tool can pick the right rules for the right SIEM
/// without parsing every body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// ISO 8601 timestamp of the run.
    pub timestamp: String,
    /// The `bicera-toolgen` schema version.
    pub schema_version: u32,
    /// The total number of emissions in the run.
    pub n_emissions: usize,
    /// The total number of artifacts rendered.
    pub n_artifacts: usize,
    /// Per-emission summary. The full artifacts are
    /// written as separate files; the manifest is the
    /// index.
    pub emissions: Vec<ManifestEntry>,
}

/// One entry in the manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManifestEntry {
    /// The tool id.
    pub tool_id: ToolId,
    /// The genome id.
    pub genome_id: GenomeId,
    /// The formats chosen for this tool.
    pub formats: Vec<ToolFormat>,
    /// The file names (one per format, in the same order
    /// as `formats`).
    pub file_names: Vec<String>,
    /// Per-format fingerprints, in the same order.
    pub fingerprints: Vec<u64>,
    /// Provenance summary.
    pub provenance: Provenance,
}

impl Manifest {
    /// Build a manifest from a list of emissions.
    pub fn from_emissions(emissions: &[Emission], timestamp: String) -> Self {
        let n_emissions = emissions.len();
        let n_artifacts = emissions.iter().map(|e| e.artifacts.len()).sum();
        let entries: Vec<ManifestEntry> = emissions
            .iter()
            .filter(|e| !e.is_empty())
            .map(|e| {
                let formats: Vec<ToolFormat> = e.artifacts.iter().map(|a| a.format).collect();
                let file_names: Vec<String> = e.artifacts.iter().map(|a| a.file_name.clone()).collect();
                let fingerprints: Vec<u64> = e.artifacts.iter().map(|a| a.fingerprint).collect();
                // The provenance is the same across all
                // artifacts in one emission (same tool,
                // same genome). Take the first.
                let provenance = e.artifacts.first().map(|a| a.provenance.clone()).unwrap_or_else(|| {
                    // Empty emission: synthesise a stub
                    // provenance. The manifest's
                    // `from_emissions` filters out empty
                    // emissions, so this branch is dead
                    // in practice, but the type system
                    // requires it.
                    Provenance {
                        tool_id: e.tool_id,
                        genome_id: e.genome_id,
                        timestamp: timestamp.clone(),
                        repurposed_from: None,
                        intended_use_purpose: String::new(),
                        intended_use_description: String::new(),
                        benignity: 0.0,
                        utility: 0.0,
                        defender_fitness: 0.0,
                    }
                });
                ManifestEntry {
                    tool_id: e.tool_id,
                    genome_id: e.genome_id,
                    formats,
                    file_names,
                    fingerprints,
                    provenance,
                }
            })
            .collect();
        Self {
            timestamp,
            schema_version: 1,
            n_emissions,
            n_artifacts,
            emissions: entries,
        }
    }

    /// Per-format artifact counts. Useful for "how many
    /// YARA rules did this run produce?" summaries.
    pub fn format_counts(&self) -> BTreeMap<ToolFormat, usize> {
        let mut m: BTreeMap<ToolFormat, usize> = BTreeMap::new();
        for e in &self.emissions {
            for &f in &e.formats {
                *m.entry(f).or_insert(0) += 1;
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::fitness::DefenderFitness;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId, ToolId};
    use bicera_core::ir::Trait;
    use bicera_core::phenotype::{BehaviorFlags, Scores};

    fn dummy_provenance() -> Provenance {
        Provenance {
            tool_id: ToolId(1),
            genome_id: GenomeId(2),
            timestamp: "2026-06-10T00:00:00Z".into(),
            repurposed_from: None,
            intended_use_purpose: "ids_rule".into(),
            intended_use_description: "rule of thumb".into(),
            benignity: 0.99,
            utility: 0.5,
            defender_fitness: 1.49,
        }
    }

    fn dummy_artifact(format: ToolFormat, body: &str) -> ToolArtifact {
        let mut h = AHasher::default();
        body.hash(&mut h);
        ToolArtifact {
            format,
            body: body.into(),
            file_name: format!("test.{}", format.extension()),
            path_hint: format.deploy_hint().into(),
            provenance: dummy_provenance(),
            fingerprint: h.finish(),
        }
    }

    #[test]
    fn format_metadata_round_trips() {
        assert_eq!(ToolFormat::Yara.extension(), "yar");
        assert_eq!(ToolFormat::Sigma.extension(), "yml");
        assert_eq!(ToolFormat::Sysmon.extension(), "xml");
        assert_eq!(ToolFormat::Bash.extension(), "sh");
        assert!(ToolFormat::Yara.deploy_hint().ends_with('/'));
    }

    #[test]
    fn artifact_path_under_uses_tool_id_and_hint() {
        let a = dummy_artifact(ToolFormat::Yara, "rule x { condition: false }");
        let p = a.path_under(std::path::Path::new("/tmp/out"));
        // The path should include the tool id, the
        // deploy hint, and the file name.
        assert!(p.to_string_lossy().contains("1"));
        assert!(p.to_string_lossy().contains("test.yar"));
    }

    #[test]
    fn emission_fingerprint_changes_with_body() {
        let e1 = Emission {
            tool_id: ToolId(1),
            genome_id: GenomeId(2),
            formats: vec![ToolFormat::Yara],
            artifacts: vec![dummy_artifact(ToolFormat::Yara, "rule a { condition: true }")],
        };
        let e2 = Emission {
            artifacts: vec![dummy_artifact(ToolFormat::Yara, "rule b { condition: false }")],
            ..e1.clone()
        };
        assert_ne!(e1.fingerprint(), e2.fingerprint());
    }

    #[test]
    fn manifest_aggregates_format_counts() {
        let emissions = vec![
            Emission {
                tool_id: ToolId(1),
                genome_id: GenomeId(1),
                formats: vec![ToolFormat::Yara, ToolFormat::Sigma],
                artifacts: vec![
                    dummy_artifact(ToolFormat::Yara, "a"),
                    dummy_artifact(ToolFormat::Sigma, "b"),
                ],
            },
            Emission {
                tool_id: ToolId(2),
                genome_id: GenomeId(2),
                formats: vec![ToolFormat::Bash],
                artifacts: vec![dummy_artifact(ToolFormat::Bash, "c")],
            },
        ];
        let m = Manifest::from_emissions(&emissions, "2026-06-10T00:00:00Z".into());
        assert_eq!(m.n_emissions, 2);
        assert_eq!(m.n_artifacts, 3);
        let counts = m.format_counts();
        assert_eq!(counts.get(&ToolFormat::Yara), Some(&1));
        assert_eq!(counts.get(&ToolFormat::Sigma), Some(&1));
        assert_eq!(counts.get(&ToolFormat::Bash), Some(&1));
        assert_eq!(counts.get(&ToolFormat::Sysmon), None);
    }

    #[test]
    fn manifest_skips_empty_emissions() {
        let e_empty = Emission {
            tool_id: ToolId(1),
            genome_id: GenomeId(1),
            formats: vec![],
            artifacts: vec![],
        };
        let e_full = Emission {
            tool_id: ToolId(2),
            genome_id: GenomeId(2),
            formats: vec![ToolFormat::Bash],
            artifacts: vec![dummy_artifact(ToolFormat::Bash, "x")],
        };
        let m = Manifest::from_emissions(&[e_empty, e_full], "2026-06-10T00:00:00Z".into());
        assert_eq!(m.n_emissions, 2);
        assert_eq!(m.n_artifacts, 1);
        assert_eq!(m.emissions.len(), 1); // empty one filtered
    }

    // Avoid unused-import warning when tests are not
    // the only consumer.
    #[allow(dead_code)]
    fn _unused() {
        let _ = (BehaviorFlags::NONE, Scores::default());
        let _: Genome = Genome::new(
            GenomeId(1),
            vec![Trait::Noop],
            Generation(0),
            Lineage::seed(),
            "t",
        )
        .unwrap();
    }

    use bicera_core::genome::Genome;
    use bicera_core::tool::{IntendedUse, Tool};

    /// A fixture used by the CLI smoke test. Emits a
    /// valid JSON document of a single Tool that the
    /// `bicera tools` subcommand can ingest.
    #[test]
    fn fixture_json_round_trips() {
        let genome = Genome::new(
            GenomeId(42),
            vec![
                Trait::ScanFile { path_pattern: "*.log".into(), recursive: true },
                Trait::LogAlert { severity: 3, channel: "ops".into() },
            ],
            Generation(0),
            Lineage::seed(),
            "fixture",
        )
        .unwrap();
        let p = bicera_core::phenotype::Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::ALERT,
            scores: Scores { benignity: 0.99, utility: 0.5, ..Default::default() },
            verdict: "ok".into(),
        };
        let tool = Tool::new(
            ToolId(7),
            genome,
            p,
            DefenderFitness { utility: 0.5, benignity: 0.99, latency: 0.0, total: 1.49 },
            IntendedUse::new("ids_rule", "Generate SIEM alerts for suspicious log activity"),
            None,
        )
        .unwrap();
        let json = serde_json::to_string_pretty(&vec![tool]).unwrap();
        // The JSON must round-trip back into a Tool.
        let back: Vec<Tool> = serde_json::from_str(&json).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].id, ToolId(7));
    }
}
