//! The tool emitter — orchestrates classification + template
//! rendering + provenance.

use crate::artifact::{Emission, Provenance, ToolArtifact};
use crate::classify::classify;
use crate::templates::{default_templates, Rendered, TemplateError, ToolTemplate};
use crate::ToolFormat;
use ahash::AHasher;
use bicera_core::tool::Tool;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Errors the emitter can produce.
#[derive(Debug, Error)]
pub enum EmissionError {
    /// The tool is not defensive (the genome carries
    /// offensive tags). The emitter records the empty
    /// emission so the manifest is still complete.
    #[error("tool not defensive: {0}")]
    NotDefensive(String),
    /// A template failed to render.
    #[error("template {0:?} failed: {1}")]
    TemplateFailed(ToolFormat, #[source] TemplateError),
    /// I/O error writing the artifact to disk.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON serialisation error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// The emitter is configured for a format it has
    /// no template for.
    #[error("no template registered for {0:?}")]
    NoTemplate(ToolFormat),
}

/// The tool emitter. Holds the templates, plus the
/// output directory and a clock for timestamps.
pub struct ToolEmitter {
    templates: HashMap<ToolFormat, Box<dyn ToolTemplate>>,
    out_dir: Option<PathBuf>,
    now_fn: Box<dyn Fn() -> String + Send + Sync>,
}

impl std::fmt::Debug for ToolEmitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolEmitter")
            .field("templates", &self.templates.keys().collect::<Vec<_>>())
            .field("out_dir", &self.out_dir)
            .finish()
    }
}

impl Default for ToolEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolEmitter {
    /// New emitter with the four default templates and
    /// no output directory (callers use `emit_to_string`
    /// or set the dir later).
    pub fn new() -> Self {
        let templates: HashMap<ToolFormat, Box<dyn ToolTemplate>> = default_templates()
            .into_iter()
            .map(|(k, v)| (k, v))
            .collect();
        Self {
            templates,
            out_dir: None,
            now_fn: Box::new(|| chrono::Utc::now().to_rfc3339()),
        }
    }

    /// Set the output directory. When set, `emit` writes
    /// artifacts to disk under this directory.
    pub fn with_out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// Override the clock (for deterministic tests).
    pub fn with_clock(mut self, f: impl Fn() -> String + Send + Sync + 'static) -> Self {
        self.now_fn = Box::new(f);
        self
    }

    /// Add or replace a template for a format. Useful
    /// for custom formats the caller wants to support.
    pub fn with_template(mut self, format: ToolFormat, tpl: Box<dyn ToolTemplate>) -> Self {
        self.templates.insert(format, tpl);
        self
    }

    /// Borrow the output directory, if any.
    pub fn out_dir(&self) -> Option<&Path> {
        self.out_dir.as_deref()
    }

    /// Render a single tool. Returns the emission (a
    /// `Vec<ToolArtifact>`, one per chosen format). The
    /// emission is also written to disk if `out_dir` is
    /// set.
    ///
    /// The function is `&mut` because it may write to
    /// disk; the rendered bodies are owned (no shared
    /// references).
    pub fn emit(&mut self, tool: &Tool) -> Result<Emission, EmissionError> {
        let formats = classify(tool);
        let mut artifacts = Vec::with_capacity(formats.len());
        for fmt in &formats {
            let tpl = self
                .templates
                .get(fmt)
                .ok_or(EmissionError::NoTemplate(*fmt))?;
            let rendered: Rendered = tpl
                .render(tool)
                .map_err(|e| EmissionError::TemplateFailed(*fmt, e))?;
            let fingerprint = fingerprint_body(&rendered.body);
            let artifact = ToolArtifact {
                format: *fmt,
                body: rendered.body,
                file_name: rendered.file_name,
                path_hint: fmt.deploy_hint().to_string(),
                provenance: build_provenance(tool, (self.now_fn)()),
                fingerprint,
            };
            artifacts.push(artifact);
        }
        let emission = Emission {
            tool_id: tool.id,
            genome_id: tool.genome.id,
            formats: formats.clone(),
            artifacts,
        };
        if let Some(dir) = &self.out_dir {
            write_emission(&emission, dir)?;
        }
        Ok(emission)
    }

    /// Render a batch of tools. The summary is
    /// `(n_emissions, n_artifacts, n_failures)`.
    pub fn emit_batch(
        &mut self,
        tools: &[Tool],
    ) -> (Vec<Result<Emission, EmissionError>>, usize, usize) {
        let mut out = Vec::with_capacity(tools.len());
        let mut n_artifacts = 0;
        let mut n_failures = 0;
        for t in tools {
            match self.emit(t) {
                Ok(e) => {
                    n_artifacts += e.artifacts.len();
                    out.push(Ok(e));
                }
                Err(err) => {
                    n_failures += 1;
                    out.push(Err(err));
                }
            }
        }
        (out, n_artifacts, n_failures)
    }
}

fn build_provenance(tool: &Tool, timestamp: String) -> Provenance {
    Provenance {
        tool_id: tool.id,
        genome_id: tool.genome.id,
        timestamp,
        repurposed_from: tool.repurposed_from,
        intended_use_purpose: tool.intended_use.purpose.clone(),
        intended_use_description: tool.intended_use.description.clone(),
        benignity: tool.phenotype.scores.benignity,
        utility: tool.phenotype.scores.utility,
        defender_fitness: tool.fitness.total,
    }
}

fn fingerprint_body(body: &str) -> u64 {
    let mut h = AHasher::default();
    body.hash(&mut h);
    h.finish()
}

fn write_emission(emission: &Emission, out_dir: &Path) -> Result<(), EmissionError> {
    for a in &emission.artifacts {
        let path = a.path_under(out_dir);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, &a.body)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::templates::BashTemplate;
    use bicera_core::fitness::DefenderFitness;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId, ToolId};
    use bicera_core::ir::{HashAlgo, QuarantineStrategy, Trait};
    use bicera_core::phenotype::{BehaviorFlags, Scores};
    use bicera_core::tool::IntendedUse;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn tmp_dir() -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("bicera-toolgen-test-{}-{}", std::process::id(), n));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn defensive_tool(traits: Vec<Trait>, purpose: &str) -> Tool {
        let g = bicera_core::genome::Genome::new(
            GenomeId(7),
            traits,
            Generation(0),
            Lineage::seed(),
            "test",
        )
        .unwrap();
        let p = bicera_core::phenotype::Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::ALERT,
            scores: Scores { benignity: 0.99, utility: 0.5, ..Default::default() },
            verdict: "ok".into(),
        };
        Tool::new(
            ToolId(13),
            g,
            p,
            DefenderFitness { utility: 0.5, benignity: 0.99, latency: 0.0, total: 1.49 },
            IntendedUse::new(purpose, "test desc"),
            None,
        )
        .unwrap()
    }

    #[test]
    fn emit_renders_classified_formats() {
        let mut emitter = ToolEmitter::new();
        let tool = defensive_tool(
            vec![Trait::LogAlert { severity: 3, channel: "ops".into() }],
            "alert",
        );
        let e = emitter.emit(&tool).unwrap();
        assert!(!e.is_empty());
        // LogAlert → Sigma + Bash (per the trait
        // vote). Both should be present.
        assert!(e.formats.contains(&ToolFormat::Sigma));
        assert!(e.formats.contains(&ToolFormat::Bash));
        assert_eq!(e.artifacts.len(), e.formats.len());
    }

    #[test]
    fn emit_refuses_offensive_genome() {
        let mut emitter = ToolEmitter::new();
        // Encrypt is in the forbidden-for-render set.
        let tool = defensive_tool(
            vec![Trait::Encrypt { key_deriv: "k".into() }],
            "irrelevant",
        );
        let e = emitter.emit(&tool).unwrap();
        assert!(e.is_empty(), "offensive genome should produce empty emission");
    }

    #[test]
    fn emit_writes_to_disk_when_out_dir_set() {
        let dir = tmp_dir();
        let mut emitter = ToolEmitter::new().with_out_dir(&dir);
        let tool = defensive_tool(
            vec![Trait::LogAlert { severity: 3, channel: "ops".into() }],
            "alert",
        );
        emitter.emit(&tool).unwrap();
        // The expected files are
        // `dir/<tool_id_display>/rules/sigma/bicera-g7-t13.yml`
        // and `dir/<tool_id_display>/ir-playbooks/bicera-g7-t13.sh`.
        // `ToolId(13).to_string()` is `tool-000000000000000d`
        // per `bicera_core::id::ToolId`'s Display impl.
        // We use `Path::join` rather than literal
        // slashes so the test works on Windows too.
        let tool_dir = dir.join(tool.id.to_string());
        let sigma_path = tool_dir.join("rules").join("sigma").join("bicera-g7-t13.yml");
        let bash_path = tool_dir.join("ir-playbooks").join("bicera-g7-t13.sh");
        assert!(sigma_path.exists(), "expected sigma at {sigma_path:?}");
        assert!(bash_path.exists(), "expected bash at {bash_path:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn emit_batch_returns_summary() {
        let mut emitter = ToolEmitter::new();
        let tools: Vec<Tool> = (0..3)
            .map(|i| {
                defensive_tool(
                    vec![Trait::LogAlert { severity: i as u8 + 1, channel: "ops".into() }],
                    "alert",
                )
            })
            .collect();
        let (results, n_artifacts, n_failures) = emitter.emit_batch(&tools);
        assert_eq!(results.len(), 3);
        assert!(n_artifacts > 0);
        assert_eq!(n_failures, 0);
    }

    #[test]
    fn with_template_replaces_default() {
        // A custom template that returns a fixed body.
        struct FixedBody(&'static str);
        impl ToolTemplate for FixedBody {
            fn render(&self, _: &Tool) -> Result<Rendered, TemplateError> {
                Ok(Rendered { body: self.0.into(), file_name: "custom.txt".into() })
            }
        }
        let mut emitter = ToolEmitter::new().with_template(
            ToolFormat::Yara,
            Box::new(FixedBody("custom yara body")),
        );
        let tool = defensive_tool(
            vec![Trait::ScanFile { path_pattern: "*".into(), recursive: true }],
            "scan",
        );
        let e = emitter.emit(&tool).unwrap();
        let yara = e.artifacts.iter().find(|a| a.format == ToolFormat::Yara).unwrap();
        assert_eq!(yara.body, "custom yara body");
        // The default YaraTemplate was replaced;
        // the body is the fixed string, not the
        // default YARA-rule output.
        assert!(!yara.body.contains("rule BICERA"));
    }

    #[test]
    fn no_template_returns_error() {
        // Build an emitter with no templates at all.
        let mut emitter = ToolEmitter {
            templates: HashMap::new(),
            out_dir: None,
            now_fn: Box::new(|| "1970-01-01T00:00:00Z".into()),
        };
        // Even with no templates, classify returns
        // the formats it would have rendered. The
        // emit must fail with NoTemplate for each.
        let tool = defensive_tool(
            vec![Trait::LogAlert { severity: 3, channel: "ops".into() }],
            "alert",
        );
        let err = emitter.emit(&tool).unwrap_err();
        assert!(matches!(err, EmissionError::NoTemplate(_)));
    }

    #[test]
    fn with_clock_overrides_timestamp() {
        // Deterministic clock for the test.
        let mut emitter = ToolEmitter::new()
            .with_clock(|| "2026-06-10T00:00:00Z".to_string());
        let tool = defensive_tool(
            vec![Trait::LogAlert { severity: 3, channel: "ops".into() }],
            "alert",
        );
        let e = emitter.emit(&tool).unwrap();
        for a in &e.artifacts {
            assert_eq!(a.provenance.timestamp, "2026-06-10T00:00:00Z");
        }
    }

    #[test]
    fn bash_template_renders_via_default_emitter() {
        // A smoke test that the bash template is
        // reachable through the default emitter.
        let mut emitter = ToolEmitter::new();
        let tool = defensive_tool(
            vec![Trait::HashArtifact { algo: HashAlgo::Blake3, salt: None }],
            "hash",
        );
        let e = emitter.emit(&tool).unwrap();
        let bash = e.artifacts.iter().find(|a| a.format == ToolFormat::Bash);
        assert!(bash.is_some());
    }

    #[test]
    fn quarantine_template_renders_via_default_emitter() {
        let mut emitter = ToolEmitter::new();
        let tool = defensive_tool(
            vec![Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove }],
            "quarantine",
        );
        let e = emitter.emit(&tool).unwrap();
        let bash = e.artifacts.iter().find(|a| a.format == ToolFormat::Bash);
        assert!(bash.is_some());
    }
}
