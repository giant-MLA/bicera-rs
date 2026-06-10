//! Tool templates — one per [`ToolFormat`](crate::ToolFormat).
//!
//! A [`ToolTemplate`] maps a symbolic [`Tool`](bicera_core::Tool)
//! to the body of a concrete artifact. The trait is small
//! (one method: `render`) and synchronous — the emitter
//! wraps it with provenance + path metadata.
//!
//! ## v1 rules
//!
//! * Pure string formatting. No I/O. The emitter writes
//!   the rendered body to disk.
//! * No `unsafe`. No network. No shell. The bodies are
//!   static text the templates generate from the genome's
//!   traits.
//! * One template per format. Adding a new format = adding
//!   a new file in this module + wiring it into
//!   [`crate::classify`].
//!
//! ## Why one module per format
//!
//! YARA / Sigma / Sysmon / bash have very different
//! shapes. Inlining all four in one file would push the
//! module past 1000 lines. Splitting by format keeps each
//! file focused and the test cases for each format small.

use bicera_core::tool::Tool;
use thiserror::Error;

/// The result of rendering. The body is the artifact's
/// text; the other fields are populated by the emitter
/// after the template returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Rendered {
    /// The body of the artifact.
    pub body: String,
    /// The file name (e.g. `bicera-g42.yar`).
    pub file_name: String,
}

/// Errors a template can return. The emitter maps
/// `TemplateError` into `EmissionError`; the distinction
/// is that a `TemplateError` is "the template can't
/// represent this tool", not "the emitter can't write to
/// disk".
#[derive(Debug, Error, PartialEq)]
pub enum TemplateError {
    /// The tool is not a defensive tool (carries
    /// offensive tags). The emitter refuses to render
    /// such genomes — this error is the result.
    #[error("tool carries offensive tags; refusing to render")]
    NotDefensive,
}

/// A single template. The trait is object-safe; the
/// emitter holds a `Box<dyn ToolTemplate>` per format.
pub trait ToolTemplate: Send + Sync {
    /// Render the tool to a body. The default
    /// implementation is for the canonical templates;
    /// specialised templates may override.
    fn render(&self, tool: &Tool) -> Result<Rendered, TemplateError>;
}

pub mod bash;
pub mod sigma;
pub mod sysmon;
pub mod yara;

pub use bash::BashTemplate;
pub use sigma::SigmaTemplate;
pub use sysmon::SysmonTemplate;
pub use yara::YaraTemplate;

/// Build the default templates. Convenience for the
/// emitter's constructor and for tests.
pub fn default_templates() -> Vec<(crate::ToolFormat, Box<dyn ToolTemplate>)> {
    vec![
        (crate::ToolFormat::Yara, Box::new(YaraTemplate)),
        (crate::ToolFormat::Sigma, Box::new(SigmaTemplate)),
        (crate::ToolFormat::Sysmon, Box::new(SysmonTemplate)),
        (crate::ToolFormat::Bash, Box::new(BashTemplate)),
    ]
}

// Allow `Rendered` to be used in tests / docs without
// the unused-import warning on this module's tests.
#[allow(unused_imports)]
pub(crate) use Rendered as _Rendered;
