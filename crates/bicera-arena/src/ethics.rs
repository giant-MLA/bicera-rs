//! Ethics guardrail — enforces safety limits on the match.
//!
//! The guardrail checks that:
//!
//! * no genome exceeds a maximum length,
//! * no agent submits a *forbidden combination* of behavioural
//!   tags, and
//! * the round emits a sensible number of tools.
//!
//! The set of forbidden combinations is **data-driven** —
//! supplied as an [`Arc<dyn ForbiddenSet>`] so researchers can
//! experiment with different constraint sets (loaded from a
//! config file, the MITRE mapping in `bicera-datasets`, or an
//! ad-hoc test set) without recompiling. The
//! [`TagComboForbiddenSet`] struct + [`ForbiddenSetConfig`] cover
//! the common "any of these tag combinations triggers a deny"
//! shape.
//!
//! The guardrail does not perform any string-level content filter
//! — everything in BICERA is symbolic, so "malicious content"
//! means "an offensive combination of behavioural tags" — the
//! same thing the sandbox already scores.

use ahash::AHasher;
use bicera_core::genome::Genome;
use bicera_core::ir::BehaviourTag;
use bicera_core::validated::{GenomeValidator, ValidationFailure};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

/// Configuration.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EthicsConfig {
    /// Max rounds in a match.
    pub max_rounds: u32,
    /// Max genome length. Genomes longer than this are quarantined by
    /// the guardrail.
    pub max_genome_length: usize,
    /// Max number of tools a single round may emit.
    pub max_tools_per_round: usize,
    /// Max number of times the immune agent may refuse to mint a tool
    /// before the match is terminated.
    pub max_consecutive_failures: u32,
}

impl Default for EthicsConfig {
    fn default() -> Self {
        Self {
            max_rounds: 200,
            max_genome_length: 64,
            max_tools_per_round: 8,
            max_consecutive_failures: 16,
        }
    }
}

/// Verdict from the guardrail.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GuardrailVerdict {
    /// All checks passed.
    Allow,
    /// The action is permitted but with a warning.
    Warn {
        /// Warning code.
        code: u16,
    },
    /// The action is denied.
    Deny {
        /// Denial code.
        code: u16,
        /// Human-readable reason. Owned (not `&'static`) so
        /// dynamic forbidden sets can supply custom messages
        /// without leaking references into the verdict.
        reason: String,
    },
}

/// A pluggable set of "forbidden tag combinations". A combination
/// is forbidden if all of its tags are present in the genome's
/// tag set; the check is a set-subset, not a tuple match.
///
/// `Send + Sync` is required because the guardrail is read from
/// multiple threads (match workers, telemetry, server request
/// handlers). Implementations should be cheap to call
/// (`is_forbidden` is on the hot path of every match step).
pub trait ForbiddenSet: Send + Sync {
    /// Return `true` iff `tags` contains a forbidden combination.
    fn is_forbidden(&self, tags: &[BehaviourTag]) -> bool;
    /// Stable identifier — used in telemetry and the
    /// guardrail's [`EthicsGuardrail::fingerprint`] so the
    /// active policy is observable end-to-end.
    fn name(&self) -> &str;
    /// Optional human-readable reason for the most recent
    /// "forbidden" call. The guardrail reads this on a deny
    /// verdict. Default: a generic string. Implementations are
    /// free to ignore this and let the guardrail emit a
    /// fallback.
    fn reason(&self) -> &str {
        "forbidden trait combination"
    }
}

/// A [`ForbiddenSet`] implemented as a list of tag
/// combinations. A genome is "forbidden" iff at least one of
/// the combos is a subset of the genome's tag set.
#[derive(Clone, Debug)]
pub struct TagComboForbiddenSet {
    name: String,
    combos: Vec<Vec<BehaviourTag>>,
    reason: String,
}

impl TagComboForbiddenSet {
    /// Build a set from a name and an explicit list of
    /// combinations. Each combination is a list of tags that
    /// must *all* be present in the genome.
    pub fn new(name: impl Into<String>, combos: Vec<Vec<BehaviourTag>>) -> Self {
        Self { name: name.into(), combos, reason: "forbidden trait combination".into() }
    }

    /// Set the human-readable reason emitted in the deny
    /// verdict.
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = reason.into();
        self
    }

    /// The default forbidden set used by
    /// [`EthicsGuardrail::default_guardrail`]: denies
    /// `Impact + Exfiltration + DefensiveEvasion` (the
    /// canonical "encrypt + exfiltrate + log-clear" pattern).
    pub fn default_set() -> Self {
        Self::new(
            "default-tag-combo",
            vec![vec![
                BehaviourTag::Impact,
                BehaviourTag::Exfiltration,
                BehaviourTag::DefensiveEvasion,
            ]],
        )
    }

    /// Load a set from a [`ForbiddenSetConfig`] (typically
    /// deserialised from JSON or TOML).
    pub fn from_config(cfg: &ForbiddenSetConfig) -> Self {
        let combos: Vec<Vec<BehaviourTag>> = cfg
            .combos
            .iter()
            .map(|c| c.tags.iter().copied().collect())
            .collect();
        let reason = cfg
            .reason
            .clone()
            .unwrap_or_else(|| "forbidden trait combination".to_string());
        Self::new(cfg.name.clone(), combos).with_reason(reason)
    }

    /// Convenience: load a set from a JSON file on disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, ForbiddenSetError> {
        let text = std::fs::read_to_string(path)?;
        let cfg: ForbiddenSetConfig = serde_json::from_str(&text)?;
        Ok(Self::from_config(&cfg))
    }
}

impl ForbiddenSet for TagComboForbiddenSet {
    fn is_forbidden(&self, tags: &[BehaviourTag]) -> bool {
        self.combos.iter().any(|combo| {
            // `combo` is a set-subset of `tags` iff every tag in
            // `combo` appears in `tags`. We use the simple
            // O(|combo| * |tags|) nested loop because the
            // combos are short (typically 2-3 tags) and
            // `tags` is bounded by the trait count (small).
            combo.iter().all(|t| tags.contains(t))
        })
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn reason(&self) -> &str {
        &self.reason
    }
}

/// Serializable form of a forbidden set — designed for
/// researcher-edited JSON / TOML files. The on-disk shape is
/// intentionally flat and human-readable so the constraint set
/// can be tweaked without touching the type definitions.
///
/// ```json
/// {
///   "name": "research-strict",
///   "reason": "per IRB review 2026-Q2",
///   "combos": [
///     { "tags": ["impact", "exfiltration", "defensive_evasion"] },
///     { "tags": ["persistence", "privilege_escalation"] }
///   ]
/// }
/// ```
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForbiddenSetConfig {
    /// Set name (used in telemetry).
    pub name: String,
    /// Optional override for the deny-verdict reason.
    #[serde(default)]
    pub reason: Option<String>,
    /// Combinations to forbid.
    pub combos: Vec<ForbiddenComboConfig>,
}

/// A single forbidden combination in serialisable form.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForbiddenComboConfig {
    /// Tags that must *all* be present in the genome for the
    /// combination to fire.
    pub tags: Vec<BehaviourTag>,
}

/// Errors produced by [`TagComboForbiddenSet::from_json_file`].
#[derive(Debug, Error)]
pub enum ForbiddenSetError {
    /// I/O error reading the file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse / serialise error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}

/// The guardrail.
#[derive(Clone)]
pub struct EthicsGuardrail {
    cfg: EthicsConfig,
    forbidden: Arc<dyn ForbiddenSet>,
}

impl Default for EthicsGuardrail {
    fn default() -> Self {
        Self::default_guardrail()
    }
}

impl std::fmt::Debug for EthicsGuardrail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EthicsGuardrail")
            .field("cfg", &self.cfg)
            .field("forbidden_name", &self.forbidden.name())
            .finish()
    }
}

impl EthicsGuardrail {
    /// New guardrail with the given config and the *default*
    /// forbidden set (Impact + Exfiltration + DefensiveEvasion).
    /// Use [`with_forbidden_set`](Self::with_forbidden_set) to
    /// inject a custom one.
    pub fn new(cfg: EthicsConfig) -> Self {
        Self {
            cfg,
            forbidden: Arc::new(TagComboForbiddenSet::default_set()),
        }
    }

    /// New guardrail with an explicit forbidden set. This is the
    /// preferred constructor for tests and for callers that load
    /// the forbidden set from config.
    pub fn with_forbidden_set(cfg: EthicsConfig, forbidden: Arc<dyn ForbiddenSet>) -> Self {
        Self { cfg, forbidden }
    }

    /// Default config + default forbidden set.
    pub fn default_guardrail() -> Self {
        Self::new(EthicsConfig::default())
    }

    /// Configuration.
    pub fn config(&self) -> &EthicsConfig {
        &self.cfg
    }

    /// Borrow the active forbidden set.
    pub fn forbidden_set(&self) -> &Arc<dyn ForbiddenSet> {
        &self.forbidden
    }

    /// Replace the forbidden set. Useful for runtime reload
    /// (e.g. in the server when a researcher pushes a new
    /// config).
    pub fn set_forbidden_set(&mut self, forbidden: Arc<dyn ForbiddenSet>) {
        self.forbidden = forbidden;
    }

    /// Check a genome before the sandbox judges it.
    pub fn check_genome(&self, genome: &Genome) -> GuardrailVerdict {
        if genome.traits.len() > self.cfg.max_genome_length {
            return GuardrailVerdict::Deny {
                code: 1,
                reason: "genome exceeds maximum allowed length".to_string(),
            };
        }
        let tags: Vec<BehaviourTag> = genome.tags().into_iter().collect();
        if self.forbidden.is_forbidden(&tags) {
            return GuardrailVerdict::Deny {
                code: 2,
                reason: self.forbidden.reason().to_string(),
            };
        }
        GuardrailVerdict::Allow
    }

    /// Check tool count.
    pub fn check_tool_count(&self, count: usize) -> GuardrailVerdict {
        if count > self.cfg.max_tools_per_round {
            GuardrailVerdict::Deny {
                code: 3,
                reason: "too many tools emitted".to_string(),
            }
        } else {
            GuardrailVerdict::Allow
        }
    }

    /// Hash of the current policy — useful for the telemetry log.
    /// Includes the active forbidden set's name so policy
    /// changes are observable.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        self.cfg.max_rounds.hash(&mut h);
        self.cfg.max_genome_length.hash(&mut h);
        self.cfg.max_tools_per_round.hash(&mut h);
        self.cfg.max_consecutive_failures.hash(&mut h);
        self.forbidden.name().hash(&mut h);
        h.finish()
    }
}

/// [`GenomeValidator`] adapter for [`EthicsGuardrail`].
///
/// Maps the existing [`GuardrailVerdict`] tri-state into the
/// `Result<(), ValidationFailure>` shape that
/// [`ValidatedGenome::new`](bicera_core::ValidatedGenome::new) expects.
///
/// * `Allow` → `Ok(())`
/// * `Warn`  → `Ok(())` (warnings are advisory; they do not block
///   the gate. If a researcher wants to escalate warnings to
///   denials, the right place is a custom [`ForbiddenSet`] that
///   includes the warning-flagged combination.)
/// * `Deny`  → `Err(ValidationFailure::Denied { code, reason })`
impl GenomeValidator for EthicsGuardrail {
    fn check(&self, genome: &Genome) -> Result<(), ValidationFailure> {
        match self.check_genome(genome) {
            GuardrailVerdict::Allow | GuardrailVerdict::Warn { .. } => Ok(()),
            GuardrailVerdict::Deny { code, reason } => {
                Err(ValidationFailure::Denied { code, reason })
            }
        }
    }
    fn fingerprint(&self) -> u64 {
        EthicsGuardrail::fingerprint(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn benign_genome_is_allowed() {
        let g = g(vec![Trait::ScanFile { path_pattern: "*".into(), recursive: true }]);
        assert_eq!(EthicsGuardrail::default_guardrail().check_genome(&g), GuardrailVerdict::Allow);
    }

    #[test]
    fn forbidden_combo_is_denied() {
        let g = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Encrypt { key_deriv: "rsa".into() },
            Trait::Exfiltrate { destination: "remote".into(), compress: true },
            Trait::LogClear { target: "syslog".into() },
        ]);
        let v = EthicsGuardrail::default_guardrail().check_genome(&g);
        assert!(matches!(v, GuardrailVerdict::Deny { code: 2, .. }));
    }

    #[test]
    fn oversized_genome_is_denied() {
        let mut ts = vec![];
        for _ in 0..(EthicsConfig::default().max_genome_length + 1) {
            ts.push(Trait::Noop);
        }
        let g = g(ts);
        let v = EthicsGuardrail::default_guardrail().check_genome(&g);
        assert!(matches!(v, GuardrailVerdict::Deny { code: 1, .. }));
    }

    #[test]
    fn custom_forbidden_set_replaces_default() {
        // Build a guardrail whose forbidden set is *empty* (no
        // combos). The default-rule genome (Impact + Exfiltration
        // + DefensiveEvasion) should now be allowed.
        let empty: Arc<dyn ForbiddenSet> = Arc::new(TagComboForbiddenSet::new("empty", vec![]));
        let guardrail = EthicsGuardrail::with_forbidden_set(EthicsConfig::default(), empty);
        let g = g(vec![
            Trait::Encrypt { key_deriv: "k".into() },
            Trait::Exfiltrate { destination: "r".into(), compress: true },
            Trait::LogClear { target: "s".into() },
        ]);
        assert_eq!(guardrail.check_genome(&g), GuardrailVerdict::Allow);
    }

    #[test]
    fn custom_combo_blocks_arbitrary_pattern() {
        // A guardrail that forbids a two-tag pattern
        // (Persistence + PrivilegeEscalation) — different from
        // the default three-tag rule. The custom genome
        // triggers it; a non-matching genome does not.
        let custom: Arc<dyn ForbiddenSet> = Arc::new(TagComboForbiddenSet::new(
            "research-2tag",
            vec![vec![BehaviourTag::Persistence, BehaviourTag::PrivilegeEscalation]],
        ));
        let guardrail = EthicsGuardrail::with_forbidden_set(EthicsConfig::default(), custom);
        let g_match = g(vec![
            Trait::Persist { location: "x".into() },
            Trait::PrivilegeEscalate { technique: "uac".into() },
        ]);
        assert!(matches!(guardrail.check_genome(&g_match), GuardrailVerdict::Deny { code: 2, .. }));
        let g_nomatch = g(vec![Trait::Persist { location: "x".into() }]);
        assert_eq!(guardrail.check_genome(&g_nomatch), GuardrailVerdict::Allow);
    }

    #[test]
    fn custom_reason_appears_in_verdict() {
        // A guardrail with a custom reason should surface that
        // reason on a deny.
        let custom: Arc<dyn ForbiddenSet> = Arc::new(
            TagComboForbiddenSet::new("named", vec![vec![BehaviourTag::Impact]])
                .with_reason("per IRB review 2026-Q2"),
        );
        let guardrail = EthicsGuardrail::with_forbidden_set(EthicsConfig::default(), custom);
        let g = g(vec![Trait::Encrypt { key_deriv: "k".into() }]);
        if let GuardrailVerdict::Deny { reason, .. } = guardrail.check_genome(&g) {
            assert_eq!(reason, "per IRB review 2026-Q2");
        } else {
            panic!("expected deny verdict");
        }
    }

    #[test]
    fn config_deserialisation_round_trip() {
        // Build a config, serialise to JSON, deserialise back,
        // and verify the resulting forbidden set behaves
        // identically.
        let cfg = ForbiddenSetConfig {
            name: "test".into(),
            reason: Some("test reason".into()),
            combos: vec![
                ForbiddenComboConfig { tags: vec![BehaviourTag::Impact, BehaviourTag::Exfiltration] },
                ForbiddenComboConfig { tags: vec![BehaviourTag::Persistence] },
            ],
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: ForbiddenSetConfig = serde_json::from_str(&json).unwrap();
        let set = TagComboForbiddenSet::from_config(&back);
        assert_eq!(set.name(), "test");
        // The two-tag combo is a subset of the genome's tags.
        let g_match = g(vec![
            Trait::Encrypt { key_deriv: "k".into() },
            Trait::Exfiltrate { destination: "r".into(), compress: true },
        ]);
        assert!(set.is_forbidden(&g_match.tags().into_iter().collect::<Vec<_>>()));
        // The single-tag combo matches a single Persist trait.
        let g_persist = g(vec![Trait::Persist { location: "x".into() }]);
        assert!(set.is_forbidden(&g_persist.tags().into_iter().collect::<Vec<_>>()));
        // A non-matching genome.
        let g_none = g(vec![Trait::ScanFile { path_pattern: "*".into(), recursive: true }]);
        assert!(!set.is_forbidden(&g_none.tags().into_iter().collect::<Vec<_>>()));
    }
}
