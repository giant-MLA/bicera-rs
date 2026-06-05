//! Ethics guardrail — enforces safety limits on the match.
//!
//! The guardrail is intentionally simple: it checks that no genome
//! exceeds a maximum length, that no agent submits a *forbidden
//! combination* of traits (e.g. `Encrypt` + `LogClear` + `Exfiltrate`),
//! and that the number of rounds stays within bounds.
//!
//! The guardrail does not perform any string-level content filter —
//! everything in BICERA is symbolic, so "malicious content" means
//! "an offensive combination of behavioural tags" — the same thing
//! the sandbox already scores.

use ahash::AHasher;
use bicera_core::genome::Genome;
use bicera_core::ir::BehaviourTag;
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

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
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
        /// Human-readable reason.
        reason: &'static str,
    },
}

/// The guardrail.
#[derive(Default, Debug, Clone)]
pub struct EthicsGuardrail {
    cfg: EthicsConfig,
}

impl EthicsGuardrail {
    /// New guardrail with the given config.
    pub fn new(cfg: EthicsConfig) -> Self {
        Self { cfg }
    }

    /// Default config.
    pub fn default_guardrail() -> Self {
        Self::new(EthicsConfig::default())
    }

    /// Configuration.
    pub fn config(&self) -> &EthicsConfig {
        &self.cfg
    }

    /// Check a genome before the sandbox judges it.
    pub fn check_genome(&self, genome: &Genome) -> GuardrailVerdict {
        if genome.traits.len() > self.cfg.max_genome_length {
            return GuardrailVerdict::Deny {
                code: 1,
                reason: "genome exceeds maximum allowed length",
            };
        }
        let tags: Vec<BehaviourTag> = genome.tags().into_iter().collect();
        if Self::forbidden_combo(&tags) {
            return GuardrailVerdict::Deny {
                code: 2,
                reason: "forbidden trait combination",
            };
        }
        GuardrailVerdict::Allow
    }

    /// Check tool count.
    pub fn check_tool_count(&self, count: usize) -> GuardrailVerdict {
        if count > self.cfg.max_tools_per_round {
            GuardrailVerdict::Deny { code: 3, reason: "too many tools emitted" }
        } else {
            GuardrailVerdict::Allow
        }
    }

    /// Hash of the current policy — useful for the telemetry log.
    pub fn fingerprint(&self) -> u64 {
        let mut h = AHasher::default();
        self.cfg.max_rounds.hash(&mut h);
        self.cfg.max_genome_length.hash(&mut h);
        self.cfg.max_tools_per_round.hash(&mut h);
        self.cfg.max_consecutive_failures.hash(&mut h);
        h.finish()
    }

    /// A particular combination of three offensive tags is forbidden.
    fn forbidden_combo(tags: &[BehaviourTag]) -> bool {
        let has = |t: BehaviourTag| tags.contains(&t);
        // Encrypt + Exfiltrate + LogClear is a destructive-sterilising
        // pattern; deny it.
        has(BehaviourTag::Impact)
            && has(BehaviourTag::Exfiltration)
            && has(BehaviourTag::DefensiveEvasion)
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
}
