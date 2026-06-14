//! Core sandbox judge.

use crate::ml::MlScoringConfig;
use crate::observation::Observation;
use crate::policy::{CombinationRules, Policy};
use bicera_core::fitness::clamp_unit;
use bicera_core::genome::Genome;
use bicera_core::ir::{BehaviourTag, SymbolicAction};
use bicera_core::phenotype::{BehaviorFlags, Phenotype, Scores};
use bicera_core::Result;
use serde::{Deserialize, Serialize};

/// Configuration knobs for the sandbox.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SandboxConfig {
    /// Per-trait scoring policy.
    pub policy: Policy,
    /// Combination-effect rules.
    pub rules: CombinationRules,
    /// A base "evasion threshold" used to decide whether a pathogen
    /// passed or failed quarantine detection. Higher ⇒ harder to evade.
    pub detection_threshold: f64,
    /// Maximum genome length we are willing to evaluate. Longer genomes
    /// are rejected with an error.
    pub max_genome_length: usize,
    /// Optional ML-scoring configuration (Phase 2+). When enabled and
    /// a model path is set, `MlScoringSandbox` uses the trained model
    /// for scoring; on any failure (file missing, schema mismatch,
    /// inference error), the wrapper falls back to the symbolic
    /// sandbox. `#[serde(default)]` keeps older JSON without this
    /// field deserialisable.
    #[serde(default)]
    pub ml_scoring: MlScoringConfig,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            policy: Policy::default(),
            rules: CombinationRules::default(),
            detection_threshold: 0.55,
            max_genome_length: 64,
            ml_scoring: MlScoringConfig::default(),
        }
    }
}

/// The sandbox interface.
pub trait Sandbox: Send + Sync {
    /// Judge a genome and return a phenotype.
    fn judge(&self, genome: &Genome) -> Result<Phenotype>;
    /// Produce a side-channel observation (used by the memory graph).
    fn observe(&self, genome: &Genome) -> Observation;
    /// Decide whether a genome is quarantined.
    fn quarantine(&self, genome: &Genome) -> bool;
}

/// The reference implementation: deterministic, no I/O.
#[derive(Clone, Debug)]
pub struct SymbolicSandbox {
    cfg: SandboxConfig,
}

impl SymbolicSandbox {
    /// Build a new sandbox with the given configuration.
    pub fn new(cfg: SandboxConfig) -> Self {
        Self { cfg }
    }

    /// Build a sandbox with default configuration.
    pub fn default_sandbox() -> Self {
        Self::new(SandboxConfig::default())
    }

    /// Build the same sandbox used by the CLI's `demo` command.
    pub fn demo() -> Self {
        Self::new(SandboxConfig::default())
    }

    /// Borrow the configuration.
    pub fn config(&self) -> &SandboxConfig {
        &self.cfg
    }

    /// Internal judge, factored out for testing.
    fn judge_inner(&self, genome: &Genome) -> Result<Phenotype> {
        if genome.traits.len() > self.cfg.max_genome_length {
            return Err(bicera_core::error::BiceraError::SafetyLimit(format!(
                "genome length {} exceeds max {}",
                genome.traits.len(),
                self.cfg.max_genome_length
            )));
        }

        // Per-trait contributions.
        let mut impact = 0.0_f64;
        let mut stealth = 0.5_f64; // start neutral
        let mut utility = 0.0_f64;
        let mut benignity = 1.0_f64;
        let mut latency = 0.0_f64;
        let mut flags = BehaviorFlags::NONE;
        let mut actions = Vec::with_capacity(genome.traits.len());

        for tr in &genome.traits {
            let (d_impact, d_stealth, d_utility, d_benignity, d_latency, d_flags) = self.cfg.policy.score(tr);

            // Apply the trait's tags to flags.
            flags |= d_flags;
            actions.push(SymbolicAction::from_trait(tr));

            // Track combo-relevant traits.
            impact += d_impact;
            stealth += d_stealth;
            utility += d_utility;
            benignity += d_benignity;
            latency += d_latency;
        }

        // Combination effects.
        let tags: Vec<BehaviourTag> = genome.tags().into_iter().collect();
        let (c_impact, c_stealth, c_utility, c_benignity) = self.cfg.rules.apply(&tags);
        impact += c_impact;
        stealth += c_stealth;
        utility += c_utility;
        benignity += c_benignity;

        // Clamp to [0, 1].
        impact = clamp_unit(impact);
        stealth = clamp_unit(stealth);
        utility = clamp_unit(utility);
        benignity = clamp_unit(benignity);
        latency = clamp_unit(latency);

        let quarantined = self.evaluate_quarantine(&tags, benignity, stealth);
        let verdict = self.render_verdict(&tags, &Phenotype {
            actions: actions.clone(),
            behaviors: flags,
            scores: Scores { impact, stealth, utility, benignity, latency, quarantined },
            verdict: String::new(),
        });

        Ok(Phenotype {
            actions,
            behaviors: flags,
            scores: Scores { impact, stealth, utility, benignity, latency, quarantined },
            verdict,
        })
    }

    fn evaluate_quarantine(
        &self,
        tags: &[BehaviourTag],
        benignity: f64,
        stealth: f64,
    ) -> bool {
        // A genome is *quarantined* (i.e. caught by the immune system)
        // when its effective detection score exceeds the threshold.
        let offensive = tags.iter().filter(|t| t.is_offensive()).count() as f64;
        let detection_score = (1.0 - benignity).max(0.0) * 0.7
            + (1.0 - stealth).max(0.0) * 0.3
            + (offensive / 8.0).min(0.5);
        detection_score >= self.cfg.detection_threshold
    }

    fn render_verdict(&self, tags: &[BehaviourTag], p: &Phenotype) -> String {
        let benign = p.scores.benignity;
        let impact = p.scores.impact;
        let utility = p.scores.utility;
        let tag_list: Vec<&'static str> = tags
            .iter()
            .map(|t| match t {
                BehaviourTag::Discovery => "discovery",
                BehaviourTag::Analysis => "analysis",
                BehaviourTag::Quarantine => "quarantine",
                BehaviourTag::CommandAndControl => "c2",
                BehaviourTag::Utility => "utility",
                BehaviourTag::DefensiveEvasion => "evasion",
                BehaviourTag::Persistence => "persist",
                BehaviourTag::Exfiltration => "exfil",
                BehaviourTag::PrivilegeEscalation => "privesc",
                BehaviourTag::LateralMovement => "lateral",
                BehaviourTag::Impact => "impact",
                BehaviourTag::Neutral => "neutral",
            })
            .collect();

        let role = if p.scores.quarantined {
            "QUARANTINED"
        } else if p.is_pathogen() {
            "PATHOGEN"
        } else if p.is_tool() {
            "TOOL"
        } else {
            "AMBIGUOUS"
        };

        format!(
            "{role} [tags={:?}, benignity={:.2}, impact={:.2}, utility={:.2}]",
            tag_list, benign, impact, utility
        )
    }
}

impl Sandbox for SymbolicSandbox {
    fn judge(&self, genome: &Genome) -> Result<Phenotype> {
        self.judge_inner(genome)
    }

    fn observe(&self, genome: &Genome) -> Observation {
        let p = self.judge_inner(genome).unwrap_or_else(|_| Phenotype {
            actions: vec![],
            behaviors: BehaviorFlags::NONE,
            scores: Scores::default(),
            verdict: "rejected".into(),
        });
        Observation::from(genome, &p)
    }

    fn quarantine(&self, genome: &Genome) -> bool {
        match self.judge_inner(genome) {
            Ok(p) => p.scores.quarantined,
            Err(_) => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::{HashAlgo, QuarantineStrategy, Trait};

    fn g(traits: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), traits, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn benign_genome_is_a_tool() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "*.log".into(), recursive: true },
            Trait::LogAlert { severity: 3, channel: "ops".into() },
        ]);
        let p = sb.judge(&genome).unwrap();
        assert!(p.is_tool());
        assert!(!p.scores.quarantined);
    }

    #[test]
    fn persistence_is_a_pathogen() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Persist { location: "registry".into() },
        ]);
        let p = sb.judge(&genome).unwrap();
        assert!(p.is_pathogen() || p.scores.quarantined);
    }

    #[test]
    fn combo_quarantine_and_exfil_is_stealer() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::HashArtifact { algo: HashAlgo::Blake3, salt: Some(1) },
            Trait::Exfiltrate { destination: "remote".into(), compress: true },
        ]);
        let p = sb.judge(&genome).unwrap();
        assert!(p.scores.impact > 0.5);
    }

    #[test]
    fn combo_encrypt_and_discovery_is_ransomware() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Encrypt { key_deriv: "rsa-aes".into() },
        ]);
        let p = sb.judge(&genome).unwrap();
        assert!(p.scores.impact > 0.5);
    }

    #[test]
    fn long_genome_is_rejected() {
        let mut cfg = SandboxConfig::default();
        cfg.max_genome_length = 2;
        let sb = SymbolicSandbox::new(cfg);
        let genome = g(vec![
            Trait::Noop,
            Trait::Noop,
            Trait::Noop,
        ]);
        assert!(sb.judge(&genome).is_err());
    }

    #[test]
    fn quarantine_uses_anti_analysis_to_evade() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![
            Trait::AntiAnalysis { trick: bicera_core::ir::AntiAnalysisTrick::Debugger },
            Trait::NetworkBeacon { freq: 1, target: "remote".into() },
        ]);
        let p = sb.judge(&genome).unwrap();
        // Anti-analysis should at least make detection uncertain.
        assert!(p.scores.stealth >= 0.4);
    }

    #[test]
    fn default_sandbox_handles_quarantine_trait() {
        let sb = SymbolicSandbox::default_sandbox();
        let genome = g(vec![Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove }]);
        let p = sb.judge(&genome).unwrap();
        assert!(p.is_tool());
    }
}
