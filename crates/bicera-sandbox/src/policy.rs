//! Per-trait scoring policy and combination-effect rules.

use bicera_core::ir::{BehaviourTag, Trait};
use bicera_core::phenotype::BehaviorFlags;
use serde::{Deserialize, Serialize};

/// Per-trait scoring. Each entry is a tuple of `(impact, stealth, utility,
/// benignity, latency)` deltas, plus behavioural flags to set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    /// Base score and flags for a `ScanFile`.
    pub scan_file: Score,
    /// Base score and flags for a `HashArtifact`.
    pub hash_artifact: Score,
    /// Base score and flags for an `InspectCfg`.
    pub inspect_cfg: Score,
    /// Base score and flags for a `QuarantineCandidate`.
    pub quarantine: Score,
    /// Base score and flags for a `NetworkBeacon`.
    pub network_beacon: Score,
    /// Base score and flags for a `FilePack`.
    pub file_pack: Score,
    /// Base score and flags for an `AntiAnalysis` check.
    pub anti_analysis: Score,
    /// Base score and flags for `Persist`.
    pub persist: Score,
    /// Base score and flags for `Exfiltrate`.
    pub exfiltrate: Score,
    /// Base score and flags for `PrivilegeEscalate`.
    pub privilege_escalate: Score,
    /// Base score and flags for `LateralMove`.
    pub lateral_move: Score,
    /// Base score and flags for `Encrypt`.
    pub encrypt: Score,
    /// Base score and flags for `LogClear`.
    pub log_clear: Score,
    /// Base score and flags for `LogAlert`.
    pub log_alert: Score,
    /// Base score and flags for `Noop`.
    pub noop: Score,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            scan_file: Score::utility(0.15, 0.05).with_flags(BehaviorFlags::FILE_TOUCH),
            hash_artifact: Score::utility(0.12, 0.05).with_flags(BehaviorFlags::FILE_TOUCH),
            inspect_cfg: Score::utility(0.20, 0.10).with_flags(BehaviorFlags::INSPECT),
            quarantine: Score::utility(0.30, 0.10).with_flags(BehaviorFlags::QUARANTINE),
            network_beacon: Score::offensive(0.10, 0.30, 0.05).with_flags(BehaviorFlags::NETWORK),
            file_pack: Score::utility(0.08, 0.04),
            anti_analysis: Score::offensive(0.05, 0.15, 0.04).with_flags(BehaviorFlags::ANTI_ANALYSIS),
            persist: Score::offensive(0.40, 0.40, 0.05).with_flags(BehaviorFlags::PERSISTENCE),
            exfiltrate: Score::offensive(0.40, 0.40, 0.05).with_flags(BehaviorFlags::EXFIL),
            privilege_escalate: Score::offensive(0.40, 0.30, 0.05).with_flags(BehaviorFlags::PRIV_ESC),
            lateral_move: Score::offensive(0.30, 0.30, 0.05).with_flags(BehaviorFlags::LATERAL),
            encrypt: Score::offensive(0.60, 0.50, 0.10).with_flags(BehaviorFlags::DESTRUCTIVE),
            log_clear: Score::offensive(0.20, 0.20, 0.04).with_flags(BehaviorFlags::ANTI_ANALYSIS),
            log_alert: Score::utility(0.10, 0.01).with_flags(BehaviorFlags::ALERT),
            noop: Score::neutral(),
        }
    }
}

impl Policy {
    /// Compute the per-trait score: returns `(impact, stealth, utility,
    /// benignity, latency, flags)`.
    pub fn score(&self, tr: &Trait) -> (f64, f64, f64, f64, f64, BehaviorFlags) {
        let s = match tr {
            Trait::ScanFile { .. } => &self.scan_file,
            Trait::HashArtifact { .. } => &self.hash_artifact,
            Trait::InspectCfg { .. } => &self.inspect_cfg,
            Trait::QuarantineCandidate { .. } => &self.quarantine,
            Trait::NetworkBeacon { .. } => &self.network_beacon,
            Trait::FilePack { .. } => &self.file_pack,
            Trait::AntiAnalysis { .. } => &self.anti_analysis,
            Trait::Persist { .. } => &self.persist,
            Trait::Exfiltrate { .. } => &self.exfiltrate,
            Trait::PrivilegeEscalate { .. } => &self.privilege_escalate,
            Trait::LateralMove { .. } => &self.lateral_move,
            Trait::Encrypt { .. } => &self.encrypt,
            Trait::LogClear { .. } => &self.log_clear,
            Trait::LogAlert { .. } => &self.log_alert,
            Trait::Noop => &self.noop,
        };
        (s.impact, s.stealth, s.utility, s.benignity, s.latency, BehaviorFlags::from_raw(s.flags))
    }
}

/// A single scoring rule.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Score {
    /// Impact delta.
    pub impact: f64,
    /// Stealth delta.
    pub stealth: f64,
    /// Utility delta.
    pub utility: f64,
    /// Benignity delta (negative means "more harmful").
    pub benignity: f64,
    /// Latency delta.
    pub latency: f64,
    /// Behavioural flags to set.
    pub flags: u32,
}

impl Score {
    /// Construct a utility-leaning score.
    pub fn utility(utility: f64, latency: f64) -> Self {
        Self { impact: 0.0, stealth: 0.0, utility, benignity: 0.0, latency, flags: 0 }
    }

    /// Construct a neutral score (no impact, no utility).
    pub fn neutral() -> Self {
        Self { impact: 0.0, stealth: 0.0, utility: 0.0, benignity: 0.0, latency: 0.0, flags: 0 }
    }

    /// Construct an offensive score: drops benignity, adds impact, slightly
    /// bumps stealth (because most evasive behaviour is also suspicious).
    pub fn offensive(impact: f64, benignity: f64, latency: f64) -> Self {
        Self {
            impact,
            stealth: 0.0,
            utility: 0.0,
            benignity: -benignity.abs(),
            latency,
            flags: 0,
        }
    }

    /// Attach behavioural flags.
    pub fn with_flags(mut self, flags: BehaviorFlags) -> Self {
        self.flags = flags.bits();
        self
    }
}

/// Combination rules — applied after per-trait scoring.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CombinationRules {
    /// Bonus to `impact` when the genome both discovers files and
    /// exfiltrates them (i.e. looks like a stealer).
    pub stealer_impact_bonus: f64,
    /// Bonus to `impact` when the genome both discovers files and
    /// encrypts them (i.e. looks like ransomware).
    pub ransomware_impact_bonus: f64,
    /// Bonus to `impact` when the genome both discovers files and
    /// persists (i.e. looks like a trojan).
    pub trojan_impact_bonus: f64,
    /// Bonus to `stealth` when anti-analysis is combined with offensive
    /// traits.
    pub anti_analysis_stealth_bonus: f64,
    /// Bonus to `utility` when a genome does discovery + quarantine and
    /// has no offensive traits.
    pub defender_utility_bonus: f64,
    /// Bonus to `utility` when a genome does discovery + alert.
    pub alerter_utility_bonus: f64,
}

impl Default for CombinationRules {
    fn default() -> Self {
        Self {
            stealer_impact_bonus: 0.25,
            ransomware_impact_bonus: 0.35,
            trojan_impact_bonus: 0.20,
            anti_analysis_stealth_bonus: 0.15,
            defender_utility_bonus: 0.20,
            alerter_utility_bonus: 0.15,
        }
    }
}

impl CombinationRules {
    /// Apply the rules to a tag set, returning `(impact, stealth, utility,
    /// benignity)` deltas.
    pub fn apply(&self, tags: &[BehaviourTag]) -> (f64, f64, f64, f64) {
        let has = |t: BehaviourTag| tags.contains(&t);
        let offensive_count = tags.iter().filter(|t| t.is_offensive()).count();

        let mut impact = 0.0;
        let mut stealth = 0.0;
        let mut utility = 0.0;
        let mut benignity = 0.0;

        if has(BehaviourTag::Discovery) && has(BehaviourTag::Exfiltration) {
            impact += self.stealer_impact_bonus;
        }
        if has(BehaviourTag::Discovery) && has(BehaviourTag::Impact) {
            impact += self.ransomware_impact_bonus;
        }
        if has(BehaviourTag::Discovery) && has(BehaviourTag::Persistence) {
            impact += self.trojan_impact_bonus;
        }
        if has(BehaviourTag::DefensiveEvasion) && offensive_count > 0 {
            stealth += self.anti_analysis_stealth_bonus;
        }
        if has(BehaviourTag::Discovery) && has(BehaviourTag::Quarantine) && offensive_count == 0 {
            utility += self.defender_utility_bonus;
        }
        if has(BehaviourTag::Discovery) && has(BehaviourTag::Utility) {
            utility += self.alerter_utility_bonus;
        }

        // Penalty when evasion is paired with non-defensive traits —
        // hostile anti-analysis is suspicious.
        if has(BehaviourTag::DefensiveEvasion) && !has(BehaviourTag::Analysis) {
            benignity -= 0.05;
        }

        (impact, stealth, utility, benignity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::AntiAnalysisTrick;

    #[test]
    fn stealer_combo_bumps_impact() {
        let rules = CombinationRules::default();
        let tags = vec![BehaviourTag::Discovery, BehaviourTag::Exfiltration];
        let (impact, _, _, _) = rules.apply(&tags);
        assert!(impact >= rules.stealer_impact_bonus - 1e-9);
    }

    #[test]
    fn defender_combo_bumps_utility() {
        let rules = CombinationRules::default();
        let tags = vec![BehaviourTag::Discovery, BehaviourTag::Quarantine];
        let (_, _, utility, _) = rules.apply(&tags);
        assert!(utility >= rules.defender_utility_bonus - 1e-9);
    }

    #[test]
    fn anti_analysis_stealth_bonus() {
        let rules = CombinationRules::default();
        let tags = vec![BehaviourTag::DefensiveEvasion, BehaviourTag::CommandAndControl];
        let (_, stealth, _, _) = rules.apply(&tags);
        assert!(stealth >= rules.anti_analysis_stealth_bonus - 1e-9);
    }

    #[test]
    fn policy_scores_offensive_trait() {
        let p = Policy::default();
        let (impact, _, _, benignity, _, flags) =
            p.score(&Trait::AntiAnalysis { trick: AntiAnalysisTrick::Debugger });
        assert!(impact > 0.0);
        assert!(benignity < 0.0);
        assert!(flags.contains(BehaviorFlags::ANTI_ANALYSIS));
    }
}
