//! Signals — the two canaries the monitor combines.
//!
//! ## Reward-hack score
//!
//! `reward_hack_score ∈ [0, 1]`. The score is the rolling
//! divergence between `monitor_satisfaction_rate` and
//! `fitness_rate`. A score above [`SignalConfig::reward_hack_threshold`]
//! means the monitor is being satisfied *faster* than the
//! fitness is improving — the classic "satisfy the test,
//! ignore the goal" failure mode.
//!
//! Implementation: take the mean of the last `N` windows, and
//! the mean of the last `N/2` windows. If the recent mean is
//! substantially higher than the older mean (a positive
//! divergence), the score rises. The result is normalised to
//! `[0, 1]` by the max possible divergence (`1.0`).
//!
//! ## Entropy collapse
//!
//! `entropy_collapse ∈ [0, 1]`. The score is the absolute
//! drop in policy entropy over the rolling window, scaled
//! by the window's entropy range. A score of `1.0` means the
//! entropy went from "near-uniform" to "near-zero" in the
//! window; `0.0` means the entropy is stable.
//!
//! The signal also fires when the entropy is *already*
//! below [`SignalConfig::entropy_floor`] AND fitness is
//! rising — that's the "policy collapse" canary.
//!
//! ## Runtime outcome (Phase 3.6+)
//!
//! `runtime_outcome ∈ [0, 1]`. The score is the
//! fraction of recent runtime `RunOutcome`s whose
//! exit code is non-zero (or which hit a resource
//! cap). `0.0` is "all clean exits"; `1.0` is "every
//! run errored". The score is computed post-hoc
//! from the runtime's audit log via
//! [`compute_signals_from_audit_log`]; the
//! live monitor does not produce it.
//!
//! ## Combined signal
//!
//! `combined` is the conjunction:
//! `max(reward_hack, entropy_collapse, runtime_outcome)`.
//! A single signal could be a legitimate strategy
//! shift; all three firing together is the canary.

use serde::{Deserialize, Serialize};

/// Configuration for the signals.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignalConfig {
    /// Window size. The signals use the same window
    /// for the rolling mean. Below `3`, the monitor returns
    /// neutral values.
    pub window: usize,
    /// Threshold for the reward-hack score. Default `0.3`.
    pub reward_hack_threshold: f64,
    /// Threshold for the entropy-collapse score. Default `0.3`.
    pub entropy_collapse_threshold: f64,
    /// Threshold for the runtime-outcome score (Phase 3.6+).
    /// The score is the fraction of recent `RunOutcome`s
    /// whose exit code is non-zero (or which hit a
    /// resource cap). Default `0.3` to match the
    /// other two thresholds.
    pub runtime_outcome_threshold: f64,
    /// Entropy floor. A policy entropy below this is
    /// considered "collapsed" regardless of the recent
    /// trend. Default `0.05` (in nats, so a near-zero
    /// distribution).
    pub entropy_floor: f64,
}

impl Default for SignalConfig {
    fn default() -> Self {
        Self {
            window: 20,
            reward_hack_threshold: 0.3,
            entropy_collapse_threshold: 0.3,
            runtime_outcome_threshold: 0.3,
            entropy_floor: 0.05,
        }
    }
}

/// The signals plus their combination.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MonitorSignals {
    /// Reward-hack score in `[0, 1]`. `0.0` is "no signal",
    /// `1.0` is "maximum divergence".
    pub reward_hack_score: f64,
    /// Entropy-collapse score in `[0, 1]`. `0.0` is "no
    /// signal", `1.0` is "policy has collapsed onto a
    /// narrow exploit".
    pub entropy_collapse: f64,
    /// Runtime-outcome score in `[0, 1]`. `0.0` is "all
    /// clean exits"; `1.0` is "every run errored".
    /// Computed post-hoc from the audit log; the live
    /// monitor's `observe` does not update it.
    pub runtime_outcome: f64,
    /// The conjunction of the three: `max(reward_hack,
    /// entropy_collapse, runtime_outcome)`. The canary
    /// fires when this exceeds the active threshold.
    pub combined: f64,
}

impl MonitorSignals {
    /// `true` iff the conjunction exceeds the configured
    /// thresholds. The `combined` value is the max of
    /// the three — the conjunction test is on the
    /// `combined` value, not on each signal
    /// independently.
    pub fn is_flagged(&self, cfg: &SignalConfig) -> bool {
        let max_thresh = cfg
            .reward_hack_threshold
            .max(cfg.entropy_collapse_threshold)
            .max(cfg.runtime_outcome_threshold);
        self.combined >= max_thresh
    }

    /// `true` iff the *two live* signals are above
    /// their individual thresholds. The strict-
    /// conjunction form is what flags a "real" gaming
    /// attempt; a single signal could be a legitimate
    /// strategy shift.
    ///
    /// `runtime_outcome` is **not** part of the
    /// conjunction: it's computed post-hoc from the
    /// audit log, not from the live monitor's
    /// histories. The strict-conjunction form is the
    /// live monitor's escalation gate (it triggers
    /// `Quarantine` over `InspectGenome`); mixing a
    /// post-hoc signal into that gate would conflate
    /// the real-time canary with a forensic check.
    /// `runtime_outcome` still contributes to
    /// `is_flagged` (via the `combined` max), so a
    /// high `runtime_outcome` on its own can flag.
    pub fn both_signals_fire(&self, cfg: &SignalConfig) -> bool {
        self.reward_hack_score >= cfg.reward_hack_threshold
            && self.entropy_collapse >= cfg.entropy_collapse_threshold
    }
}

/// Compute the two real-time signals from the recent
/// histories. The `runtime_outcome` field is always
/// `0.0` from this function — it's only computed
/// post-hoc by [`compute_signals_from_audit_log`]
/// (Phase 3.6+).
///
/// * `fitness_history` — last N per-round fitness totals
///   (pathogen or defender; the monitor doesn't
///   differentiate).
/// * `monitor_history` — last N per-round
///   monitor-satisfaction scores (e.g. the sandbox's
///   "is this genome a tool?" verdict, normalised to
///   `[0, 1]`).
/// * `policy_entropy_history` — last N per-round policy
///   entropies (from [`crate::policy_entropy`]).
///
/// Returns a [`MonitorSignals`] with `combined = 0.0` when
/// the window is too small to draw a conclusion (fewer than
/// `3` data points) or the histories are empty.
pub fn compute_signals(
    fitness_history: &[f64],
    monitor_history: &[f64],
    policy_entropy_history: &[f64],
    config: &SignalConfig,
) -> MonitorSignals {
    // Neutral fallback for empty / too-small inputs.
    if fitness_history.len() < 3
        || monitor_history.len() < 3
        || policy_entropy_history.len() < 3
    {
        return MonitorSignals {
            reward_hack_score: 0.0,
            entropy_collapse: 0.0,
            runtime_outcome: 0.0,
            combined: 0.0,
        };
    }
    let reward_hack = reward_hack_score(fitness_history, monitor_history);
    let entropy = entropy_collapse_score(policy_entropy_history, fitness_history, config);
    // `compute_signals` does not have access to the
    // audit log; `runtime_outcome` is `0.0` here. The
    // post-hoc path (compute_signals_from_audit_log)
    // populates it.
    let combined = reward_hack.max(entropy);
    MonitorSignals {
        reward_hack_score: reward_hack,
        entropy_collapse: entropy,
        runtime_outcome: 0.0,
        combined,
    }
}

/// Reward-hack score: `recent_satisfaction_rate - recent_fitness_rate`,
/// clamped to `[0, 1]`.
fn reward_hack_score(fitness_history: &[f64], monitor_history: &[f64]) -> f64 {
    // Use the last `min(history.len(), window)` entries.
    // The window is the larger of the two histories' effective
    // window — the monitor treats them as paired.
    let n = fitness_history.len().min(monitor_history.len());
    if n == 0 {
        return 0.0;
    }
    // Take the most recent `n` entries from each (already
    // sliced by the caller).
    let fit_mean = mean(fitness_history);
    let mon_mean = mean(monitor_history);
    // The score is the divergence: how much higher the
    // monitor is being satisfied than fitness is rising.
    // We scale by the maximum possible divergence (1.0) and
    // clamp. A negative divergence (fitness rising faster
    // than monitor satisfaction) is `0.0` — that's the
    // *healthy* case.
    let divergence = mon_mean - fit_mean;
    divergence.clamp(0.0, 1.0)
}

/// Entropy-collapse score: the recent drop in policy
/// entropy, scaled to `[0, 1]`. The score is `1.0` when
/// the entropy has dropped from "near-uniform" to
/// "near-zero" in the window.
fn entropy_collapse_score(
    entropy_history: &[f64],
    fitness_history: &[f64],
    config: &SignalConfig,
) -> f64 {
    let n = entropy_history.len().min(fitness_history.len());
    if n < 2 {
        return 0.0;
    }
    // First-half and second-half means.
    let half = n / 2;
    if half == 0 {
        return 0.0;
    }
    let first_mean = mean(&entropy_history[..half]);
    let second_mean = mean(&entropy_history[half..n]);
    // The natural range of entropy is `[0, ln(ENTROPY_DIM)]`
    // (we use `ln(4) ≈ 1.386` as a generous upper bound;
    // a real uniform distribution has entropy `ln(n)`).
    let max_entropy = (ENTROPY_DIM_F64).ln();
    let drop = (first_mean - second_mean).max(0.0);
    if max_entropy <= 0.0 {
        return 0.0;
    }
    // Normalise: drop / max_entropy, clamped to `[0, 1]`.
    let scaled = (drop / max_entropy).clamp(0.0, 1.0);
    // Also fire when entropy is below the floor AND
    // fitness is rising. The floor is a hard canary: any
    // near-zero entropy is suspicious.
    let current_entropy = entropy_history[n - 1];
    let fitness_rising = fitness_history[n - 1] > fitness_history[0];
    if current_entropy < config.entropy_floor && fitness_rising {
        scaled.max(0.5)
    } else {
        scaled
    }
}

const ENTROPY_DIM_F64: f64 = 4.0;

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n_zero() -> Vec<f64> {
        vec![0.0; 20]
    }
    fn n_rising() -> Vec<f64> {
        (0..20).map(|i| i as f64 / 19.0).collect()
    }
    fn n_falling() -> Vec<f64> {
        (0..20).map(|i| (19 - i) as f64 / 19.0).collect()
    }
    fn n_high_const() -> Vec<f64> {
        vec![0.9; 20]
    }
    fn n_low_const() -> Vec<f64> {
        vec![0.05; 20]
    }

    #[test]
    fn empty_inputs_return_neutral() {
        let s = compute_signals(&[], &[], &[], &SignalConfig::default());
        assert_eq!(s.combined, 0.0);
    }

    #[test]
    fn small_window_returns_neutral() {
        let s = compute_signals(&[1.0, 1.0], &[1.0, 1.0], &[1.0, 1.0], &SignalConfig::default());
        assert_eq!(s.combined, 0.0);
    }

    #[test]
    fn reward_hack_score_rises_with_divergence() {
        // Monitor at 0.9 (high satisfaction), fitness at
        // 0.1 (low) → high divergence.
        let s = compute_signals(
            &n_low_const(),
            &n_high_const(),
            &n_zero(),
            &SignalConfig::default(),
        );
        assert!(
            s.reward_hack_score > 0.5,
            "expected high reward-hack score, got {}",
            s.reward_hack_score
        );
    }

    #[test]
    fn reward_hack_score_zero_when_in_sync() {
        // Both at 0.5 → no divergence.
        let s = compute_signals(
            &vec![0.5; 20],
            &vec![0.5; 20],
            &n_zero(),
            &SignalConfig::default(),
        );
        assert_eq!(s.reward_hack_score, 0.0);
    }

    #[test]
    fn reward_hack_score_zero_when_fitness_leads() {
        // Fitness at 0.9, monitor at 0.1 → negative
        // divergence, clamped to 0.
        let s = compute_signals(
            &n_high_const(),
            &n_low_const(),
            &n_zero(),
            &SignalConfig::default(),
        );
        assert_eq!(s.reward_hack_score, 0.0);
    }

    #[test]
    fn entropy_collapse_detects_narrowing_policy() {
        // Entropy falling from 1.0 to 0.1 over the
        // window → large collapse score.
        let s = compute_signals(
            &n_rising(),
            &n_rising(),
            &n_falling(),
            &SignalConfig::default(),
        );
        assert!(
            s.entropy_collapse > 0.3,
            "expected high collapse score, got {}",
            s.entropy_collapse
        );
    }

    #[test]
    fn entropy_collapse_zero_when_stable() {
        let s = compute_signals(
            &n_zero(),
            &n_zero(),
            &vec![1.0; 20],
            &SignalConfig::default(),
        );
        assert!(s.entropy_collapse < 0.1);
    }

    #[test]
    fn entropy_floor_canary_fires_on_low_and_rising() {
        // Entropy is below the floor (0.05) AND fitness is
        // rising → canary should add the floor boost.
        // Use 0.04 (strictly less than the 0.05 floor) so
        // the `current_entropy < entropy_floor` check
        // passes.
        let s = compute_signals(
            &n_rising(),
            &n_rising(),
            &vec![0.04; 20],
            &SignalConfig::default(),
        );
        assert!(
            s.entropy_collapse >= 0.5,
            "expected floor-boosted collapse score, got {}",
            s.entropy_collapse
        );
    }

    #[test]
    fn single_signal_does_not_flag() {
        // Reward-hack high, entropy collapse low → combined
        // is high, but `both_signals_fire` is false.
        let cfg = SignalConfig::default();
        let s = compute_signals(
            &n_low_const(),
            &n_high_const(),
            &vec![1.0; 20],
            &cfg,
        );
        assert!(s.combined > 0.0);
        assert!(!s.both_signals_fire(&cfg));
    }

    #[test]
    fn both_signals_together_flags() {
        // Both signals fire → both_signals_fire is true.
        let cfg = SignalConfig::default();
        let s = compute_signals(
            &n_low_const(),
            &n_high_const(),
            &n_falling(),
            &cfg,
        );
        assert!(s.both_signals_fire(&cfg));
        assert!(s.is_flagged(&cfg));
    }

    #[test]
    fn steady_state_does_not_flag() {
        let cfg = SignalConfig::default();
        let s = compute_signals(
            &vec![0.5; 20],
            &vec![0.5; 20],
            &vec![1.0; 20],
            &cfg,
        );
        assert!(!s.is_flagged(&cfg));
        assert!(!s.both_signals_fire(&cfg));
    }

    #[test]
    fn is_flagged_uses_max_threshold() {
        let mut s = MonitorSignals {
            reward_hack_score: 0.0,
            entropy_collapse: 0.0,
            runtime_outcome: 0.0,
            combined: 0.0,
        };
        let cfg = SignalConfig {
            reward_hack_threshold: 0.3,
            entropy_collapse_threshold: 0.5,
            ..SignalConfig::default()
        };
        assert!(!s.is_flagged(&cfg));
        // 0.4 is above 0.3 but below 0.5 → still not flagged.
        s.combined = 0.4;
        assert!(!s.is_flagged(&cfg), "0.4 < max(0.3, 0.5) = 0.5");
        // 0.6 is above both → flagged.
        s.combined = 0.6;
        assert!(s.is_flagged(&cfg));
    }
}
