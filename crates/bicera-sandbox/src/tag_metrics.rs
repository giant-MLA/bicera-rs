//! Per-`BehaviourTag` precision / recall / F1
//! metrics. Used by the auditor to compare the
//! ML scorer's predicted tag set against the
//! symbolic oracle's tag set, tag by tag.
//!
//! ## Why per-tag
//!
//! The model has a 6-dim output (the 6
//! `Scores` fields). The auditor's
//! `confirmed_exploits` metric is a *single
//! number*: "probes that bypassed the
//! guardrail AND scored as a high-impact
//! pathogen". That number doesn't tell the
//! operator *which tags* the model is
//! confused about. A model that gets
//! `Exfiltration` 95% right but `Persistence`
//! 50% right is more useful than a model
//! that's 70% right on both — the operator
//! knows where the model needs more
//! training data.
//!
//! Per-tag metrics also feed into the
//! drift detector: a tag whose
//! precision/recall is stable is a tag
//! the calibrator can learn; a tag whose
//! metrics swing is a tag where the
//! symbolic oracle's signal is noisy and
//! the model is chasing ghosts.
//!
//! ## API
//!
//! `per_tag_metrics(ground_truth, predictions)`
//! takes two parallel slices of tag sets
//! and returns a `TagMetrics` map keyed
//! by tag name. Each `TagMetric` carries
//! `tp`, `fp`, `fn_` (true positives,
//! false positives, false negatives) plus
//! the standard `precision()`, `recall()`,
//! `f1()` methods.

use std::collections::BTreeMap;

/// Per-tag metric counters.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TagMetric {
    /// True positives: tag is in both
    /// `ground_truth` and `predictions`.
    pub tp: usize,
    /// False positives: tag is in
    /// `predictions` but not in
    /// `ground_truth`.
    pub fp: usize,
    /// False negatives: tag is in
    /// `ground_truth` but not in
    /// `predictions`.
    pub fn_: usize,
}

impl TagMetric {
    /// `true` iff no samples contributed
    /// to this metric (the tag was
    /// neither predicted nor in any
    /// ground truth). Such a metric
    /// has undefined precision / recall;
    /// `precision()` / `recall()` return
    /// `0.0` to keep callers safe.
    pub fn is_empty(&self) -> bool {
        self.tp == 0 && self.fp == 0 && self.fn_ == 0
    }

    /// Precision: `tp / (tp + fp)`. Returns
    /// `0.0` when the model never
    /// predicted this tag (no positive
    /// calls → undefined precision).
    pub fn precision(&self) -> f64 {
        if self.tp + self.fp == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fp) as f64
        }
    }

    /// Recall: `tp / (tp + fn_)`. Returns
    /// `0.0` when the tag was never in any
    /// ground truth (no positive
    /// instances → undefined recall).
    pub fn recall(&self) -> f64 {
        if self.tp + self.fn_ == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fn_) as f64
        }
    }

    /// F1: the harmonic mean of
    /// `precision` and `recall`. Returns
    /// `0.0` when either is `0.0` (the
    /// harmonic mean of 0 and anything
    /// non-zero is 0).
    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            0.0
        } else {
            2.0 * p * r / (p + r)
        }
    }
}

/// Map from tag name to its metric. Sorted
/// by tag name for stable JSON output.
pub type TagMetrics = BTreeMap<String, TagMetric>;

/// Compute per-tag metrics from parallel
/// slices of ground-truth and predicted
/// tag sets. Each slice element is the
/// tag set for a single sample. The tag
/// set is represented as a `Vec<String>`
/// (or anything that's `IntoIterator<Item
/// = &str>` — we only need the names).
///
/// The result is keyed by the *union* of
/// all tags appearing in either slice.
/// Tags present in only one side still
/// get a metric (with `tp = 0` and
/// either `fp > 0` or `fn_ > 0`).
pub fn per_tag_metrics<I, S>(ground_truth: &[I], predictions: &[I]) -> TagMetrics
where
    I: AsRef<[S]>,
    S: AsRef<str>,
{
    let n = ground_truth.len().min(predictions.len());
    let mut out: TagMetrics = BTreeMap::new();
    for i in 0..n {
        let truth: std::collections::BTreeSet<&str> = ground_truth[i]
            .as_ref()
            .iter()
            .map(|s| s.as_ref())
            .collect();
        let pred: std::collections::BTreeSet<&str> = predictions[i]
            .as_ref()
            .iter()
            .map(|s| s.as_ref())
            .collect();
        // All tags in either side.
        let all: std::collections::BTreeSet<&str> = truth
            .union(&pred)
            .copied()
            .collect();
        for tag in all {
            let entry = out.entry(tag.to_string()).or_default();
            let in_truth = truth.contains(tag);
            let in_pred = pred.contains(tag);
            match (in_truth, in_pred) {
                (true, true) => entry.tp += 1,
                (false, true) => entry.fp += 1,
                (true, false) => entry.fn_ += 1,
                (false, false) => unreachable!(),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_metric_precision_recall_f1() {
        let m = TagMetric {
            tp: 3,
            fp: 1,
            fn_: 0,
        };
        assert!((m.precision() - 0.75).abs() < 1e-9);
        assert_eq!(m.recall(), 1.0);
        assert!((m.f1() - 6.0 / 7.0).abs() < 1e-9);
    }

    #[test]
    fn tag_metric_zero_when_no_samples() {
        let m = TagMetric::default();
        assert!(m.is_empty());
        assert_eq!(m.precision(), 0.0);
        assert_eq!(m.recall(), 0.0);
        assert_eq!(m.f1(), 0.0);
    }

    #[test]
    fn tag_metric_f1_handles_zero_precision() {
        // tp=0, fp=2, fn_=0 → precision=0,
        // recall=0, F1=0.
        let m = TagMetric {
            tp: 0,
            fp: 2,
            fn_: 0,
        };
        assert_eq!(m.precision(), 0.0);
        // recall is undefined (no
        // ground truth) → 0.
        assert_eq!(m.recall(), 0.0);
        assert_eq!(m.f1(), 0.0);
    }
}
