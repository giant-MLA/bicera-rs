//! Diversity enforcement for seed populations.
//!
//! Population collapse — where an evolutionary search converges
//! onto a single dominant strategy early in training — is a real
//! failure mode of GA / CMA-ES / PSO. The cheapest defence is to
//! refuse to admit more than `N` seeds that fall into the same
//! *bucket* (a coarse strategy descriptor) at seed time.
//!
//! ## Design
//!
//! The filter is generic over a *bucket function* the caller
//! provides. The bucket function maps an item to a small `usize`
//! — the "strategy id". Two items in the same bucket are
//! considered "the same strategy" by the diversity gate. The
//! agent that uses this module supplies a bucket function based
//! on whatever signal makes sense for its domain (dominant tag,
//! embedding argmax, action-sequence motif, etc.).
//!
//! The filter itself knows nothing about genomes, embeddings, or
//! tags — it's a pure data-shaping pass. This keeps
//! `bicera-wetware` decoupled from `bicera-datasets` (which owns
//! the embedding types) and from `bicera-core::ir`.
//!
//! Per the Chapter-three design (2026-06-09), the default cap is
//! `2` per bucket, both for the attacker and the defender. A
//! larger cap relaxes the gate; `1` would refuse all duplicates
//! and effectively deduplicate the seed library.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::Hash;

/// Configuration for the diversity filter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DiversityConfig {
    /// Maximum number of seeds admitted per bucket. `1` means
    /// "deduplicate the seed library by strategy". `0` is
    /// treated as "no diversity gate" (i.e. admit everything).
    pub per_bucket_cap: usize,
    /// Master switch. When `false`, the filter is a no-op and
    /// the input is returned unchanged (split into a degenerate
    /// "kept" with all entries and an empty "rejected" list).
    pub enabled: bool,
}

impl Default for DiversityConfig {
    fn default() -> Self {
        Self { per_bucket_cap: 2, enabled: true }
    }
}

impl DiversityConfig {
    /// Disabled configuration — the filter admits everything.
    pub fn disabled() -> Self {
        Self { per_bucket_cap: 0, enabled: false }
    }
}

/// Apply the diversity filter.
///
/// Returns `(kept, rejected)` in input order. The `kept` list
/// preserves input order. The `rejected` list contains the items
/// that the filter dropped because their bucket was full.
///
/// If `cfg.enabled` is `false`, every input goes into `kept`
/// and `rejected` is empty.
///
/// # Example
///
/// ```
/// use bicera_wetware::diversity::{filter_by_bucket, DiversityConfig};
///
/// let items = vec!["stealer", "stealer", "ransomware", "ransomware", "trojan"];
/// let bucket = |s: &&str| match *s {
///     "stealer" => 0,
///     "ransomware" => 1,
///     "trojan" => 2,
///     _ => 99,
/// };
/// let (kept, rejected) = filter_by_bucket(items, bucket, &DiversityConfig::default());
/// // Default cap is 2 — 1 stealer and 1 ransomware are kept,
/// // the rest are rejected.
/// assert_eq!(kept.len(), 2);
/// assert_eq!(rejected.len(), 3);
/// ```
pub fn filter_by_bucket<T, F>(items: Vec<T>, bucket: F, cfg: &DiversityConfig) -> (Vec<T>, Vec<T>)
where
    F: Fn(&T) -> usize,
{
    if !cfg.enabled || cfg.per_bucket_cap == 0 {
        return (items, Vec::new());
    }
    let mut counts: HashMap<usize, usize> = HashMap::new();
    let mut kept = Vec::with_capacity(items.len());
    let mut rejected = Vec::new();
    for item in items {
        let b = bucket(&item);
        let count = counts.entry(b).or_insert(0);
        if *count < cfg.per_bucket_cap {
            kept.push(item);
            *count += 1;
        } else {
            rejected.push(item);
        }
    }
    (kept, rejected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bucket_kind(item: &(&'static str, u8)) -> usize {
        // Bucket by the first letter of the kind name.
        item.0.as_bytes()[0] as usize
    }

    #[test]
    fn disabled_config_is_a_no_op() {
        let items = vec![("a", 1), ("a", 2), ("a", 3)];
        let (kept, rejected) = filter_by_bucket(items, bucket_kind, &DiversityConfig::disabled());
        assert_eq!(kept.len(), 3);
        assert!(rejected.is_empty());
    }

    #[test]
    fn cap_one_deduplicates() {
        let items = vec![("alpha", 1), ("alpha", 2), ("beta", 3), ("alpha", 4)];
        let (kept, rejected) = filter_by_bucket(items, bucket_kind, &DiversityConfig { per_bucket_cap: 1, enabled: true });
        // The bucket is "first letter"; alpha→'a', beta→'b'.
        // 'a' gets one, 'b' gets one; the other two alphas are
        // rejected.
        assert_eq!(kept.len(), 2);
        assert_eq!(rejected.len(), 2);
    }

    #[test]
    fn cap_two_keeps_two_per_bucket() {
        let items = vec![("alpha", 1), ("alpha", 2), ("alpha", 3), ("beta", 4), ("beta", 5)];
        let (kept, rejected) = filter_by_bucket(items, bucket_kind, &DiversityConfig { per_bucket_cap: 2, enabled: true });
        // Two 'a's kept, one rejected. Two 'b's kept, none rejected.
        assert_eq!(kept.len(), 4);
        assert_eq!(rejected.len(), 1);
    }

    #[test]
    fn empty_input_returns_empty() {
        let (kept, rejected): (Vec<i32>, Vec<i32>) =
            filter_by_bucket(Vec::new(), |x| *x as usize, &DiversityConfig::default());
        assert!(kept.is_empty());
        assert!(rejected.is_empty());
    }

    #[test]
    fn order_preserved_in_kept() {
        let items = vec![("zebra", 1), ("alpha", 2), ("zulu", 3), ("alpha", 4)];
        let (kept, _) = filter_by_bucket(items, bucket_kind, &DiversityConfig { per_bucket_cap: 1, enabled: true });
        // 'z' (zebra) first, 'a' (alpha) second.
        assert_eq!(kept[0].0, "zebra");
        assert_eq!(kept[1].0, "alpha");
    }
}
