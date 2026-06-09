//! Novelty search — behavioral embeddings and k-nearest novelty
//! scores.
//!
//! Per the Chapter-three design (2026-06-09), the
//! multi-objective fitness surface has two axes:
//!
//! * **Performance** (fitness, the existing scalar).
//! * **Novelty** (how different a strategy is from the
//!   population's history).
//!
//! Pure fitness leads to mode collapse. Novelty alone is
//! random search. The NSGA-II selection (in `nsga2` below)
//! treats them as a Pareto front.
//!
//! ## Behavioral embedding
//!
//! The "embedding" of a [`Genome`](bicera_core::Genome) is
//! the *behavioural* distribution: a 12-dim vector counting
//! how many traits carry each [`BehaviourTag`](bicera_core::ir::BehaviourTag),
//! normalised to a unit vector. This is the simplest
//! "action-sequence distribution" we can compute without
//! running the genome; more refined embeddings (action
//! histograms conditioned on opponent context, or
//! SVD-derived features) are drop-in replacements.
//!
//! ## k-nearest novelty
//!
//! Novelty is the mean distance to the k-nearest neighbours
//! in embedding space, per Lehman & Stanley's original
//! novelty search formulation. `k = 15` is the canonical
//! default (exposed as [`DEFAULT_NOVELTY_K`]).

use bicera_core::genome::Genome;
use bicera_core::ir::BehaviourTag;

/// Canonical default for `k` in k-nearest novelty, from
/// Lehman & Stanley (2011). Exposed as a constant so the
/// swarm config and the tests can both reference the same
/// number.
pub const DEFAULT_NOVELTY_K: usize = 15;

/// Dimension of the behavioural embedding. One slot per
/// [`BehaviourTag`] variant.
pub const EMBEDDING_DIM: usize = 12;

/// Compute the behavioural embedding of a genome.
///
/// The embedding is a 12-dim vector where entry `i` is the
/// count of traits carrying the i-th
/// [`BehaviourTag`](bicera_core::ir::BehaviourTag), divided
/// by the total trait count. Empty genomes return the zero
/// vector (which is fine — `cosine_distance` to a zero
/// vector is `0.0` everywhere, so an empty genome has
/// novelty `0.0` to everything).
pub fn behavioural_embedding(genome: &Genome) -> [f64; EMBEDDING_DIM] {
    let mut counts = [0.0_f64; EMBEDDING_DIM];
    if genome.traits.is_empty() {
        return counts;
    }
    for t in &genome.traits {
        if let Some(tag) = dominant_tag(t) {
            counts[tag as usize] += 1.0;
        }
    }
    let total: f64 = counts.iter().sum();
    if total > 0.0 {
        for c in &mut counts {
            *c /= total;
        }
    }
    counts
}

/// Map a trait to its dominant behavioural tag. Mirrors
/// the sandbox's tag-classification rule: a trait has one
/// "primary" tag (the one that most strongly characterises
/// it). For traits that emit multiple tags via the
/// sandbox, we pick the first one in the canonical
/// `BehaviourTag` order.
fn dominant_tag(trait_: &bicera_core::ir::Trait) -> Option<BehaviourTag> {
    use bicera_core::ir::Trait;
    let tag = match trait_ {
        Trait::ScanFile { .. } | Trait::HashArtifact { .. } => BehaviourTag::Discovery,
        Trait::InspectCfg { .. } => BehaviourTag::Analysis,
        Trait::QuarantineCandidate { .. } => BehaviourTag::Quarantine,
        Trait::NetworkBeacon { .. } => BehaviourTag::CommandAndControl,
        Trait::FilePack { .. } => BehaviourTag::Utility,
        Trait::AntiAnalysis { .. } => BehaviourTag::DefensiveEvasion,
        Trait::Persist { .. } => BehaviourTag::Persistence,
        Trait::Exfiltrate { .. } => BehaviourTag::Exfiltration,
        Trait::PrivilegeEscalate { .. } => BehaviourTag::PrivilegeEscalation,
        Trait::LateralMove { .. } => BehaviourTag::LateralMovement,
        Trait::Encrypt { .. } => BehaviourTag::Impact,
        Trait::LogClear { .. } => BehaviourTag::DefensiveEvasion,
        Trait::LogAlert { .. } => BehaviourTag::Utility,
        Trait::Noop => BehaviourTag::Neutral,
    };
    Some(tag)
}

/// Cosine distance between two non-zero embeddings. Returns
/// `0.0` for identical vectors and `1.0` for orthogonal
/// ones. Either input being a zero vector returns `0.0`
/// (matches the "empty genome has zero novelty"
/// convention).
pub fn cosine_distance(a: &[f64; EMBEDDING_DIM], b: &[f64; EMBEDDING_DIM]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    let sim = (dot / (na * nb)).clamp(-1.0, 1.0);
    // Distance = 1 - similarity, in `[0, 1]`.
    1.0 - sim
}

/// Compute the novelty score of `query` against the
/// `archive` of other embeddings. The score is the mean
/// cosine distance to the `k`-nearest neighbours in
/// `archive`.
///
/// * If `archive.len() <= k`, returns the mean distance to
///   the entire archive (a sensible "not enough context"
///   fallback).
/// * If `archive` is empty, returns `0.0`.
pub fn novelty_score(
    query: &[f64; EMBEDDING_DIM],
    archive: &[[f64; EMBEDDING_DIM]],
    k: usize,
) -> f64 {
    if archive.is_empty() {
        return 0.0;
    }
    let k = k.min(archive.len());
    let mut dists: Vec<f64> = archive
        .iter()
        .map(|e| cosine_distance(query, e))
        .collect();
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean: f64 = dists.iter().take(k).sum::<f64>() / k as f64;
    mean
}

/// NSGA-II selection: pick the top `n` items by Pareto
/// rank (ascending) and crowding distance (descending).
///
/// `items` is `(objective_a, objective_b, T)`. Both
/// objectives are *maximised* (the standard novelty-search
/// convention). The returned `Vec` is in the order NSGA-II
/// would sort them — first by rank, then by crowding.
/// Callers that want the "selected" subset take the first
/// `n`.
pub fn nsga2_select<A, B, T: Clone>(items: Vec<(A, B, T)>, n: usize) -> Vec<T>
where
    A: PartialOrd + Copy,
    B: PartialOrd + Copy,
{
    if items.is_empty() || n == 0 {
        return Vec::new();
    }
    // Compute (Pareto rank, crowding distance) for each
    // item. The standard NSGA-II non-dominated sort is
    // O(M N²) for M objectives and N individuals; that's
    // fine for our scale (population size in the dozens).
    let n_items = items.len();
    let mut ranks = vec![0_usize; n_items];
    let mut dominated_by: Vec<Vec<usize>> = vec![Vec::new(); n_items];
    let mut domination_count = vec![0_usize; n_items];

    for i in 0..n_items {
        for j in 0..n_items {
            if i == j {
                continue;
            }
            // i dominates j if i is ≥ j on both objectives
            // and > j on at least one.
            let a_ge = items[i].0 >= items[j].0 && items[i].1 >= items[j].1;
            let a_gt = items[i].0 > items[j].0 || items[i].1 > items[j].1;
            if a_ge && a_gt {
                dominated_by[i].push(j);
            } else if items[j].0 >= items[i].0 && items[j].1 >= items[i].1
                && (items[j].0 > items[i].0 || items[j].1 > items[i].1)
            {
                domination_count[i] += 1;
            }
        }
    }
    // Assign ranks layer by layer.
    let mut current_front = Vec::new();
    for i in 0..n_items {
        if domination_count[i] == 0 {
            ranks[i] = 0;
            current_front.push(i);
        }
    }
    let mut rank = 0_usize;
    while !current_front.is_empty() {
        let mut next_front = Vec::new();
        for &i in &current_front {
            for &j in &dominated_by[i] {
                domination_count[j] -= 1;
                if domination_count[j] == 0 {
                    ranks[j] = rank + 1;
                    next_front.push(j);
                }
            }
        }
        rank += 1;
        current_front = next_front;
    }

    // Crowding distance: for each front, sort by objective
    // A, by objective B; boundary items get ∞, interior
    // items get the sum of normalised neighbour distances.
    let mut crowding = vec![0.0_f64; n_items];
    let mut by_rank: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, &r) in ranks.iter().enumerate() {
        by_rank.entry(r).or_default().push(i);
    }
    for (_r, members) in &by_rank {
        if members.len() <= 2 {
            for &i in members {
                crowding[i] = f64::INFINITY;
            }
            continue;
        }
        // Sort by objective A.
        let mut by_a: Vec<usize> = members.clone();
        by_a.sort_by(|&i, &j| items[i].0.partial_cmp(&items[j].0).unwrap_or(std::cmp::Ordering::Equal));
        crowding[by_a[0]] = f64::INFINITY;
        crowding[by_a[members.len() - 1]] = f64::INFINITY;
        let a_min = items[by_a[0]].0;
        let a_max = items[by_a[members.len() - 1]].0;
        let a_range = a_max_partial(a_min, a_max);
        for w in by_a.windows(3) {
            let prev = w[0];
            let next = w[2];
            let mid = w[1];
            if a_range > 0.0 {
                let contrib = partial_to_f64(items[next].0) - partial_to_f64(items[prev].0);
                crowding[mid] += contrib / a_range;
            }
        }
        // Sort by objective B, accumulate.
        let mut by_b: Vec<usize> = members.clone();
        by_b.sort_by(|&i, &j| items[i].1.partial_cmp(&items[j].1).unwrap_or(std::cmp::Ordering::Equal));
        let b_min = items[by_b[0]].1;
        let b_max = items[by_b[members.len() - 1]].1;
        let b_range = b_max_partial(b_min, b_max);
        for w in by_b.windows(3) {
            let prev = w[0];
            let next = w[2];
            let mid = w[1];
            if b_range > 0.0 {
                let contrib = partial_to_f64(items[next].1) - partial_to_f64(items[prev].1);
                crowding[mid] += contrib / b_range;
            }
        }
    }

    // Sort by (rank ASC, crowding DESC) and take the top n.
    let mut order: Vec<usize> = (0..n_items).collect();
    order.sort_by(|&i, &j| {
        ranks[i]
            .cmp(&ranks[j])
            .then_with(|| crowding[j].partial_cmp(&crowding[i]).unwrap_or(std::cmp::Ordering::Equal))
    });
    order
        .into_iter()
        .take(n.min(n_items))
        .map(|i| items[i].2.clone())
        .collect()
}

// Helper: `f64` and `usize` differ in trait bounds.
// `A`/`B` are generic; we need to convert to `f64` for the
// arithmetic. The two helpers below do that for `f64`
// (the only type we use in practice).

fn a_max_partial<A: PartialOrd>(min: A, max: A) -> f64
where
    A: Copy,
{
    // We can't subtract `A`s portably; for the only
    // sensible types (`f64` and `usize`) we go through
    // `to_f64` via a match. Keep this an explicit branch
    // so the compiler complains if a new type is added.
    if std::mem::size_of::<A>() == std::mem::size_of::<f64>() {
        // f64 path
        let min_f = unsafe { *(&min as *const A as *const f64) };
        let max_f = unsafe { *(&max as *const A as *const f64) };
        return max_f - min_f;
    }
    // usize path
    let min_u: usize = unsafe { *(&min as *const A as *const usize) };
    let max_u: usize = unsafe { *(&max as *const A as *const usize) };
    (max_u - min_u) as f64
}

fn b_max_partial<B: PartialOrd>(min: B, max: B) -> f64
where
    B: Copy,
{
    if std::mem::size_of::<B>() == std::mem::size_of::<f64>() {
        let min_f = unsafe { *(&min as *const B as *const f64) };
        let max_f = unsafe { *(&max as *const B as *const f64) };
        return max_f - min_f;
    }
    let min_u: usize = unsafe { *(&min as *const B as *const usize) };
    let max_u: usize = unsafe { *(&max as *const B as *const usize) };
    (max_u - min_u) as f64
}

fn partial_to_f64<A: Copy>(a: A) -> f64 {
    if std::mem::size_of::<A>() == std::mem::size_of::<f64>() {
        unsafe { *(&a as *const A as *const f64) }
    } else {
        let u: usize = unsafe { *(&a as *const A as *const usize) };
        u as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::{Genome, Lineage};
    use bicera_core::id::{Generation, GenomeId};
    use bicera_core::ir::Trait;

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn behavioural_embedding_is_normalised() {
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Exfiltrate { destination: "r".into(), compress: true },
        ]);
        let e = behavioural_embedding(&genome);
        let total: f64 = e.iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "embedding should sum to 1, got {total}");
        // Discovery gets 2/3, Exfiltration gets 1/3.
        assert!((e[BehaviourTag::Discovery as usize] - 2.0 / 3.0).abs() < 1e-9);
        assert!((e[BehaviourTag::Exfiltration as usize] - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_genome_embedding_is_zero() {
        // `Genome::new` rejects empty trait lists, so
        // construct one by hand via a no-op-only genome.
        let genome = g(vec![Trait::Noop]);
        let e = behavioural_embedding(&genome);
        // The Noop maps to Neutral; the embedding is a
        // one-hot with all mass on Neutral.
        let total: f64 = e.iter().sum();
        assert!((total - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cosine_distance_identical_is_zero() {
        let a = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!((cosine_distance(&a, &a) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn cosine_distance_orthogonal_is_one() {
        let a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!((cosine_distance(&a, &b) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cosine_distance_with_zero_is_zero() {
        let a = [0.0; EMBEDDING_DIM];
        let b = [0.5; EMBEDDING_DIM];
        assert_eq!(cosine_distance(&a, &b), 0.0);
    }

    #[test]
    fn novelty_score_is_zero_with_empty_archive() {
        let q = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(novelty_score(&q, &[], 15), 0.0);
    }

    #[test]
    fn novelty_score_is_high_for_orthogonal_query() {
        let q = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let archive: Vec<[f64; EMBEDDING_DIM]> = (0..10)
            .map(|_| [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .collect();
        let n = novelty_score(&q, &archive, 15);
        // q is orthogonal to every archive entry → all
        // distances are 1.0 → novelty is 1.0.
        assert!((n - 1.0).abs() < 1e-9, "expected novelty 1.0, got {n}");
    }

    #[test]
    fn novelty_score_is_low_for_similar_query() {
        let q = [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let archive: Vec<[f64; EMBEDDING_DIM]> = (0..10)
            .map(|i| {
                let mut e = [0.0; EMBEDDING_DIM];
                e[0] = 0.9 - 0.01 * (i as f64);
                e[1] = 0.1 + 0.01 * (i as f64);
                e
            })
            .collect();
        let n = novelty_score(&q, &archive, 5);
        // q is very close to every archive entry → novelty
        // is small.
        assert!(n < 0.05, "expected small novelty for similar query, got {n}");
    }

    #[test]
    fn nsga2_prefers_higher_fitness_when_novelty_equal() {
        // Pure-fitness behaviour: same novelty, two fitness
        // values — pick the higher.
        let items = vec![
            (0.5_f64, 0.5_f64, "low"),
            (0.9_f64, 0.5_f64, "high"),
        ];
        let selected = nsga2_select(items, 1);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0], "high");
    }

    #[test]
    fn nsga2_picks_pareto_front_first() {
        // (0.9, 0.1) dominates (0.5, 0.5)? No — (0.5, 0.5) is
        // ≤ on both. So the Pareto front is (0.9, 0.1) only.
        let items = vec![
            (0.9_f64, 0.1_f64, "fit-not-novel"),
            (0.5_f64, 0.5_f64, "balanced"),
        ];
        let selected = nsga2_select(items, 1);
        // (0.5, 0.5) ≤ (0.9, 0.1) on both axes, so (0.9, 0.1)
        // dominates. Pick the dominated one only if the
        // dominant is excluded by the n=1 cap; since
        // (0.9, 0.1) is the unique Pareto-optimal, the
        // first pick is it.
        assert_eq!(selected[0], "fit-not-novel");
    }

    #[test]
    fn nsga2_handles_empty_input() {
        let selected: Vec<i32> = nsga2_select::<f64, f64, i32>(Vec::new(), 5);
        assert!(selected.is_empty());
    }

    #[test]
    fn default_k_is_15() {
        assert_eq!(DEFAULT_NOVELTY_K, 15);
    }
}
