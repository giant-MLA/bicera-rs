//! Trait embeddings — small (4-8D) dense vectors learned from
//! co-occurrence in the hand-crafted seed genomes.
//!
//! Why this exists: tag-Jaccard similarity treats every tag as
//! equidistant, so `CommandAndControl` and `Persistence` are no
//! more similar than either is to `Utility`. The user-facing
//! intuition is that some tags are semantically closer than
//! others, and a learned embedding captures that.
//!
//! ## Training
//!
//! Given a corpus of genomes (the hand-crafted seeds from
//! `bicera-attacker::seed` and the defender's templates), build
//! a trait × trait co-occurrence matrix `M` where
//! `M[i][j] = # genomes containing both trait i and trait j`.
//! Then run power iteration on the symmetric matrix `M^T M` to
//! extract the top-`dim` eigenvectors, which form the embedding
//! basis.
//!
//! For our 15-trait problem the matrix is 15×15, the top
//! eigenvector is the stationary distribution of the
//! co-occurrence random walk, and the second-and-later
//! eigenvectors capture the next-largest modes of variation
//! (e.g. "offensive vs defensive", "mobility vs stationary").
//!
//! The training is deterministic — given the same seed
//! genomes, the same `dim`, and the same RNG seed (used only
//! for the initial random vector in power iteration), the same
//! embeddings come out. We use a fixed seed by default; callers
//! can override via [`TraitEmbeddings::train_from_seeds`].

use bicera_core::ir::Trait;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// The 15 Trait variants the corpus is built over. We
/// enumerate them explicitly so the matrix layout is stable
/// across runs (no dependence on `HashMap` iteration order).
pub const TRAIT_INDEX: &[fn(&Trait) -> bool] = &[
    |t| matches!(t, Trait::ScanFile { .. }),
    |t| matches!(t, Trait::HashArtifact { .. }),
    |t| matches!(t, Trait::InspectCfg { .. }),
    |t| matches!(t, Trait::QuarantineCandidate { .. }),
    |t| matches!(t, Trait::NetworkBeacon { .. }),
    |t| matches!(t, Trait::FilePack { .. }),
    |t| matches!(t, Trait::AntiAnalysis { .. }),
    |t| matches!(t, Trait::Persist { .. }),
    |t| matches!(t, Trait::Exfiltrate { .. }),
    |t| matches!(t, Trait::PrivilegeEscalate { .. }),
    |t| matches!(t, Trait::LateralMove { .. }),
    |t| matches!(t, Trait::Encrypt { .. }),
    |t| matches!(t, Trait::LogClear { .. }),
    |t| matches!(t, Trait::LogAlert { .. }),
    |t| matches!(t, Trait::Noop),
];

/// Number of trait variants. Compile-time assertion that the
/// index table above is complete.
pub const NUM_TRAITS: usize = 15;
const _: () = assert!(TRAIT_INDEX.len() == NUM_TRAITS);

/// A set of learned trait embeddings. The `vectors` field
/// is row-major, with `vectors[i]` being the `dim`-dimensional
/// embedding of the trait at index `i` in [`TRAIT_INDEX`].
#[derive(Clone, Debug)]
pub struct TraitEmbeddings {
    /// Embedding dimension.
    pub dim: usize,
    /// Row-major `NUM_TRAITS × dim` matrix.
    pub vectors: Vec<Vec<f64>>,
}

impl TraitEmbeddings {
    /// Train embeddings from a corpus of genomes. Each genome
    /// is a slice of `Trait`; the co-occurrence matrix is built
    /// by adding +1 to `M[i][j]` for every pair `(i, j)` of
    /// distinct trait indices in the genome, plus +1 to the
    /// diagonal for self-co-occurrence.
    ///
    /// `dim` is the embedding dimension; values in `[4, 8]` are
    /// sensible for the 15-trait problem.
    pub fn train_from_seeds(genomes: &[Vec<Trait>], dim: usize) -> Self {
        assert!(dim > 0 && dim <= NUM_TRAITS, "dim must be in 1..=NUM_TRAITS");
        // 1. Build the symmetric co-occurrence matrix.
        let mut m = vec![vec![0.0_f64; NUM_TRAITS]; NUM_TRAITS];
        for genome in genomes {
            // Resolve each trait to its index.
            let idxs: Vec<usize> = genome
                .iter()
                .filter_map(|t| trait_index(t))
                .collect();
            // Symmetric: add +1 to (i, j) and (j, i) for every pair,
            // and +1 to (i, i) for self-co-occurrence.
            for &i in &idxs {
                m[i][i] += 1.0;
                for &j in &idxs {
                    if i != j {
                        m[i][j] += 1.0;
                    }
                }
            }
        }
        // 2. Form M^T M (symmetric) and extract the top `dim`
        //    eigenvectors via power iteration with orthogonal
        //    deflation. Each eigenvector becomes one column of
        //    the embedding.
        let mtm = mat_mul(&m, &m);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(dim);
        for k in 0..dim {
            // Power iteration with a deterministic initial vector
            // (we don't want random seeds in a research pipeline).
            let init: Vec<f64> = (0..NUM_TRAITS)
                .map(|i| ((i as f64 + k as f64 + 1.0) * 0.1).sin())
                .collect();
            let v = power_iteration(&mtm, &init, 200, &basis);
            basis.push(v);
        }
        // 3. Project the original trait rows onto the basis to
        //    produce the embeddings. Trait i's embedding is the
        //    `dim`-vector of dot products `M[i] · basis[k]`.
        let mut vectors = vec![vec![0.0_f64; dim]; NUM_TRAITS];
        for i in 0..NUM_TRAITS {
            for k in 0..dim {
                let mut acc = 0.0;
                for j in 0..NUM_TRAITS {
                    acc += m[i][j] * basis[k][j];
                }
                vectors[i][k] = acc;
            }
        }
        // 4. L2-normalise each row so cosine similarity is
        //    well-defined.
        for row in vectors.iter_mut() {
            let norm: f64 = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 0.0 {
                for v in row.iter_mut() {
                    *v /= norm;
                }
            }
        }
        Self { dim, vectors }
    }

    /// The embedding of a single trait, or an empty slice if the
    /// trait isn't in our index (shouldn't happen, but is
    /// defensive).
    pub fn embedding_of(&self, t: &Trait) -> &[f64] {
        match trait_index(t) {
            Some(i) => &self.vectors[i],
            None => &[],
        }
    }

    /// Embedding of an observation: the L2-normalised mean of its
    /// traits' embeddings. This makes multi-trait observations
    /// directly comparable via cosine.
    ///
    /// Takes a slice of [`Trait`]s (e.g. the genome's trait
    /// list) and looks each one up in the index. For an
    /// observation's [`BehaviourTag`] set (which is what the
    /// memory graph stores), use
    /// [`observation_embedding_from_tags`](Self::observation_embedding_from_tags).
    pub fn observation_embedding(&self, traits: &[Trait]) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        let mut acc = vec![0.0_f64; self.dim];
        let mut n = 0_usize;
        for t in traits {
            let emb = self.embedding_of(t);
            if emb.is_empty() {
                continue;
            }
            for (i, v) in emb.iter().enumerate() {
                if i < self.dim {
                    acc[i] += *v;
                }
            }
            n += 1;
        }
        if n > 0 {
            for v in acc.iter_mut() {
                *v /= n as f64;
            }
        }
        // L2-normalise.
        let norm: f64 = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in acc.iter_mut() {
                *v /= norm;
            }
        }
        acc
    }

    /// Embedding of an observation from its [`BehaviourTag`] set.
    /// The memory graph stores observations with a tag set
    /// (not a trait list), so this is the version called from
    /// the graph. Each tag is mapped to the embedding of the
    /// first trait variant that bears it (see [`TRAIT_INDEX`]).
    pub fn observation_embedding_from_tags(
        &self,
        tags: &[bicera_core::ir::BehaviourTag],
    ) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        let mut acc = vec![0.0_f64; self.dim];
        let mut n = 0_usize;
        for tag in tags {
            if let Some(i) = canonical_trait_for_tag(*tag) {
                let emb = &self.vectors[i];
                for (k, v) in emb.iter().enumerate() {
                    if k < self.dim {
                        acc[k] += *v;
                    }
                }
                n += 1;
            }
        }
        if n > 0 {
            for v in acc.iter_mut() {
                *v /= n as f64;
            }
        }
        let norm: f64 = acc.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in acc.iter_mut() {
                *v /= norm;
            }
        }
        acc
    }

    /// Cosine similarity between two observation embeddings.
    /// Both arguments are assumed to already be L2-normalised
    /// (i.e. produced by [`observation_embedding`](Self::observation_embedding)).
    pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        let mut dot = 0.0;
        for (x, y) in a.iter().zip(b.iter()) {
            dot += *x * *y;
        }
        // Clamp to [-1, 1] to defend against floating-point drift.
        dot.clamp(-1.0, 1.0)
    }

    /// Stable hash of the embedding table — useful for
    /// telemetry / cache keys.
    pub fn fingerprint(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.dim.hash(&mut h);
        for row in &self.vectors {
            for v in row {
                v.to_bits().hash(&mut h);
            }
        }
        h.finish()
    }
}

/// Resolve a trait to its index in [`TRAIT_INDEX`].
fn trait_index(t: &Trait) -> Option<usize> {
    for (i, pred) in TRAIT_INDEX.iter().enumerate() {
        if pred(t) {
            return Some(i);
        }
    }
    None
}

/// Map a [`BehaviourTag`] to the canonical trait index. The
/// mapping follows the same enum-variant order as
/// [`TRAIT_INDEX`]: the *first* trait variant that bears the
/// given tag wins. Used by
/// [`TraitEmbeddings::observation_embedding_from_tags`] so
/// observations (which only carry tags) can be embedded
/// without re-deriving the trait list.
fn canonical_trait_for_tag(tag: bicera_core::ir::BehaviourTag) -> Option<usize> {
    use bicera_core::ir::BehaviourTag as T;
    match tag {
        T::Discovery => Some(0),         // ScanFile
        T::Analysis => Some(2),          // InspectCfg
        T::Quarantine => Some(3),        // QuarantineCandidate
        T::CommandAndControl => Some(4), // NetworkBeacon
        T::Utility => Some(5),           // FilePack
        T::DefensiveEvasion => Some(6),  // AntiAnalysis
        T::Persistence => Some(7),       // Persist
        T::Exfiltration => Some(8),      // Exfiltrate
        T::PrivilegeEscalation => Some(9), // PrivilegeEscalate
        T::LateralMovement => Some(10),  // LateralMove
        T::Impact => Some(11),           // Encrypt
        T::Neutral => Some(14),          // Noop
    }
}

/// Multiply two square matrices. Used to form `M^T M`.
fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    let mut out = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

/// Power iteration with orthogonal deflation. Finds the
/// eigenvector of `a` that is *most orthogonal* to every
/// already-found basis vector — that gives the next-largest
/// eigenvalue of `a` after the ones whose eigenvectors are
/// already in `prev_basis`.
fn power_iteration(
    a: &[Vec<f64>],
    init: &[f64],
    n_iters: usize,
    prev_basis: &[Vec<f64>],
) -> Vec<f64> {
    let n = a.len();
    debug_assert_eq!(init.len(), n);
    let mut v = normalise(init);
    for _ in 0..n_iters {
        // v_new = A * v
        let mut v_new = vec![0.0_f64; n];
        for i in 0..n {
            for j in 0..n {
                v_new[i] += a[i][j] * v[j];
            }
        }
        // Orthogonalise against prev_basis (Gram-Schmidt).
        for b in prev_basis {
            let mut proj = 0.0;
            for j in 0..n {
                proj += v_new[j] * b[j];
            }
            for j in 0..n {
                v_new[j] -= proj * b[j];
            }
        }
        v = normalise(&v_new);
        if v.iter().all(|x| x.abs() < 1e-12) {
            // Defensive: if we collapsed to zero, return the
            // last init.
            return normalise(init);
        }
    }
    v
}

/// L2-normalise a vector in place and return it.
fn normalise(v: &[f64]) -> Vec<f64> {
    let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::{
        AntiAnalysisTrick, HashAlgo, PackAlgo, QuarantineStrategy,
    };

    fn stealer() -> Vec<Trait> {
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::HashArtifact { algo: HashAlgo::Blake3, salt: Some(1) },
            Trait::Exfiltrate { destination: "remote".into(), compress: true },
        ]
    }
    fn ransomware() -> Vec<Trait> {
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Encrypt { key_deriv: "rsa-aes".into() },
        ]
    }
    fn trojan() -> Vec<Trait> {
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: false },
            Trait::Persist { location: "service:foo".into() },
        ]
    }
    fn worm() -> Vec<Trait> {
        vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::LateralMove { target: "peer-0".into() },
            Trait::PrivilegeEscalate { technique: "uac_bypass".into() },
        ]
    }
    fn noop() -> Vec<Trait> {
        vec![Trait::Noop, Trait::Noop, Trait::Noop]
    }
    fn evasive() -> Vec<Trait> {
        vec![
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::Timing },
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::Debugger },
            Trait::AntiAnalysis { trick: AntiAnalysisTrick::SandboxArtefact },
        ]
    }
    fn packer() -> Vec<Trait> {
        vec![
            Trait::FilePack { algo: PackAlgo::Deflate },
            Trait::LogAlert { severity: 1, channel: "ops".into() },
            Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove },
        ]
    }

    #[test]
    fn training_produces_deterministic_embeddings() {
        let corpus: Vec<Vec<Trait>> = vec![
            stealer(), ransomware(), trojan(), worm(), noop(), evasive(), packer(),
        ];
        let a = TraitEmbeddings::train_from_seeds(&corpus, 4);
        let b = TraitEmbeddings::train_from_seeds(&corpus, 4);
        assert_eq!(a.dim, 4);
        assert_eq!(a.vectors.len(), NUM_TRAITS);
        for i in 0..NUM_TRAITS {
            assert_eq!(a.vectors[i], b.vectors[i], "row {i} differs between runs");
        }
    }

    #[test]
    fn observation_embedding_is_unit_norm() {
        let corpus: Vec<Vec<Trait>> = vec![stealer(), ransomware(), worm()];
        let emb = TraitEmbeddings::train_from_seeds(&corpus, 4);
        let v = emb.observation_embedding(&stealer());
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9, "expected unit norm, got {norm}");
    }

    #[test]
    fn cosine_in_unit_cube() {
        let corpus: Vec<Vec<Trait>> = vec![stealer(), ransomware(), worm()];
        let emb = TraitEmbeddings::train_from_seeds(&corpus, 4);
        let a = emb.observation_embedding(&stealer());
        let b = emb.observation_embedding(&stealer());
        let c = emb.observation_embedding(&worm());
        let self_sim = TraitEmbeddings::cosine(&a, &b);
        let cross_sim = TraitEmbeddings::cosine(&a, &c);
        assert!((self_sim - 1.0).abs() < 1e-9, "self-similarity should be 1.0");
        assert!(cross_sim <= 1.0 && cross_sim >= -1.0);
    }

    #[test]
    fn similar_observations_score_higher_than_dissimilar() {
        // Stealer and ransomware both share ScanFile. Stealer
        // and noop have nothing in common. Embeddings should
        // capture this: similarity(stealer, ransomware) >
        // similarity(stealer, noop).
        let corpus: Vec<Vec<Trait>> = vec![
            stealer(), ransomware(), trojan(), worm(), noop(), evasive(), packer(),
        ];
        let emb = TraitEmbeddings::train_from_seeds(&corpus, 4);
        let a = emb.observation_embedding(&stealer());
        let b = emb.observation_embedding(&ransomware());
        let n = emb.observation_embedding(&noop());
        let s_ab = TraitEmbeddings::cosine(&a, &b);
        let s_an = TraitEmbeddings::cosine(&a, &n);
        assert!(
            s_ab > s_an,
            "expected stealer-ransomware similarity > stealer-noop, got {s_ab} vs {s_an}"
        );
    }
}
