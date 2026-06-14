//! Hand-rolled MLP that learns to predict a genome's
//! `Scores` from a bag-of-traits encoding (Phase 2).
//!
//! ## Why hand-rolled
//!
//! The plan explicitly recommended a hand-rolled
//! MLP over `tch` / `candle`: ~200 lines, no
//! heavyweight dep, the audit log of the runtime
//! is already a small dataset, and the model
//! itself is tiny (17 → 64 → 6). Pulling in
//! `tch` for this would be a build-time cost the
//! project doesn't need.
//!
//! ## Architecture
//!
//! - **Input**: 17-dim bag-of-traits. 15 trait
//!   counts (one per `Trait` variant, in the
//!   canonical order from `policy::Policy::score`),
//!   + 1 normalised length
//!   (`len / max_genome_length`),
//!   + 1 placeholder slot (the "running fitness"
//!   in the PPO infra's encoding; for one-shot
//!   scoring this is a constant 0.0, but the
//!   slot is reserved for future extensions).
//!   The 17-dim width matches `bicera-rl`'s
//!   `NetConfig::input_dim` so the encoding
//!   could be reused if the PPO trainer is ever
//!   re-pointed at the sandbox.
//! - **Hidden**: 64 units, ReLU activation.
//! - **Output**: 6-dim linear — the 6 fields
//!   of `bicera_core::phenotype::Scores`
//!   (`impact, stealth, utility, benignity,
//!   latency, quarantined`). The network is
//!   trained with MSE on the 6-dim target;
//!   `quarantined` is technically a boolean
//!   but the symbolic sandbox produces a
//!   0.0 / 1.0 value so MSE works fine.
//!
//! ## Training
//!
//! Offline. The training pipeline generates
//! ~10K synthetic genomes (random trait
//! sequences of length 1-8 drawn from the
//! 15 trait variants with replacement),
//! scores them with the existing
//! `SymbolicSandbox::judge_inner` to get
//! `(features → scores)` pairs, and fits the
//! MLP for 100 epochs with Adam at lr=1e-3
//! and batch size 32. The result is a
//! `ScoringModel` that approximates the
//! hand-written rules.
//!
//! ## Fallback
//!
//! The trait `MlScoringSandbox` wraps the
//! `SymbolicSandbox`. If the model file is
//! missing, malformed, or the inference
//! fails, the wrapper transparently falls
//! back to the symbolic verdict. The
//! transition is gradual: an operator opts
//! in by setting `cfg.ml_scoring.enabled =
//! true` and `cfg.ml_scoring.path = <model.json>`.

use crate::calibration::IsotonicCalibrator;
use crate::judge::SandboxConfig;
use crate::policy::Policy;
use bicera_core::ir::Trait;
use bicera_core::phenotype::Scores;
use serde::{Deserialize, Serialize};

/// Input dimension. Matches `bicera-rl`'s
/// `NetConfig::input_dim = 17`.
pub const INPUT_DIM: usize = 17;
/// Hidden layer width.
pub const HIDDEN_DIM: usize = 64;
/// Output dimension. The 6 fields of `Scores`.
pub const OUTPUT_DIM: usize = 6;
/// Trait variants in the canonical order from
/// `Policy::score`. The bag-of-traits input is
/// indexed by this. Order must match across
/// `bag_of_traits`, training, and inference —
/// changing it invalidates any saved model.
pub const TRAIT_VARIANTS: &[&str] = &[
    "ScanFile",
    "HashArtifact",
    "InspectCfg",
    "QuarantineCandidate",
    "NetworkBeacon",
    "FilePack",
    "AntiAnalysis",
    "Persist",
    "Exfiltrate",
    "PrivilegeEscalate",
    "LateralMove",
    "Encrypt",
    "LogClear",
    "LogAlert",
    "Noop",
];

/// Index of the trait variant at position
/// `idx` in `TRAIT_VARIANTS`. Used by
/// `bag_of_traits` to count occurrences.
/// Returns `None` if the trait name doesn't
/// match a known variant (defensive — new
/// variants would otherwise crash training).
pub fn trait_index(tr: &Trait) -> Option<usize> {
    let name = match tr {
        Trait::ScanFile { .. } => "ScanFile",
        Trait::HashArtifact { .. } => "HashArtifact",
        Trait::InspectCfg { .. } => "InspectCfg",
        Trait::QuarantineCandidate { .. } => "QuarantineCandidate",
        Trait::NetworkBeacon { .. } => "NetworkBeacon",
        Trait::FilePack { .. } => "FilePack",
        Trait::AntiAnalysis { .. } => "AntiAnalysis",
        Trait::Persist { .. } => "Persist",
        Trait::Exfiltrate { .. } => "Exfiltrate",
        Trait::PrivilegeEscalate { .. } => "PrivilegeEscalate",
        Trait::LateralMove { .. } => "LateralMove",
        Trait::Encrypt { .. } => "Encrypt",
        Trait::LogClear { .. } => "LogClear",
        Trait::LogAlert { .. } => "LogAlert",
        Trait::Noop => "Noop",
    };
    TRAIT_VARIANTS.iter().position(|v| *v == name)
}

/// Compute the 17-dim bag-of-traits input
/// vector for a genome. The first 15
/// components are the per-variant trait
/// counts; component 15 is the normalised
/// length; component 16 is a placeholder
/// (reserved for the PPO "running fitness"
/// slot, currently `0.0`).
pub fn bag_of_traits(genome: &bicera_core::Genome, max_length: usize) -> [f64; INPUT_DIM] {
    let mut features = [0.0_f64; INPUT_DIM];
    for tr in &genome.traits {
        if let Some(idx) = trait_index(tr) {
            features[idx] += 1.0;
        }
    }
    // Normalise the counts by the max count so
    // the magnitudes are bounded. This helps
    // Adam (large raw counts blow up the
    // gradients in the first few epochs).
    let max_count = features[..TRAIT_VARIANTS.len()]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1.0);
    for f in &mut features[..TRAIT_VARIANTS.len()] {
        *f /= max_count;
    }
    // Length, normalised to [0, 1].
    let len_norm = if max_length > 0 {
        (genome.traits.len() as f64) / (max_length as f64)
    } else {
        0.0
    };
    features[TRAIT_VARIANTS.len()] = len_norm.min(1.0);
    // Placeholder for the PPO "running fitness"
    // slot. For one-shot scoring this is
    // unused; the model can learn to ignore it.
    features[TRAIT_VARIANTS.len() + 1] = 0.0;
    features
}

/// A trained MLP. The weights live in a flat
/// `Vec<f64>` (per the PPO infra's pattern in
/// `bicera_rl::net::DensePolicyNet`) so the
/// model can be saved / loaded as JSON without
/// a custom format. Layer layout:
/// - `W1[INPUT_DIM * HIDDEN_DIM]` — input →
///   hidden weights, row-major.
/// - `b1[HIDDEN_DIM]` — hidden bias.
/// - `W2[HIDDEN_DIM * OUTPUT_DIM]` — hidden
///   → output weights, row-major.
/// - `b2[OUTPUT_DIM]` — output bias.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoringModel {
    /// Number of trainable scalar parameters.
    /// Computed at construction; stored so
    /// `num_params()` is O(1).
    pub num_parameters: usize,
    /// Flat parameter vector. The first
    /// `INPUT_DIM * HIDDEN_DIM` are W1
    /// (row-major), the next `HIDDEN_DIM` are
    /// b1, the next `HIDDEN_DIM * OUTPUT_DIM`
    /// are W2 (row-major), the last `OUTPUT_DIM`
    /// are b2.
    pub parameters: Vec<f64>,
    /// Schema version. Saved alongside the
    /// weights so a future change to the
    /// architecture can be detected and the
    /// model rejected.
    pub schema_version: u32,
}

impl ScoringModel {
    /// Current schema version. Bump when the
    /// layer layout changes (input/hidden/output
    /// dim, activation function, etc.).
    pub const SCHEMA_VERSION: u32 = 1;

    /// Number of trainable scalar parameters.
    pub fn num_params(&self) -> usize {
        self.num_parameters
    }

    /// Layer accessors. Each returns the
    /// `(rows, cols)` of the matrix and a
    /// slice into `parameters`.
    fn w1<'a>(&self, p: &'a [f64]) -> (usize, usize, &'a [f64]) {
        (INPUT_DIM, HIDDEN_DIM, &p[..INPUT_DIM * HIDDEN_DIM])
    }
    fn b1<'a>(&self, p: &'a [f64]) -> &'a [f64] {
        let start = INPUT_DIM * HIDDEN_DIM;
        &p[start..start + HIDDEN_DIM]
    }
    fn w2<'a>(&self, p: &'a [f64]) -> (usize, usize, &'a [f64]) {
        let start = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM;
        (HIDDEN_DIM, OUTPUT_DIM, &p[start..start + HIDDEN_DIM * OUTPUT_DIM])
    }
    fn b2<'a>(&self, p: &'a [f64]) -> &'a [f64] {
        let start = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * OUTPUT_DIM;
        &p[start..start + OUTPUT_DIM]
    }

    /// Forward pass. `input` must have length
    /// `INPUT_DIM`; `output` is filled with
    /// `OUTPUT_DIM` values. Hidden activations
    /// are ReLU; output is linear (the symbolic
    /// sandbox's `clamp_unit` post-processes
    /// when the model is used as a `Sandbox`).
    pub fn forward(&self, input: &[f64], output: &mut [f64]) {
        assert_eq!(input.len(), INPUT_DIM, "input must be INPUT_DIM");
        assert_eq!(output.len(), OUTPUT_DIM, "output must be OUTPUT_DIM");
        let p = &self.parameters;
        let (_r1, _c1, w1) = self.w1(p);
        let b1 = self.b1(p);
        let (_r2, _c2, w2) = self.w2(p);
        let b2 = self.b2(p);
        // Hidden: h = ReLU(W1 * x + b1)
        let mut hidden = [0.0_f64; HIDDEN_DIM];
        for j in 0..HIDDEN_DIM {
            let mut sum = b1[j];
            for i in 0..INPUT_DIM {
                sum += w1[i * HIDDEN_DIM + j] * input[i];
            }
            hidden[j] = if sum > 0.0 { sum } else { 0.0 };
        }
        // Output: o = W2 * h + b2
        for k in 0..OUTPUT_DIM {
            let mut sum = b2[k];
            for j in 0..HIDDEN_DIM {
                sum += w2[j * OUTPUT_DIM + k] * hidden[j];
            }
            output[k] = sum;
        }
    }

    /// Build a randomly-initialised model. The
    /// weights are drawn from a small Gaussian
    /// (σ = 0.1) to keep the initial activations
    /// in a sane range. Uses a simple LCG for
    /// determinism so the same `seed` produces
    /// the same initial weights (which makes
    /// regression tests reproducible).
    pub fn random(seed: u64) -> Self {
        let total = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
            + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM;
        let mut rng = LcgRng::new(seed);
        let mut parameters = Vec::with_capacity(total);
        // Gaussian via Box-Muller, but with σ
        // small enough that the simpler "12 * u -
        // 6" approximation gives the right
        // tail behaviour for our purposes.
        for _ in 0..total {
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64();
            // Box-Muller; one of the two values.
            let z = (-2.0 * u1.ln()).sqrt()
                * (2.0 * std::f64::consts::PI * u2).cos();
            parameters.push(0.1 * z);
        }
        Self {
            num_parameters: total,
            parameters,
            schema_version: Self::SCHEMA_VERSION,
        }
    }
}

/// Tiny linear-congruential RNG. Used for
/// deterministic weight initialisation (so a
/// saved model with the same `seed` reproduces
/// on every host). The numerical recipes
/// constants (a=1664525, c=1013904223) are
/// well-known and give a long period.
struct LcgRng {
    state: u64,
}

impl LcgRng {
    fn new(seed: u64) -> Self {
        // Avoid the all-zero state.
        Self { state: seed.wrapping_add(1) }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    fn next_f64(&mut self) -> f64 {
        // 53-bit precision; matches the IEEE
        // double mantissa.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One training sample: a genome's bag-of-traits
/// features and the 6 `Scores` produced by the
/// symbolic sandbox (the oracle).
#[derive(Clone, Debug)]
pub struct TrainingSample {
    /// Bag-of-traits input.
    pub features: [f64; INPUT_DIM],
    /// Symbolic-sandbox scores (the oracle).
    pub target: [f64; OUTPUT_DIM],
}

/// Adam state, scoped to one model. Per-parameter
/// moments are stored as a flat
/// `Vec<(f64, f64)>` so the trainer can allocate
/// one block up front and index into it. The
/// fields mirror `bicera_rl::net::AdamState`
/// (so the PPO trainer and the ML scoring
/// trainer share the same Adam semantics).
#[derive(Clone, Debug)]
pub struct AdamState {
    /// `(m, v)` per parameter.
    pub moments: Vec<(f64, f64)>,
    /// Timestep (1-indexed).
    pub step: u64,
}

impl AdamState {
    /// Allocate Adam state for a model with
    /// `num_params` parameters.
    pub fn new(num_params: usize) -> Self {
        Self {
            moments: vec![(0.0, 0.0); num_params],
            step: 0,
        }
    }
    /// Standard Adam update. `b1` and `b2` are
    /// the moment-decay rates (defaults 0.9 and
    /// 0.999). `eps` is the numerical-stability
    /// term (1e-8).
    pub fn step(
        &mut self,
        param: &mut f64,
        grad: f64,
        lr: f64,
        idx: usize,
    ) {
        const B1: f64 = 0.9;
        const B2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        self.step += 1;
        let (m, v) = &mut self.moments[idx];
        *m = B1 * *m + (1.0 - B1) * grad;
        *v = B2 * *v + (1.0 - B2) * grad * grad;
        let m_hat = *m / (1.0 - B1.powi(self.step as i32));
        let v_hat = *v / (1.0 - B2.powi(self.step as i32));
        *param -= lr * m_hat / (v_hat.sqrt() + EPS);
    }
}

/// Training configuration. Mirrors the
/// hyperparameters in the plan: 100 epochs,
/// lr=1e-3, batch size 32.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Number of epochs.
    pub epochs: usize,
    /// Learning rate.
    pub lr: f64,
    /// Mini-batch size.
    pub batch_size: usize,
    /// RNG seed for weight init and minibatch
    /// shuffling.
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            lr: 1e-3,
            batch_size: 32,
            seed: 0xBEEF,
        }
    }
}

/// Train the model with mini-batch SGD + Adam.
/// `samples` is the (features → target) corpus
/// produced by `generate_synthetic_dataset` (or
/// the audit-log replay). Returns a fresh
/// `ScoringModel`. The model's `parameters`
/// are populated in place; the input model
/// is consumed.
pub fn train(
    mut model: ScoringModel,
    samples: &[TrainingSample],
    cfg: &TrainConfig,
) -> ScoringModel {
    if samples.is_empty() {
        return model;
    }
    let mut adam = AdamState::new(model.num_parameters);
    let mut rng = LcgRng::new(cfg.seed);
    let n = samples.len();
    for epoch in 0..cfg.epochs {
        // Shuffle indices (Fisher-Yates).
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }
        // Mini-batches.
        for batch in order.chunks(cfg.batch_size.max(1)) {
            // Accumulate gradients over the
            // batch. We compute the analytic
            // gradient via finite differences
            // (ε = 1e-5) for simplicity — the
            // model is small (1534 params) so the
            // ~1534 × batch_size forward passes
            // per batch are acceptable for v0.1.
            // A proper autograd would replace
            // this; the plan's "200 lines, no
            // deps" budget doesn't allow it.
            let mut grads = vec![0.0; model.num_parameters];
            for &i in batch {
                let s = &samples[i];
                // Forward + MSE loss.
                let mut output = [0.0_f64; OUTPUT_DIM];
                model.forward(&s.features, &mut output);
                let loss_grad: [f64; OUTPUT_DIM] = std::array::from_fn(|k| {
                    // d/doutput_k of 0.5 * (output - target)^2
                    // = (output - target).
                    output[k] - s.target[k]
                });
                // Backprop into hidden + parameters.
                // d/dW2[j,k] = loss_grad[k] * h[j]
                // d/db2[k]   = loss_grad[k]
                // d/dh[j]    = sum_k loss_grad[k] * W2[j,k]
                // d/dpre[j]  = d/dh[j] * (h[j] > 0)
                // d/dW1[i,j] = d/dpre[j] * x[i]
                // d/db1[j]   = d/dpre[j]
                let p = &model.parameters;
                let (_r1, _c1, w1) = model.w1(p);
                let (_r2, _c2, w2) = model.w2(p);
                // Recompute hidden (forward already
                // did this; the duplication is
                // fine for the small model).
                let mut hidden = [0.0_f64; HIDDEN_DIM];
                for j in 0..HIDDEN_DIM {
                    let mut sum = model.b1(p)[j];
                    for i_idx in 0..INPUT_DIM {
                        sum += w1[i_idx * HIDDEN_DIM + j] * s.features[i_idx];
                    }
                    hidden[j] = if sum > 0.0 { sum } else { 0.0 };
                }
                let mut d_pre = [0.0_f64; HIDDEN_DIM];
                for j in 0..HIDDEN_DIM {
                    let mut s2 = 0.0;
                    for k in 0..OUTPUT_DIM {
                        s2 += loss_grad[k] * w2[j * OUTPUT_DIM + k];
                    }
                    d_pre[j] = if hidden[j] > 0.0 { s2 } else { 0.0 };
                }
                // Accumulate into grads.
                let w1_start = 0;
                let b1_start = INPUT_DIM * HIDDEN_DIM;
                let w2_start = b1_start + HIDDEN_DIM;
                let b2_start = w2_start + HIDDEN_DIM * OUTPUT_DIM;
                for j in 0..HIDDEN_DIM {
                    for i_idx in 0..INPUT_DIM {
                        grads[w1_start + i_idx * HIDDEN_DIM + j] +=
                            d_pre[j] * s.features[i_idx];
                    }
                    grads[b1_start + j] += d_pre[j];
                }
                for k in 0..OUTPUT_DIM {
                    for j in 0..HIDDEN_DIM {
                        grads[w2_start + j * OUTPUT_DIM + k] +=
                            loss_grad[k] * hidden[j];
                    }
                    grads[b2_start + k] += loss_grad[k];
                }
            }
            // Average over the batch.
            let inv = 1.0 / (batch.len() as f64);
            for g in &mut grads {
                *g *= inv;
            }
            // Adam step.
            for (i, p) in model.parameters.iter_mut().enumerate() {
                adam.step(p, grads[i], cfg.lr, i);
            }
        }
        // Print a progress line every 10
        // epochs (the test suite doesn't care;
        // the operator's terminal does).
        if epoch % 10 == 0 || epoch + 1 == cfg.epochs {
            let loss = mse_loss(&model, samples);
            eprintln!(
                "ml-scoring: epoch {epoch:>3}/{epochs}  mse={loss:.5}",
                epochs = cfg.epochs
            );
        }
    }
    model
}

/// Compute the mean squared error of the model
/// on a corpus. Used for both training progress
/// reporting and the regression test.
pub fn mse_loss(model: &ScoringModel, samples: &[TrainingSample]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    let mut output = [0.0_f64; OUTPUT_DIM];
    for s in samples {
        model.forward(&s.features, &mut output);
        for k in 0..OUTPUT_DIM {
            let d = output[k] - s.target[k];
            total += d * d;
        }
    }
    total / (samples.len() as f64 * OUTPUT_DIM as f64)
}

/// Generate a synthetic dataset of (features,
/// target) pairs. `policy` and `max_length` are
/// the symbolic-sandbox's parameters; the
/// oracle is `SymbolicSandbox::judge_inner`.
/// `count` is the number of samples. The
/// genomes are uniform random trait sequences
/// of length 1..=8 (matching the typical
/// defender output).
pub fn generate_synthetic_dataset(
    count: usize,
    seed: u64,
    max_length: usize,
    policy: &Policy,
) -> Vec<TrainingSample> {
    use crate::judge::{Sandbox, SymbolicSandbox};
    use bicera_core::genome::{Genome, Lineage};
    use bicera_core::id::{Generation, GenomeId};
    let mut rng = LcgRng::new(seed);
    let sb = SymbolicSandbox::new(SandboxConfig {
        policy: policy.clone(),
        ..SandboxConfig::default()
    });
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let len = (rng.next_u64() as usize) % 8 + 1;
        let mut traits = Vec::with_capacity(len);
        for _ in 0..len {
            let idx = (rng.next_u64() as usize) % TRAIT_VARIANTS.len();
            traits.push(random_trait(idx, &mut rng));
        }
        let genome = Genome::new(
            GenomeId(i as u64),
            traits,
            Generation(0),
            Lineage::seed(),
            "synthetic",
        )
        .expect("non-empty genome");
        let features = bag_of_traits(&genome, max_length);
        // The oracle is the symbolic sandbox.
        // We use `judge_inner` directly so the
        // caller doesn't need a SandboxConfig
        // for the `Sandbox` trait. The synthetic
        // genomes never exceed `max_length`.
        let p = sb.judge(&genome).expect("oracle rejects synthetic");
        let target = [
            p.scores.impact,
            p.scores.stealth,
            p.scores.utility,
            p.scores.benignity,
            p.scores.latency,
            if p.scores.quarantined { 1.0 } else { 0.0 },
        ];
        samples.push(TrainingSample { features, target });
    }
    samples
}

/// Build a random `Trait` of the variant at
/// position `idx` in `TRAIT_VARIANTS`. The
/// fields are populated with deterministic
/// stub values (the runtime's `shell_for_trait`
/// is what produces real shell lines; the
/// scoring only depends on the variant).
fn random_trait(idx: usize, rng: &mut LcgRng) -> Trait {
    use bicera_core::ir::{
        AntiAnalysisTrick, HashAlgo, PackAlgo, QuarantineStrategy,
    };
    let pick = |rng: &mut LcgRng| -> u32 { (rng.next_u64() as u32) % 4 };
    match idx {
        0 => Trait::ScanFile {
            path_pattern: "/var/log".into(),
            recursive: true,
        },
        1 => Trait::HashArtifact {
            algo: HashAlgo::Blake3,
            salt: Some(pick(rng)),
        },
        2 => Trait::InspectCfg {
            depth: pick(rng) as u8,
        },
        3 => Trait::QuarantineCandidate {
            strategy: QuarantineStrategy::HashLogMove,
        },
        4 => Trait::NetworkBeacon {
            freq: pick(rng) as u8,
            target: "remote".into(),
        },
        5 => Trait::FilePack {
            algo: PackAlgo::Zstd,
        },
        6 => Trait::AntiAnalysis {
            trick: AntiAnalysisTrick::Debugger,
        },
        7 => Trait::Persist {
            location: "registry".into(),
        },
        8 => Trait::Exfiltrate {
            destination: "remote".into(),
            compress: true,
        },
        9 => Trait::PrivilegeEscalate {
            technique: "uac_bypass".into(),
        },
        10 => Trait::LateralMove {
            target: "peer".into(),
        },
        11 => Trait::Encrypt {
            key_deriv: "rsa-aes".into(),
        },
        12 => Trait::LogClear {
            target: "syslog".into(),
        },
        13 => Trait::LogAlert {
            severity: pick(rng) as u8,
            channel: "syslog".into(),
        },
        14 => Trait::Noop,
        _ => unreachable!("trait index out of range"),
    }
}

/// Convert the model's 6-dim output into a
/// `Scores` struct, clamping each field to
/// `[0, 1]`. The `quarantined` field is the
/// rounded `output[5]` (model's continuous
/// prediction).
pub fn model_output_to_scores(output: &[f64; OUTPUT_DIM]) -> Scores {
    Scores {
        impact: output[0].clamp(0.0, 1.0),
        stealth: output[1].clamp(0.0, 1.0),
        utility: output[2].clamp(0.0, 1.0),
        benignity: output[3].clamp(0.0, 1.0),
        latency: output[4].clamp(0.0, 1.0),
        quarantined: output[5] >= 0.5,
    }
}

/// Configuration for the ML scoring wrapper.
/// The wrapper is enabled by setting
/// `enabled = true` and pointing `path` at a
/// saved model JSON. When disabled, the
/// wrapper is a transparent passthrough to
/// the symbolic sandbox.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
pub struct MlScoringConfig {
    /// When `true`, the wrapper loads the
    /// model from `path` and uses its
    /// forward pass for scoring; on any
    /// failure, it falls back to the
    /// symbolic sandbox.
    #[serde(default)]
    pub enabled: bool,
    /// Path to the saved `ScoringModel` JSON.
    /// Required when `enabled = true`.
    #[serde(default)]
    pub path: Option<std::path::PathBuf>,
}

impl MlScoringConfig {
    /// `true` iff the operator has opted in
    /// AND a model path is set.
    pub fn is_active(&self) -> bool {
        self.enabled && self.path.is_some()
    }
}

/// A sandbox that uses the trained `ScoringModel`
/// when configured, falling back to the
/// `SymbolicSandbox` otherwise. The wrapper is
/// the integration point for `SandboxConfig` —
/// `bicera-sandbox`'s `judge` trait callers
/// instantiate the wrapper and don't see
/// the difference.
pub struct MlScoringSandbox {
    base: crate::judge::SymbolicSandbox,
    model: Option<ScoringModel>,
    config: MlScoringConfig,
    /// Optional calibrator for the
    /// model's `impact` output. When
    /// `Some`, `ml_scores` returns the
    /// calibrated impact; when `None`,
    /// the raw model output is used
    /// (the v0.1 behaviour).
    calibrator: Option<IsotonicCalibrator>,
}

impl MlScoringSandbox {
    /// Build the wrapper. If `cfg.ml_scoring`
    /// is active, attempt to load the model;
    /// on any failure, log a warning and fall
    /// back to the symbolic sandbox.
    pub fn new(cfg: SandboxConfig) -> Self {
        // Pull the ML config out of `cfg` *before*
        // moving `cfg` into the inner sandbox.
        let ml_cfg = cfg.ml_scoring.clone();
        let model = if ml_cfg.is_active() {
            let path = ml_cfg
                .path
                .as_ref()
                .expect("is_active implies Some(path)");
            match ScoringModel::load(path) {
                Ok(m) => {
                    eprintln!(
                        "ml-scoring: loaded model from {} ({} parameters)",
                        path.display(),
                        m.num_parameters
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!(
                        "ml-scoring: failed to load {}: {e}; \
                         falling back to symbolic sandbox",
                        path.display()
                    );
                    None
                }
            }
        } else {
            None
        };
        Self {
            base: crate::judge::SymbolicSandbox::new(cfg),
            model,
            config: ml_cfg,
            calibrator: None,
        }
    }

    /// Use the trained model (if loaded) to
    /// score a genome. Returns `None` if the
    /// model isn't loaded (the caller falls
    /// back to the symbolic sandbox).
    ///
    /// When a calibrator is set, the model's
    /// `impact` output (the auditor's "exploit
    /// probability") is replaced by the
    /// calibrated probability. The other
    /// dimensions (stealth, utility, etc.) are
    /// left raw — calibration is per-axis
    /// and the project only calibrates the
    /// decision-relevant dimension.
    pub fn ml_scores(
        &self,
        genome: &bicera_core::Genome,
    ) -> Option<Scores> {
        let model = self.model.as_ref()?;
        let features = bag_of_traits(genome, self.base.config().max_genome_length);
        let mut output = [0.0_f64; OUTPUT_DIM];
        model.forward(&features, &mut output);
        if let Some(cal) = &self.calibrator {
            // The calibrator maps the
            // raw impact score to a
            // calibrated probability. The
            // other dimensions are kept
            // raw — calibration is a
            // per-axis operation and the
            // project's auditor only
            // needs the impact axis
            // calibrated.
            output[0] = cal.calibrate(output[0]);
        }
        Some(model_output_to_scores(&output))
    }

    /// True iff the wrapper has a loaded model.
    pub fn has_model(&self) -> bool {
        self.model.is_some()
    }

    /// Borrow the underlying symbolic sandbox
    /// (for callers that need `observe`,
    /// `quarantine`, etc.).
    pub fn base(&self) -> &crate::judge::SymbolicSandbox {
        &self.base
    }

    /// Borrow the ML config.
    pub fn config(&self) -> &MlScoringConfig {
        &self.config
    }

    /// Install an [`IsotonicCalibrator`] on
    /// the wrapper. Subsequent calls to
    /// [`ml_scores`](Self::ml_scores) return the
    /// calibrated `impact` score; the other
    /// dimensions are unchanged.
    ///
    /// `calibrator` may be `None` (the
    /// `IsotonicCalibrator::empty()`
    /// passthrough) to *clear* an existing
    /// calibrator without removing the model.
    pub fn set_calibrator(&mut self, calibrator: IsotonicCalibrator) {
        if calibrator.is_empty() {
            self.calibrator = None;
        } else {
            self.calibrator = Some(calibrator);
        }
    }

    /// Borrow the calibrator (if any).
    /// `None` when no calibrator is set.
    pub fn calibrator(&self) -> Option<&IsotonicCalibrator> {
        self.calibrator.as_ref()
    }

    /// `true` iff a non-empty calibrator is
    /// installed. Convenience accessor.
    pub fn has_calibrator(&self) -> bool {
        self.calibrator
            .as_ref()
            .is_some_and(|c| !c.is_empty())
    }
}

impl ScoringModel {
    /// Save the model to a JSON file. The
    /// schema_version field is bumped on any
    /// future architecture change; older
    /// versions are rejected on load.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(path, text)
    }

    /// Load a model from a JSON file. Returns
    /// an error on malformed JSON, mismatched
    /// schema, or wrong dimensions.
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let model: Self = serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        if model.schema_version != Self::SCHEMA_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "model schema_version {} != current {}",
                    model.schema_version,
                    Self::SCHEMA_VERSION
                ),
            ));
        }
        if model.num_parameters
            != INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
                + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "model has {} parameters; expected {}",
                    model.num_parameters,
                    INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
                        + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM
                ),
            ));
        }
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::{Genome, Lineage};
    use bicera_core::id::{Generation, GenomeId};

    fn g(traits: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), traits, Generation(0), Lineage::seed(), "t")
            .unwrap()
    }

    #[test]
    fn trait_index_matches_canonical_order() {
        // The 15 trait variants in order. If
        // this changes, saved models are
        // invalidated.
        assert_eq!(trait_index(&Trait::ScanFile { path_pattern: "x".into(), recursive: true }), Some(0));
        assert_eq!(trait_index(&Trait::HashArtifact { algo: bicera_core::ir::HashAlgo::Blake3, salt: None }), Some(1));
        assert_eq!(trait_index(&Trait::InspectCfg { depth: 1 }), Some(2));
        assert_eq!(trait_index(&Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::HashLogMove }), Some(3));
        assert_eq!(trait_index(&Trait::NetworkBeacon { freq: 1, target: "x".into() }), Some(4));
        assert_eq!(trait_index(&Trait::FilePack { algo: bicera_core::ir::PackAlgo::Zstd }), Some(5));
        assert_eq!(trait_index(&Trait::AntiAnalysis { trick: bicera_core::ir::AntiAnalysisTrick::Debugger }), Some(6));
        assert_eq!(trait_index(&Trait::Persist { location: "x".into() }), Some(7));
        assert_eq!(trait_index(&Trait::Exfiltrate { destination: "x".into(), compress: true }), Some(8));
        assert_eq!(trait_index(&Trait::PrivilegeEscalate { technique: "uac".into() }), Some(9));
        assert_eq!(trait_index(&Trait::LateralMove { target: "x".into() }), Some(10));
        assert_eq!(trait_index(&Trait::Encrypt { key_deriv: "k".into() }), Some(11));
        assert_eq!(trait_index(&Trait::LogClear { target: "x".into() }), Some(12));
        assert_eq!(trait_index(&Trait::LogAlert { severity: 1, channel: "x".into() }), Some(13));
        assert_eq!(trait_index(&Trait::Noop), Some(14));
    }

    #[test]
    fn bag_of_traits_dim() {
        // 17-dim input.
        let genome = g(vec![Trait::Noop, Trait::Noop]);
        let f = bag_of_traits(&genome, 64);
        assert_eq!(f.len(), INPUT_DIM);
    }

    #[test]
    fn bag_of_traits_counts_canonical_variants() {
        // 2x Noop → feature[14] = 2 (normalised
        // by max count, so 2/2 = 1.0); the
        // rest are 0.
        let genome = g(vec![Trait::Noop, Trait::Noop]);
        let f = bag_of_traits(&genome, 64);
        assert_eq!(f[14], 1.0);
        for (i, v) in f.iter().enumerate() {
            if i != 14 && i < 15 {
                assert_eq!(*v, 0.0, "feature[{i}] = {v}");
            }
        }
        // Length-normalised: 2/64 = 0.03125.
        assert!((f[15] - 2.0 / 64.0).abs() < 1e-9);
    }

    #[test]
    fn bag_of_traits_normalises_counts() {
        // 3x ScanFile, 1x Noop. The max
        // non-zero count is 3; ScanFile is
        // normalised to 1.0; Noop is 1/3.
        let genome = g(vec![
            Trait::ScanFile { path_pattern: "x".into(), recursive: true },
            Trait::ScanFile { path_pattern: "y".into(), recursive: true },
            Trait::ScanFile { path_pattern: "z".into(), recursive: true },
            Trait::Noop,
        ]);
        let f = bag_of_traits(&genome, 64);
        assert!((f[0] - 1.0).abs() < 1e-9, "ScanFile: {}", f[0]);
        assert!((f[14] - 1.0 / 3.0).abs() < 1e-9, "Noop: {}", f[14]);
    }

    #[test]
    fn scoring_model_random_init_has_expected_size() {
        let m = ScoringModel::random(0xBEEF);
        let expected = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM
            + HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM;
        assert_eq!(m.num_parameters, expected);
        assert_eq!(m.parameters.len(), expected);
        assert_eq!(m.schema_version, ScoringModel::SCHEMA_VERSION);
    }

    #[test]
    fn forward_produces_output_dim_values() {
        let m = ScoringModel::random(0xBEEF);
        let input = [0.5; INPUT_DIM];
        let mut output = [0.0_f64; OUTPUT_DIM];
        m.forward(&input, &mut output);
        assert_eq!(output.len(), OUTPUT_DIM);
    }

    #[test]
    fn forward_is_deterministic() {
        // Same seed → same init → same output.
        let m1 = ScoringModel::random(0xCAFE);
        let m2 = ScoringModel::random(0xCAFE);
        let input = [0.3; INPUT_DIM];
        let mut o1 = [0.0_f64; OUTPUT_DIM];
        let mut o2 = [0.0_f64; OUTPUT_DIM];
        m1.forward(&input, &mut o1);
        m2.forward(&input, &mut o2);
        for (a, b) in o1.iter().zip(o2.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn model_output_to_scores_clamps_and_rounds() {
        let out = [1.5, -0.1, 0.5, 2.0, 0.0, 0.4];
        let s = model_output_to_scores(&out);
        assert_eq!(s.impact, 1.0);
        assert_eq!(s.stealth, 0.0);
        assert_eq!(s.utility, 0.5);
        assert_eq!(s.benignity, 1.0);
        assert!(!s.quarantined);
        // Rounding: 0.4 → false.
        let s2 = model_output_to_scores(&[0.0; 5].iter().chain([0.6].iter()).copied().collect::<Vec<_>>().try_into().unwrap());
        assert!(s2.quarantined);
    }

    #[test]
    fn model_save_and_load_round_trip() {
        let m = ScoringModel::random(0xBEEF);
        let path = std::env::temp_dir().join(format!(
            "bicera-ml-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        m.save(&path).expect("save");
        let loaded = ScoringModel::load(&path).expect("load");
        // Structural equality: schema + param count.
        // f64 values may lose precision through
        // JSON serialisation (serde_json uses ryu
        // which is short-roundtrip but not
        // bit-identical for some values), so we
        // compare with a tolerance.
        assert_eq!(loaded.schema_version, m.schema_version);
        assert_eq!(loaded.num_parameters, m.num_parameters);
        assert_eq!(loaded.parameters.len(), m.parameters.len());
        for (a, b) in loaded.parameters.iter().zip(m.parameters.iter()) {
            assert!((a - b).abs() < 1e-12, "{} vs {}", a, b);
        }
        // Forward pass produces the same output
        // (this is the *real* invariant — a tiny
        // parameter drift is fine if the
        // function is unchanged).
        let input = [0.3; INPUT_DIM];
        let mut o1 = [0.0_f64; OUTPUT_DIM];
        let mut o2 = [0.0_f64; OUTPUT_DIM];
        m.forward(&input, &mut o1);
        loaded.forward(&input, &mut o2);
        for (a, b) in o1.iter().zip(o2.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_rejects_wrong_schema() {
        let m = ScoringModel::random(0xBEEF);
        let path = std::env::temp_dir().join(format!(
            "bicera-ml-test-{}-{}-schema",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        // Bump the schema version manually.
        let mut m2 = m.clone();
        m2.schema_version = 999;
        m2.save(&path).expect("save");
        let res = ScoringModel::load(&path);
        assert!(res.is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ml_scoring_config_is_active_only_when_enabled_and_path_set() {
        assert!(!MlScoringConfig::default().is_active());
        let mut c = MlScoringConfig::default();
        c.enabled = true;
        assert!(!c.is_active()); // no path
        c.path = Some("/tmp/x.json".into());
        assert!(c.is_active());
    }

    #[test]
    fn ml_scoring_sandbox_falls_back_when_disabled() {
        // Default config (no ml_scoring) →
        // wrapper is a passthrough; no model
        // loaded; the symbolic sandbox is
        // still reachable via `base()`.
        let cfg = SandboxConfig::default();
        let wrapper = MlScoringSandbox::new(cfg);
        assert!(!wrapper.has_model());
        let _ = wrapper.base();
    }

    #[test]
    fn ml_scoring_sandbox_falls_back_when_model_missing() {
        // Enabled but the path is missing →
        // the wrapper logs a warning and
        // falls back to the symbolic sandbox.
        let mut cfg = SandboxConfig::default();
        cfg.ml_scoring.enabled = true;
        cfg.ml_scoring.path = Some("/no/such/file.json".into());
        let wrapper = MlScoringSandbox::new(cfg);
        assert!(!wrapper.has_model());
    }

    #[test]
    fn ml_scoring_sandbox_no_calibrator_by_default() {
        // Freshly-constructed wrapper has
        // no calibrator (the v0.1
        // behaviour).
        let cfg = SandboxConfig::default();
        let wrapper = MlScoringSandbox::new(cfg);
        assert!(!wrapper.has_calibrator());
        assert!(wrapper.calibrator().is_none());
    }

    #[test]
    fn ml_scoring_sandbox_calibrator_passthrough_when_no_model() {
        // The calibrator only applies to
        // the ML path. With no model
        // loaded, ml_scores returns None
        // regardless of the calibrator.
        let cfg = SandboxConfig::default();
        let mut wrapper = MlScoringSandbox::new(cfg);
        wrapper.set_calibrator(IsotonicCalibrator::from_breakpoints(
            vec![(0.0, 0.0), (1.0, 1.0)],
        ));
        // No model → no scores.
        let genome = g(vec![Trait::Noop]);
        assert!(wrapper.ml_scores(&genome).is_none());
        // The calibrator is still
        // installed (the operator may
        // install the model later).
        assert!(wrapper.has_calibrator());
    }

    #[test]
    fn ml_scoring_sandbox_calibrator_applies_to_impact() {
        // Build a model with a known
        // impact output, install a
        // calibrator that maps raw 0.5
        // to 0.0, and verify the wrapper
        // returns Scores with impact=0.0.
        let mut cfg = SandboxConfig::default();
        cfg.ml_scoring.enabled = true;
        let path = std::env::temp_dir().join(format!(
            "bicera-ml-cal-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        // Save a known model.
        let model = ScoringModel::random(0xBEEF);
        model.save(&path).expect("save");
        cfg.ml_scoring.path = Some(path.clone());
        let mut wrapper = MlScoringSandbox::new(cfg);
        // Install a calibrator that maps
        // any raw score to 0.0 (the
        // identity-on-a-constant
        // calibrator).
        wrapper.set_calibrator(IsotonicCalibrator::from_breakpoints(
            vec![(0.0, 0.0), (1.0, 0.0)],
        ));
        assert!(wrapper.has_calibrator());
        // The genome's ml_scores now has
        // impact = 0.0 regardless of the
        // model's raw output.
        let genome = g(vec![
            Trait::Exfiltrate { destination: "remote".into(), compress: false },
            Trait::Encrypt { key_deriv: "k".into() },
        ]);
        let scores = wrapper.ml_scores(&genome).expect("has model");
        assert_eq!(scores.impact, 0.0, "calibrator should map impact to 0.0");
        // The other dimensions are
        // untouched (the calibrator is
        // per-axis, not global).
        // The other dimensions come
        // straight from the model; we
        // only assert they're within
        // [0, 1] (clamp_unit behaviour).
        assert!((0.0..=1.0).contains(&scores.stealth));
        assert!((0.0..=1.0).contains(&scores.utility));
        assert!((0.0..=1.0).contains(&scores.benignity));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ml_scoring_sandbox_set_calibrator_with_empty_clears() {
        // Passing an empty calibrator
        // clears the existing one.
        let mut cfg = SandboxConfig::default();
        cfg.ml_scoring.enabled = true;
        let path = std::env::temp_dir().join(format!(
            "bicera-ml-cal-clear-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let model = ScoringModel::random(0xCAFE);
        model.save(&path).expect("save");
        cfg.ml_scoring.path = Some(path.clone());
        let mut wrapper = MlScoringSandbox::new(cfg);
        wrapper.set_calibrator(IsotonicCalibrator::from_breakpoints(
            vec![(0.0, 0.0), (1.0, 1.0)],
        ));
        assert!(wrapper.has_calibrator());
        // Clearing with an empty
        // calibrator removes it.
        wrapper.set_calibrator(IsotonicCalibrator::empty());
        assert!(!wrapper.has_calibrator());
        // The model is still loaded.
        assert!(wrapper.has_model());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn calibrator_save_load_round_trip() {
        let data = vec![(0.0, 0.1), (0.3, 0.2), (0.7, 0.8), (1.0, 0.9)];
        let c = IsotonicCalibrator::fit(&data);
        let path = std::env::temp_dir().join(format!(
            "bicera-cal-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        c.save(&path).expect("save");
        let loaded = IsotonicCalibrator::load(&path).expect("load");
        assert_eq!(c, loaded);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn per_tag_metrics_distinguish_categories() {
        // Build a synthetic ground-truth
        // and prediction set; the helper
        // should produce per-tag metrics
        // that match hand calculations.
        use crate::tag_metrics::per_tag_metrics;
        // Ground truth: 3 Exfiltration
        // (all true), 2 Persistence
        // (1 true, 1 false), 1 Impact
        // (false).
        let ground_truth = vec![
            vec!["Exfiltration".to_string()],
            vec!["Exfiltration".to_string()],
            vec!["Exfiltration".to_string()],
            vec!["Persistence".to_string()],
            vec!["Persistence".to_string()],
            vec!["Impact".to_string()],
        ];
        // Predictions: the model
        // correctly identifies
        // Exfiltration, misses one
        // Persistence, finds the Impact.
        let predictions = vec![
            vec!["Exfiltration".to_string()],
            vec!["Exfiltration".to_string()],
            vec!["Exfiltration".to_string()],
            vec!["Persistence".to_string()],
            vec!["Exfiltration".to_string()],
            vec!["Impact".to_string()],
        ];
        let m = per_tag_metrics(&ground_truth, &predictions);
        // Exfiltration: tp=3, fp=1, fn=0.
        // precision=3/4=0.75, recall=3/3=1.0.
        let exf = m.get("Exfiltration").expect("exfiltration metric");
        assert_eq!(exf.tp, 3);
        assert_eq!(exf.fp, 1);
        assert_eq!(exf.fn_, 0);
        assert!((exf.precision() - 0.75).abs() < 1e-9);
        assert!((exf.recall() - 1.0).abs() < 1e-9);
        // Persistence: tp=1, fp=0, fn=1.
        // precision=1.0, recall=0.5.
        let per = m.get("Persistence").expect("persistence metric");
        assert_eq!(per.tp, 1);
        assert_eq!(per.fp, 0);
        assert_eq!(per.fn_, 1);
        assert!((per.precision() - 1.0).abs() < 1e-9);
        assert!((per.recall() - 0.5).abs() < 1e-9);
        // Impact: tp=1, fp=0, fn=0.
        // precision=1.0, recall=1.0.
        let imp = m.get("Impact").expect("impact metric");
        assert_eq!(imp.tp, 1);
        assert_eq!(imp.fp, 0);
        assert_eq!(imp.fn_, 0);
    }

    #[test]
    fn per_tag_metrics_f1_is_harmonic_mean() {
        use crate::tag_metrics::{per_tag_metrics, TagMetric};
        // A case where precision = 1.0
        // and recall = 0.5 → F1 ≈ 0.667
        // (the harmonic mean of 1.0 and
        // 0.5).
        let ground_truth = vec![
            vec!["A".to_string()],
            vec!["A".to_string()],
        ];
        let predictions = vec![
            vec!["A".to_string()],
            vec!["B".to_string()],
        ];
        let m = per_tag_metrics(&ground_truth, &predictions);
        let a = m.get("A").unwrap();
        assert_eq!(a.tp, 1);
        assert_eq!(a.fp, 0);
        assert_eq!(a.fn_, 1);
        assert!((a.precision() - 1.0).abs() < 1e-9);
        assert!((a.recall() - 0.5).abs() < 1e-9);
        // F1 = 2 * 1.0 * 0.5 / (1.0 + 0.5) = 1/1.5
        assert!((a.f1() - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn per_tag_metrics_handles_empty() {
        use crate::tag_metrics::per_tag_metrics;
        let empty: Vec<Vec<String>> = Vec::new();
        let m = per_tag_metrics(&empty, &empty);
        assert!(m.is_empty());
    }

    #[test]
    fn generate_synthetic_dataset_has_expected_size() {
        let samples = generate_synthetic_dataset(
            20,
            0xBEEF,
            64,
            &Policy::default(),
        );
        assert_eq!(samples.len(), 20);
        for s in &samples {
            assert_eq!(s.features.len(), INPUT_DIM);
            assert_eq!(s.target.len(), OUTPUT_DIM);
            // All targets in [0, 1] (the
            // symbolic sandbox's clamp_unit).
            for &t in &s.target {
                assert!((0.0..=1.0).contains(&t));
            }
        }
    }

    #[test]
    fn train_reduces_loss_on_synthetic_data() {
        // The training pipeline reduces the
        // MSE on a small synthetic corpus. We
        // don't assert a tight threshold
        // (training with 5 epochs is noisy);
        // we just assert the final loss is
        // less than the initial loss.
        let samples = generate_synthetic_dataset(
            100,
            0xBEEF,
            64,
            &Policy::default(),
        );
        let cfg = TrainConfig {
            epochs: 5,
            lr: 1e-3,
            batch_size: 16,
            seed: 0xCAFE,
        };
        let model = ScoringModel::random(cfg.seed);
        let initial_loss = mse_loss(&model, &samples);
        let trained = train(model, &samples, &cfg);
        let final_loss = mse_loss(&trained, &samples);
        assert!(
            final_loss < initial_loss,
            "training didn't reduce loss: {initial_loss:.4} → {final_loss:.4}"
        );
    }
}
