//! Tiny pure-Rust MLP that implements [`PolicyNet`].
//!
//! The shape is deliberately close to a Burn `Module`: a stack of
//! dense layers with a `tanh` activation, two output heads — a
//! policy logits vector over the action space and a value scalar.
//! All weights live in a single `Vec<f64>` and parameters are
//! addressable by `(layer, row, col)` so the PPO trainer can
//! compute finite-difference gradients without taking on a
//! full autodiff stack.

use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

/// A single PPO training sample used by
/// [`DensePolicyNet::ppo_minibatch_grad`] to compute analytical
/// gradients. The fields match what the trainer caches during the
/// rollout pass.
#[derive(Clone, Debug)]
pub struct PpoSample<'a> {
    /// The state vector at which the action was taken.
    pub state: &'a [f64],
    /// The action index.
    pub action: usize,
    /// Log-probability of `action` under the policy that produced
    /// the rollout (kept constant during the update pass).
    pub old_log_prob: f64,
    /// GAE advantage for this transition.
    pub advantage: f64,
    /// Discounted return for this transition.
    pub return_: f64,
}

/// Network configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetConfig {
    /// Input dimension.
    pub input_dim: usize,
    /// Hidden-layer width.
    pub hidden_dim: usize,
    /// Action-space size (== number of logits in the policy head).
    pub action_dim: usize,
    /// RNG seed for weight init.
    pub seed: u64,
}

impl NetConfig {
    /// Sensible default for the attacker env. `input_dim` matches
    /// [`crate::env::STATE_DIM`] (bag of 15 trait counts + length +
    /// running fitness = 17).
    pub fn for_attacker() -> Self {
        Self {
            input_dim: 17,
            hidden_dim: 16,
            action_dim: 15,
            seed: 0xAAA1,
        }
    }

    /// Sensible default for the defender env. `input_dim` matches
    /// [`crate::env::STATE_DIM`] (17); `action_dim` is 16 to include
    /// the synthetic "end" action (see [`crate::env::GenomeAssemblyEnv`]).
    pub fn for_defender() -> Self {
        Self {
            input_dim: 17,
            hidden_dim: 16,
            action_dim: 16,
            seed: 0xDDD2,
        }
    }
}

/// Network + value head. The PPO trainer talks to this trait; the
/// concrete `DensePolicyNet` is the default backend.
pub trait PolicyNet {
    /// Forward pass: returns `(policy_logits, value)` for a single
    /// state vector.
    fn forward(&self, state: &[f64]) -> (Vec<f64>, f64);
    /// Number of trainable scalar parameters. Used to allocate the
    /// parameter buffer.
    fn num_params(&self) -> usize;
    /// Get the i-th parameter.
    fn param(&self, i: usize) -> f64;
    /// Set the i-th parameter.
    fn set_param(&mut self, i: usize, value: f64);
    /// Apply an Adam update to a parameter slot.
    fn adam_step(&mut self, i: usize, grad: f64, lr: f64, state: &mut AdamState) -> f64;
    /// Action-space size.
    fn action_dim(&self) -> usize;
}

/// Tiny Adam state. Per-parameter moments are kept in a flat
/// `Vec<(f64, f64)>` so the trainer can allocate one block up
/// front and index into it.
#[derive(Clone, Debug, Default)]
pub struct AdamState {
    /// (m, v) per parameter.
    pub moments: Vec<(f64, f64)>,
    /// Timestep (1-indexed).
    pub step: u64,
}

impl AdamState {
    /// Build a state with `n` zeroed moments.
    pub fn new(n: usize) -> Self {
        Self { moments: vec![(0.0, 0.0); n], step: 0 }
    }
}

/// A two-layer MLP with two heads. Layout:
///
/// ```text
/// params = [ W1 (hidden×in), b1 (hidden), W2p (action×hidden), b2p (action), W2v (hidden), b2v (1) ]
/// ```
///
/// `W1` is row-major with shape `(hidden, in)`. `W2p` is
/// row-major `(action, hidden)`. `W2v` is shape `(hidden,)`.
#[derive(Clone, Debug)]
pub struct DensePolicyNet {
    cfg: NetConfig,
    params: Vec<f64>,
}

impl DensePolicyNet {
    /// Build a new network with the given config.
    pub fn new(cfg: NetConfig) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let h = cfg.hidden_dim;
        let in_d = cfg.input_dim;
        let a = cfg.action_dim;
        let n = h * in_d + h + a * h + a + h + 1;
        let scale = (1.0 / (in_d as f64).sqrt()).max(1e-3);
        let mut params: Vec<f64> = (0..n)
            .map(|_| {
                let v: f64 = StandardNormal.sample(&mut rng);
                v * scale
            })
            .collect();
        // Zero-init the value bias (last slot) so initial values
        // don't dominate early updates.
        if let Some(last) = params.last_mut() {
            *last = 0.0;
        }
        Self { cfg, params }
    }

    /// Construct from an existing flat param vector (used for
    /// checkpoint loading).
    pub fn from_params(cfg: NetConfig, params: Vec<f64>) -> Self {
        Self { cfg, params }
    }

    /// Flatten the parameters into a `Vec<f64>`. Used for
    /// checkpointing.
    pub fn params(&self) -> &[f64] {
        &self.params
    }

    /// Compute the analytical gradient of the PPO clipped-surrogate
    /// + value-MSE − entropy objective over a minibatch.
    ///
    /// For each sample `s` the per-sample loss is
    /// `L = pol_loss(s) + c_v * val_loss(s) - c_e * ent(s)` where
    /// `pol_loss` is the standard PPO clipped surrogate. We sum
    /// `∂L/∂θ` across the batch, divide by the batch size, and
    /// return the flat gradient in the same layout as
    /// [`Self::params`].
    ///
    /// `samples` provides the (state, action, old log-prob, advantage,
    /// return) needed for the surrogate. All math is in
    /// `f64`; no autodiff crate is required.
    pub fn ppo_minibatch_grad(
        &self,
        samples: &[PpoSample<'_>],
        clip_epsilon: f64,
        value_coef: f64,
        entropy_coef: f64,
    ) -> Vec<f64> {
        let s = self.slices();
        let h = self.cfg.hidden_dim;
        let in_d = self.cfg.input_dim;
        let a = self.cfg.action_dim;
        let n = samples.len().max(1) as f64;

        // Accumulators for the six parameter tensors.
        let mut d_w1 = vec![0.0_f64; h * in_d];
        let mut d_b1 = vec![0.0_f64; h];
        let mut d_w2p = vec![0.0_f64; a * h];
        let mut d_b2p = vec![0.0_f64; a];
        let mut d_w2v = vec![0.0_f64; h];
        let mut d_b2v = 0.0_f64;

        let params = &self.params;
        for sample in samples {
            let fwd = self.forward_full(sample.state);
            let probs = softmax(&fwd.logits);
            let p_a = probs
                .get(sample.action)
                .copied()
                .unwrap_or(1e-12)
                .max(1e-12);
            let log_p_a = p_a.ln();
            let ratio = (log_p_a - sample.old_log_prob).exp();
            // `in_range` is true exactly when the unclipped term is
            // the one we minimise — outside this band the clipped
            // term is constant and the policy gradient is zero.
            let in_range = ratio >= 1.0 - clip_epsilon && ratio <= 1.0 + clip_epsilon;
            // Shannon entropy of the policy (filtered to keep `ln`
            // well-defined).
            let ent: f64 = -probs
                .iter()
                .filter(|p| **p > 1e-12)
                .map(|p| *p * p.ln())
                .sum::<f64>();

            // dL/d_logits[k]: sum of policy-loss grad (zero when
            // clipped) and the entropy-bonus grad.
            let mut d_logits = vec![0.0_f64; a];
            if in_range {
                // dL/d_logits[k] = -adv * ratio * (δ_{k,action} - p_k)
                let d_pol_action = -sample.advantage * ratio;
                for k in 0..a {
                    let delta = if k == sample.action {
                        1.0 - probs[k]
                    } else {
                        -probs[k]
                    };
                    d_logits[k] = d_pol_action * delta;
                }
            }
            // Entropy bonus: d(-c_e * ent)/d(logits) = c_e * p * (ln p + ent)
            for k in 0..a {
                let p = probs[k].max(1e-12);
                d_logits[k] += entropy_coef * p * (p.ln() + ent);
            }

            // dL/d_value = 2 * c_v * (value - ret)
            let d_value = 2.0 * value_coef * (fwd.value - sample.return_);

            // dL/d_hidden = d_logits · W2p + d_value · W2v
            let mut d_hidden = vec![0.0_f64; h];
            for i in 0..h {
                let mut acc = 0.0;
                for k in 0..a {
                    acc += d_logits[k] * params[s.w2p.start + k * h + i];
                }
                acc += d_value * params[s.w2v.start + i];
                d_hidden[i] = acc;
            }

            // dL/d_pre_hidden = d_hidden * (1 - tanh^2)
            let mut d_pre = vec![0.0_f64; h];
            for i in 0..h {
                d_pre[i] = d_hidden[i] * (1.0 - fwd.hidden[i].powi(2));
            }

            // Accumulate gradients for this sample.
            for i in 0..h {
                d_b1[i] += d_pre[i];
                for j in 0..in_d {
                    d_w1[i * in_d + j] += d_pre[i] * sample.state[j];
                }
            }
            for k in 0..a {
                d_b2p[k] += d_logits[k];
                for i in 0..h {
                    d_w2p[k * h + i] += d_logits[k] * fwd.hidden[i];
                }
            }
            for i in 0..h {
                d_w2v[i] += d_value * fwd.hidden[i];
            }
            d_b2v += d_value;
        }

        // Average over the minibatch and assemble the flat gradient
        // in the same layout as `params`.
        let mut grad = vec![0.0_f64; self.params.len()];
        for v in d_w1.iter_mut() { *v /= n; }
        for v in d_b1.iter_mut() { *v /= n; }
        for v in d_w2p.iter_mut() { *v /= n; }
        for v in d_b2p.iter_mut() { *v /= n; }
        for v in d_w2v.iter_mut() { *v /= n; }
        d_b2v /= n;

        grad[s.w1.clone()].copy_from_slice(&d_w1);
        grad[s.b1.clone()].copy_from_slice(&d_b1);
        grad[s.w2p.clone()].copy_from_slice(&d_w2p);
        grad[s.b2p.clone()].copy_from_slice(&d_b2p);
        grad[s.w2v.clone()].copy_from_slice(&d_w2v);
        // b2v is a single scalar slot.
        if let Some(slot) = grad.get_mut(s.b2v.start) {
            *slot = d_b2v;
        }
        grad
    }

    /// Width of the hidden layer.
    pub fn hidden_dim(&self) -> usize {
        self.cfg.hidden_dim
    }

    /// Input dimension.
    pub fn input_dim(&self) -> usize {
        self.cfg.input_dim
    }

    /// Compute the slice ranges for the four sub-tensors.
    fn slices(&self) -> Slices {
        let h = self.cfg.hidden_dim;
        let in_d = self.cfg.input_dim;
        let a = self.cfg.action_dim;
        let w1_end = h * in_d;
        let b1_end = w1_end + h;
        let w2p_end = b1_end + a * h;
        let b2p_end = w2p_end + a;
        let w2v_end = b2p_end + h;
        let b2v_end = w2v_end + 1;
        Slices {
            w1: 0..w1_end,
            b1: w1_end..b1_end,
            w2p: b1_end..w2p_end,
            b2p: w2p_end..b2p_end,
            w2v: b2p_end..w2v_end,
            b2v: w2v_end..b2v_end,
        }
    }

    /// Full forward pass returning all intermediates (used for
    /// finite-difference gradients and to keep the math auditable).
    pub fn forward_full(&self, x: &[f64]) -> ForwardResult {
        let s = self.slices();
        let h = self.cfg.hidden_dim;
        let in_d = self.cfg.input_dim;
        let a = self.cfg.action_dim;
        let mut hidden = vec![0.0_f64; h];
        for i in 0..h {
            let mut acc = self.params[s.b1.start + i];
            for j in 0..in_d {
                acc += self.params[s.w1.start + i * in_d + j] * x[j];
            }
            hidden[i] = acc.tanh();
        }
        let mut logits = vec![0.0_f64; a];
        for i in 0..a {
            let mut acc = self.params[s.b2p.start + i];
            for j in 0..h {
                acc += self.params[s.w2p.start + i * h + j] * hidden[j];
            }
            logits[i] = acc;
        }
        let mut value = self.params[s.b2v.start];
        for j in 0..h {
            value += self.params[s.w2v.start + j] * hidden[j];
        }
        ForwardResult { hidden, logits, value }
    }
}

struct Slices {
    w1: std::ops::Range<usize>,
    b1: std::ops::Range<usize>,
    w2p: std::ops::Range<usize>,
    b2p: std::ops::Range<usize>,
    w2v: std::ops::Range<usize>,
    b2v: std::ops::Range<usize>,
}

/// Returned by [`DensePolicyNet::forward_full`].
#[derive(Clone, Debug)]
pub struct ForwardResult {
    /// Hidden activations.
    pub hidden: Vec<f64>,
    /// Policy logits.
    pub logits: Vec<f64>,
    /// Value estimate.
    pub value: f64,
}

impl PolicyNet for DensePolicyNet {
    fn forward(&self, state: &[f64]) -> (Vec<f64>, f64) {
        let r = self.forward_full(state);
        (r.logits, r.value)
    }

    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn param(&self, i: usize) -> f64 {
        self.params.get(i).copied().unwrap_or(0.0)
    }

    fn set_param(&mut self, i: usize, value: f64) {
        if let Some(slot) = self.params.get_mut(i) {
            *slot = value;
        }
    }

    fn adam_step(&mut self, i: usize, grad: f64, lr: f64, state: &mut AdamState) -> f64 {
        // Standard Adam. b1=0.9, b2=0.999, eps=1e-8.
        let (mut m, mut v) = state.moments.get(i).copied().unwrap_or((0.0, 0.0));
        state.step += 1;
        let b1 = 0.9_f64;
        let b2 = 0.999_f64;
        let eps = 1e-8_f64;
        m = b1 * m + (1.0 - b1) * grad;
        v = b2 * v + (1.0 - b2) * grad * grad;
        if let Some(slot) = state.moments.get_mut(i) {
            *slot = (m, v);
        }
        let m_hat = m / (1.0 - b1.powi(state.step as i32));
        let v_hat = v / (1.0 - b2.powi(state.step as i32));
        let update = lr * m_hat / (v_hat.sqrt() + eps);
        if let Some(slot) = self.params.get_mut(i) {
            *slot -= update;
        }
        update
    }

    fn action_dim(&self) -> usize {
        self.cfg.action_dim
    }
}

/// Numerically-stable softmax over a slice.
pub fn softmax(logits: &[f64]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / logits.len() as f64; logits.len()];
    }
    for e in exps.iter_mut() {
        *e /= sum;
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_shape_matches_config() {
        let cfg = NetConfig {
            input_dim: 4,
            hidden_dim: 8,
            action_dim: 5,
            seed: 1,
        };
        let net = DensePolicyNet::new(cfg);
        let (logits, value) = net.forward(&[0.1, 0.2, 0.3, 0.4]);
        assert_eq!(logits.len(), 5);
        assert!(value.is_finite());
        assert!(logits.iter().all(|l| l.is_finite()));
    }

    #[test]
    fn softmax_is_a_distribution() {
        let s = softmax(&[1.0, 2.0, 3.0, 4.0]);
        let sum: f64 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(s.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn adam_step_moves_param() {
        let mut net = DensePolicyNet::new(NetConfig {
            input_dim: 1,
            hidden_dim: 1,
            action_dim: 1,
            seed: 1,
        });
        let mut st = AdamState::new(net.num_params());
        let p0 = net.param(0);
        for _ in 0..10 {
            net.adam_step(0, 0.5, 0.01, &mut st);
        }
        let p1 = net.param(0);
        assert!((p1 - p0).abs() > 1e-9);
    }
}
