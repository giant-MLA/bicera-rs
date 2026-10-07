//! From-scratch PPO trainer.
//!
//! The PPO loss is the standard clipped surrogate
//!
//! ```text
//! L_clip = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
//! ```
//!
//! with a value-MSE term and an entropy bonus. Adam is used for
//! parameter updates.
//!
//! ## Gradient
//!
//! Gradients are computed **analytically** in
//! [`DensePolicyNet::ppo_minibatch_grad`](crate::net::DensePolicyNet::ppo_minibatch_grad)
//! — a closed-form backward through the two-layer MLP for the PPO
//! loss. This replaces the original finite-difference estimator
//! (2×|θ| forward passes per gradient) with a single forward +
//! analytic backward per minibatch. Finite differences remain
//! available as a debug / CI cross-check via
//! [`PpoTrainer::fd_minibatch_grad`].

use crate::env::BiceraEnv;
use crate::net::{softmax, AdamState, DensePolicyNet, PolicyNet, PpoSample};
use crate::replay::{Transition, TransitionBuffer};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// PPO hyperparameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PpoConfig {
    /// Number of transitions to collect per rollout.
    pub rollout_len: usize,
    /// Number of PPO epochs to run per rollout.
    pub num_epochs: usize,
    /// Minibatch size for the PPO update pass.
    pub minibatch_size: usize,
    /// Discount factor in `[0, 1)`.
    pub gamma: f64,
    /// GAE lambda in `[0, 1)`.
    pub lambda: f64,
    /// PPO clip ratio ε.
    pub clip_epsilon: f64,
    /// Value-loss coefficient.
    pub value_coef: f64,
    /// Entropy-bonus coefficient.
    pub entropy_coef: f64,
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Finite-difference ε. Used only by the debug FD check
    /// ([`PpoTrainer::fd_minibatch_grad`]); the default trainer path
    /// uses analytical gradients.
    pub fd_eps: f64,
    /// RNG seed for the trainer.
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            rollout_len: 256,
            num_epochs: 4,
            minibatch_size: 32,
            gamma: 0.99,
            lambda: 0.95,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            learning_rate: 1e-3,
            fd_eps: 1e-4,
            seed: 0xC0DE_F00D,
        }
    }
}

/// A snapshot of training statistics for one rollout.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PpoStats {
    /// Episode index (rollout count, 0-based).
    pub episode: usize,
    /// Mean episode return over the rollout's completed episodes.
    pub mean_return: f64,
    /// Mean PPO-clip loss (over the update pass).
    pub mean_policy_loss: f64,
    /// Mean value loss.
    pub mean_value_loss: f64,
    /// Mean entropy of the policy distribution.
    pub mean_entropy: f64,
}

/// Snapshot of one transition used during the update pass. We
/// pre-extract the *constant* parts (state, action, old log-prob,
/// advantage, return) so the per-minibatch loss is a pure function
/// of the current network parameters.
pub(crate) struct Cached {
    state: Vec<f64>,
    action: usize,
    log_prob_old: f64,
    adv: f64,
    ret: f64,
}

/// The PPO trainer.
///
/// The trainer is generic over the env (so attacker / defender
/// envs are both supported) and is specialised to
/// [`DensePolicyNet`] for the policy net — the analytical backward
/// is hand-written for the two-layer MLP. A future Burn / candle
/// backend would replace the backward call with an autodiff-based
/// version (the rest of the trainer — buffer, GAE, clipping — does
/// not need to change).
pub struct PpoTrainer<E: BiceraEnv> {
    cfg: PpoConfig,
    net: DensePolicyNet,
    adam: AdamState,
    buffer: TransitionBuffer,
    env: E,
    rng: rand::rngs::StdRng,
    stats: Vec<PpoStats>,
    state: Vec<f64>,
    episodes: usize,
}

impl<E: BiceraEnv> PpoTrainer<E> {
    /// Build a new trainer.
    pub fn new(cfg: PpoConfig, net: DensePolicyNet, env: E) -> Self {
        let adam = AdamState::new(net.num_params());
        let rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let buffer = TransitionBuffer::new(cfg.rollout_len);
        Self {
            cfg,
            net,
            adam,
            buffer,
            env,
            rng,
            stats: Vec::new(),
            state: Vec::new(),
            episodes: 0,
        }
    }

    /// Borrow the network (e.g. to save a checkpoint).
    pub fn net(&self) -> &DensePolicyNet {
        &self.net
    }

    /// Borrow the network mutably (e.g. to load weights).
    pub fn net_mut(&mut self) -> &mut DensePolicyNet {
        &mut self.net
    }

    /// All stats emitted so far.
    pub fn stats(&self) -> &[PpoStats] {
        &self.stats
    }

    /// Run a complete rollout + PPO update. Returns the [`PpoStats`]
    /// for the rollout.
    pub fn step(&mut self) -> Result<PpoStats, PpoError> {
        if self.state.is_empty() {
            self.state = self.env.reset();
        }
        // 1. Collect a rollout.
        self.buffer.clear();
        let mut completed_returns: Vec<f64> = Vec::new();
        for _ in 0..self.cfg.rollout_len {
            let (logits, value) = self.net.forward(&self.state);
            let probs = softmax(&logits);
            let action = sample_action(&probs, &mut self.rng);
            let log_prob = log_prob_action(&probs, action);
            let prev_state = self.state.clone();
            let outcome = self.env.step(action);
            if outcome.done {
                completed_returns.push(outcome.reward);
            }
            self.buffer.push(Transition::from_step(
                &prev_state,
                action,
                log_prob,
                value,
                &outcome,
            ));
            self.state = outcome.state;
            if outcome.done {
                self.episodes += 1;
                self.state = self.env.reset();
            }
        }
        let last_value = self.net.forward(&self.state).1;

        // 2. Compute advantages and returns.
        let (advs, rets) = self.buffer.advantages(self.cfg.gamma, self.cfg.lambda, last_value);

        // 3. Normalise advantages.
        let adv_mean = advs.iter().sum::<f64>() / advs.len().max(1) as f64;
        let adv_var = advs.iter().map(|a| (a - adv_mean).powi(2)).sum::<f64>() / advs.len().max(1) as f64;
        let adv_std = adv_var.sqrt().max(1e-6);
        let advs_n: Vec<f64> = advs.iter().map(|a| (a - adv_mean) / adv_std).collect();

        // 4. Build the cached snapshot list.
        let cached: Vec<Cached> = {
            let buf = &self.buffer;
            (0..buf.len())
                .map(|i| {
                    let t = buf.iter().nth(i).expect("in-bounds");
                    Cached {
                        state: t.state.clone(),
                        action: t.action,
                        log_prob_old: t.log_prob,
                        adv: advs_n[i],
                        ret: rets[i],
                    }
                })
                .collect()
        };

        // 5. PPO update pass.
        let mut policy_loss_acc = 0.0;
        let mut value_loss_acc = 0.0;
        let mut entropy_acc = 0.0;
        let mut n_updates = 0;

        for _epoch in 0..self.cfg.num_epochs {
            let mut idx: Vec<usize> = (0..cached.len()).collect();
            idx.shuffle(&mut self.rng);
            for chunk in idx.chunks(self.cfg.minibatch_size) {
                let (pol_loss, val_loss, ent) = self.update_minibatch(chunk, &cached);
                policy_loss_acc += pol_loss;
                value_loss_acc += val_loss;
                entropy_acc += ent;
                n_updates += 1;
            }
        }

        let n = n_updates.max(1) as f64;
        let stats = PpoStats {
            episode: self.stats.len(),
            mean_return: if completed_returns.is_empty() {
                0.0
            } else {
                completed_returns.iter().sum::<f64>() / completed_returns.len() as f64
            },
            mean_policy_loss: policy_loss_acc / n,
            mean_value_loss: value_loss_acc / n,
            mean_entropy: entropy_acc / n,
        };
        self.stats.push(stats.clone());
        Ok(stats)
    }

    /// Compute the analytical gradient of the per-minibatch loss
    /// w.r.t. every parameter, and apply the Adam step. Returns
    /// the (policy_loss, value_loss, entropy) at the *current*
    /// parameters.
    fn update_minibatch(&mut self, indices: &[usize], cached: &[Cached]) -> (f64, f64, f64) {
        let (pol_loss, val_loss, ent) = self.minibatch_loss(indices, cached);

        // Build the borrowed samples for the analytical backward.
        let samples: Vec<PpoSample<'_>> = indices
            .iter()
            .map(|&i| {
                let c = &cached[i];
                PpoSample {
                    state: &c.state,
                    action: c.action,
                    old_log_prob: c.log_prob_old,
                    advantage: c.adv,
                    return_: c.ret,
                }
            })
            .collect();

        let grads = self.net.ppo_minibatch_grad(
            &samples,
            self.cfg.clip_epsilon,
            self.cfg.value_coef,
            self.cfg.entropy_coef,
        );

        for p in 0..self.net.num_params() {
            self.net
                .adam_step(p, grads[p], self.cfg.learning_rate, &mut self.adam);
        }
        (pol_loss, val_loss, ent)
    }

    /// Per-minibatch loss with the *current* network parameters.
    fn minibatch_loss(&self, indices: &[usize], cached: &[Cached]) -> (f64, f64, f64) {
        let mut pol = 0.0;
        let mut val = 0.0;
        let mut ent = 0.0;
        for &i in indices {
            let c = &cached[i];
            let (logits, value) = self.net.forward(&c.state);
            let probs = softmax(&logits);
            let log_prob_new = probs
                .get(c.action)
                .copied()
                .unwrap_or(1e-12)
                .max(1e-12)
                .ln();
            let ratio = (log_prob_new - c.log_prob_old).exp();
            let unclipped = ratio * c.adv;
            let clipped = ratio.clamp(1.0 - self.cfg.clip_epsilon, 1.0 + self.cfg.clip_epsilon) * c.adv;
            pol += -unclipped.min(clipped);
            val += (c.ret - value).powi(2);
            for p in &probs {
                if *p > 1e-12 {
                    ent -= *p * p.ln();
                }
            }
        }
        let n = indices.len().max(1) as f64;
        (pol / n, val / n, ent / n)
    }

    /// Cross-check the analytical gradient against a finite-
    /// difference estimate. This is O(|θ|) forward passes per call
    /// so it's not used in the main update path — it lives here for
    /// CI / debug verification that the analytical backward is
    /// correct.
    #[allow(dead_code)]
    pub(crate) fn fd_minibatch_grad(
        &self,
        indices: &[usize],
        cached: &[Cached],
        fd_eps: f64,
    ) -> Vec<f64> {
        let n_params = self.net.num_params();
        let mut grads = vec![0.0_f64; n_params];
        let mut net = self.net.clone();
        for p in 0..n_params {
            let x = net.param(p);
            net.set_param(p, x + fd_eps);
            let lp = {
                // We need to compute the loss with the perturbed
                // net, so use a local minibatch_loss helper.
                let (a, b, c) = Self::loss_with(&net, indices, cached, &self.cfg);
                a + self.cfg.value_coef * b - self.cfg.entropy_coef * c
            };
            net.set_param(p, x - fd_eps);
            let lm = {
                let (a, b, c) = Self::loss_with(&net, indices, cached, &self.cfg);
                a + self.cfg.value_coef * b - self.cfg.entropy_coef * c
            };
            net.set_param(p, x);
            grads[p] = (lp - lm) / (2.0 * fd_eps);
        }
        grads
    }

    /// Helper for [`Self::fd_minibatch_grad`] — compute the PPO
    /// loss components for a (possibly perturbed) net.
    #[allow(dead_code)]
    fn loss_with(
        net: &DensePolicyNet,
        indices: &[usize],
        cached: &[Cached],
        cfg: &PpoConfig,
    ) -> (f64, f64, f64) {
        let mut pol = 0.0;
        let mut val = 0.0;
        let mut ent = 0.0;
        for &i in indices {
            let c = &cached[i];
            let (logits, value) = net.forward(&c.state);
            let probs = softmax(&logits);
            let log_prob_new = probs
                .get(c.action)
                .copied()
                .unwrap_or(1e-12)
                .max(1e-12)
                .ln();
            let ratio = (log_prob_new - c.log_prob_old).exp();
            let unclipped = ratio * c.adv;
            let clipped = ratio.clamp(1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * c.adv;
            pol += -unclipped.min(clipped);
            val += (c.ret - value).powi(2);
            for p in &probs {
                if *p > 1e-12 {
                    ent -= *p * p.ln();
                }
            }
        }
        let n = indices.len().max(1) as f64;
        (pol / n, val / n, ent / n)
    }
}

/// Sample one action from a categorical distribution.
fn sample_action(probs: &[f64], rng: &mut impl Rng) -> usize {
    if probs.is_empty() {
        return 0;
    }
    let r: f64 = rng.gen();
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if r <= acc {
            return i;
        }
    }
    probs.len() - 1
}

/// Log-probability of `action` under a categorical distribution.
fn log_prob_action(probs: &[f64], action: usize) -> f64 {
    probs
        .get(action)
        .map(|p| p.max(1e-12).ln())
        .unwrap_or(f64::NEG_INFINITY)
}

/// Errors produced by the trainer.
#[derive(Debug, thiserror::Error)]
pub enum PpoError {
    /// The trainer cannot make progress (e.g. zero-action env).
    #[error("training produced no transitions")]
    NoTransitions,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::TraitSelectionEnv;
    use crate::net::{DensePolicyNet, NetConfig};

    #[test]
    fn trainer_runs_one_rollout() {
        let cfg = PpoConfig {
            rollout_len: 32,
            minibatch_size: 8,
            num_epochs: 2,
            ..PpoConfig::default()
        };
        let net = DensePolicyNet::new(NetConfig {
            input_dim: 17,
            hidden_dim: 4,
            action_dim: 15,
            seed: 1,
        });
        let env = TraitSelectionEnv::new(2);
        let mut trainer = PpoTrainer::new(cfg, net, env);
        let stats = trainer.step().expect("one rollout");
        assert_eq!(stats.episode, 0);
        assert_eq!(trainer.stats().len(), 1);
    }

    #[test]
    fn sample_action_stays_in_range() {
        let probs = vec![0.2; 5];
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        for _ in 0..100 {
            let a = sample_action(&probs, &mut rng);
            assert!(a < 5);
        }
    }

    #[test]
    fn analytical_gradient_matches_fd() {
        // Build a tiny trainer and a small cached batch by hand.
        // Then check that the analytical gradient agrees with the
        // finite-difference estimate to a few decimal places. This
        // catches sign / layout bugs in the analytical backward.
        use crate::env::TraitSelectionEnv;
        let cfg = PpoConfig {
            rollout_len: 8,
            minibatch_size: 4,
            num_epochs: 1,
            clip_epsilon: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.01,
            learning_rate: 1e-3,
            fd_eps: 1e-4,
            ..PpoConfig::default()
        };
        let net = DensePolicyNet::new(NetConfig {
            input_dim: 17,
            hidden_dim: 4,
            action_dim: 5,
            seed: 42,
        });
        let env = TraitSelectionEnv::new(2);
        let mut trainer = PpoTrainer::new(cfg.clone(), net, env);
        trainer.state = trainer.env.reset();

        // Collect a small rollout by hand.
        let mut cached: Vec<Cached> = Vec::new();
        for _ in 0..cfg.rollout_len {
            let (logits, _value) = trainer.net.forward(&trainer.state);
            let probs = softmax(&logits);
            let action = sample_action(&probs, &mut trainer.rng);
            let log_prob = probs.get(action).copied().unwrap_or(1e-12).max(1e-12).ln();
            let prev = trainer.state.clone();
            let out = trainer.env.step(action);
            cached.push(Cached {
                state: prev,
                action,
                log_prob_old: log_prob,
                adv: 0.1, // synthetic
                ret: 0.5,
            });
            trainer.state = out.state;
            if out.done {
                trainer.state = trainer.env.reset();
            }
        }

        // Compare analytical and FD gradients for the full batch.
        let samples: Vec<PpoSample<'_>> = cached
            .iter()
            .map(|c| PpoSample {
                state: &c.state,
                action: c.action,
                old_log_prob: c.log_prob_old,
                advantage: c.adv,
                return_: c.ret,
            })
            .collect();
        let analytical = trainer
            .net
            .ppo_minibatch_grad(&samples, cfg.clip_epsilon, cfg.value_coef, cfg.entropy_coef);
        let fd = trainer.fd_minibatch_grad(&(0..cached.len()).collect::<Vec<_>>(), &cached, cfg.fd_eps);
        assert_eq!(analytical.len(), fd.len());
        let mut max_abs = 0.0_f64;
        for (a, f) in analytical.iter().zip(fd.iter()) {
            max_abs = max_abs.max((a - f).abs());
        }
        // FD with eps=1e-4 has truncation + roundoff error on the
        // order of 1e-2 for a few-hundred-parameter net. We allow
        // 1e-2 as a generous sanity threshold.
        assert!(
            max_abs < 1e-2,
            "max abs diff between analytical and FD gradient: {max_abs} (too large)"
        );
    }
}
