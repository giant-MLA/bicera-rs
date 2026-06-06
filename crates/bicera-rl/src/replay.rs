//! Transition buffer used by the PPO trainer.

use crate::env::StepOutcome;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// A single transition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transition {
    /// State at which the action was taken.
    pub state: Vec<f64>,
    /// Action taken.
    pub action: usize,
    /// Log-probability of the action under the policy that took it.
    pub log_prob: f64,
    /// Value estimate at `state`.
    pub value: f64,
    /// Reward received.
    pub reward: f64,
    /// `true` iff the episode ended after this transition.
    pub done: bool,
}

impl Transition {
    /// Convert an env step into a transition (the trainer fills in
    /// `log_prob` and `value` from the policy that took the action).
    pub fn from_step(prev_state: &[f64], action: usize, log_prob: f64, value: f64, step: &StepOutcome) -> Self {
        Self {
            state: prev_state.to_vec(),
            action,
            log_prob,
            value,
            reward: step.reward,
            done: step.done,
        }
    }
}

/// A fixed-capacity FIFO buffer of transitions. When the buffer is
/// full, the next `push` evicts the oldest entry.
#[derive(Clone, Debug, Default)]
pub struct TransitionBuffer {
    capacity: usize,
    buf: Vec<Transition>,
}

impl TransitionBuffer {
    /// Construct an empty buffer with the given capacity. The PPO
    /// trainer uses this to collect a rollout before doing an
    /// update pass.
    pub fn new(capacity: usize) -> Self {
        Self { capacity, buf: Vec::with_capacity(capacity) }
    }

    /// Push a transition. Evicts the oldest if at capacity.
    pub fn push(&mut self, t: Transition) {
        if self.buf.len() >= self.capacity {
            self.buf.remove(0);
        }
        self.buf.push(t);
    }

    /// Length.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Is the buffer empty?
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// All transitions in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &Transition> {
        self.buf.iter()
    }

    /// Clear the buffer.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Group by episode end. The PPO trainer uses this to compute
    /// returns/advantages per episode.
    pub fn episodes(&self) -> Vec<Vec<&Transition>> {
        let mut out: Vec<Vec<&Transition>> = Vec::new();
        let mut current: Vec<&Transition> = Vec::new();
        for t in &self.buf {
            current.push(t);
            if t.done {
                out.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
        out
    }

    /// Rollout returns `G_t` (discounted cumulative reward) per
    /// transition, grouped by episode. The last transition of a
    /// done episode bootstraps with 0; everything else uses the
    /// standard discounted formula.
    pub fn returns(&self, gamma: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.buf.len());
        for ep in self.episodes() {
            let mut g = 0.0;
            for t in ep.iter().rev() {
                g = t.reward + gamma * g;
                out.push(g);
            }
            // `out` got pushed in reverse order for the episode.
            // We need to fix the order to match the buffer's
            // chronological order.
            let n = ep.len();
            // Drop the n we just pushed and re-insert in correct
            // order.
            for _ in 0..n {
                out.pop();
            }
            let mut forward: Vec<f64> = Vec::with_capacity(n);
            let mut acc = 0.0;
            for t in ep.iter().rev() {
                acc = t.reward + gamma * acc;
                forward.push(acc);
            }
            forward.reverse();
            out.extend(forward);
        }
        out
    }

    /// Compute GAE advantages per transition.
    pub fn advantages(
        &self,
        gamma: f64,
        lambda: f64,
        last_value: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        // Returns indexed the same way as `self.buf` (chronological).
        let mut advs: Vec<f64> = vec![0.0; self.buf.len()];
        let mut rets: Vec<f64> = vec![0.0; self.buf.len()];
        let mut next_value = last_value;
        let mut next_done: f64 = 0.0; // 1.0 at the start of a new episode
        let mut gae = 0.0;
        // We work in reverse to compute the GAE recursion.
        // Track episode boundaries with a separate pass: when we
        // cross a `done` from right to left, the next state's
        // bootstrapped value is 0 and the GAE resets.
        for (i, t) in self.buf.iter().enumerate().rev() {
            let delta = t.reward + gamma * next_value * (1.0 - next_done) - t.value;
            gae = delta + gamma * lambda * (1.0 - next_done) * gae;
            advs[i] = gae;
            rets[i] = gae + t.value;
            next_value = t.value;
            next_done = if t.done { 1.0 } else { 0.0 };
            let _ = i;
        }
        (advs, rets)
    }
}

/// Helper: count the number of times each `(state, action)` pair
/// appears. Used to compute empirical action distributions for
/// diagnostics.
#[allow(dead_code)]
pub fn action_histogram(buf: &TransitionBuffer) -> IndexMap<usize, usize> {
    let mut h: IndexMap<usize, usize> = IndexMap::new();
    for t in buf.iter() {
        *h.entry(t.action).or_insert(0) += 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy(action: usize, reward: f64, done: bool) -> Transition {
        Transition {
            state: vec![0.0; 4],
            action,
            log_prob: 0.0,
            value: 0.0,
            reward,
            done,
        }
    }

    #[test]
    fn episodes_group_by_done() {
        let mut b = TransitionBuffer::new(100);
        b.push(dummy(0, 0.0, false));
        b.push(dummy(1, 0.0, false));
        b.push(dummy(2, 0.0, true));
        b.push(dummy(0, 0.0, true));
        let eps = b.episodes();
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].len(), 3);
        assert_eq!(eps[1].len(), 1);
    }

    #[test]
    fn returns_sum_to_terminal_reward() {
        let mut b = TransitionBuffer::new(100);
        b.push(dummy(0, 1.0, false));
        b.push(dummy(0, 1.0, false));
        b.push(dummy(0, 1.0, true));
        let r = b.returns(1.0);
        assert_eq!(r.len(), 3);
        assert!((r[0] - 3.0).abs() < 1e-9);
        assert!((r[1] - 2.0).abs() < 1e-9);
        assert!((r[2] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn advantages_have_same_length_as_buffer() {
        let mut b = TransitionBuffer::new(100);
        b.push(dummy(0, 0.5, false));
        b.push(dummy(0, 0.5, true));
        let (advs, rets) = b.advantages(0.99, 0.95, 0.0);
        assert_eq!(advs.len(), 2);
        assert_eq!(rets.len(), 2);
    }
}
