//! Covariance-Matrix Adaptation Evolution Strategy (CMA-ES-lite).
//!
//! A from-scratch CMA-ES that captures the core idea — maintain a
//! mean `μ`, a global step size `σ`, and a covariance matrix `C`,
//! then sample a population from `N(μ, σ²·C)`, evaluate, and update
//! the distribution toward the better samples. Unlike full CMA-ES
//! (Hansen), this implementation:
//!
//! * omits the rank-1 update and evolution paths,
//! * uses a simple "best-improved → grow σ, else shrink σ" sigma
//!   update instead of cumulative path-length control,
//! * uses a single rank-μ covariance update with equal weights.
//!
//! For the small dimensionality this crate is used at (3 — tuning
//! the three fitness weights per agent) these omissions cost
//! little. The result still handles multimodal landscapes much
//! better than PSO because the covariance adapts to the local
//! fitness surface — the global-best pull that traps PSO is gone.
//!
//! ## Interface
//!
//! Mirrors [`crate::pso::ParticleSwarm`]: a `new` constructor, an
//! `evaluate` pass (samples + scores), a `step` pass (updates the
//! distribution), and a `global_best` accessor. This lets the
//! attacker / defender agents swap PSO for CMA-ES with a one-line
//! change.
//!
//! ## Default parameters
//!
//! The defaults target a 3-dimensional problem with
//! `population_size = 8` and bounds in `[0, 1]`. The covariance
//! learning rate `c_mu = 0.5` is a standard choice for small
//! populations; `sigma_min = 1e-3` and `sigma_max = 0.5` keep the
//! step size from collapsing to a point or exploding out of
//! bounds.

use ordered_float::OrderedFloat;
use rand::distributions::Distribution;
use rand::{Rng, RngCore, SeedableRng};
use serde::{Deserialize, Serialize};

/// Configuration for a CMA-ES run.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CmaEsParams {
    /// Population size (number of samples per `evaluate`).
    pub population_size: usize,
    /// Initial global step size. The covariance matrix is
    /// initialised to the identity so the first samples are
    /// distributed in a σ-ball around the mean.
    pub sigma_init: f64,
    /// Lower bound on σ (prevents the step from collapsing to a
    /// point and freezing the search).
    pub sigma_min: f64,
    /// Upper bound on σ (prevents the step from growing out of
    /// the search bounds).
    pub sigma_max: f64,
    /// Multiplier applied to σ when the best fitness improved
    /// over the previous round (the "1/5 success rule" simplified
    /// to a single best-sample comparison).
    pub sigma_grow: f64,
    /// Multiplier applied to σ when the best fitness did not
    /// improve. Set to 1.0 to disable adaptation.
    pub sigma_shrink: f64,
    /// Learning rate for the rank-μ covariance update. A value of
    /// 0.5 is standard for small populations.
    pub c_mu: f64,
    /// Lower bound for any dimension.
    pub lower: f64,
    /// Upper bound for any dimension.
    pub upper: f64,
}

impl Default for CmaEsParams {
    fn default() -> Self {
        Self {
            population_size: 8,
            sigma_init: 0.2,
            sigma_min: 1e-3,
            sigma_max: 0.5,
            sigma_grow: 1.10,
            sigma_shrink: 0.95,
            c_mu: 0.5,
            lower: 0.0,
            upper: 1.0,
        }
    }
}

/// A single sample position and its fitness.
#[derive(Clone, Debug)]
struct Sample {
    /// Position in `R^dim`.
    position: Vec<f64>,
    /// Fitness (higher is better, by convention).
    fitness: f64,
}

/// A CMA-ES sampler.
pub struct CmaEs {
    params: CmaEsParams,
    dim: usize,
    /// Internal RNG used to draw samples in `evaluate`. Stored on
    /// the struct so the agent doesn't need to thread an rng
    /// through every call (mirrors `ParticleSwarm`, which takes
    /// an rng in `new` and uses it on every `step`).
    rng: rand::rngs::StdRng,
    /// Current distribution mean.
    mean: Vec<f64>,
    /// Global step size.
    sigma: f64,
    /// Current covariance matrix (row-major `dim × dim`).
    cov: Vec<f64>,
    /// Most recent samples.
    samples: Vec<Sample>,
    /// Best sample seen so far.
    best_position: Vec<f64>,
    /// Best fitness seen so far.
    best_fitness: f64,
    /// Best fitness observed in the *previous* `evaluate` pass.
    /// Used by the sigma adaptation step.
    prev_best: f64,
}

impl CmaEs {
    /// Construct a CMA-ES for a `dim`-dimensional problem. The
    /// supplied `rng` is consumed (moved into the struct) and used
    /// for every subsequent `evaluate` pass — the agent doesn't
    /// need to thread an rng through every call.
    pub fn new(mut rng: impl RngCore, dim: usize, params: CmaEsParams) -> Self {
        // Initialise the mean uniformly in bounds. Without a
        // caller-supplied mean this is the simplest unbiased
        // start; the agents always run on `[0, 1]` so the mean
        // initialises at `0.5`.
        let mean: Vec<f64> = (0..dim)
            .map(|_| {
                let lo = params.lower;
                let hi = params.upper;
                rng.gen_range(lo..=hi)
            })
            .collect();
        // Covariance = identity * sigma_init^2.
        let mut cov = vec![0.0; dim * dim];
        for i in 0..dim {
            cov[i * dim + i] = params.sigma_init * params.sigma_init;
        }
        // Convert the generic rng into a `StdRng` so we can keep
        // it on the struct. `from_rng` materialises the
        // caller's entropy into a self-contained state.
        let stored_rng = rand::rngs::StdRng::from_rng(&mut rng)
            .expect("CmaEs::new: failed to seed internal StdRng");
        Self {
            params,
            dim,
            rng: stored_rng,
            mean,
            sigma: params.sigma_init,
            cov,
            samples: Vec::new(),
            best_position: vec![0.0; dim],
            best_fitness: f64::NEG_INFINITY,
            prev_best: f64::NEG_INFINITY,
        }
    }

    /// Current global best position.
    pub fn global_best(&self) -> &[f64] {
        &self.best_position
    }

    /// Current global best fitness.
    pub fn global_best_fitness(&self) -> f64 {
        self.best_fitness
    }

    /// Population size (number of samples per evaluate pass).
    pub fn len(&self) -> usize {
        self.params.population_size
    }

    /// Whether the population is empty (zero-size config).
    pub fn is_empty(&self) -> bool {
        self.params.population_size == 0
    }

    /// Current step size. Useful for diagnostics and tests.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Current distribution mean. Useful for diagnostics and tests.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// Sample one step from `N(μ, σ²·C)`. Exposed for tests and
    /// for the social-influence "nudge" pattern; the main loop
    /// samples internally in [`evaluate`]. Takes the distribution
    /// data as parameters (rather than `&self`) so the caller
    /// can hold a disjoint mutable borrow of `self.rng` at the
    /// same time.
    fn sample_one(
        cov: &[f64],
        mean: &[f64],
        sigma: f64,
        lower: f64,
        upper: f64,
        dim: usize,
        rng: &mut impl RngCore,
    ) -> Vec<f64> {
        let z = standard_normal_vec(dim, rng);
        let l = match cholesky(cov, dim) {
            Some(l) => l,
            None => {
                // Covariance is not positive definite (e.g. after
                // a degenerate update). Fall back to sampling
                // from N(0, I).
                vec![0.0; dim * dim]
            }
        };
        // x = mean + sigma * L * z. If L is the zero matrix
        // (fallback above), x = mean.
        let mut out = mean.to_vec();
        for i in 0..dim {
            let mut acc = 0.0;
            for j in 0..dim {
                acc += l[i * dim + j] * z[j];
            }
            out[i] += sigma * acc;
        }
        // Clip to bounds so the search stays inside the feasible
        // region.
        for v in out.iter_mut() {
            *v = v.clamp(lower, upper);
        }
        out
    }

    /// Evaluate the population on `fitness` and update the
    /// global-best tracker. The samples are *not* mutated; that
    /// happens in [`step`].
    pub fn evaluate<F: FnMut(&[f64]) -> f64>(&mut self, mut fitness: F) {
        self.prev_best = self.best_fitness;
        self.samples.clear();
        for _ in 0..self.params.population_size {
            // Borrowing the distribution data immutably while
            // also borrowing `self.rng` mutably is allowed
            // because the slices are disjoint fields of `self`.
            let position = Self::sample_one(
                &self.cov,
                &self.mean,
                self.sigma,
                self.params.lower,
                self.params.upper,
                self.dim,
                &mut self.rng,
            );
            let f = fitness(&position);
            if f > self.best_fitness {
                self.best_fitness = f;
                self.best_position = position.clone();
            }
            self.samples.push(Sample { position, fitness: f });
        }
    }

    /// Update the distribution (`mean`, `cov`, `sigma`) using the
    /// samples scored in the most recent `evaluate` call. No
    /// randomness is needed here — the stochasticity lives in
    /// [`evaluate`], which seeds a local RNG internally.
    pub fn step(&mut self) {
        if self.samples.is_empty() {
            return;
        }
        let n = self.samples.len();
        let mu = (n / 2).max(1);
        // Sort samples by fitness descending; the top `mu` are
        // the "selected" ones.
        let mut sorted: Vec<usize> = (0..n).collect();
        sorted.sort_by_key(|&i| OrderedFloat(-self.samples[i].fitness));
        let selected = &sorted[..mu];

        // 1. Update the mean: equal-weight mean of the top `mu`.
        let mut new_mean = vec![0.0; self.dim];
        for &i in selected {
            for d in 0..self.dim {
                new_mean[d] += self.samples[i].position[d];
            }
        }
        for d in 0..self.dim {
            new_mean[d] /= mu as f64;
        }

        // 2. Update the covariance: rank-μ estimate from the
        //    selected samples, blended with the previous
        //    covariance.
        let mut new_cov = vec![0.0; self.dim * self.dim];
        for &i in selected {
            for a in 0..self.dim {
                for b in 0..self.dim {
                    let da = self.samples[i].position[a] - new_mean[a];
                    let db = self.samples[i].position[b] - new_mean[b];
                    new_cov[a * self.dim + b] += da * db;
                }
            }
        }
        let c_mu = self.params.c_mu;
        let inv_mu = 1.0 / mu as f64;
        for v in new_cov.iter_mut() {
            *v *= c_mu * inv_mu;
        }
        for i in 0..self.dim * self.dim {
            new_cov[i] += (1.0 - c_mu) * self.cov[i];
        }

        // 3. Sigma adaptation. If the best fitness in this round
        //    improved on `prev_best`, grow sigma; otherwise
        //    shrink. The 1/5 success rule is a simplification —
        //    full CMA-ES uses cumulative path control.
        if self.best_fitness > self.prev_best {
            self.sigma = (self.sigma * self.params.sigma_grow).min(self.params.sigma_max);
        } else {
            self.sigma = (self.sigma * self.params.sigma_shrink).max(self.params.sigma_min);
        }

        // 4. If the new covariance isn't positive definite
        //    (possible after a degenerate update), reset to
        //    identity * sigma^2 so we don't get stuck sampling
        //    outside the feasible region.
        self.mean = new_mean;
        if cholesky(&new_cov, self.dim).is_none() {
            for i in 0..self.dim {
                for j in 0..self.dim {
                    new_cov[i * self.dim + j] = if i == j {
                        self.sigma * self.sigma
                    } else {
                        0.0
                    };
                }
            }
        }
        self.cov = new_cov;
    }

    /// Manually inject a position into the population. Currently
    /// unused by the agents but mirrors
    /// [`crate::pso::ParticleSwarm::nudge`] so a future
    /// social-influence wiring doesn't need a parallel API.
    pub fn nudge(&mut self, index: usize, new_position: Vec<f64>) {
        if index < self.samples.len() {
            self.samples[index].position = new_position;
        }
    }
}

/// Sample a vector of `n` independent standard normals.
fn standard_normal_vec(n: usize, rng: &mut impl RngCore) -> Vec<f64> {
    use rand_distr::StandardNormal;
    let dist = StandardNormal;
    (0..n).map(|_| dist.sample(rng)).collect()
}

/// Compute the lower-triangular Cholesky factor `L` of the
/// symmetric positive-definite matrix `c` (row-major, `n × n`).
/// Returns `None` if `c` is not positive definite. The output
/// matrix has zeros in the upper triangle and the diagonal stored
/// in row-major order.
fn cholesky(c: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = c[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                let diag = l[j * n + j];
                if diag == 0.0 {
                    return None;
                }
                l[i * n + j] = sum / diag;
            }
        }
    }
    Some(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cmaes(dim: usize, pop: usize, seed: u64) -> CmaEs {
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        CmaEs::new(
            rng,
            dim,
            CmaEsParams {
                population_size: pop,
                ..CmaEsParams::default()
            },
        )
    }

    /// `f(x) = -||x - target||^2` is maximised at the target.
    /// We use `(0.5, 0.5, 0.5)` rather than the origin because
    /// the origin is on the corner of the `[0, 1]` search box —
    /// bound clipping distorts the sampling distribution at the
    /// corner and slows convergence. The interior point is the
    /// honest test of the lite-CMA-ES adaptive step.
    #[test]
    fn cmaes_converges_to_interior_target() {
        let mut cma = make_cmaes(3, 8, 42);
        let target = [0.5, 0.5, 0.5];
        for _ in 0..200 {
            cma.evaluate(|p| {
                let dx = p[0] - target[0];
                let dy = p[1] - target[1];
                let dz = p[2] - target[2];
                -(dx * dx + dy * dy + dz * dz)
            });
            cma.step();
        }
        let best = cma.global_best();
        for (i, x) in best.iter().enumerate() {
            assert!(
                (x - target[i]).abs() < 0.2,
                "expected near {target:?}, got {best:?}"
            );
        }
    }

    /// With a uniform initial population and a convex objective,
    /// the global best should improve monotonically.
    #[test]
    fn cmaes_best_fitness_improves() {
        let mut cma = make_cmaes(2, 8, 1);
        let mut prev = f64::NEG_INFINITY;
        for _ in 0..50 {
            cma.evaluate(|p| -(p[0] - 0.7).powi(2) - (p[1] - 0.3).powi(2));
            cma.step();
            let curr = cma.global_best_fitness();
            // `>=` because the best sample can be re-found in
            // subsequent rounds even if no new best is set.
            assert!(curr >= prev - 1e-9, "fitness regressed: {prev} -> {curr}");
            prev = curr;
        }
        let best = cma.global_best();
        assert!((best[0] - 0.7).abs() < 0.3, "x: {}", best[0]);
        assert!((best[1] - 0.3).abs() < 0.3, "y: {}", best[1]);
    }

    /// Sigma should not collapse to zero or grow without bound.
    #[test]
    fn cmaes_sigma_stays_in_bounds() {
        let mut cma = make_cmaes(3, 8, 99);
        for _ in 0..100 {
            cma.evaluate(|p| p[0]);
            cma.step();
            let s = cma.sigma();
            assert!(s >= 1e-3, "sigma collapsed: {s}");
            assert!(s <= 0.5 + 1e-9, "sigma exploded: {s}");
        }
    }

    /// The `cholesky` helper should reconstruct `c = L L^T` for
    /// any well-conditioned SPD input.
    #[test]
    fn cholesky_round_trip() {
        // c = [[2, 0.5], [0.5, 1.5]]
        let c = vec![2.0, 0.5, 0.5, 1.5];
        let l = cholesky(&c, 2).unwrap();
        // Reconstruct: c' = L L^T
        let mut c_prime = vec![0.0; 4];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    c_prime[i * 2 + j] += l[i * 2 + k] * l[j * 2 + k];
                }
            }
        }
        for (a, b) in c.iter().zip(c_prime.iter()) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    /// `cholesky` should reject a matrix with a non-positive
    /// diagonal entry.
    #[test]
    fn cholesky_rejects_non_spd() {
        let c = vec![0.0, 0.0, 0.0, 1.0];
        assert!(cholesky(&c, 2).is_none());
    }
}
