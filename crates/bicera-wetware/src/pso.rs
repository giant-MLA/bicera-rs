//! Particle-swarm optimisation, used to tune the agents' weights.

use ordered_float::OrderedFloat;
use rand::{Rng, RngCore};
use serde::{Deserialize, Serialize};

/// Configuration for a PSO run.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwarmParams {
    /// Number of particles.
    pub num_particles: usize,
    /// Cognitive coefficient (pull towards personal best).
    pub c_cog: f64,
    /// Social coefficient (pull towards global best).
    pub c_soc: f64,
    /// Inertia weight.
    pub inertia: f64,
    /// Maximum particle velocity, in absolute value, per dimension.
    pub max_velocity: f64,
    /// Lower bound for any dimension.
    pub lower: f64,
    /// Upper bound for any dimension.
    pub upper: f64,
}

impl Default for SwarmParams {
    fn default() -> Self {
        Self {
            num_particles: 16,
            c_cog: 1.5,
            c_soc: 1.5,
            inertia: 0.7,
            max_velocity: 0.2,
            lower: 0.0,
            upper: 1.0,
        }
    }
}

/// A single particle position + velocity.
#[derive(Clone, Debug)]
pub struct Particle {
    /// Current position.
    pub position: Vec<f64>,
    /// Current velocity.
    pub velocity: Vec<f64>,
    /// Best position this particle has seen.
    pub best_position: Vec<f64>,
    /// Best fitness this particle has seen.
    pub best_fitness: f64,
}

impl Particle {
    /// Create a fresh particle.
    pub fn new(rng: &mut impl RngCore, dims: usize, params: &SwarmParams) -> Self {
        let mut position = Vec::with_capacity(dims);
        for _ in 0..dims {
            position.push(rng.gen_range(params.lower..=params.upper));
        }
        let velocity = vec![0.0; dims];
        Self {
            best_position: position.clone(),
            position,
            velocity,
            best_fitness: f64::NEG_INFINITY,
        }
    }
}

/// A particle swarm.
pub struct ParticleSwarm {
    params: SwarmParams,
    particles: Vec<Particle>,
    global_best_position: Vec<f64>,
    global_best_fitness: f64,
}

impl ParticleSwarm {
    /// Construct a swarm for a `dims`-dimensional problem.
    pub fn new(rng: &mut impl RngCore, dims: usize, params: SwarmParams) -> Self {
        let particles: Vec<Particle> = (0..params.num_particles)
            .map(|_| Particle::new(rng, dims, &params))
            .collect();
        Self {
            params,
            particles,
            global_best_position: vec![0.0; dims],
            global_best_fitness: f64::NEG_INFINITY,
        }
    }

    /// Current global best.
    pub fn global_best(&self) -> &[f64] {
        &self.global_best_position
    }

    /// Current global best fitness.
    pub fn global_best_fitness(&self) -> f64 {
        self.global_best_fitness
    }

    /// Evaluate the swarm on a fitness function and update bests.
    pub fn evaluate<F: FnMut(&[f64]) -> f64>(&mut self, mut fitness: F) {
        for p in &mut self.particles {
            let f = fitness(&p.position);
            if f > p.best_fitness {
                p.best_fitness = f;
                p.best_position = p.position.clone();
            }
            if f > self.global_best_fitness {
                self.global_best_fitness = f;
                self.global_best_position = p.position.clone();
            }
        }
    }

    /// One step of swarm dynamics.
    pub fn step(&mut self, rng: &mut impl RngCore) {
        for p in &mut self.particles {
            for d in 0..p.position.len() {
                let r1: f64 = rng.gen();
                let r2: f64 = rng.gen();
                let cog = self.params.c_cog * r1 * (p.best_position[d] - p.position[d]);
                let soc = self.params.c_soc * r2 * (self.global_best_position[d] - p.position[d]);
                p.velocity[d] = self.params.inertia * p.velocity[d] + cog + soc;
                p.velocity[d] = p.velocity[d].clamp(-self.params.max_velocity, self.params.max_velocity);
                p.position[d] = (p.position[d] + p.velocity[d])
                    .clamp(self.params.lower, self.params.upper);
            }
        }
    }

    /// Top-`k` particles by current fitness, descending.
    pub fn top_k(&self, fitness: impl Fn(&[f64]) -> f64, k: usize) -> Vec<(Vec<f64>, f64)> {
        let mut scored: Vec<(Vec<f64>, f64)> = self
            .particles
            .iter()
            .map(|p| (p.position.clone(), fitness(&p.position)))
            .collect();
        scored.sort_by_key(|(_, f)| OrderedFloat(-*f));
        scored.truncate(k);
        scored
    }

    /// Set a particle to a particular position (used to inject social
    /// influence from the memory graph).
    pub fn nudge(&mut self, index: usize, new_position: Vec<f64>) {
        if let Some(p) = self.particles.get_mut(index) {
            p.position = new_position;
        }
    }

    /// Number of particles.
    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// Whether the swarm is empty.
    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// `f(x) = -||x - target||^2` is maximised at the target.
    fn quadratic(rng: &mut impl RngCore) -> ParticleSwarm {
        let params = SwarmParams { num_particles: 8, ..Default::default() };
        ParticleSwarm::new(rng, 3, params)
    }

    #[test]
    fn swarm_converges_to_origin() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let mut swarm = quadratic(&mut rng);
        for _ in 0..200 {
            swarm.evaluate(|p| -(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]));
            swarm.step(&mut rng);
        }
        let best = swarm.global_best();
        for x in best {
            assert!(x.abs() < 0.3, "expected near zero, got {x}");
        }
    }

    #[test]
    fn top_k_returns_in_order() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut swarm = quadratic(&mut rng);
        swarm.evaluate(|p| p[0]);
        let top = swarm.top_k(|p| p[0], 3);
        assert!(top.windows(2).all(|w| w[0].1 >= w[1].1));
    }

    // Shuffle usage in the shuffle test is unused, so silence the
    // warning here.
    #[allow(dead_code)]
    fn _suppress() {}
}
