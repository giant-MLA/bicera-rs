//! The pathogen agent.

use crate::policy::PathogenPolicy;
use crate::seed::{PathogenSeed, SeedKind};
use bicera_core::agent::{Agent, AgentId, AgentRole, MatchOutcome};
use bicera_core::fitness::{DefenderFitness, Fitness, PathogenFitness};
use bicera_core::genome::{Genome, Lineage};
use bicera_core::id::{Generation, GenomeId};
use bicera_core::ir::Trait;
use bicera_core::phenotype::Phenotype;
use bicera_core::tool::Tool;
use bicera_core::Result;
use bicera_sandbox::Sandbox;
use bicera_wetware::ga::{
    crossover::SinglePoint, mutation::PointMutation, repair::NoRepair, selection::Tournament, Crossover, GaParams, Mutation, Repair, Selection,
};
use bicera_wetware::pso::{ParticleSwarm, SwarmParams};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// Configuration for the pathogen agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenConfig {
    /// Pathogen id.
    pub id: AgentId,
    /// Human-readable name.
    pub name: String,
    /// Number of seed genomes.
    pub seed_size: usize,
    /// GA parameters.
    pub ga: GaParams,
    /// Swarm parameters.
    pub swarm: SwarmParams,
    /// RNG seed.
    pub seed: u64,
    /// Initial policy.
    pub policy: PathogenPolicy,
}

impl Default for PathogenConfig {
    fn default() -> Self {
        Self {
            id: AgentId(1),
            name: "pathogen".into(),
            seed_size: 6,
            ga: GaParams { population_size: 24, ..Default::default() },
            swarm: SwarmParams { num_particles: 8, ..Default::default() },
            seed: 0xCAFE_F00D,
            policy: PathogenPolicy::default(),
        }
    }
}

/// A report emitted after a single match step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenReport {
    /// Round in which the report was produced.
    pub round: u32,
    /// Chosen pathogen genome.
    pub genome: Genome,
    /// Phenotype.
    pub phenotype: Phenotype,
    /// Fitness.
    pub fitness: PathogenFitness,
    /// Updated policy.
    pub policy: PathogenPolicy,
}

/// The pathogen agent.
pub struct PathogenAgent {
    cfg: PathogenConfig,
    rng: rand::rngs::StdRng,
    population: Vec<Genome>,
    fitness: Vec<PathogenFitness>,
    swarm: ParticleSwarm,
    history: Vec<PathogenReport>,
    generation: Generation,
}

impl PathogenAgent {
    /// Build a new pathogen from a configuration.
    pub fn new(cfg: PathogenConfig) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let population = Self::seed_population(&cfg, &mut rng);
        let swarm = ParticleSwarm::new(&mut rng, 3, cfg.swarm);
        Self {
            cfg,
            rng,
            population,
            fitness: Vec::new(),
            swarm,
            history: Vec::new(),
            generation: Generation(0),
        }
    }

    /// Configuration.
    pub fn config(&self) -> &PathogenConfig {
        &self.cfg
    }

    /// Current population.
    pub fn population(&self) -> &[Genome] {
        &self.population
    }

    /// Number of rounds so far.
    pub fn round(&self) -> u32 {
        self.history.len() as u32
    }

    /// All reports emitted so far.
    pub fn history(&self) -> &[PathogenReport] {
        &self.history
    }

    /// Step the agent: pick the best genome, judge it, evolve, update
    /// the policy from the swarm, and return the chosen report.
    pub fn step<S: Sandbox + ?Sized>(&mut self, sandbox: &S) -> Result<PathogenReport> {
        // 1. Score the population.
        self.fitness = self
            .population
            .iter()
            .map(|g| {
                let p = sandbox.judge(g)?;
                Ok(PathogenFitness::from_phenotype(&p, &self.cfg.policy.weights))
            })
            .collect::<Result<Vec<_>>>()?;

        // 2. Use the swarm to bias selection toward the *most successful*
        // particle's neighbourhood. We map the 3 swarm dimensions to
        // the three pathogen fitness components.
        let sum_s: f64 = self.fitness.iter().map(|f| f.stealth).sum();
        let sum_i: f64 = self.fitness.iter().map(|f| f.impact).sum();
        let sum_m: f64 = self.fitness.iter().map(|f| f.malice).sum();
        self.swarm.evaluate(|pos| pos[0] * sum_s + pos[1] * sum_i + pos[2] * sum_m);
        self.swarm.step(&mut self.rng);
        let global = self.swarm.global_best().to_vec();
        let bias = ((global[0] + global[1] + global[2]) / 3.0).clamp(0.0, 1.0);
        self.cfg.policy.update_rates(bias);

        // 3. Pick the best genome as our submission for this round.
        let mut order: Vec<usize> = (0..self.population.len()).collect();
        order.sort_by(|&a, &b| {
            self.fitness[b]
                .total()
                .partial_cmp(&self.fitness[a].total())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let best_idx = order[0];
        let chosen = self.population[best_idx].clone();
        let phenotype = sandbox.judge(&chosen)?;
        let fitness = PathogenFitness::from_phenotype(&phenotype, &self.cfg.policy.weights);

        // 4. Update policy with the result.
        self.cfg.policy.update(&fitness);

        // 5. Record a report.
        let round = self.history.len() as u32;
        let report = PathogenReport {
            round,
            genome: chosen.clone(),
            phenotype: phenotype.clone(),
            fitness,
            policy: self.cfg.policy.clone(),
        };
        self.history.push(report.clone());

        // 6. Evolve the population.
        let next = self.evolve_with(sandbox)?;
        // 7. Replace population and bump generation.
        self.population = next;
        self.generation = self.generation.next();
        Ok(report)
    }

    fn evolve_with<S: Sandbox + ?Sized>(&mut self, sandbox: &S) -> Result<Vec<Genome>> {
        if self.population.is_empty() {
            return Ok(Vec::new());
        }
        if self.fitness.len() != self.population.len() {
            self.fitness = self
                .population
                .iter()
                .map(|g| {
                    let p = sandbox.judge(g)?;
                    Ok(PathogenFitness::from_phenotype(&p, &self.cfg.policy.weights))
                })
                .collect::<Result<Vec<_>>>()?;
        }

        let params = GaParams {
            mutation_rate: self.cfg.policy.mutation_rate,
            crossover_rate: self.cfg.policy.crossover_rate,
            ..self.cfg.ga
        };
        let selection: Tournament = Tournament;
        let crossover: SinglePoint = SinglePoint;
        let mutation: PointMutation = PointMutation::default();
        let repair: NoRepair = NoRepair;
        bicera_wetware::ga::evolve(
            &params,
            &selection,
            &crossover,
            &mutation,
            &repair,
            &mut self.rng,
            self.population.clone(),
            self.fitness.clone(),
            self.generation.next(),
            self.cfg.id,
        )
    }

    fn seed_population(cfg: &PathogenConfig, rng: &mut impl Rng) -> Vec<Genome> {
        let kinds = [
            SeedKind::Stealer,
            SeedKind::Ransomware,
            SeedKind::Trojan,
            SeedKind::Worm,
            SeedKind::EvasiveFiller,
            SeedKind::NoopFiller,
        ];
        let mut out = Vec::with_capacity(cfg.seed_size);
        for i in 0..cfg.seed_size {
            let kind = kinds[i % kinds.len()];
            let id = GenomeId::from_seed(cfg.seed, &format!("seed.{i}"));
            out.push(PathogenSeed::new(id, kind).genome);
        }
        while out.len() < cfg.seed_size {
            let id = GenomeId::from_seed(rng.gen::<u64>(), "seed.filler");
            let traits = vec![
                random_trait(rng),
                random_trait(rng),
                random_trait(rng),
            ];
            out.push(
                Genome::new(id, traits, Generation(0), Lineage::seed(), "pathogen.seed.random")
                    .expect("non-empty filler"),
            );
        }
        out
    }
}

fn random_trait(rng: &mut impl Rng) -> Trait {
    use bicera_core::ir::*;
    let patterns = ["*.log", "*.tmp", "*"];
    let p = *patterns.choose(rng).unwrap_or(&"*");
    let rec = rng.gen_bool(0.5);
    let salt = if rng.gen_bool(0.3) { Some(rng.gen::<u32>()) } else { None };
    match rng.gen_range(0..3) {
        0 => Trait::ScanFile { path_pattern: p.to_string(), recursive: rec },
        1 => Trait::HashArtifact { algo: HashAlgo::Blake3, salt },
        _ => Trait::AntiAnalysis { trick: AntiAnalysisTrick::Timing },
    }
}

impl Agent for PathogenAgent {
    fn role(&self) -> AgentRole {
        AgentRole::Pathogen
    }
    fn id(&self) -> AgentId {
        self.cfg.id
    }
    fn name(&self) -> &str {
        &self.cfg.name
    }
    fn population_size(&self) -> usize {
        self.population.len()
    }
}

/// Convert a report into a `MatchOutcome` for the arena to consume.
pub fn outcome_from(report: &PathogenReport, tools: Vec<Tool>, best_def: DefenderFitness) -> MatchOutcome {
    let evaded = !report.phenotype.scores.quarantined
        && report.phenotype.scores.stealth > 0.5
        && report.phenotype.scores.impact > 0.3;
    MatchOutcome {
        pathogen_genome: report.genome.id,
        pathogen_phenotype: report.phenotype.clone(),
        pathogen_fitness: report.fitness,
        tools,
        best_defender_fitness: best_def,
        quarantined: !evaded && report.phenotype.scores.quarantined,
        evaded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_sandbox::SymbolicSandbox;

    #[test]
    fn seed_population_is_valid() {
        let cfg = PathogenConfig::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let pop = PathogenAgent::seed_population(&cfg, &mut rng);
        for g in &pop {
            assert!(!g.traits.is_empty());
        }
    }

    #[test]
    fn full_step_emits_a_report() {
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        let report = agent.step(&sandbox).unwrap();
        assert_eq!(report.round, 0);
        assert!(!report.genome.traits.is_empty());
    }

    #[test]
    fn twenty_rounds_dont_panic() {
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        for _ in 0..20 {
            agent.step(&sandbox).unwrap();
        }
        assert_eq!(agent.history().len(), 20);
    }
}
