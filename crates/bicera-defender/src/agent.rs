//! The immune / defender agent.

use crate::analyzer::Analyzer;
use crate::policy::DefenderPolicy;
use ahash::AHasher;
use bicera_core::agent::{Agent, AgentId, AgentRole};
use bicera_core::fitness::{DefenderFitness, Fitness};
use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::{Generation, GenomeId, ToolId};
use bicera_core::ir::Trait;
use bicera_core::phenotype::Phenotype;
use bicera_core::tool::{IntendedUse, Tool};
use bicera_core::Result;
use bicera_sandbox::Sandbox;
use bicera_wetware::aco::AntColony;
use bicera_wetware::ga::{
    crossover::SinglePoint, mutation::PointMutation, repair::StripHarmful, selection::Tournament, Crossover, GaParams, Mutation, Repair, Selection,
};
use bicera_wetware::pso::{ParticleSwarm, SwarmParams};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::hash::{Hash, Hasher};

/// Configuration for the defender agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenderConfig {
    /// Defender id.
    pub id: AgentId,
    /// Name.
    pub name: String,
    /// GA parameters.
    pub ga: GaParams,
    /// Swarm parameters.
    pub swarm: SwarmParams,
    /// RNG seed.
    pub seed: u64,
    /// Initial policy.
    pub policy: DefenderPolicy,
}

impl Default for DefenderConfig {
    fn default() -> Self {
        Self {
            id: AgentId(2),
            name: "immune".into(),
            ga: GaParams {
                population_size: 24,
                min_len: 1,
                max_len: 16,
                mutation_rate: 0.10,
                crossover_rate: 0.7,
                ..Default::default()
            },
            swarm: SwarmParams { num_particles: 8, ..Default::default() },
            seed: 0x5EED_BEEF,
            policy: DefenderPolicy::default(),
        }
    }
}

/// A report emitted after a single match step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DefenderReport {
    /// Round.
    pub round: u32,
    /// Tools minted in this round (zero or more).
    pub tools: Vec<Tool>,
    /// Best defender fitness in the round.
    pub best_fitness: DefenderFitness,
    /// Updated policy.
    pub policy: DefenderPolicy,
}

/// The defender agent.
pub struct DefenderAgent {
    cfg: DefenderConfig,
    rng: rand::rngs::StdRng,
    population: Vec<Genome>,
    fitness: Vec<DefenderFitness>,
    swarm: ParticleSwarm,
    analyzer: Analyzer,
    history: Vec<DefenderReport>,
    generation: Generation,
    tool_counter: u64,
}

impl DefenderAgent {
    /// Build a new defender.
    pub fn new(cfg: DefenderConfig) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let swarm = ParticleSwarm::new(&mut rng, 3, cfg.swarm);
        let seed_pop = Self::seed_population(&cfg, &mut rng);
        Self {
            cfg,
            rng,
            population: seed_pop,
            fitness: Vec::new(),
            swarm,
            analyzer: Analyzer::new(),
            history: Vec::new(),
            generation: Generation(0),
            tool_counter: 0,
        }
    }

    /// Configuration.
    pub fn config(&self) -> &DefenderConfig {
        &self.cfg
    }

    /// Current population.
    pub fn population(&self) -> &[Genome] {
        &self.population
    }

    /// All reports.
    pub fn history(&self) -> &[DefenderReport] {
        &self.history
    }

    /// Step the agent against a single pathogen.
    pub fn step<S: Sandbox + ?Sized>(&mut self, sandbox: &S, pathogen: &Genome) -> Result<DefenderReport> {
        // 1. Analyse the pathogen.
        let analysis = self.analyzer.analyse(sandbox, pathogen, 4, 4);
        let intended = IntendedUse::new(
            format!("derived.from.{}", pathogen.label),
            "auto-derived defensive tool from pathogen genome",
        );

        // 2. Build an initial defender genome from the analysis.
        let mut seeds = Vec::new();
        // Seed A: the keep-only subset of the pathogen.
        if !analysis.keep_indices.is_empty() {
            let ts: Vec<Trait> = analysis.keep_indices.iter().map(|&i| pathogen.traits[i].clone()).collect();
            seeds.push(Genome::new(
                GenomeId::from_seed(pathogen.id.0, "immune.keep"),
                ts,
                Generation(0),
                Lineage::child(vec![pathogen.id], Operator::Repurpose).with_repurposed(pathogen.id),
                "immune.keep",
            )?);
        }
        // Seed B: StripHarmful's output.
        let stripped = StripHarmful.apply(pathogen);
        seeds.push(stripped);

        // 3. Score the seed population.
        let mut all_pop = self.population.clone();
        all_pop.extend(seeds.iter().cloned());
        let mut all_fit = self.score_population(sandbox, &all_pop)?;

        // 4. Pick the top-K defender candidates based on fitness.
        let mut order: Vec<usize> = (0..all_pop.len()).collect();
        order.sort_by(|&a, &b| {
            all_fit[b]
                .total()
                .partial_cmp(&all_fit[a].total())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let take = self.cfg.policy.population_size.min(all_pop.len());
        self.population = order.iter().take(take).map(|&i| all_pop[i].clone()).collect();
        self.fitness = order.iter().take(take).map(|&i| all_fit[i]).collect();

        // 5. Update swarm + policy.
        let sum_u: f64 = self.fitness.iter().map(|f| f.utility).sum();
        let sum_b: f64 = self.fitness.iter().map(|f| f.benignity).sum();
        let sum_l: f64 = self.fitness.iter().map(|f| f.latency).sum();
        self.swarm.evaluate(|pos| pos[0] * sum_u + pos[1] * sum_b - pos[2] * sum_l);
        self.swarm.step(&mut self.rng);
        let best_idx = order[0];
        let best_fit = all_fit[best_idx];
        self.cfg.policy.update(&best_fit);

        // 6. Mint any tools whose phenotype is actually a tool.
        let mut tools = Vec::new();
        for i in order.iter().take(take) {
            let genome = &all_pop[*i];
            let phenotype = sandbox.judge(genome)?;
            let fitness = all_fit[*i];
            if phenotype.is_tool() {
                self.tool_counter += 1;
                let id = ToolId(self.tool_counter);
                if let Ok(tool) = Tool::new(
                    id,
                    genome.clone(),
                    phenotype,
                    fitness,
                    intended.clone(),
                    Some(pathogen.id),
                ) {
                    tools.push(tool);
                }
            }
        }
        // The pathogen's stripped version is also a candidate to mint.
        if let Some(stripped_seed) = seeds.last() {
            let stripped_phenotype = sandbox.judge(stripped_seed)?;
            let stripped_fit = DefenderFitness::from_phenotype(&stripped_phenotype, &self.cfg.policy.weights);
            if stripped_phenotype.is_tool() {
                self.tool_counter += 1;
                let id = ToolId(self.tool_counter);
                if let Ok(tool) = Tool::new(
                    id,
                    stripped_seed.clone(),
                    stripped_phenotype,
                    stripped_fit,
                    intended.clone(),
                    Some(pathogen.id),
                ) {
                    tools.push(tool);
                }
            }
        }

        // 7. Record a report.
        let round = self.history.len() as u32;
        let report = DefenderReport {
            round,
            tools: tools.clone(),
            best_fitness: best_fit,
            policy: self.cfg.policy.clone(),
        };
        self.history.push(report.clone());

        // 8. Evolve the population.
        let next = self.evolve_with(sandbox)?;
        self.population = next;
        self.generation = self.generation.next();
        Ok(report)
    }

    fn evolve_with<S: Sandbox + ?Sized>(&mut self, sandbox: &S) -> Result<Vec<Genome>> {
        if self.population.is_empty() {
            return Ok(Vec::new());
        }
        if self.fitness.len() != self.population.len() {
            self.fitness = self.score_population(sandbox, &self.population)?;
        }
        let params = GaParams {
            mutation_rate: self.cfg.policy.mutation_rate,
            crossover_rate: self.cfg.policy.crossover_rate,
            population_size: self.cfg.policy.population_size,
            ..self.cfg.ga
        };
        let selection: Tournament = Tournament;
        let crossover: SinglePoint = SinglePoint;
        let mutation: PointMutation = PointMutation::default();
        let repair: StripHarmful = StripHarmful;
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

    fn score_population<S: Sandbox + ?Sized>(
        &self,
        sandbox: &S,
        pop: &[Genome],
    ) -> Result<Vec<DefenderFitness>> {
        pop.iter()
            .map(|g| {
                let p = sandbox.judge(g)?;
                Ok(DefenderFitness::from_phenotype(&p, &self.cfg.policy.weights))
            })
            .collect()
    }

    fn seed_population(cfg: &DefenderConfig, rng: &mut impl Rng) -> Vec<Genome> {
        let templates: Vec<Vec<Trait>> = vec![
            vec![Trait::ScanFile { path_pattern: "*.log".into(), recursive: true }, Trait::LogAlert { severity: 3, channel: "ops".into() }],
            vec![Trait::ScanFile { path_pattern: "*".into(), recursive: true }, Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::HashLogMove }],
            vec![Trait::HashArtifact { algo: bicera_core::ir::HashAlgo::Blake3, salt: None }, Trait::LogAlert { severity: 2, channel: "ops".into() }],
            vec![Trait::InspectCfg { depth: 4 }, Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::Move }],
        ];
        let mut out = Vec::with_capacity(templates.len());
        for (i, ts) in templates.into_iter().enumerate() {
            let id = GenomeId::from_seed(cfg.seed, &format!("seed.{i}"));
            out.push(
                Genome::new(id, ts, Generation(0), Lineage::seed(), "immune.seed").expect("non-empty seed"),
            );
        }
        // Add a couple of random ones.
        for _ in 0..2 {
            let id = GenomeId::from_seed(rng.gen::<u64>(), "seed.random");
            let ts = vec![
                random_utility_trait(rng),
                random_utility_trait(rng),
            ];
            out.push(
                Genome::new(id, ts, Generation(0), Lineage::seed(), "immune.seed.random")
                    .expect("non-empty seed"),
            );
        }
        out
    }
}

fn random_utility_trait(rng: &mut impl Rng) -> Trait {
    use bicera_core::ir::*;
    let pool: &[Trait] = &[
        Trait::ScanFile { path_pattern: "*.log".into(), recursive: true },
        Trait::LogAlert { severity: 1, channel: "ops".into() },
        Trait::HashArtifact { algo: HashAlgo::Blake3, salt: None },
    ];
    pool.choose(rng).unwrap().clone()
}

impl Agent for DefenderAgent {
    fn role(&self) -> AgentRole {
        AgentRole::Immune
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

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_attacker::seed::{PathogenSeed, SeedKind};
    use bicera_sandbox::SymbolicSandbox;

    #[test]
    fn full_step_emits_a_report() {
        let mut agent = DefenderAgent::new(DefenderConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        let pathogen = PathogenSeed::new(GenomeId(42), SeedKind::Stealer).genome;
        let report = agent.step(&sandbox, &pathogen).unwrap();
        assert_eq!(report.round, 0);
        // The defender should produce at least one tool (the stripped
        // version of a stealer is plausibly benign).
        assert!(!report.tools.is_empty() || report.best_fitness.utility > 0.0);
    }

    #[test]
    fn twenty_rounds_dont_panic() {
        let mut agent = DefenderAgent::new(DefenderConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        for i in 0..20 {
            let pathogen = PathogenSeed::new(GenomeId(100 + i), SeedKind::Stealer).genome;
            agent.step(&sandbox, &pathogen).unwrap();
        }
        assert_eq!(agent.history().len(), 20);
    }
}
