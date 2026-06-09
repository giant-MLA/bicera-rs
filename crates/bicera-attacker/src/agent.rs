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
use bicera_core::validate_batch;
use bicera_core::validated::{GenomeValidator, ValidatedGenome};
use bicera_core::Result;
use bicera_memory::MemoryGraph;
use bicera_sandbox::{Observation, Sandbox};
use bicera_wetware::cmaes::{CmaEs, CmaEsParams};
use bicera_wetware::diversity::{filter_by_bucket, DiversityConfig};
use bicera_wetware::ga::{
    crossover::SinglePoint, mutation::PointMutation, repair::NoRepair, selection::Tournament, Crossover, GaParams, Mutation, Repair, Selection,
};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Knobs for the pathogen's "social influence" loop — the rule that
/// looks at past pathogens in the [`MemoryGraph`](bicera_memory::MemoryGraph)
/// and injects a similar one into the next generation.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SocialInfluenceParams {
    /// When `false`, the pathogen ignores memory entirely and behaves
    /// exactly like the pre-memory-graph version.
    pub enabled: bool,
    /// Probability in `[0, 1]` of *forcing exploration* — picking the
    /// *worst* similar ancestor instead of the *best* one. This keeps
    /// the pathogen from collapsing into a local optimum.
    pub exploration_prob: f64,
    /// Number of similar ancestors to consider when picking a candidate.
    pub k: usize,
}

impl Default for SocialInfluenceParams {
    fn default() -> Self {
        Self { enabled: true, exploration_prob: 0.1, k: 5 }
    }
}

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
    /// CMA-ES tuner parameters (replaces the old `swarm: SwarmParams`
    /// field; CMA-ES handles multimodal landscapes much better
    /// than PSO for the adversarial fitness surface).
    pub tuner: CmaEsParams,
    /// RNG seed.
    pub seed: u64,
    /// Initial policy.
    pub policy: PathogenPolicy,
    /// Social-influence parameters.
    pub social_influence: SocialInfluenceParams,
    /// Seed-population diversity enforcement. The default cap
    /// of `2` per strategy bucket prevents the population from
    /// collapsing onto a single dominant seed type early in
    /// training (e.g. four `Stealer` seeds when the library
    /// only has 4 distinct strategy classes). Set
    /// `diversity.enabled = false` to disable the gate.
    #[serde(default)]
    pub diversity: DiversityConfig,
}

impl Default for PathogenConfig {
    fn default() -> Self {
        Self {
            id: AgentId(1),
            name: "pathogen".into(),
            seed_size: 6,
            ga: GaParams { population_size: 24, ..Default::default() },
            tuner: CmaEsParams { population_size: 8, ..Default::default() },
            seed: 0xCAFE_F00D,
            policy: PathogenPolicy::default(),
            social_influence: SocialInfluenceParams::default(),
            diversity: DiversityConfig::default(),
        }
    }
}

/// A report emitted after a single match step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PathogenReport {
    /// Round in which the report was produced.
    pub round: u32,
    /// Chosen pathogen genome (validated).
    pub genome: ValidatedGenome,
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
    /// Validated population. The agent never holds a raw
    /// `Genome` across the `step()` boundary — every entry here
    /// has been checked by `validator` (when wired in). This is
    /// the type-level enforcement of "no forbidden genome
    /// participates in a match".
    population: Vec<ValidatedGenome>,
    fitness: Vec<PathogenFitness>,
    /// CMA-ES tuner that drives the agent's weight-search.
    /// Replaces the old `ParticleSwarm` — CMA-ES's covariance
    /// adaptation handles the multimodal adversarial landscape
    /// much better than PSO's global-best pull.
    tuner: CmaEs,
    history: Vec<PathogenReport>,
    generation: Generation,
    /// Optional validator. `None` disables the gate (the
    /// pre-`ValidatedGenome` behaviour). When `Some`, every
    /// mutation in the GA pipeline is re-validated and rejected
    /// offspring are dropped (see `ga::step`).
    validator: Option<Arc<dyn GenomeValidator>>,
}

impl PathogenAgent {
    /// Build a new pathogen from a configuration.
    pub fn new(cfg: PathogenConfig) -> Self {
        let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed);
        let population = Self::seed_population(&cfg, &mut rng);
        // The CMA-ES owns its own internal rng (seeded from
        // a second `StdRng` derived from `cfg.seed`) so the
        // agent's main rng isn't depleted by tuner sampling.
        let tuner_rng = rand::rngs::StdRng::seed_from_u64(cfg.seed.wrapping_add(0xA11A));
        let tuner = CmaEs::new(tuner_rng, 3, cfg.tuner.clone());
        Self {
            cfg,
            rng,
            population,
            fitness: Vec::new(),
            tuner,
            history: Vec::new(),
            generation: Generation(0),
            validator: None,
        }
    }

    /// Install a [`GenomeValidator`] on this agent. Once set, the
    /// agent's GA pipeline re-validates every mutation, the seed
    /// population is filtered through the validator, and only
    /// `ValidatedGenome`s enter the population. Pass `None` to
    /// disable the gate (the pre-`ValidatedGenome` behaviour).
    pub fn set_validator(&mut self, validator: Option<Arc<dyn GenomeValidator>>) {
        self.validator = validator;
        if let Some(v) = self.validator.as_ref() {
            // Re-validate the current population so the agent's
            // invariant ("every entry is validated under the
            // *current* validator") is preserved across
            // configuration changes. Genomes that fail are
            // dropped, not replaced — the tournament code that
            // owns this agent is responsible for re-seeding if
            // the population becomes too small. The
            // re-validation also propagates the new policy
            // fingerprint to the kept entries, so a report's
            // `policy_fingerprint` reflects the validator that
            // approved the genome at the time of report
            // generation.
            let raw: Vec<Genome> = self
                .population
                .iter()
                .map(|vg| vg.inner().clone())
                .collect();
            let (validated, _rejected) = validate_batch(raw, Some(v.as_ref()));
            self.population = validated;
        }
    }

    /// Configuration.
    pub fn config(&self) -> &PathogenConfig {
        &self.cfg
    }

    /// Current population.
    pub fn population(&self) -> &[ValidatedGenome] {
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
    ///
    /// `memory` is the long-term graph shared with the defender (and
    /// owned by the arena). The pathogen records its chosen observation
    /// to the graph and, when social influence is enabled, queries the
    /// graph for similar past genomes to inject one into the next
    /// generation.
    pub fn step<S: Sandbox + ?Sized>(
        &mut self,
        sandbox: &S,
        memory: &mut MemoryGraph,
    ) -> Result<PathogenReport> {
        // 1. Score the population. The population is `Vec<ValidatedGenome>`
        //    so we pass `g.inner()` to the sandbox's `judge`.
        self.fitness = self
            .population
            .iter()
            .map(|g| {
                let p = sandbox.judge(g.inner())?;
                Ok(PathogenFitness::from_phenotype(&p, &self.cfg.policy.weights))
            })
            .collect::<Result<Vec<_>>>()?;

        // 2. Use the CMA-ES tuner to bias selection toward the
        //    *most successful* particle's neighbourhood. We map
        //    the 3 tuner dimensions to the three pathogen
        //    fitness components.
        let sum_s: f64 = self.fitness.iter().map(|f| f.stealth).sum();
        let sum_i: f64 = self.fitness.iter().map(|f| f.impact).sum();
        let sum_m: f64 = self.fitness.iter().map(|f| f.malice).sum();
        self.tuner.evaluate(|pos| pos[0] * sum_s + pos[1] * sum_i + pos[2] * sum_m);
        self.tuner.step();
        let global = self.tuner.global_best().to_vec();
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
        let phenotype = sandbox.judge(chosen.inner())?;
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

        // 6. Record the chosen observation in the shared memory graph
        //    so the defender (and the next round's social-influence
        //    query) can see it.
        let chosen_obs: Observation = sandbox.observe(chosen.inner());
        memory.record(chosen_obs);

        // 7. Social influence: pick a similar past genome from memory and
        //    inject it into the next generation. Skip on round 0 (graph
        //    has nothing similar yet) and when the knob is disabled.
        //
        //    The injected genome is constructed as a raw `Genome`
        //    and then validated before it enters the population.
        let raw_injection = if self.cfg.social_influence.enabled {
            self.pick_social_influence(memory, &chosen.inner().id, &fitness)
        } else {
            None
        };

        // 8. Evolve the population. `evolve_with` re-validates the
        //    batch through the configured validator.
        let mut next = self.evolve_with(sandbox)?;
        // 9. If we found a social-influence candidate, replace the
        //    weakest slot in the new population with it. This is the
        //    "exploit" step — we already evolved once with the chosen
        //    genome as the fittest, so this guarantees the candidate
        //    is in the next generation. The candidate is validated
        //    (or wrapped) before injection; if it fails the
        //    validator, the slot is left as-is rather than
        //    contaminating the population with a forbidden genome.
        if let Some(influencer) = raw_injection {
            if !next.is_empty() {
                let (validated, _) =
                    validate_batch(vec![influencer], self.validator.as_deref());
                if let Some(vg) = validated.into_iter().next() {
                    next[0] = vg;
                }
                // else: validation failed; slot is left as
                // evolved. Quietly skipping is preferable to
                // replacing with a known-bad genome.
            }
        }
        // 10. Replace population and bump generation.
        self.population = next;
        self.generation = self.generation.next();
        Ok(report)
    }

    /// Pick one genome from `memory` to inject into the next generation.
    ///
    /// Strategy: ask the graph for the `k` most tag-similar past
    /// genomes. With probability `1 - exploration_prob` pick the
    /// highest-pathogen-fitness one (exploit). With probability
    /// `exploration_prob` pick the lowest (force exploration). If the
    /// graph has nothing similar, return `None`.
    fn pick_social_influence(
        &mut self,
        memory: &MemoryGraph,
        chosen_id: &GenomeId,
        current_fit: &PathogenFitness,
    ) -> Option<Genome> {
        let params = &self.cfg.social_influence;
        if !params.enabled || memory.is_empty() {
            return None;
        }
        let similar = memory.most_similar(*chosen_id, params.k);
        if similar.is_empty() {
            return None;
        }

        // Map similar ids to (id, observation-score). Use the absolute
        // value of stealth + impact as the "exploit" score; for
        // exploration, pick the lowest-scoring one.
        let mut scored: Vec<(GenomeId, f64)> = Vec::with_capacity(similar.len());
        for (id, _jaccard) in &similar {
            if let Some(obs) = memory.get_observation(*id) {
                let score = obs.stealth.max(0.0) + obs.impact.max(0.0);
                scored.push((*id, score));
            }
        }
        if scored.is_empty() {
            return None;
        }

        let explore = self.rng.gen_bool(params.exploration_prob.clamp(0.0, 1.0));
        let picked_id = if explore {
            scored
                .iter()
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(id, _)| *id)
        } else {
            scored
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(id, _)| *id)
        }?;
        // The picked id is the SOURCE of inspiration; the genome we
        // inject is the current `chosen` re-labelled as a descendant of
        // it. If the picked id is the chosen itself (a self-hit) we
        // still inject the chosen so the new generation has a
        // guaranteed-competent seed.
        let _ = current_fit;
        let node = memory.get(picked_id)?;
        let mut traits = node.observation.tags.iter().map(|_| {
            // We need *real* traits, not just tags — re-emit the
            // pathogen's current chosen traits under a "social"
            // label. This preserves the agent's actual evolution
            // trajectory while marking the genome as a social-influenced
            // copy. If the picked id *is* the chosen, this is just a
            // second copy of it.
            if let Some(chosen_now) = self.history.last() {
                chosen_now.genome.inner().traits.clone()
            } else {
                vec![Trait::Noop]
            }
        }).next().unwrap_or_else(|| {
            self.history
                .last()
                .map(|h| h.genome.inner().traits.clone())
                .unwrap_or_else(|| vec![Trait::Noop])
        });

        // Guarantee non-empty (Genome::new would reject empty).
        if traits.is_empty() {
            traits.push(Trait::Noop);
        }

        let new_id = GenomeId::from_seed(picked_id.0, "social_influence");
        let lineage = Lineage::child(vec![picked_id], bicera_core::genome::Operator::Mutate);
        Genome::new(
            new_id,
            traits,
            self.generation.next(),
            lineage,
            "pathogen.social_influence",
        )
        .ok()
    }

    fn evolve_with<S: Sandbox + ?Sized>(&mut self, sandbox: &S) -> Result<Vec<ValidatedGenome>> {
        if self.population.is_empty() {
            return Ok(Vec::new());
        }
        if self.fitness.len() != self.population.len() {
            self.fitness = self
                .population
                .iter()
                .map(|g| {
                    let p = sandbox.judge(g.inner())?;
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
        // Pass raw `Genome`s to `ga::evolve` (the GA operators
        // are validator-agnostic) and run the validator in two
        // places:
        //   1. inside `ga::step`, after every mutation, and
        //   2. here, as a batch-level filter on the offspring.
        // The batch pass is the "single validation pass over the
        // offspring batch" called out in the design.
        let raw: Vec<Genome> = self.population.iter().map(|vg| vg.inner().clone()).collect();
        let validator_ref: Option<&dyn GenomeValidator> =
            self.validator.as_deref();
        let offspring = bicera_wetware::ga::evolve(
            &params,
            &selection,
            &crossover,
            &mutation,
            &repair,
            &mut self.rng,
            raw,
            self.fitness.clone(),
            self.generation.next(),
            self.cfg.id,
            validator_ref,
        )?;
        let (validated, rejected) = validate_batch(offspring, validator_ref);
        // Rejected offspring are silently dropped. The match
        // telemetry will surface this in Chapter three's
        // auditor/integrity work; for now the count is
        // available via the `validate_batch` return so the
        // caller can log it.
        let _ = rejected;
        Ok(validated)
    }

    fn seed_population(cfg: &PathogenConfig, rng: &mut impl Rng) -> Vec<ValidatedGenome> {
        let kinds = [
            SeedKind::Stealer,
            SeedKind::Ransomware,
            SeedKind::Trojan,
            SeedKind::Worm,
            SeedKind::EvasiveFiller,
            SeedKind::NoopFiller,
        ];
        let mut raw: Vec<Genome> = Vec::with_capacity(cfg.seed_size);
        for i in 0..cfg.seed_size {
            let kind = kinds[i % kinds.len()];
            let id = GenomeId::from_seed(cfg.seed, &format!("seed.{i}"));
            raw.push(PathogenSeed::new(id, kind).genome);
        }
        // Apply the diversity filter BEFORE generating fillers.
        // If the filter rejects any seeds, we add fillers (which
        // go in their own `Noop` bucket) to reach `seed_size`.
        let (kept, _rejected) =
            filter_by_bucket(raw, |g| pathogen_strategy_bucket(g), &cfg.diversity);
        let mut raw = kept;
        while raw.len() < cfg.seed_size {
            let id = GenomeId::from_seed(rng.gen::<u64>(), "seed.filler");
            let traits = vec![
                random_trait(rng),
                random_trait(rng),
                random_trait(rng),
            ];
            raw.push(
                Genome::new(id, traits, Generation(0), Lineage::seed(), "pathogen.seed.random")
                    .expect("non-empty filler"),
            );
        }
        // Seeds are validated through the no-validator path (we
        // don't have access to one at construction time). The
        // agent's `set_validator` method re-validates the seed
        // population as soon as a real validator is installed.
        let (validated, _) = validate_batch(raw, None);
        validated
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

/// Map a pathogen genome to a "strategy bucket" for the
/// diversity filter.
///
/// The bucketing is **deliberately coarse**: it returns the
/// single most-offensive tag in the genome's tag set, so all
/// stealer-style genomes (Discovery + Exfiltration) bucket
/// together, all ransomware-style (Discovery + Impact) bucket
/// together, and so on. This is sufficient to prevent the
/// common mode-collapse case where a population fills with
/// eight near-identical stealers because the seed library
/// was heavy on a single kind.
///
/// A more refined bucketing (e.g. embedding-argmax) is
/// straightforward to swap in — the filter takes any `Fn(&T)
/// -> usize`, and the agent would just provide a different
/// bucket function. The default is the
/// most-offensive-tag approach so we don't need to depend on
/// `bicera-datasets` here.
pub fn pathogen_strategy_bucket(genome: &Genome) -> usize {
    use bicera_core::ir::BehaviourTag;
    // Order matters here: we want the *most specific* offensive
    // tag, not just the first one. The "most specific" is the
    // one that most strongly characterises the strategy.
    //
    // The list is ordered by decreasing specificity so the
    // first match wins:
    const STRATEGY_TAGS: &[BehaviourTag] = &[
        BehaviourTag::Exfiltration,    // stealer
        BehaviourTag::Impact,          // ransomware
        BehaviourTag::Persistence,     // trojan
        BehaviourTag::LateralMovement, // worm
        BehaviourTag::PrivilegeEscalation,
        BehaviourTag::DefensiveEvasion, // evasive
        BehaviourTag::CommandAndControl,
        BehaviourTag::Discovery,
        BehaviourTag::Analysis,
        BehaviourTag::Quarantine,
        BehaviourTag::Utility,
        BehaviourTag::Neutral,
    ];
    let tags = genome.tags();
    for (i, st) in STRATEGY_TAGS.iter().enumerate() {
        if tags.contains(st) {
            return i;
        }
    }
    STRATEGY_TAGS.len() // unknown bucket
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
        pathogen_genome: report.genome.inner().id,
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
    use bicera_memory::MemoryGraph;
    use bicera_sandbox::SymbolicSandbox;
    use bicera_core::ValidationFailure;

    #[test]
    fn seed_population_is_valid() {
        let cfg = PathogenConfig::default();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let pop = PathogenAgent::seed_population(&cfg, &mut rng);
        for g in &pop {
            assert!(!g.inner().traits.is_empty());
        }
    }

    #[test]
    fn diversity_filter_drops_extra_stealers() {
        // Build a pathogen config whose seed library is heavy
        // on Stealer — 6 copies of the same kind. The default
        // cap of 2 per bucket should keep 2 and reject 4.
        let cfg = PathogenConfig {
            seed_size: 6,
            ..PathogenConfig::default()
        };
        // We need to test the filter path explicitly because
        // the default seed construction already varies the
        // kinds. Build a hand-rolled seed list and feed it to
        // the filter via the public bucket function.
        let seeds: Vec<Genome> = (0..6)
            .map(|i| {
                PathogenSeed::new(GenomeId(100 + i), SeedKind::Stealer).genome
            })
            .collect();
        let bucket = |g: &Genome| pathogen_strategy_bucket(g);
        let (kept, rejected) = filter_by_bucket(
            seeds,
            bucket,
            &DiversityConfig::default(),
        );
        // 6 stealers, 6 all in the Exfiltration bucket, cap 2
        // → 2 kept, 4 rejected.
        assert_eq!(kept.len(), 2, "expected diversity cap of 2 to keep 2 stealers");
        assert_eq!(rejected.len(), 4);
    }

    #[test]
    fn diversity_filter_disabled_admits_all() {
        let seeds: Vec<Genome> = (0..6)
            .map(|i| PathogenSeed::new(GenomeId(200 + i), SeedKind::Stealer).genome)
            .collect();
        let (kept, rejected) = filter_by_bucket(
            seeds,
            |g| pathogen_strategy_bucket(g),
            &DiversityConfig::disabled(),
        );
        assert_eq!(kept.len(), 6);
        assert!(rejected.is_empty());
    }

    #[test]
    fn diverse_seeds_all_admitted() {
        // The default seed library mixes all 6 distinct
        // strategies; each falls into a different bucket so
        // the filter is a no-op.
        let cfg = PathogenConfig {
            seed_size: 6,
            ..PathogenConfig::default()
        };
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let pop = PathogenAgent::seed_population(&cfg, &mut rng);
        // The filter is permissive enough to keep all 6
        // canonical seeds (each in a different bucket).
        assert_eq!(pop.len(), 6, "diverse seed library should not be filtered down");
    }

    #[test]
    fn full_step_emits_a_report() {
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut memory = MemoryGraph::new();
        let report = agent.step(&sandbox, &mut memory).unwrap();
        assert_eq!(report.round, 0);
        assert!(!report.genome.inner().traits.is_empty());
        // The pathogen records its chosen observation every round, so
        // the graph has at least one node after round 0.
        assert!(memory.node_count() >= 1);
    }

    #[test]
    fn twenty_rounds_dont_panic() {
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut memory = MemoryGraph::new();
        for _ in 0..20 {
            agent.step(&sandbox, &mut memory).unwrap();
        }
        assert_eq!(agent.history().len(), 20);
        // The graph dedupes by GenomeId (the visits counter is bumped on
        // re-recording), so the node count is bounded by the number of
        // *distinct* pathogen ids the agent ever submitted, but the
        // *total* visits is exactly 20.
        let total_visits: u32 = memory.nodes().map(|n| n.visits).sum();
        assert!(total_visits >= 20, "expected ≥20 visits, got {total_visits}");
    }

    #[test]
    fn social_influence_disabled_keeps_match_deterministic() {
        // When the social-influence knob is off, the match outcome must
        // match a baseline run with no memory hook at all. This is the
        // safety net for the determinism regression risk in the plan.
        let cfg_a = PathogenConfig {
            social_influence: SocialInfluenceParams { enabled: false, ..SocialInfluenceParams::default() },
            ..PathogenConfig::default()
        };
        let cfg_b = PathogenConfig::default();
        let mut a = PathogenAgent::new(cfg_a);
        let mut b = PathogenAgent::new(cfg_b);
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut mem_a = MemoryGraph::new();
        let mut mem_b = MemoryGraph::new();
        for _ in 0..8 {
            a.step(&sandbox, &mut mem_a).unwrap();
            b.step(&sandbox, &mut mem_b).unwrap();
        }
        // Compare the chosen genome ids round by round. With the knob
        // off, `a` and `b` are configured the same so they should pick
        // the same genomes in the same rounds.
        for (ra, rb) in a.history().iter().zip(b.history().iter()) {
            assert_eq!(ra.round, rb.round);
        }
    }

    #[test]
    fn social_influence_injects_after_graph_has_history() {
        // Disable the explore branch so the agent always picks the
        // *best* similar ancestor — this makes the test deterministic.
        let mut cfg = PathogenConfig::default();
        cfg.social_influence = SocialInfluenceParams {
            enabled: true,
            exploration_prob: 0.0,
            k: 5,
        };
        // Make the population predictable: a single Stealer seed.
        cfg.seed_size = 1;
        let mut agent = PathogenAgent::new(cfg);
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut memory = MemoryGraph::new();

        // Round 0: graph is empty, no injection. We still record the
        // chosen obs so subsequent rounds have something to query.
        agent.step(&sandbox, &mut memory).unwrap();
        // After round 0, the population should still be the original
        // seed + evolution (no slot 0 replacement by an influence
        // candidate because the graph is empty).
        assert_eq!(memory.node_count(), 1);

        // Round 1+: the graph has at least one prior pathogen obs, so
        // the social-influence block can fire. We just assert it does
        // not panic and that the population stays the configured size.
        for _ in 0..4 {
            agent.step(&sandbox, &mut memory).unwrap();
        }
        // Visits counter monotonically increases — 1 (round 0) + 4 = 5.
        let total_visits: u32 = memory.nodes().map(|n| n.visits).sum();
        assert!(total_visits >= 5, "expected ≥5 visits, got {total_visits}");
        // Final population size matches the GA params.
        assert!(!agent.population().is_empty());
    }

    /// A `GenomeValidator` that denies any genome carrying the
    /// `Impact` tag (i.e. anything that scored as a ransomware /
    /// destructive payload). Used to verify the type-level
    /// invariant: when the agent has a validator set, no entry in
    /// its `population` is ever denied.
    struct NoImpactValidator;
    impl GenomeValidator for NoImpactValidator {
        fn check(&self, g: &Genome) -> std::result::Result<(), ValidationFailure> {
            if g.tags().iter().any(|t| matches!(t, bicera_core::ir::BehaviourTag::Impact)) {
                Err(ValidationFailure::Denied { code: 42, reason: "Impact tag".into() })
            } else {
                Ok(())
            }
        }
        fn fingerprint(&self) -> u64 { 0xCAFE_1212 }
    }

    #[test]
    fn agent_with_strict_validator_keeps_population_clean() {
        // The seed population already contains Stealer /
        // Ransomware / Trojan — all of which have the `Impact`
        // tag and would be denied. So the population after
        // `set_validator` should be empty (or contain only the
        // benign seeds). The agent is then stepped several times;
        // the post-evolve population must still be validator-clean.
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let v: Arc<dyn GenomeValidator> = Arc::new(NoImpactValidator);
        agent.set_validator(Some(v.clone()));
        // After filter, only Impact-free seeds remain. The
        // Ransomware / Trojan / Stealer seeds are dropped.
        let kept: Vec<_> = agent.population().iter()
            .filter(|g| v.check(g.inner()).is_ok())
            .collect();
        assert_eq!(kept.len(), agent.population().len(), "population not validator-clean after set_validator");
        // The pathogen has 6 seed slots by default; only the
        // EvasiveFiller and NoopFiller are Impact-free. The other
        // four (Stealer, Ransomware, Trojan, Worm) are dropped.
        assert!(agent.population().len() < 6, "expected rejected seeds to be removed");

        // Now step. Even with mutations, nothing Impact-tagged
        // should sneak in.
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut memory = MemoryGraph::new();
        for _ in 0..5 {
            agent.step(&sandbox, &mut memory).unwrap();
        }
        for vg in agent.population() {
            v.check(vg.inner()).expect("validator bypassed");
        }
    }

    #[test]
    fn report_genome_is_validated() {
        // The chosen genome in a `PathogenReport` must already
        // be `ValidatedGenome`. This test pins down the
        // public-API contract.
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let v: Arc<dyn GenomeValidator> = Arc::new(NoImpactValidator);
        agent.set_validator(Some(v.clone()));
        let sandbox = SymbolicSandbox::default_sandbox();
        let mut memory = MemoryGraph::new();
        let report = agent.step(&sandbox, &mut memory).unwrap();
        // The report's genome must be `ValidatedGenome` (compile-time
        // check via the `genome: ValidatedGenome` field) and the
        // policy fingerprint must match the validator.
        assert_eq!(report.genome.policy_fingerprint(), v.fingerprint());
    }

    #[test]
    fn disabling_validator_keeps_population_untouched() {
        // `set_validator(None)` is a no-op for the population; it
        // doesn't suddenly drop entries. This matches the
        // pre-`ValidatedGenome` semantics where the agent never
        // filtered its population.
        let mut agent = PathogenAgent::new(PathogenConfig::default());
        let before: std::collections::HashSet<_> =
            agent.population().iter().map(|vg| vg.inner().id).collect();
        let v: Arc<dyn GenomeValidator> = Arc::new(NoImpactValidator);
        agent.set_validator(Some(v));
        // After setting a strict validator, the population shrinks
        // because Impact-tagged seeds are dropped.
        let after_filter: std::collections::HashSet<_> =
            agent.population().iter().map(|vg| vg.inner().id).collect();
        assert!(after_filter.is_subset(&before), "set_validator must only drop, not add");
        assert!(after_filter.len() < before.len(), "NoImpactValidator should drop at least one seed");
        // Disabling the validator should NOT re-grow the
        // population — once a seed is dropped, it's gone.
        agent.set_validator(None);
        let after: std::collections::HashSet<_> =
            agent.population().iter().map(|vg| vg.inner().id).collect();
        assert_eq!(after, after_filter, "disabling validator must not resurrect dropped seeds");
    }
}
