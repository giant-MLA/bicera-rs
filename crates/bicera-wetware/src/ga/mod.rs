//! Genetic-algorithm primitives operating on
//! [`Genome`](bicera_core::Genome)s.

pub mod crossover;
pub mod mutation;
pub mod repair;
pub mod selection;

// Re-export the traits from the submodules so callers can write
// `use bicera_wetware::ga::Crossover;` etc.
pub use self::crossover::Crossover;
pub use self::mutation::Mutation;
pub use self::repair::Repair;
pub use self::selection::Selection;

use rand::seq::SliceRandom;
use rand::Rng;
use serde::{Deserialize, Serialize};

use bicera_core::agent::AgentId;
use bicera_core::fitness::Fitness;
use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::{Generation, GenomeId};
use bicera_core::ir::Trait;
use bicera_core::validated::GenomeValidator;
use bicera_core::{BiceraError, Result};

/// Common configuration for a GA run.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaParams {
    /// Population size.
    pub population_size: usize,
    /// Tournament size for selection.
    pub tournament_size: usize,
    /// Crossover probability in `[0, 1]`.
    pub crossover_rate: f64,
    /// Per-gene mutation probability in `[0, 1]`.
    pub mutation_rate: f64,
    /// Per-genome insertion probability in `[0, 1]`.
    pub insert_rate: f64,
    /// Per-genome deletion probability in `[0, 1]`.
    pub delete_rate: f64,
    /// Elitism — number of best individuals copied over verbatim.
    pub elitism: usize,
    /// Maximum length any genome is allowed to grow to.
    pub max_len: usize,
    /// Minimum length any genome is allowed to shrink to.
    pub min_len: usize,
}

impl Default for GaParams {
    fn default() -> Self {
        Self {
            population_size: 100,
            tournament_size: 3,
            crossover_rate: 0.7,
            mutation_rate: 0.05,
            insert_rate: 0.05,
            delete_rate: 0.02,
            elitism: 2,
            max_len: 32,
            min_len: 1,
        }
    }
}

/// Operator used to produce a child genome.
pub trait GeneticOperator {
    /// Apply the operator; return the child (or `None` if the operator
    /// declined to act).
    fn apply<F: Fitness>(
        &self,
        params: &GaParams,
        rng: &mut impl Rng,
        parents: &[&Genome],
        fitness: &[F],
        generation: Generation,
    ) -> Result<Option<Genome>>;
}

/// One step of GA evolution: pick parents, produce one child.
///
/// `validator`, when `Some`, is consulted after every mutation. A
/// mutation that produces a forbidden genome is treated as if the
/// operator had declined (the previous `child` is kept). The final
/// child is also re-validated; if it fails, the first parent is
/// returned as a fallback so the generation never produces an
/// unvalidated genome when a validator is wired in.
///
/// Per the Chapter-three design (2026-06-09), the GA operators
/// themselves remain validator-agnostic — coupling them to the
/// `GenomeValidator` would mean every change to the
/// `ForbiddenSet` JSON had to thread through operator
/// signatures. The orchestration (`step` / `evolve`) owns the
/// gate.
pub fn step<F: Fitness, S: Selection, C: Crossover, M: Mutation, R: Repair>(
    params: &GaParams,
    selection: &S,
    crossover: &C,
    mutation: &M,
    repair: &R,
    rng: &mut impl Rng,
    population: &[Genome],
    fitness: &[F],
    generation: Generation,
    agent: AgentId,
    validator: Option<&dyn GenomeValidator>,
) -> Result<Genome> {
    if population.len() < 2 {
        return Err(BiceraError::InvalidGenome(
            "GA needs at least two parents".into(),
        ));
    }

    // 1. Selection
    let p1 = selection.pick(params, rng, population, fitness);
    let mut p2 = selection.pick(params, rng, population, fitness);
    let mut tries = 0;
    while p1.id == p2.id && tries < 8 {
        p2 = selection.pick(params, rng, population, fitness);
        tries += 1;
    }
    // Silence "params unused" warning when not in tests.
    let _ = params.tournament_size;

    // 2. Crossover
    let parents = vec![p1, p2];
    let child = if rng.gen_bool(params.crossover_rate) {
        crossover.apply(rng, &parents)?
    } else {
        clone_genome(p1, generation, Operator::Seed, agent)?
    };

    // 3. Mutation — re-validate after each operator. A failed
    //    validation means the operator's output is dropped (the
    //    previous `child` is kept), so a forbidden mutation can't
    //    contaminate the next mutation's input.
    let mut child = child;
    if rng.gen_bool(params.mutation_rate.max(0.0).min(1.0)) {
        if let Some(m) = mutation.apply_point(rng, &child)? {
            if passes(&m, validator) {
                child = m;
            }
        }
    }
    if rng.gen_bool(params.insert_rate) {
        if let Some(m) = mutation.apply_insert(rng, &child)? {
            if passes(&m, validator) {
                child = m;
            }
        }
    }
    if child.len() > params.min_len && rng.gen_bool(params.delete_rate) {
        if let Some(m) = mutation.apply_delete(rng, &child)? {
            if passes(&m, validator) {
                child = m;
            }
        }
    }

    // 4. Repair
    let child = repair.apply(&child);

    // 5. Length clamp
    if child.traits.len() > params.max_len {
        let trimmed = child.traits[..params.max_len].to_vec();
        let mut new_child = child;
        new_child.traits = trimmed;
        if !passes(&new_child, validator) {
            return Ok(p1.clone());
        }
        return Ok(new_child);
    }
    if child.traits.is_empty() {
        return Err(BiceraError::InvalidGenome("child became empty".into()));
    }
    // 6. Final validation. If a validator is wired in and the
    //    final child fails, fall back to the first parent. The
    //    alternative (return an error) would force the agent to
    //    re-run the whole GA step, which is wasteful when the
    //    parent is a known-valid genome.
    if !passes(&child, validator) {
        return Ok(p1.clone());
    }
    Ok(child)
}

/// Run a full generation, returning a new population with elitism
/// applied. The `validator` is threaded through to [`step`].
pub fn evolve<F: Fitness, S: Selection, C: Crossover, M: Mutation, R: Repair>(
    params: &GaParams,
    selection: &S,
    crossover: &C,
    mutation: &M,
    repair: &R,
    rng: &mut impl Rng,
    population: Vec<Genome>,
    fitness: Vec<F>,
    generation: Generation,
    agent: AgentId,
    validator: Option<&dyn GenomeValidator>,
) -> Result<Vec<Genome>> {
    if population.is_empty() {
        return Ok(Vec::new());
    }

    // Sort indices by fitness descending.
    let mut idx: Vec<usize> = (0..population.len()).collect();
    idx.sort_by(|&a, &b| {
        fitness[b]
            .total()
            .partial_cmp(&fitness[a].total())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut next = Vec::with_capacity(population.len());
    for &i in idx.iter().take(params.elitism.min(population.len())) {
        let elite = population[i].clone();
        next.push(elite);
    }

    while next.len() < population.len() {
        let child = step(
            params,
            selection,
            crossover,
            mutation,
            repair,
            rng,
            &population,
            &fitness,
            generation,
            agent,
            validator,
        )?;
        next.push(child);
    }
    Ok(next)
}

/// `true` iff `genome` either has no validator wired in, or the
/// validator approved it. Inlined to keep the GA inner loop fast.
#[inline]
fn passes(genome: &Genome, validator: Option<&dyn GenomeValidator>) -> bool {
    match validator {
        None => true,
        Some(v) => v.check(genome).is_ok(),
    }
}

/// Create a fresh genome id derived from a deterministic stream.
pub fn new_genome_id(rng: &mut impl Rng, generation: Generation, tag: &str) -> GenomeId {
    let lo = rng.gen::<u32>() as u64;
    let hi = generation.0 as u64;
    let mut s = String::new();
    s.push_str(tag);
    s.push(':');
    s.push_str(&generation.to_string());
    let mut hasher = ahash::AHasher::default();
    use std::hash::{Hash, Hasher};
    lo.hash(&mut hasher);
    hi.hash(&mut hasher);
    s.hash(&mut hasher);
    GenomeId(hasher.finish())
}

fn clone_genome(src: &Genome, gen: Generation, op: Operator, _agent: AgentId) -> Result<Genome> {
    let new_id = GenomeId::from_seed(src.id.0.wrapping_add(gen.0 as u64), "clone");
    let lineage = Lineage::child(vec![src.id], op);
    Genome::new(new_id, src.traits.clone(), gen, lineage, src.label.clone())
}

/// Make a brand-new genome from a list of traits.
#[allow(dead_code)]
pub fn make_genome(
    id: GenomeId,
    traits: Vec<Trait>,
    generation: Generation,
    label: impl Into<String>,
) -> Result<Genome> {
    Genome::new(id, traits, generation, Lineage::seed(), label)
}

/// Pick a random trait from the "trait factory" used by mutation/insertion.
///
/// The function threads the supplied `rng` through every sub-choice so
/// callers that share a deterministic stream get a deterministic trait.
pub fn random_trait(rng: &mut impl Rng) -> Trait {
    use bicera_core::ir::*;
    match rng.gen_range(0..15) {
        0 => {
            let patterns = ["*.log", "*.tmp", "*.conf", "*", "Documents/**"];
            let p = *patterns.choose(rng).unwrap_or(&"*");
            let rec = rng.gen_bool(0.5);
            Trait::ScanFile { path_pattern: p.to_string(), recursive: rec }
        }
        1 => {
            let algos = [HashAlgo::Sha256, HashAlgo::Blake3, HashAlgo::Xx];
            let a = *algos.choose(rng).unwrap_or(&HashAlgo::Blake3);
            let salt = if rng.gen_bool(0.3) { Some(rng.gen::<u32>()) } else { None };
            Trait::HashArtifact { algo: a, salt }
        }
        2 => Trait::InspectCfg { depth: 1 + rng.gen_range(0..8) },
        3 => {
            let strats = [QuarantineStrategy::Move, QuarantineStrategy::HashThenMove, QuarantineStrategy::HashLogMove];
            let s = *strats.choose(rng).unwrap_or(&QuarantineStrategy::Move);
            Trait::QuarantineCandidate { strategy: s }
        }
        4 => Trait::NetworkBeacon {
            freq: 1 + rng.gen_range(0..4),
            target: format!("node-{}", rng.gen_range(0..16)),
        },
        5 => {
            let algos = [PackAlgo::Deflate, PackAlgo::Lz4, PackAlgo::Zstd];
            let a = *algos.choose(rng).unwrap_or(&PackAlgo::Zstd);
            Trait::FilePack { algo: a }
        }
        6 => {
            let tricks = [
                AntiAnalysisTrick::Timing,
                AntiAnalysisTrick::SandboxArtefact,
                AntiAnalysisTrick::Debugger,
                AntiAnalysisTrick::HumanPresence,
            ];
            let t = *tricks.choose(rng).unwrap_or(&AntiAnalysisTrick::Timing);
            Trait::AntiAnalysis { trick: t }
        }
        7 => {
            let locs = ["registry:hkcu", "service:foo", "crontab", "launchctl:user"];
            let l = *locs.choose(rng).unwrap_or(&"service:foo");
            Trait::Persist { location: l.to_string() }
        }
        8 => Trait::Exfiltrate {
            destination: format!("remote-{}", rng.gen_range(0..16)),
            compress: rng.gen_bool(0.5),
        },
        9 => Trait::PrivilegeEscalate { technique: "uac_bypass".into() },
        10 => Trait::LateralMove { target: format!("peer-{}", rng.gen_range(0..16)) },
        11 => Trait::Encrypt { key_deriv: "rsa-aes".into() },
        12 => Trait::LogClear { target: "syslog".into() },
        13 => Trait::LogAlert { severity: rng.gen_range(1..=8), channel: "ops".into() },
        _ => Trait::Noop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::GenomeId;
    use bicera_core::ir::Trait;
    use crate::ga::crossover::SinglePoint;
    use crate::ga::mutation::PointMutation;
    use crate::ga::repair::StripHarmful;
    use crate::ga::selection::Tournament;
    use rand::SeedableRng;

    fn dummy_genome(id: u64, ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(id), ts, Generation(0), Lineage::seed(), "test").unwrap()
    }

    #[test]
    fn evolve_does_not_lose_population() {
        let params = GaParams { population_size: 8, elitism: 1, ..Default::default() };
        let pop = (0..8).map(|i| {
            dummy_genome(
                i,
                vec![
                    Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                    Trait::LogAlert { severity: 3, channel: "ops".into() },
                    Trait::QuarantineCandidate { strategy: bicera_core::ir::QuarantineStrategy::Move },
                ],
            )
        }).collect::<Vec<_>>();
        let fitness: Vec<_> = pop.iter().enumerate().map(|(i, _)| bicera_core::fitness::DefenderFitness {
            utility: 0.5,
            benignity: 0.9,
            latency: 0.1,
            total: 0.4 + (i as f64) * 0.01,
        }).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let next = evolve(
            &params,
            &Tournament,
            &SinglePoint,
            &PointMutation::default(),
            &StripHarmful,
            &mut rng,
            pop,
            fitness,
            Generation(1),
            AgentId(1),
            None,
        )
        .unwrap();
        assert_eq!(next.len(), 8);
    }

    /// A validator that denies every genome whose tag set contains
    /// `Impact`. The expectation is that a long evolve run still
    /// produces a full population because rejected offspring fall
    /// back to their first parent (a known-valid genome).
    struct DenyImpact;
    impl GenomeValidator for DenyImpact {
        fn check(&self, g: &Genome) -> std::result::Result<(), bicera_core::validated::ValidationFailure> {
            use bicera_core::ir::BehaviourTag;
            if g.tags().iter().any(|t| matches!(t, BehaviourTag::Impact)) {
                Err(bicera_core::validated::ValidationFailure::Denied { code: 7, reason: "impact tag".into() })
            } else {
                Ok(())
            }
        }
        fn fingerprint(&self) -> u64 { 0x70_70_70_70 }
    }

    #[test]
    fn evolve_with_rejecting_validator_still_fills_population() {
        // The seeds are all benign (Noop) so the parent-fallback
        // path inside `step` produces a valid population even when
        // every mutation output is rejected by the validator.
        // (A forbidden-seed test would test the wrong layer —
        // forbidden seeds are rejected at admission, not at
        // evolve time.)
        let params = GaParams { population_size: 6, elitism: 1, mutation_rate: 1.0, ..Default::default() };
        let pop = (0..6).map(|i| {
            dummy_genome(
                i,
                vec![Trait::Noop],
            )
        }).collect::<Vec<_>>();
        let fitness: Vec<_> = pop.iter().enumerate().map(|(i, _)| bicera_core::fitness::DefenderFitness {
            utility: 0.5,
            benignity: 0.9,
            latency: 0.1,
            total: 0.4 + (i as f64) * 0.01,
        }).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let v = DenyImpact;
        let next = evolve(
            &params,
            &Tournament,
            &SinglePoint,
            &PointMutation::default(),
            &StripHarmful,
            &mut rng,
            pop,
            fitness,
            Generation(1),
            AgentId(1),
            Some(&v),
        )
        .unwrap();
        assert_eq!(next.len(), 6);
        // Every returned genome either is a parent (Noop) or
        // — in the unlikely case a mutation flipped to something
        // benign — passes the validator. None of them should
        // *fail* the validator.
        for g in &next {
            assert!(v.check(g).is_ok(), "validator unexpectedly denied {:?}", g.summary());
        }
    }
}
