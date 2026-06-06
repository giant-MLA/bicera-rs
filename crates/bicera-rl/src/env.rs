//! Reinforcement-learning environments for BICERA agents.
//!
//! Two concrete envs are provided:
//!
//! * [`TraitSelectionEnv`] — state = last-3-traits + length; action =
//!   index of the next trait (16 discrete actions). The episode builds
//!   a genome one trait at a time and the reward is the *pathogen*
//!   fitness (impact + stealth + malice) of the running genome.
//! * [`GenomeAssemblyEnv`] — similar but with action = {append, end,
//!   noop}. Reward is the full fitness when the episode ends.
//!
//! Both envs are intentionally small so the prototype can train
//! end-to-end in seconds. A more elaborate env (token-level
//! Transformer over the trait vocabulary) is left for future work.

use bicera_core::fitness::PathogenFitness;
use bicera_core::ir::Trait;
use bicera_sandbox::{Sandbox, SymbolicSandbox};
use rand::{Rng, SeedableRng};

/// The outcome of a single env step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOutcome {
    /// New state.
    pub state: Vec<f64>,
    /// Reward.
    pub reward: f64,
    /// `true` iff the episode is over.
    pub done: bool,
}

/// Generic env interface.
pub trait BiceraEnv {
    /// Reset to a fresh episode. Returns the initial state.
    fn reset(&mut self) -> Vec<f64>;
    /// Apply `action`, returning the new state, the reward, and the
    /// done flag. The trainer calls this until `done` is `true`.
    fn step(&mut self, action: usize) -> StepOutcome;
    /// Action-space size.
    fn action_dim(&self) -> usize;
}

/// Trait-index ↔ action. The 16 discrete actions are the 15 trait
/// variants (in their declaration order) plus a synthetic "end"
/// action that terminates the episode.
pub fn trait_to_action(t: &Trait) -> Option<usize> {
    use bicera_core::ir::*;
    // Order is the same as the declaration in `ir.rs`. We just
    // compute a stable index from a discriminant.
    Some(match t {
        Trait::ScanFile { .. } => 0,
        Trait::HashArtifact { .. } => 1,
        Trait::InspectCfg { .. } => 2,
        Trait::QuarantineCandidate { .. } => 3,
        Trait::NetworkBeacon { .. } => 4,
        Trait::FilePack { .. } => 5,
        Trait::AntiAnalysis { .. } => 6,
        Trait::Persist { .. } => 7,
        Trait::Exfiltrate { .. } => 8,
        Trait::PrivilegeEscalate { .. } => 9,
        Trait::LateralMove { .. } => 10,
        Trait::Encrypt { .. } => 11,
        Trait::LogClear { .. } => 12,
        Trait::LogAlert { .. } => 13,
        Trait::Noop => 14,
    })
}

/// Build a trait for a given action index.
pub fn action_to_trait(a: usize) -> Trait {
    use bicera_core::ir::*;
    match a {
        0 => Trait::ScanFile { path_pattern: "*".into(), recursive: true },
        1 => Trait::HashArtifact { algo: HashAlgo::Blake3, salt: None },
        2 => Trait::InspectCfg { depth: 4 },
        3 => Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove },
        4 => Trait::NetworkBeacon { freq: 1, target: "c2".into() },
        5 => Trait::FilePack { algo: PackAlgo::Deflate },
        6 => Trait::AntiAnalysis { trick: AntiAnalysisTrick::Debugger },
        7 => Trait::Persist { location: "reg".into() },
        8 => Trait::Exfiltrate { destination: "remote".into(), compress: true },
        9 => Trait::PrivilegeEscalate { technique: "uac".into() },
        10 => Trait::LateralMove { target: "peer".into() },
        11 => Trait::Encrypt { key_deriv: "rsa-aes".into() },
        12 => Trait::LogClear { target: "system".into() },
        13 => Trait::LogAlert { severity: 4, channel: "ops".into() },
        14 => Trait::Noop,
        _ => Trait::Noop,
    }
}

/// Number of [`Trait`] variants. The bag-of-traits state slot count
/// is anchored on this so a new trait variant is a one-line change
/// here plus the `trait_to_action` mapping below.
pub const NUM_TRAITS: usize = 15;
const MAX_GENOME_LEN: usize = 12;

/// State layout: `[bag_of_traits (NUM_TRAITS), genome_len / MAX_LEN,
/// running_fitness]`. The bag slot count is `NUM_TRAITS` so each
/// trait variant gets its own normalised count (`count / MAX_LEN`).
/// Total dimension: `NUM_TRAITS + 2 = 17`.
///
/// **Why this layout?** The previous 4-dim layout threw away most of
/// the selection history: the policy net only saw the last 3 trait
/// indices and the genome length, with no signal about which traits
/// had *already* been selected. The bag-of-traits gives the net
/// full visibility into the running composition at a still-tiny
/// dimensionality. A future GRU over the trait *sequence* can layer
/// on top of this for order reasoning (matters once
/// `CombinationRules` introduces sequence bonuses).
pub const STATE_DIM: usize = NUM_TRAITS + 2;

/// Compute the bag-of-traits count vector for a genome. Each slot
/// is `count[trait_idx] / MAX_GENOME_LEN` so the values are bounded
/// in `[0, 1]`. Trait-index mapping comes from [`trait_to_action`].
fn trait_bag(traits: &[Trait]) -> [f64; NUM_TRAITS] {
    let mut bag = [0.0_f64; NUM_TRAITS];
    for t in traits {
        if let Some(idx) = trait_to_action(t) {
            // `trait_to_action` is defined to return indices in
            // `0..NUM_TRAITS`, so the bounds check is defensive.
            if idx < NUM_TRAITS {
                bag[idx] += 1.0;
            }
        }
    }
    let inv = 1.0 / MAX_GENOME_LEN as f64;
    for v in bag.iter_mut() {
        *v *= inv;
    }
    bag
}

/// Build the canonical 17-dim state vector from a (possibly empty)
/// trait list and the current running fitness. The fitness slot is
/// clipped to `[0, 1]` — `PathogenFitness::total` is a weighted sum
/// of `[0, 1]` components so it should already be there, but the
/// clip defends against future weight changes.
fn build_state(traits: &[Trait], fitness: f64) -> [f64; STATE_DIM] {
    let mut s = [0.0_f64; STATE_DIM];
    let bag = trait_bag(traits);
    s[..NUM_TRAITS].copy_from_slice(&bag);
    s[NUM_TRAITS] = traits.len() as f64 / MAX_GENOME_LEN as f64;
    s[NUM_TRAITS + 1] = fitness.clamp(0.0, 1.0);
    s
}

/// Pick a random initial state for the attacker. At reset the
/// genome is empty, so the bag is all zeros, the length slot is
/// zero, and the fitness slot is zero. The rng parameter is
/// preserved for API compatibility (callers may pass it; the state
/// at reset is deterministic and truthful).
pub fn random_attacker_state(_rng: &mut impl Rng) -> Vec<f64> {
    build_state(&[], 0.0).to_vec()
}

/// Env: build an attacking genome one trait at a time.
#[derive(Clone, Debug)]
pub struct TraitSelectionEnv {
    sandbox: SymbolicSandbox,
    rng: rand::rngs::StdRng,
    /// The trait sequence built so far.
    traits: Vec<Trait>,
    /// A tiny scoring function that returns the current PathogenFitness.
    score: f64,
    /// Cached previous fitness for the reward = delta calculation.
    prev: f64,
}

impl TraitSelectionEnv {
    /// Build a new env.
    pub fn new(seed: u64) -> Self {
        Self {
            sandbox: SymbolicSandbox::default_sandbox(),
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            traits: Vec::new(),
            score: 0.0,
            prev: 0.0,
        }
    }

    fn fitness(&self) -> f64 {
        if self.traits.is_empty() {
            return 0.0;
        }
        let g = bicera_core::genome::Genome::new(
            bicera_core::id::GenomeId(0),
            self.traits.clone(),
            bicera_core::id::Generation(0),
            bicera_core::genome::Lineage::seed(),
            "env",
        )
        .expect("non-empty");
        match self.sandbox.judge(&g) {
            Ok(p) => PathogenFitness::from_phenotype(&p, &bicera_core::fitness::PathogenWeights::default()).total,
            Err(_) => 0.0,
        }
    }

    /// Borrow the built genome. Useful for tests.
    pub fn genome(&self) -> Option<bicera_core::genome::Genome> {
        if self.traits.is_empty() {
            return None;
        }
        bicera_core::genome::Genome::new(
            bicera_core::id::GenomeId(0),
            self.traits.clone(),
            bicera_core::id::Generation(0),
            bicera_core::genome::Lineage::seed(),
            "env",
        )
        .ok()
    }
}

impl BiceraEnv for TraitSelectionEnv {
    fn reset(&mut self) -> Vec<f64> {
        self.traits.clear();
        self.score = 0.0;
        self.prev = 0.0;
        random_attacker_state(&mut self.rng)
    }

    fn step(&mut self, action: usize) -> StepOutcome {
        let tr = action_to_trait(action.min(14));
        self.traits.push(tr);
        self.score = self.fitness();
        let reward = self.score - self.prev;
        self.prev = self.score;
        let done = self.traits.len() >= MAX_GENOME_LEN;
        let state = build_state(&self.traits, self.score).to_vec();
        StepOutcome { state, reward, done }
    }

    fn action_dim(&self) -> usize {
        15
    }
}

/// Env: build a genome with explicit "end" actions. The action space
/// is `[append: 0..15, end: 15]`, so 16 total. When the agent picks
/// 15, the episode ends and the *full* fitness is returned as the
/// reward.
#[derive(Clone, Debug)]
pub struct GenomeAssemblyEnv {
    inner: TraitSelectionEnv,
    end_action: usize,
}

impl GenomeAssemblyEnv {
    /// Build a new env.
    pub fn new(seed: u64) -> Self {
        Self {
            inner: TraitSelectionEnv::new(seed),
            end_action: 15,
        }
    }
}

impl BiceraEnv for GenomeAssemblyEnv {
    fn reset(&mut self) -> Vec<f64> {
        self.inner.reset()
    }

    fn step(&mut self, action: usize) -> StepOutcome {
        if action == self.end_action {
            let f = self.inner.fitness();
            return StepOutcome {
                state: build_state(&self.inner.traits, f).to_vec(),
                reward: f,
                done: true,
            };
        }
        self.inner.step(action)
    }

    fn action_dim(&self) -> usize {
        16
    }
}

/// Build a sandbox to validate env genomes — the env never actually
/// uses this externally, but it lives in the module for symmetry.
#[allow(dead_code)]
pub(crate) fn fresh_sandbox() -> SymbolicSandbox {
    SymbolicSandbox::default_sandbox()
}

/// Convenience: a random start state for a defender env. Like the
/// attacker reset, the genome is empty so this is just the
/// zero-state. Kept as a separate function (rather than re-exported
/// from the attacker helper) so defender callers can grow their own
/// initialisation policy without affecting attacker symmetry.
pub fn random_defender_state(_rng: &mut impl Rng) -> Vec<f64> {
    build_state(&[], 0.0).to_vec()
}

/// `BehaviourFlags` is exported here so the env can flag its state
/// without re-importing the entire phenotype module.
#[allow(dead_code)]
pub use bicera_core::phenotype::BehaviorFlags as _Reexport;

/// Either attacker or defender env. Lets the PPO trainer be
/// monomorphised on a single type instead of two.
#[derive(Clone, Debug)]
pub enum AnyBiceraEnv {
    /// Attacker env: builds a pathogen one trait at a time.
    Attacker(TraitSelectionEnv),
    /// Defender env: builds a genome, supports an explicit "end" action.
    Defender(GenomeAssemblyEnv),
}

impl BiceraEnv for AnyBiceraEnv {
    fn reset(&mut self) -> Vec<f64> {
        match self {
            AnyBiceraEnv::Attacker(e) => e.reset(),
            AnyBiceraEnv::Defender(e) => e.reset(),
        }
    }
    fn step(&mut self, action: usize) -> StepOutcome {
        match self {
            AnyBiceraEnv::Attacker(e) => e.step(action),
            AnyBiceraEnv::Defender(e) => e.step(action),
        }
    }
    fn action_dim(&self) -> usize {
        match self {
            AnyBiceraEnv::Attacker(e) => e.action_dim(),
            AnyBiceraEnv::Defender(e) => e.action_dim(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_resets_to_state() {
        let mut env = TraitSelectionEnv::new(7);
        let s = env.reset();
        assert_eq!(s.len(), STATE_DIM);
    }

    #[test]
    fn env_step_increments_genome() {
        let mut env = TraitSelectionEnv::new(7);
        env.reset();
        let _out = env.step(11); // Encrypt
        let g = env.genome().expect("genome");
        assert_eq!(g.traits.len(), 1);
    }

    #[test]
    fn env_done_after_max_len() {
        let mut env = TraitSelectionEnv::new(7);
        env.reset();
        let mut last_done = false;
        for _ in 0..MAX_GENOME_LEN {
            let out = env.step(11);
            last_done = out.done;
        }
        assert!(last_done);
    }

    #[test]
    fn assembly_env_ends_on_end_action() {
        let mut env = GenomeAssemblyEnv::new(11);
        env.reset();
        let out = env.step(15);
        assert!(out.done);
        // Reward should be the genome's full fitness (zero if no traits).
        assert!(out.reward.is_finite());
    }

    #[test]
    fn random_attacker_state_is_bounded() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..10 {
            let s = random_attacker_state(&mut rng);
            assert_eq!(s.len(), STATE_DIM);
            assert!(s.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn trait_bag_tracks_counts() {
        use bicera_core::ir::Trait;
        // The bag is internal; build it directly via trait_bag.
        let t1 = Trait::Encrypt { key_deriv: "k".into() };
        let t2 = Trait::Encrypt { key_deriv: "k2".into() };
        let t3 = Trait::Noop;
        let bag = trait_bag(&[t1, t2, t3]);
        let encrypt_idx = trait_to_action(&Trait::Encrypt { key_deriv: "".into() }).unwrap();
        let noop_idx = trait_to_action(&Trait::Noop).unwrap();
        let inv = 1.0 / MAX_GENOME_LEN as f64;
        assert!((bag[encrypt_idx] - 2.0 * inv).abs() < 1e-12);
        assert!((bag[noop_idx] - inv).abs() < 1e-12);
        // Other slots should be zero.
        let zeros: f64 = bag.iter().enumerate()
            .filter(|(i, _)| *i != encrypt_idx && *i != noop_idx)
            .map(|(_, v)| *v)
            .sum();
        assert!(zeros.abs() < 1e-12);
    }

    #[test]
    fn build_state_layout_matches_docstring() {
        use bicera_core::ir::Trait;
        // Empty genome: all bag slots 0, length 0, fitness 0.
        let s = build_state(&[], 0.0);
        assert_eq!(s.len(), STATE_DIM);
        assert!(s.iter().all(|v| *v == 0.0));
        // After one trait, the bag should have 1/MAX_LEN in one slot,
        // length should be 1/MAX_LEN, fitness should equal the input.
        let one = Trait::Noop;
        let s = build_state(&[one], 0.42);
        let inv = 1.0 / MAX_GENOME_LEN as f64;
        let noop_idx = trait_to_action(&Trait::Noop).unwrap();
        assert!((s[noop_idx] - inv).abs() < 1e-12);
        assert!((s[NUM_TRAITS] - inv).abs() < 1e-12);
        assert!((s[NUM_TRAITS + 1] - 0.42).abs() < 1e-12);
        // Fitness outside [0, 1] is clipped.
        let s = build_state(&[], 1.5);
        assert!((s[NUM_TRAITS + 1] - 1.0).abs() < 1e-12);
        let s = build_state(&[], -0.3);
        assert!(s[NUM_TRAITS + 1].abs() < 1e-12);
    }
}
