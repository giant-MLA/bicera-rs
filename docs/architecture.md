# BICERA — architecture

This document is a deeper companion to the top-level `README.md`. It
walks through the data flow of a single match, then dives into each
crate.

## Recent changes (Chapter 2)

This revision is "Chapter two" of the BICERA narrative, building
on the Chapter-one C++ → Rust migration. The major changes:

* **RL state** — the PPO policy net now sees a 17-dim state
  vector (15-slot bag-of-traits + genome length + running
  fitness) instead of the old 4-dim "last-3-traits + length"
  layout. Full visibility into the running composition.
* **Analytical PPO gradient** — the trainer uses a closed-form
  backward through the two-layer MLP (`ppo_minibatch_grad` in
  `DensePolicyNet`) instead of per-parameter finite differences.
  FD remains available as a debug / CI cross-check.
* **Federated averaging** — `aggregator.rs` now exposes
  `federated_average_weighted` and `momentum_pathogen` /
  `momentum_defender` so the aggregate policy is a
  fitness-weighted mean blended with the previous aggregate
  via `α = 0.7` (see `DEFAULT_MOMENTUM`). The uniform-mean
  variant is kept for ablation.
* **`FitnessProportionate` pairing** — a third
  `PairingMode` next to `RoundRobin` and `BestVsBest`. The
  coordinator dispatches to `pairs_fitness_proportionate`
  when the mode is set; top-k sources are sampled with
  probability ∝ mean fitness.
* **PSO → CMA-ES** — both agents now use the new
  `bicera_wetware::cmaes::CmaEs` (a lite covariance-matrix
  adaptation evolution strategy) in place of `ParticleSwarm`.
  `pso` is still in the crate for ablation. The agent
  config field is now `tuner: CmaEsParams`.
* **Defender Seed C: ε-greedy / softmax over top-k** — the
  `social_influence: SocialInfluenceParams` struct replaces
  the old `social_influence_enabled: bool` knob, with a
  `mode: { Argmax, EpsilonGreedy, Softmax }` selector,
  `epsilon`, `temperature`, and `k`. Default mode is
  `Softmax` with `τ = 1.0` so the defender population
  doesn't lock onto a single historical tool strategy.
* **`SubstituteHarmful` GA repair** — a new repair operator
  alongside `StripHarmful` that replaces forbidden traits
  with the nearest benign alternative (by tag Jaccard,
  with a curated fallback map for harmful tags that have
  no benign same-tagged neighbour). Preserves genome
  length.
* **Data-driven `EthicsGuardrail`** — the forbidden
  combinations are no longer hardcoded. `EthicsGuardrail`
  accepts an `Arc<dyn ForbiddenSet>`; the default is
  `TagComboForbiddenSet::default_set()` (the legacy
  `Impact + Exfiltration + DefensiveEvasion` rule), but
  the guardrail can be reloaded at runtime via
  `set_forbidden_set` with a custom JSON-loaded set.
* **Learned trait embeddings + cosine** — the memory
  graph's `most_similar` now uses cosine similarity over
  small (4-dim) embeddings trained from co-occurrence in
  the hand-crafted seed genomes (SVD via power iteration
  in `bicera-datasets::embeddings`). Tag-Jaccard is kept
  for the `tag_similarity` helper on `Observation` but
  the graph no longer uses it for ranking.
* **Tournament determinism CI check** — the new
  `tournament_serial_vs_parallel_fingerprints_match`
  test (and the `make ci-tournament-det` Makefile
  target) runs the same tournament serially and via
  rayon and asserts that the per-match entry
  fingerprints are byte-identical, catching any future
  refactor that introduces shared mutable state.

Tests: 121 → 155 passing.

## Data flow

```
                          ┌────────────────────────────┐
                          │  PathogenAgent             │
                          │  (population of Genomes)   │
                          └─────────────┬──────────────┘
                                        │ 1. step(): pick best
                                        ▼
                              Genome  ────────────────┐
                                                   │
                                                   │ 2. judge()
                                                   ▼
                                          Sandbox ──► Phenotype
                                                   │
                                                   │ 3. analyse() + step()
                                                   ▼
                          ┌────────────────────────────┐
                          │  DefenderAgent             │
                          │  (population of Genomes)   │
                          └─────────────┬──────────────┘
                                        │ 4. mint Tools
                                        ▼
                              Telemetry event ──► Log
                                        │
                                        ▼
                                 Memory graph
                          (lineage, similarity, influence)
```

## Crates, in dependency order

### `bicera-core`

The shared vocabulary. Everything that other crates talk about lives
here:

* `ir::Trait` — the symbolic IR. Tagged as Discovery, Analysis,
  Quarantine, CommandAndControl, Utility, DefensiveEvasion,
  Persistence, Exfiltration, PrivilegeEscalation, LateralMovement,
  Impact, or Neutral.
* `genome::Genome` — an ordered list of traits with `id`,
  `generation`, and `lineage`. Lineage tracks parents, the
  `Operator` that produced it, and an optional `repurposed_from`
  marker used by the immune agent.
* `phenotype::Phenotype` — the output of a sandbox judgment. It
  carries the `actions` (one `SymbolicAction` per trait), the
  `BehaviorFlags`, the `Scores` (`impact`, `stealth`, `utility`,
  `benignity`, `latency`, `quarantined`), and a free-form `verdict`
  string used in logs.
* `tool::Tool` — a benign derivative of a genome, with an
  `IntendedUse`, a `Phenotype`, a `DefenderFitness`, and the id of
  the pathogen it was repurposed from.
* `fitness` — `PathogenFitness` and `DefenderFitness`, with their
  respective `Weights` and a `from_phenotype` constructor.
* `telemetry` — `TelemetryLog` and `Event` discriminated by
  `EventKind`.
* `rng` — `DeterministicRng` wrapping `StdRng` for reproducibility.

### `bicera-sandbox`

* `judge::SymbolicSandbox` — the reference implementation. It walks
  each trait, sums per-trait deltas from `policy::Policy`, applies
  `policy::CombinationRules` to the resulting tag set, clamps, and
  decides whether the genome is `quarantined`.
* `policy::Policy` — per-trait `Score` rules.
* `policy::CombinationRules` — pair-wise and triple-wise bonuses.
* `observation::Observation` — flat summary stored in the memory
  graph.

### `bicera-memory`

* `graph::MemoryGraph` — a `petgraph::DiGraph` of `Node`s
  (`GenomeId` + `Observation`) with `Edge`s of kinds
  `Ancestor`, `Similar`, `Influences`, `Repurposed`.
* `lineage::LineageTracker` — convenience wrapper that emits
  ancestor + repurposed edges when registering a new child.
* `influence::InfluenceStore` — list of `InfluenceEdge`s; each
  agent computes a `delta` for each high-fitness observation it
  sees, and the totals pull future policies in their direction.

### `bicera-wetware`

* `ga` — a small GA with:
  * `selection::Tournament` (configurable size),
  * `crossover::{SinglePoint, Uniform, UnionSorted}`,
  * `mutation::PointMutation` (point, insert, delete),
  * `repair::{StripHarmful, SubstituteHarmful, NoRepair}` —
    the immune agent uses `StripHarmful` or
    `SubstituteHarmful` (the latter replaces forbidden
    traits with the nearest benign alternative by tag
    Jaccard, with a curated fallback map for harmful tags
    that have no benign same-tagged neighbour); the
    pathogen uses `NoRepair`.
  * `GaParams`, `GeneticOperator`, and the free functions
    `step`/`evolve`.
* `cmaes` — a lite covariance-matrix adaptation evolution
  strategy. `CmaEs` stores a mean, a step size `σ`, and a
  `dim × dim` covariance matrix; samples are drawn from
  `N(μ, σ²·C)` (via Cholesky of `C`). Used by both agents
  to tune their fitness weights and rates. The lite
  variant omits the rank-1 update and evolution paths;
  the simpler "best-improved → grow σ, else shrink σ"
  sigma update replaces cumulative path control.
* `pso` — a generic PSO with position/velocity updates driven by
  `c_cog`, `c_soc`, `inertia`, and `max_velocity`. **Kept
  for ablation**; the agents themselves use `cmaes`.
* `aco` — ant-colony optimisation over a `CfgGraph`. Each ant
  walks the graph; the path with the most analysis-/quarantine-
  tagged nodes receives a pheromone boost. The immune agent uses
  this to *sniff* a pathogen's CFG.
* `cfg` — `CfgGraph` is built mechanically from a `Genome`. It
  contains one node per trait and linear forward edges.

### `bicera-attacker`

`PathogenAgent` keeps a population seeded with hand-crafted
"known-technique" genomes (stealer, ransomware, trojan, worm, and
some evasive/no-op fillers), evolves them with the GA, and tunes
its `PathogenPolicy` (weights + mutation/crossover rates) with a
**CMA-ES tuner**. The tuner's 3 dimensions map to the 3 fitness
components (stealth, impact, malice). Each round picks the
highest-fitness genome, judges it, emits a `PathogenReport`, and
evolves. (The PSO from the previous chapter is still available
in `bicera-wetware::pso` for ablation comparisons.)

### `bicera-defender`

`DefenderAgent` keeps a population seeded with hand-crafted
defensive templates (file scanner, hash+alert, quarantine, CFG
inspector). For each pathogen:

1. Analyse its CFG with ACO.
2. Build three initial candidate seeds: one from the
   `keep_indices` of the analysis, one from `StripHarmful`'s
   output, and one (Seed C) from the social-influence
   selector that picks among the top-`k` prior tools via
   `SocialInfluenceParams` (`{Argmax, EpsilonGreedy,
   Softmax}` over the influence-mass distribution).
3. Score them, fold them into the population, keep the top-K.
4. Tune the `DefenderPolicy` (weights) with the same
   CMA-ES tuner.
5. Mint any candidate whose phenotype is `is_tool()`.
6. Evolve (the immune agent's repair pass is
   `StripHarmful` by default; switch to
   `SubstituteHarmful` to preserve genome length).

### `bicera-swarm`

* **Coordinator** (`coordinator.rs`) — `SwarmCoordinator` owns
  N pathogens + M defenders + a shared `MemoryGraph` +
  `InfluenceStore`. Each `step()` pairs agents via
  `pairing::pairs_for_round` (or `pairs_fitness_proportionate`
  when the mode is `FitnessProportionate`), runs one match
  per pair via `bicera-arena`, and updates the leaderboard.
* **Federated averaging** (`aggregator.rs`) — every
  `aggregation_interval` rounds the coordinator calls
  `federated_average_weighted` (a fitness-weighted mean of
  policies, blended with the previous aggregate via
  `momentum_pathogen` / `momentum_defender` at
  `α = DEFAULT_MOMENTUM = 0.7`). Uniform mean + no
  momentum is still available via the legacy
  `federated_average_policies` for ablation.
* **Per-round callback** — `SwarmCoordinator::set_on_round`
  installs an optional `Box<dyn Fn(u32, &Leaderboard) + Send + Sync>`
  that fires at the end of every round with the
  (1-indexed) round number and the current leaderboard.
  `bicera-server` uses this to push `LeaderboardUpdate`
  events to its WebSocket hub. The callback is `None` for
  headless runs (`bicera-swarm/examples/swarm_smoke.rs`).
* **Leaderboard** (`leaderboard.rs`) — `IndexMap<AgentId,
  AgentStats>` of per-agent telemetry (`rounds_played`,
  `evasions`, `quarantines`, `tools_minted`, total + mean
  fitness per role). The `entries()` iterator is what
  `bicera-server`'s REST and WS surfaces consume.
* **Read-only swarm endpoints** — `bicera-server` exposes
  two REST endpoints that read back swarm state:
  `GET /api/swarm/:job_id/leaderboard` returns the current
  per-agent entries as a `Vec<LeaderboardEntry>`;
  `GET /api/swarm/:job_id/graph` returns the full
  `bicera_memory::graph::GraphSnapshot` (all nodes + edges)
  that the UI's force-directed graph renderer fetches on
  demand.

### `bicera-arena`

`Match` orchestrates one match: a fixed number of rounds, each
running pathogen.step() → guardrail.check() → immune.step(), with
telemetry events for every state change. `EthicsGuardrail` denies
oversized genomes and a **data-driven** set of forbidden trait
combinations (see `ForbiddenSet` below).

The `runner::run_match` helper wires together the default sandbox,
pathogen, and immune, returns a `RunOutcome { summary, telemetry,
report }`.

#### Social influence

The arena owns a single `MemoryGraph` + `InfluenceStore` that both
agents read from and the arena writes to. The wiring is:

* `PathogenAgent::step(&mut self, sandbox, &mut MemoryGraph)` —
  after picking the chosen genome for the round, the pathogen records
  its observation in the graph, then queries
  `memory.most_similar(chosen.id, k)` for **embedding-cosine-
  similar** past pathogens (the previous chapter's tag-Jaccard
  ranking was replaced by learned 4-dim trait embeddings trained
  from co-occurrence in the hand-crafted seed genomes; see
  `bicera-datasets::embeddings`). With probability
  `1 - exploration_prob` it picks the highest-fitness one
  (exploit) and with `exploration_prob` it picks the lowest
  (forced exploration). The chosen genome is injected as slot 0
  of the next generation. A `SocialInfluenceParams` knob lets
  callers disable this entirely.
* `DefenderAgent::step(&mut self, sandbox, &pathogen, &MemoryGraph, &InfluenceStore)` —
  after building the keep-subset and stripped versions of the
  pathogen (Seeds A and B), the defender queries
  `influence.top_sources_for_role(Immune, k)` for the most
  successful prior tools and selects among them via
  `SocialInfluenceParams::mode` (Argmax, EpsilonGreedy, or
  Softmax; default is `Softmax` with `τ = 1.0`). The chosen
  source's tags are rendered back into a fresh genome (Seed C).
  A `DefenderConfig::social_influence.enabled = false` knob
  disables the path entirely.

The arena records the per-round observations in `Match::step()`
*after* both agents have acted, including a `Repurposed` edge from
each pathogen to each tool it produced. `Match::memory()` and
`Match::influence()` are public so callers (e.g. the tournament
runner) can inspect the post-match graph state.

#### `EthicsGuardrail` and `ForbiddenSet`

The guardrail's forbidden combinations are no longer hardcoded.
`EthicsGuardrail` carries an `Arc<dyn ForbiddenSet>`; the default
is `TagComboForbiddenSet::default_set()` (the legacy
`Impact + Exfiltration + DefensiveEvasion` rule). Researchers can
swap the set at runtime via `set_forbidden_set`, or load one from
JSON via `TagComboForbiddenSet::from_json_file`. The `fingerprint`
of the guardrail includes the active forbidden-set name so
policy changes are observable in telemetry.

#### Tournament runner

`tournament::run_tournament` runs N matches in parallel (via
`rayon`) or serially, aggregates the per-match summaries, and writes
a `TournamentResult` plus a per-match CSV. The CLI exposes this via
`bicera tournament --matches N --rounds R --parallel --out-json
... --out-csv ...`. Each match is deterministic given its seed, so
serial and parallel runs produce identical entries; the
`tournament_serial_vs_parallel_fingerprints_match` test (and the
`make ci-tournament-det` Makefile target) assert this on every
CI run.

### `bicera-cli`

`bicera <cmd>` with subcommands `run`, `tournament`, `demo`, `inspect`, `version`.

## Configuration knobs

Everything is configurable but has sensible defaults. The interesting
ones:

* `bicera_sandbox::SandboxConfig::detection_threshold` — higher =
  harder for a pathogen to evade.
* `bicera_sandbox::policy::CombinationRules::*_bonus` — change how
  much credit the sandbox gives a genome for being a stealer, a
  ransomware, or a defender tool.
* `bicera_wetware::ga::GaParams::population_size`,
  `crossover_rate`, `mutation_rate` — standard GA knobs.
* `bicera_arena::EthicsConfig::max_rounds`,
  `max_genome_length`, `max_tools_per_round`,
  `max_consecutive_failures` — safety limits.

## Determinism

Every crate that uses randomness accepts an explicit `Rng` or `seed`.
The default `MatchConfig::seed` and the per-agent seeds are
deterministic, so a match with the same `seed` produces the same
`MatchReport`. This is what the
`integration_match::same_seed_same_outcome` test asserts.
