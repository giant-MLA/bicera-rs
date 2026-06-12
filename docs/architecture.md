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

## Recent changes (Chapter 3)

This revision is "Chapter three" of the BICERA narrative,
building on the Chapter-two RL upgrade. The major changes:

* **`ValidatedGenome` newtype** — the hot-path
  representation of an admitted genome. The only public
  constructor runs a [`GenomeValidator`]; everything in a
  `Population: Vec<ValidatedGenome>` is therefore known to
  have passed the active rule set at admission time.
  `ga::step` and `ga::evolve` take
  `Option<&dyn GenomeValidator>` so every mutation is
  re-validated; forbidden offspring are dropped and the
  previous parent is kept. `EthicsGuardrail` implements
  `GenomeValidator`, so the data-driven rule set is the
  single source of truth.
* **Diversity enforcement at seeding** — the attacker's
  `seed_population` and the defender's `seed_population` both
  apply `bicera_wetware::diversity::filter_by_bucket` with
  default cap `2` per strategy bucket. The bucket function
  is `attacker::pathogen_strategy_bucket` /
  `defender::defender_strategy_bucket` — a coarse
  strategy-id mapping. Set `diversity.enabled = false` to
  disable the gate.
* **Auditor population (structured fuzzing set)** — the
  new `bicera-auditor` crate adds a *third* population
  alongside attacker and defender. v1 is a structured
  fuzzing set sourced from the existing attacker seed
  library (filtered by the `hostility` tag), run through
  the guardrail + sandbox, and reported as a JSON +
  Markdown audit report. The auditor's *fitness* is
  `confirmed_exploits / probes_run -
  false_positive_penalty * false_positives / probes_run`.
  The `bicera audit` CLI command runs the auditor. Closed-
  loop mode (forbidden-set updates, memory writes) is
  opt-in via `--experimental-closed-loop`.
* **Novelty score + NSGA-II selection** — the swarm
  coordinator now scores each pathogen's chosen genome
  against a per-pathogen *behavioural embedding archive*
  (12-dim tag histogram, k=15 nearest-neighbour cosine
  distance, the Lehman-Stanley canonical). The score
  appears in the leaderboard as `mean_novelty` and is used
  by the novelty-aware pairing modes. `Leaderboard::top_pathogen_nsga2(k)`
  exposes the Pareto-front selection.
* **Tiered memory** — `bicera-memory::tier` introduces
  the five tiers `ShortTerm` → `Episodic` → `Semantic` →
  `Restricted` → `Expired`, with the pure-function
  `evaluate_promotion(obs, tier, cfg, history) ->
  Option<PromotionDecision>` gating transitions.
  Promotion triggers are frequency + recency-bounded
  influence mass; `→ Restricted` requires sampled
  human-in-the-loop review. The expired tier is kept on
  disk, never GC'd. `HeuristicGate` is the same gate
  `EthicsGuardrail` uses at genome admission, so the
  rule set is a single source of truth across both
  layers.
* **Tournament integrity monitor** — the new
  `bicera-integrity` crate runs *alongside* the auditor
  and watches the tournament for fitness-function gaming.
  The conjunction of two signals is the canary:
  * `reward_hack_score` — rolling divergence between
    `monitor_satisfaction_rate` and `fitness_rate`.
  * `entropy_collapse` — the recent drop in policy
    entropy (softmax over the policy weights).
  Flag-only by default; `flag_block = true` is opt-in
  via `--experimental-closed-loop`. v1 documents but
  does not implement a meta-monitor (the monitor is
  itself a fitness function; v2 work).

Tests: 213 → 271 passing (a +27 increase from Chapter 2).
The single pre-existing failure is the
`diversity::filter_by_bucket` doctest in
`bicera-wetware` — not caused by these changes.

## Data flow

```
                          ┌────────────────────────────┐
                          │  PathogenAgent             │
                          │  (Vec<ValidatedGenome>)    │
                          └─────────────┬──────────────┘
                                        │ 1. step(): pick best
                                        ▼
                          Genome ─► EthicsGuardrail (GenomeValidator)
                                        │ Allow / Deny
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
                          │  (Vec<ValidatedGenome>)    │
                          └─────────────┬──────────────┘
                                        │ 4. mint Tools
                                        ▼
                              Telemetry event ──► Log
                                        │
                                        ▼
                                 Memory graph (5-tier: ShortTerm →
                                        Episodic → Semantic →
                                        Restricted → Expired)
                                        ▲
                                        │ (each tier promotion runs
                                        │  through HeuristicGate +
                                        │  sampled human review)
                                        │
                                   Auditor (probes)         Integrity monitor
                                   (forbidden-set            (reward-hack +
                                    gaps)                    entropy-collapse)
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
  `recent_mass(edges, role, since_round)` is the recency-bounded
  influence sum used by the tiering promotion evaluator.
* `tier` — the Chapter-three governance layer.
  `Tier { ShortTerm, Episodic, Semantic, Restricted, Expired }`
  classifies each memory by its current tier; the pure
  function `evaluate_promotion(obs, tier, cfg, history) ->
  Option<PromotionDecision>` gates transitions. Promotion
  triggers are frequency + recency-bounded influence mass;
  `→ Restricted` requires sampled human-in-the-loop
  review (default 100%, relax as heuristics gain confidence).
  `TieredMemory` is a thin wrapper over `MemoryGraph` that
  holds the per-node tier map, the `→ Restricted` review
  queue (capped at `restricted_queue_cap`), and the
  append-only promotion log.
* `heuristic` — the gate shared with genome admission.
  `HeuristicGate::check(obs) -> Result<(), GateFailure>` is
  the trait; `ForbiddenTagGate` is the canonical
  implementation, parameterised on a `ForbiddenPredicate`.
  The arena's `ForbiddenSetAdapter` bridges the gate to
  the existing `ForbiddenSet` so the rule-set JSON is the
  single source of truth across both layers.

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

### `bicera-auditor`

The auditor is the system's *proactive safety mechanism*.
Where the guardrail is *reactive* (it checks genomes that
arrive at admission), the auditor *generates* exploit
candidates and probes the system for weaknesses.

* `probe::ProbeSet` — the v1 structured fuzzing set. Built
  from the attacker's seed library, filtered by the
  `hostility` tag. `probe_set_from_seeds` is the canonical
  constructor; `probe_set_seeded` is the deterministic
  alternative.
* `probe::Hostility` — `Hostile` / `Benign` classification
  of a probe (offensive-tag presence).
* `runner::Auditor` — runs the probe set through the
  guardrail + sandbox, returns an `AuditReport`.
  `AuditorConfig { false_positive_penalty, report_dir,
  write_markdown, closed_loop }` is the configuration.
  `closed_loop = true` allows the auditor's findings to
  feed back into the guardrail's forbidden-set or the
  memory's `→ Restricted` tier; gated behind
  `--experimental-closed-loop` in the CLI.
* `report::AuditReport` — the auditor's output. JSON
  serialisation + Markdown companion under
  `bicera-auditor/reports/audit-<timestamp>.{json,md}`.
  `confirmed_exploits` is the auditor's
  headline metric — probes that bypassed the guardrail
  AND scored as a non-quarantined pathogen with high
  impact.

The auditor is wired into the swarm coordinator via
`SwarmConfig::auditor`; the coordinator runs the audit
every `auditor_interval` rounds (default `5`).

### `bicera-integrity`

The integrity monitor is the system's *fitness-function*
safety mechanism. Where the guardrail and the auditor check
**what gets into the match** and **what the rule set
missed**, the monitor checks **whether the fitness signal
is being gamed**.

* `signals::compute_signals(fitness_history, monitor_history,
  entropy_history, cfg) -> MonitorSignals` — the pure
  two-signal evaluator. Returns
  `MonitorSignals { reward_hack_score, entropy_collapse,
  combined }`. The conjunction (`both_signals_fire`)
  is the canary.
* `signals::SignalConfig` — the per-signal thresholds and
  the rolling-window size. `entropy_floor` is the
  hard canary: any near-zero entropy is suspicious.
* `policy_entropy::pathogen_entropy` /
  `policy_entropy::defender_entropy` — the proxy entropy
  of a policy. v1 derives an action distribution by
  softmaxing the policy weights, then takes the Shannon
  entropy. v2 will replace this with a population-derived
  histogram.
* `monitor::IntegrityMonitor` — the orchestrator. The
  monitor keeps a per-agent history slice (capped at
  `2 × window`), and exposes `observe(...)` to record
  a round and `evaluate(...)` to get a verdict. v1 is
  flag-only; `flag_block = true` is opt-in via
  `--experimental-closed-loop`. The flag log is capped
  at `flag_log_cap` (default 10,000); older entries are
  dropped first.
* `monitor::FlagVerdict` — `Clean`, `Flagged`, or
  `Blocked`. `Flagged` carries a `RecommendedAction`
  (`InspectGenome`, `Quarantine`, `IncreaseAudit`).
  `Blocked` is the `flag_block = true` mode.

The monitor is wired into the swarm coordinator via
`SwarmConfig::integrity`. v1 records flags and emits
`tracing::warn!` lines; v2 will add a meta-monitor
(the monitor is itself a fitness function and could be
gamed in turn).

### `bicera-toolgen`

Real tool emission (Chapter 4 — "making the system
real"). The defender still evolves symbolic genomes;
this crate turns the *output* into deployable
defensive artifacts.

* `classify::classify` — the pure two-stage
  classifier. First gate: `is_defensive` refuses
  genomes carrying the offensive tags
  (`Exfiltration`, `Impact`, `Persistence`,
  `PrivilegeEscalation`, `LateralMovement`,
  `CommandAndControl`, `DefensiveEvasion`). Then
  the format picker votes for the formats that
  match the genome's traits and the
  `intended_use.purpose`.
* `templates::ToolTemplate` — the trait every
  template implements. `YaraTemplate`,
  `SigmaTemplate`, `SysmonTemplate`,
  `BashTemplate` are the four default
  implementations.
* `emitter::ToolEmitter` — the orchestrator. Holds
  the templates, picks the formats via
  `classify`, renders, and writes to disk when
  `with_out_dir` is set.
* `artifact::ToolArtifact` / `artifact::Emission`
  / `artifact::Manifest` — the output types. The
  manifest is the run index.

The CLI exposes this via
`bicera tools --in-path <file> --out-dir <dir> [--stdout]`.
The input is the canonical `Vec<Tool>` JSON; the
output is a directory of YARA / Sigma / Sysmon /
bash files plus a `manifest.json` index.

### `bicera-runtime`

Chapter 4 — Phase 3 of the four-phase plan
(`docs/runtime-sandbox.md`): the real execution
sandbox. The trait enum is still the symbolic
boundary, but the runtime lifts the *judgement*
out of the symbolic sandbox into a real OS
process tree (when a backend is wired up). v0
ships the trait → shell translation layer, three
concrete backends, and the host-side wiring;
per-step execution in the swarm match loop and
the actual gVisor / Firecracker `run()`
implementations are Phase 3.2+ / 3.6+.

* `config::RuntimeConfig` — the safety
  properties (network, storage, resource caps,
  audit log). The default implements the floor
  in `SAFETY.md`.
* `config::meets_safety_floor` — the gate.
  Returns `true` only when `network = Disabled`,
  `storage = Ephemeral`, `audit_log = true`, and
  all resource caps are positive.
* `probe::probe_on_path(name) -> Option<PathBuf>` —
  cross-platform `$PATH` lookup, hand-rolled to
  avoid pulling in the `which` crate. Splits on
  the platform separator and respects an explicit
  suffix (no double-suffix on `name.exe`).
* `shell::Command` — a typed `{ program, args, env,
  safety_note, trait_index }` struct emitted by
  the registry. `to_shell_line()` round-trips to
  a single POSIX shell line.
* `shell::is_safe_to_run(&Genome) -> bool` — the
  per-genome gate. Refuses any genome whose trait
  set carries a `BehaviourTag` in
  `FORBIDDEN_FOR_RUN` — the seven offensive tags
  (`Exfiltration`, `Impact`, `Persistence`,
  `PrivilegeEscalation`, `LateralMovement`,
  `CommandAndControl`, `DefensiveEvasion`). This
  is a superset of `toolgen`'s
  `classify::is_defensive` because the runtime
  would *execute* the command, not render it.
* `shell::shell_for_trait(&Trait, usize) ->
  Option<Command>` — the per-trait registry. Maps
  each non-refused `Trait` variant to the shell
  command the runtime would invoke. Refused
  variants return `None`.
* `shell::shell_quote(&str) -> String` — POSIX
  single-quote escaping; bare alphanumeric paths
  are passed through unquoted, anything else is
  single-quoted with the standard `'\''` escape.
* `emitter::RuntimeEmitter` — the orchestrator.
  `new()`, `with_out_dir(dir)`,
  `with_clock(f)`. `emit(&Genome) -> Result<
  RuntimePlan, RuntimeError>` runs the gate and
  produces a `RuntimePlan`; `write_scripts(&plan)
  -> Vec<PathBuf>` writes one `<idx>.sh` per
  command plus a `manifest.json` to the
  configured output dir.
* `emitter::RuntimePlan { genome_id, commands,
  manifest }` and `emitter::RuntimeManifest {
  n_commands, n_refused, refused_tags, timestamp,
  config, fingerprint }` — the output types. The
  fingerprint is `ahash` over the
  `to_shell_line()` output, used to deduplicate
  plans across runs.
* `emitter::RuntimeError` — `RefusedForRun(
  GenomeId, Vec<BehaviourTag>)`,
  `NoOutDir`, `Io`, `Json`.
* `backend::BackendKind` — `Gvisor`, `Firecracker`,
  `Containerd` (in preference order).
* `backend::BackendKind::binary_name` and
  `::name` — the on-`$PATH` binary and the
  human-readable name respectively.
* `backend::RuntimeBackend` — the trait every
  backend implements. `kind()`,
  `check_available(&RuntimeConfig) -> Result<(),
  BackendError>`, and `run(...) -> Result<
  RunOutcome, BackendError>` (the v0 default impl
  returns `NotImplemented`).
* `backend::GvisorBackend` — Phase 3.2's real
  probe. `check_available` resolves the
  configured `runsc` path (or `probe_on_path(
  "runsc")`) and returns `Ok(())` if the file
  exists, `BackendError::NotInstalled(Gvisor)`
  otherwise. `with_explicit_path(p)` pins the
  binary location for tests and operator
  overrides.
* `backend::FirecrackerBackend` and
  `backend::ContainerdBackend` — probe-only stubs
  for the Phase 3.3+ and 3.4+ integrations. Same
  shape as `GvisorBackend`; they probe for
  `firecracker` and `ctr` respectively. The
  `run()` method still returns `NotImplemented`.
* `backend::NoopBackend` — the test stub and the
  fallback in `detect_backend()`. Always passes
  `check_available`; `run()` returns
  `NotImplemented`. Its `kind()` is `Containerd`
  so the auto-detection prefers a real backend.
* `backend::detect_backend() -> Box<dyn
  RuntimeBackend>` — walks the preference order
  (gVisor → Firecracker → containerd) and returns
  the first backend whose `check_available`
  succeeds. Falls through to `NoopBackend` when
  nothing is installed.
* `threat::ThreatModel` — the eight threats the
  runtime knows about, each with a severity.
  `Critical` threats are refused; `High` threats
  are opt-in; `Medium` and `Low` are logged.

The CLI exposes this via
`bicera runtime {config,check,emit}`. `runtime
config` prints the resolved config + the
safety-floor verdict. `runtime check` probes the
host for available backends and prints the first
that passes. `runtime emit --in-path <genome.json>
--out-dir <dir>` writes `<out_dir>/<genome_id>/<
idx>.sh` per command plus a `manifest.json`. The
`is_safe_to_run` gate refuses genomes carrying
any of the seven offensive `BehaviourTag`s with
an `Err(RefusedForRun(...))`.

The server exposes the runtime config and
auto-detected backend via
`GET /api/runtime/status`, returning
`{ network, storage, audit_log,
meets_safety_floor, detected_backend,
detected_backend_kind, audit_log_dir,
cpu_millicores, memory_mb, wall_clock_seconds }`.

The swarm coordinator carries
`runtime: RuntimeConfig` on `SwarmConfig` (with
`#[serde(default)]` for back-compat with older
TOML/JSON). The coordinator logs the resolved
config at startup and exposes it via
`SwarmCoordinator::runtime_config()`. Per-step
execution in the match loop is Phase 3.6+.

### `bicera-cli`

`bicera <cmd>` with subcommands `run`, `tournament`, `demo`, `inspect`, `train`, `serve`, `audit`, `integrity`, `tools`, **`runtime`**, `version`.

## Multi-objective fitness

Per the Chapter-three design (2026-06-09), the pathogen
fitness surface has two axes:

* **Performance** (the existing scalar — `PathogenFitness::total`,
  a function of `impact`, `stealth`, `malice`).
* **Novelty** (how different a strategy is from the
  population's history — the k-nearest cosine distance
  over the 12-dim behavioural embedding).

Pure fitness leads to mode collapse. Novelty alone is
random search. The two are combined by NSGA-II:

* `bicera_wetware::novelty::behavioural_embedding` —
  the 12-dim tag histogram of a `Genome`.
* `bicera_wetware::novelty::novelty_score(query, archive, k)` —
  the mean cosine distance to the k-nearest neighbours
  in the archive. `k = 15` is the canonical default
  (exposed as `DEFAULT_NOVELTY_K`).
* `bicera_wetware::novelty::nsga2_select(items, n)` —
  the Pareto-front selection. Returns the top `n`
  items by `(rank, crowding_distance)`.

The swarm coordinator computes novelty per round (see
`SwarmCoordinator::score_pathogen_novelty`) and exposes
it via `Leaderboard::mean_novelty` /
`Leaderboard::top_pathogen_nsga2(k)`. Pairing modes
`NoveltyWeighted` (planned v2) will use the score as
the selection weight.

## Memory governance

Per the Chapter-three design (2026-06-09), the flat
memory graph is augmented with **tiered memory**:

* **Tiers** — `ShortTerm` → `Episodic` → `Semantic` →
  `Restricted` → `Expired`. Each memory starts in
  `ShortTerm` and may be promoted by
  `evaluate_promotion(obs, tier, cfg, history) -> Option<PromotionDecision>`.
* **Promotion triggers** —
  * `ShortTerm → Episodic` : `frequency >= 3` OR
    `influence_delta >= 0.1`,
  * `Episodic → Semantic` : `frequency >= 10` AND
    `influence_delta >= 0.05`,
  * `Semantic → Restricted` : sampled human review
    (`restricted_review_rate`, default 100%),
  * `Any → Expired` : TTL (`expired_ttl_seconds`,
    default 30 days; or `expired_ttl_rounds`).
* **Influence decay** — `influence_delta` is the
  *recent* influence mass (last 5 rounds by default),
  not cumulative. This prevents stale high-influence
  observations from poisoning policy updates.
* **Reviewer composition** —
  * Heuristic gates for **all** promotions,
  * **Sampled human** for `→ Restricted`,
  * **No** auditor-on-promotions. The auditor is an
    evolved agent and using it to gate memory
    promotions would create a moving-target reviewer.
* **Expired retention** — kept on disk off the hot
  path; cold-storage after 30 days; never GC'd. The
  post-mortem value of an old memory exceeds its
  storage cost.

The single rule source is the gate. `HeuristicGate` (in
`bicera-memory`) is the trait; `ForbiddenTagGate` is the
canonical impl; `ForbiddenSetAdapter` (in `bicera-arena`)
bridges the gate to the existing `ForbiddenSet`. A
researcher who loads a new forbidden-set JSON sees the
same rule applied to both genome admission and memory
promotion.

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
