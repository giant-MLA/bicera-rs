# BICERA — architecture

This document is a deeper companion to the top-level `README.md`. It
walks through the data flow of a single match, then dives into each
crate.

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
  * `repair::{StripHarmful, NoRepair}` — the immune agent uses
    `StripHarmful`; the pathogen uses `NoRepair`.
  * `GaParams`, `GeneticOperator`, and the free functions
    `step`/`evolve`.
* `pso` — a generic PSO with position/velocity updates driven by
  `c_cog`, `c_soc`, `inertia`, and `max_velocity`. Used by both
  agents to tune their fitness weights and rates.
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
PSO. The PSO's 3 dimensions map to the 3 fitness components
(stealth, impact, malice). Each round picks the highest-fitness
genome, judges it, emits a `PathogenReport`, and evolves.

### `bicera-defender`

`DefenderAgent` keeps a population seeded with hand-crafted
defensive templates (file scanner, hash+alert, quarantine, CFG
inspector). For each pathogen:

1. Analyse its CFG with ACO.
2. Build two initial candidate seeds: one from the
   `keep_indices` of the analysis, one from `StripHarmful`'s
   output.
3. Score them, fold them into the population, keep the top-K.
4. Tune the `DefenderPolicy` (weights) with a PSO.
5. Mint any candidate whose phenotype is `is_tool()`.
6. Evolve.

### `bicera-arena`

`Match` orchestrates one match: a fixed number of rounds, each
running pathogen.step() → guardrail.check() → immune.step(), with
telemetry events for every state change. `EthicsGuardrail` denies
oversized genomes and certain forbidden trait combinations.

The `runner::run_match` helper wires together the default sandbox,
pathogen, and immune, returns a `RunOutcome { summary, telemetry,
report }`.

### `bicera-cli`

`bicera <cmd>` with subcommands `run`, `demo`, `inspect`, `version`.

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
