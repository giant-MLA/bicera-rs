# BICERA — architecture (the simple view)

This is the **structural** view of the codebase, in contrast to:

* `architecture.md` / `architecture.mmd` — the full system
  tour (12 crates, dependency edges, data flow arrows).
* `logic-flow.mmd` — the per-round control flow.

Here we lay the crates out in **role-based layers** with no
flow arrows. Each box is a crate or crate-group; the layered
shape shows *what depends on what* (compile-time), not the
*order of operations at runtime* (the per-round flow).

Chapter-2 upgrades from the previous revision are in **bold**:
CMA-ES replaces PSO as the default tuner, `bicera-datasets`
is now a first-class foundation crate (it carries the trait
embeddings), and the orchestration crates (`bicera-swarm`,
`bicera-rl`, `bicera-server`) sit on top.

Chapter-3 additions are marked **★ NEW ★**:
* `bicera-memory` gains `tier::TieredMemory` (5 tiers:
  ShortTerm → Episodic → Semantic → Restricted → Expired)
  and `heuristic::ForbiddenTagGate` (the same gate the
  guardrail uses — a single rule source across both layers).
* `bicera-core` gains `validated::ValidatedGenome` (the
  hot-path newtype; `ga::step` and `ga::evolve` re-validate
  every mutation).
* `bicera-wetware` gains `diversity::filter_by_bucket`
  (per-bucket seed cap) and `novelty::nsga2_select`
  (multi-objective Pareto-front selection).
* `bicera-auditor` and `bicera-integrity` are new safety
  crates (see "Safety" layer below).

```
┌─────────────────────────────────────────────────────────────────────┐
│  Foundation  (no BICERA-internal deps; the shared vocabulary + data) │
│                                                                     │
│   ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐  │
│   │ bicera-  │   │ bicera-      │   │ bicera-      │   │ bicera-  │  │
│   │ core     │   │ sandbox      │   │ memory       │   │ datasets │  │
│   │          │   │              │   │              │   │          │  │
│   │ Trait    │   │ Symbolic     │   │ MemoryGraph  │   │ MITRE    │  │
│   │ Genome   │   │ Sandbox      │   │ Lineage      │   │ D3FEND   │  │
│   │ Fitness  │   │ Policy       │   │ Influence    │   │ trait    │  │
│   │ IDs      │   │ Observation  │   │ Store        │   │ embedd.  │  │
│   │ ★ Valid. │   │              │   │ ★ Tiered     │   │          │  │
│   │  Genome ★│   │              │   │   Memory ★  │   │          │  │
│   │          │   │              │   │ ★ Heuristic  │   │          │  │
│   │          │   │              │   │   Gate ★    │   │          │  │
│   └──────────┘   └──────────────┘   └──────────────┘   └──────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Algorithms  (bicera-wetware — bio-inspired optimisers)              │
│                                                                     │
│   ┌────────────┐   ┌────────────────────┐   ┌────────────────────┐  │
│   │ ga         │   │ cmaes              │   │ pso (ablation)     │  │
│   │            │   │ ★ default tuner ★  │   │                    │  │
│   │ Tournament │   │                    │   │ ParticleSwarm      │  │
│   │ StripHarm. │   │ CmaEs, mean+σ+C    │   │ (c_cog,c_soc,      │  │
│   │ ★ Subst.   │   │ (rank-μ cov.       │   │  inertia)          │  │
│   │   Harmful ★│   │  update)           │   │                    │  │
│   │ ★ Valid. ★ │   │                    │   │                    │  │
│   └────────────┘   └────────────────────┘   └────────────────────┘  │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ aco + cfg  —  AntColony over CfgGraph  (the immune sniffs CFG) │ │
│   └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
│   ┌──────────────────┐   ┌──────────────────────────────────────┐  │
│   │ ★ diversity ★    │   │ ★ novelty ★                          │  │
│   │ per-bucket cap   │   │ 12-dim behavioural embedding,        │  │
│   │ (attacker+       │   │ k=15 k-nearest cosine,               │  │
│   │  defender)       │   │ NSGA-II Pareto selection             │  │
│   └──────────────────┘   └──────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Agents  (the two co-evolving populations)                           │
│                                                                     │
│   ┌──────────────────────────┐   ┌──────────────────────────────┐   │
│   │ PathogenAgent           │   │ DefenderAgent                │   │
│   │  (bicera-attacker)      │   │  (bicera-defender)           │   │
│   │                          │   │                              │   │
│   │  - population            │   │  - population                │   │
│   │  - GA evolve             │   │  - GA evolve                  │   │
│   │  - ★ CMA-ES tuner ★     │   │  - ★ CMA-ES tuner ★          │   │
│   │  - seeds: stealer,       │   │  - seeds: scanner, hasher,   │   │
│   │    ransomware, trojan,  │   │    quarantine, inspector     │   │
│   │    worm, evasive filler  │   │  - ★ Seed C: softmax over    │   │
│   │                          │   │    top-k (ε-greedy opt.) ★   │   │
│   │                          │   │  - ★ SubstituteHarmful ★     │   │
│   └──────────────────────────┘   └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Arena  (bicera-arena — the match loop + safety + tournament)        │
│                                                                     │
│   ┌─────────────┐   ┌────────────────────────┐   ┌──────────────┐    │
│   │ Match       │   │ EthicsGuardrail        │   │ Tournament   │    │
│   │             │   │                        │   │              │    │
│   │ - step() /  │   │ - max_rounds           │   │ - N matches  │    │
│   │   round     │   │ - max_genome_length    │   │   (serial or │    │
│   │ - Telemetry │   │ - ★ Arc<dyn           │   │   rayon)      │    │
│   │   + Report  │   │    ForbiddenSet> ★    │   │ - ★ serial== │    │
│   │             │   │ - failure cap          │   │   parallel    │    │
│   │             │   │                        │   │   fingerprint │    │
│   │             │   │                        │   │   CI check ★  │    │
│   └─────────────┘   └────────────────────────┘   └──────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Safety  (★ NEW ★ — proactive guard + fitness-function monitor)     │
│                                                                     │
│   ┌──────────────────────────┐   ┌──────────────────────────────┐   │
│   │ bicera-auditor           │   │ bicera-integrity             │   │
│   │  ★ NEW ★                 │   │  ★ NEW ★                     │   │
│   │                          │   │                              │   │
│   │ - structured fuzzing set │   │ - reward-hack +              │   │
│   │   (probe_set_from_seeds) │   │   entropy-collapse signals   │   │
│   │ - probe × guardrail ×    │   │ - IntegrityMonitor           │   │
│   │   sandbox → AuditReport  │   │   per-agent history          │   │
│   │ - JSON + Markdown        │   │ - flag-only default          │   │
│   │ - closed_loop opt-in     │   │ - flag_block opt-in          │   │
│   │   (--experimental-       │   │   (--experimental-           │   │
│   │    closed-loop)          │   │    closed-loop)              │   │
│   └──────────────────────────┘   └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Orchestration  (multi-agent + RL + server, all optional)           │
│                                                                     │
│   ┌──────────────────────────┐   ┌──────────────────────────────┐   │
│   │ bicera-swarm             │   │ bicera-rl                    │   │
│   │                          │   │                              │   │
│   │ - SwarmCoordinator       │   │ - PPO + ★ analytical        │   │
│   │ - ★ FitnessProport.     │   │   backprop ★ (FD as debug)  │   │
│   │   pairing ★              │   │ - ★ 17-dim bag-of-traits    │   │
│   │ - ★ federated avg        │   │   state ★                    │   │
│   │   (fitness-weighted      │   │ - DensePolicyNet +           │   │
│   │    + momentum) ★        │   │   checkpoints               │   │
│   │ - Leaderboard            │   │                              │   │
│   └──────────────────────────┘   └──────────────────────────────┘   │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ bicera-server  —  REST + WebSocket hub, telemetry, snapshots    │ │
│   │                       (consumed by the Yew SPA in `ui/`)        │ │
│   └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│  User  (the entry points)                                           │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ bicera  CLI  —  run · demo · tournament · inspect · train ·     │ │
│   │                   serve · audit · integrity · version            │ │
│   └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ ui/  (Yew + WASM SPA)  —  live training, swarm, memory viewer  │ │
│   └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

## What depends on what

```
Foundation       ←  Algorithms      ←  Agents      ←  Arena      ←  Safety
                                                                       ↑
                                                                       └── Orchestration (optional layer on top)
                                                                                          ↑
                                                                                          └── User
```

* Everything in **Foundation** can be used by every layer
  above; they're the vocabulary and the data.
* **Algorithms** depend on `bicera-core` only.
* **Agents** depend on `bicera-wetware` (algorithms) +
  `bicera-sandbox` (to judge) + `bicera-memory` (for social
  influence) + `bicera-datasets` (for trait embeddings).
* **Arena** owns one `MemoryGraph` + `InfluenceStore` shared
  by the agents it drives.
* **Safety** (Chapter 3) sits next to the arena:
  `bicera-auditor` runs structured probes through the
  guardrail + sandbox and writes reports; `bicera-integrity`
  watches the swarm's fitness signal for gaming. Both
  are flag-only by default; closed-loop behaviours
  (forbidden-set updates, memory `→ Restricted` writes,
  genome block) are opt-in via the same
  `--experimental-closed-loop` flag.
* **Orchestration** crates (`bicera-swarm`, `bicera-rl`,
  `bicera-server`) sit on top of the agents and arena; they
  don't add new domain primitives, they coordinate or train
  what's already there.
* **User** (CLI + Yew SPA) is the only outward-facing surface.

## Crate map (one-liner per crate)

| Crate | Role |
|---|---|
| `bicera-core` | Shared types — `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs, **ValidatedGenome newtype**. |
| `bicera-sandbox` | Deterministic judge. Walks a genome's traits and produces a `Phenotype` + scores. |
| `bicera-memory` | `MemoryGraph` (lineage + influence edges) + `InfluenceStore` (mass over tool sources) + **TieredMemory (5 tiers)** + **HeuristicGate**. |
| `bicera-datasets` | MITRE ATT&CK + D3FEND corpora mapped to BICERA traits; learned 4-dim trait embeddings. |
| `bicera-wetware` | `ga` (Tournament, StripHarmful, **SubstituteHarmful**, **Validator hook**), `cmaes` (**default tuner**), `pso` (kept for ablation), `aco`, `cfg`, **diversity**, **novelty / NSGA-II**. |
| `bicera-attacker` | `PathogenAgent`: population + GA + **CMA-ES tuner** + **diversity-gated seeds**. |
| `bicera-defender` | `DefenderAgent`: population + GA + **CMA-ES tuner** + **Seed C softmax** + **SubstituteHarmful** + **diversity-gated seeds**. |
| `bicera-arena` | `Match` (per-round loop), `EthicsGuardrail` (**data-driven ForbiddenSet**), **memory_gate (ForbiddenSet adapter)**, `tournament` (**serial-vs-parallel fingerprint check**). |
| `bicera-auditor` | **NEW** — `Auditor` + structured `ProbeSet` (from attacker seeds), `AuditReport` (JSON+Markdown), closed-loop opt-in. |
| `bicera-integrity` | **NEW** — `IntegrityMonitor` (reward-hack + entropy-collapse), per-agent history, flag-only by default. |
| `bicera-swarm` | `SwarmCoordinator`, `Leaderboard`, **fitness-proportionate pairing**, **federated avg with momentum**, **per-pathogen novelty archive**, **integrity monitor wiring**. |
| `bicera-rl` | PPO trainer with **analytical backprop** (FD as debug), **17-dim bag-of-traits state**, `DensePolicyNet`, checkpoints. |
| `bicera-server` | REST + WebSocket hub, telemetry, graph snapshots. |
| `bicera-cli` | `bicera <cmd>` with `run` / `demo` / `tournament` / `inspect` / `train` / `serve` / `audit` / `integrity` / `version`. |
| `ui/` | Yew + WASM SPA (consumes the server's API). |
