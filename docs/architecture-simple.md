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
│   └────────────┘   └────────────────────┘   └────────────────────┘  │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ aco + cfg  —  AntColony over CfgGraph  (the immune sniffs CFG) │ │
│   └────────────────────────────────────────────────────────────────┘ │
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
│   │ bicera  CLI  —  run · demo · tournament · inspect · version    │ │
│   └────────────────────────────────────────────────────────────────┘ │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ ui/  (Yew + WASM SPA)  —  live training, swarm, memory viewer  │ │
│   └────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

## What depends on what

```
Foundation       ←  Algorithms      ←  Agents      ←  Arena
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
* **Orchestration** crates (`bicera-swarm`, `bicera-rl`,
  `bicera-server`) sit on top of the agents and arena; they
  don't add new domain primitives, they coordinate or train
  what's already there.
* **User** (CLI + Yew SPA) is the only outward-facing surface.

## Crate map (one-liner per crate)

| Crate | Role |
|---|---|
| `bicera-core` | Shared types — `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs. |
| `bicera-sandbox` | Deterministic judge. Walks a genome's traits and produces a `Phenotype` + scores. |
| `bicera-memory` | `MemoryGraph` (lineage + influence edges) + `InfluenceStore` (mass over tool sources). |
| `bicera-datasets` | MITRE ATT&CK + D3FEND corpora mapped to BICERA traits; learned 4-dim trait embeddings. |
| `bicera-wetware` | `ga` (Tournament, StripHarmful, **SubstituteHarmful**), `cmaes` (**default tuner**), `pso` (kept for ablation), `aco`, `cfg`. |
| `bicera-attacker` | `PathogenAgent`: population + GA + **CMA-ES tuner**. |
| `bicera-defender` | `DefenderAgent`: population + GA + **CMA-ES tuner** + **Seed C softmax** + **SubstituteHarmful**. |
| `bicera-arena` | `Match` (per-round loop), `EthicsGuardrail` (**data-driven ForbiddenSet**), `tournament` (**serial-vs-parallel fingerprint check**). |
| `bicera-swarm` | `SwarmCoordinator`, `Leaderboard`, **fitness-proportionate pairing**, **federated avg with momentum**. |
| `bicera-rl` | PPO trainer with **analytical backprop** (FD as debug), **17-dim bag-of-traits state**, `DensePolicyNet`, checkpoints. |
| `bicera-server` | REST + WebSocket hub, telemetry, graph snapshots. |
| `bicera-cli` | `bicera <cmd>` with `run` / `demo` / `tournament` / `inspect` / `version`. |
| `ui/` | Yew + WASM SPA (consumes the server's API). |
