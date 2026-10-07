# BICERA — architecture (the simple view)

This is the **structural** view of the codebase, in contrast to:

* `architecture.md` / `architecture.mmd` — the full system
  tour (12 crates, dependency edges, data flow arrows).
* `logic-flow.mmd` — the per-round control flow.

> **Note on `architecture.svg`.** The rendered SVG is a snapshot
> from before the Linux-only consolidation — it still shows
> gVisor / containerd / WSL2. `architecture.mmd` is the current
> source of truth; re-render the SVG with a Mermaid renderer
> (`mmdc -i docs/architecture.mmd -o docs/architecture.svg`) if
> you need the image.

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

Chapter-4 additions are marked **▶ Chapter 4 ◀**:
* `bicera-toolgen` (real tool emission: defender
  genomes → YARA / Sigma / Sysmon / bash artifacts).
* `bicera-runtime` (real execution sandbox; trait →
  shell registry, RuntimeEmitter, one concrete
  backend: Firecracker on Linux + x86_64).
  **Linux only**: no Windows host, no WSL bridge,
  no gVisor / containerd alternative.

Chapter-5 additions are marked **✦ Chapter 5 ✦**:
* `bicera-cve-feeds` (Phase 4) — CISA KEV + NVD
  parsers, hand-curated top-table of 10
  representative CVEs, keyword-mapping fallback.
  The defender's seed population and the
  auditor's probe set consume it.
  **Chapter 6 adds**: STIX 2.x bundle
  parser (download via `ureq` + parse
  + diff), `MitreEntry` type for the
  unified ATT&CK technique shape, and
  MITRE → defender seed + auditor probe
  integration via `seed_from_mitre` /
  `Probe::from_mitre`. The static
  `bicera-datasets` ATT&CK corpus is
  now augmented (not replaced) by the
  refreshable STIX feed.
* `bicera-storage` (Meta: persistence) — Postgres
  backend (sqlx) for the memory graph, leaderboard,
  and audit log. v0.1 is opt-in write-through;
  v0.2 drops the in-memory mirror.
* The runtime backend is now real: Firecracker
  is the sole backend on Linux + x86_64 (the gVisor
  + containerd backends were removed in the
  Linux-only consolidation). The `RuntimeBackend`
  trait gains `run_plan` (one boot, N commands)
  for Phase 3.6.
* `bicera-sandbox` gains a hand-rolled MLP in
  `src/ml.rs` (Phase 2). `MlScoringSandbox`
  wraps `SymbolicSandbox`; on a missing /
  failed model it transparently falls back.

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
│   │ - runtime: RuntimeConfig │   │                              │   │
│   │ - ★ run_plan wiring ★    │   │                              │   │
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
│  ✦ Chapter 5 — Data ✦ (real-world inputs + durability)             │
│                                                                     │
│   ┌──────────────────────────┐   ┌──────────────────────────────┐   │
│   │ ✦ bicera-cve-feeds ✦      │   │ ✦ bicera-storage ✦           │   │
│   │                          │   │                              │   │
│   │ ✦ Phase 4 ✦               │   │ ✦ Meta: persistence ✦        │   │
│   │ - KEV + NVD parsers      │   │ - sqlx::PgPool (max 8 conns) │   │
│   │ - top-table (10 CVEs     │   │ - 4 tables, 6 indexes         │   │
│   │   in v0.1; 200 in v0.2)  │   │   (memory_nodes, _edges,      │   │
│   │ - keyword mapping        │   │    leaderboard_entries,       │   │
│   │   (v0.1; fuzzy v0.2)     │   │    audit_log)                 │   │
│   │ - idempotent refresh     │   │ - 3 backends (write-through;  │   │
│   │ - seed_from_cve /        │   │   in-memory mirror is v0.1   │   │
│   │   probe_set_from_cves    │   │   default; v0.2 drops it)     │   │
│   └──────────────────────────┘   └──────────────────────────────┘   │
│                                                                     │
│   Both ship opt-in via the CLI:                                     │
│   ✦ `bicera cve-feeds {list,stats,refresh}` ✦                       │
│   ✦ `bicera storage {init,migrate,stats}` ✦                         │
└─────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│  User  (the entry points)                                           │
│                                                                     │
│   ┌────────────────────────────────────────────────────────────────┐ │
│   │ bicera  CLI  —  run · demo · tournament · inspect · train ·     │ │
│   │                   serve · audit · integrity · tools · runtime ·  │ │
│   │                   ✦ cve-feeds · storage ✦ · version              │ │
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
                                                                                          ├── Data (Chapter 5)
                                                                                          │
                                                                                          └── User
```

* Everything in **Foundation** can be used by every layer
  above; they're the vocabulary and the data.
* **Algorithms** depend on `bicera-core` only.
* **Agents** depend on `bicera-wetware` (algorithms) +
  `bicera-sandbox` (to judge) + `bicera-memory` (for social
  influence) + `bicera-datasets` (for trait embeddings).
  In Chapter 5, the **defender** also depends on
  `bicera-cve-feeds` (the seed population is augmented with
  real-CVE genomes).
* **Arena** owns one `MemoryGraph` + `InfluenceStore` shared
  by the agents it drives.
* **Safety** (Chapter 3) sits next to the arena:
  `bicera-auditor` runs structured probes through the
  guardrail + sandbox and writes reports; `bicera-integrity`
  watches the swarm's fitness signal for gaming. Both
  are flag-only by default; closed-loop behaviours
  (forbidden-set updates, memory `→ Restricted` writes,
  genome block) are opt-in via the same
  `--experimental-closed-loop` flag. In Chapter 5,
  `bicera-auditor` also depends on `bicera-cve-feeds`
  (the probe set is augmented with real-CVE probes).
* **Orchestration** crates (`bicera-swarm`, `bicera-rl`,
  `bicera-server`) sit on top of the agents and arena; they
  don't add new domain primitives, they coordinate or train
  what's already there.
* **Data** (Chapter 5) is the side layer that brings
  real-world inputs and durability:
  `bicera-cve-feeds` is consumed by the defender
  (`seed_from_cve`) and the auditor
  (`probe_set_from_cves`); `bicera-storage` is consumed by
  the swarm coordinator (write-through on memory + audit
  + leaderboard), the runtime (v0.2), and the server
  (v0.2). Both are opt-in via the CLI in v0.1.
* **User** (CLI + Yew SPA) is the only outward-facing surface.

## Crate map (one-liner per crate)

| Crate | Role |
|---|---|
| `bicera-core` | Shared types — `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs, `ValidatedGenome` newtype. |
| `bicera-sandbox` | Deterministic judge. Walks a genome's traits and produces a `Phenotype` + scores. **+ hand-rolled MLP (Phase 2)** for learned scoring. **+ `calibration::IsotonicCalibrator` (Chapter 5)** — PAVA isotonic regression on a held-out validation set; the wrapper applies it to the `impact` axis. **+ `tag_metrics::per_tag_metrics(...)` (Chapter 5)** — per-`BehaviourTag` precision / recall / F1. |
| `bicera-memory` | `MemoryGraph` (lineage + influence edges) + `InfluenceStore` (mass over tool sources) + `TieredMemory` (5 tiers) + `HeuristicGate`. |
| `bicera-datasets` | MITRE ATT&CK + D3FEND corpora mapped to BICERA traits; learned 4-dim trait embeddings. |
| `bicera-wetware` | `ga` (Tournament, StripHarmful, SubstituteHarmful, Validator hook), `cmaes` (default tuner), `pso` (kept for ablation), `aco`, `cfg`, `diversity`, `novelty / NSGA-II`. |
| `bicera-attacker` | `PathogenAgent`: population + GA + CMA-ES tuner + diversity-gated seeds. |
| `bicera-defender` | `DefenderAgent`: population + GA + CMA-ES tuner + Seed C softmax + SubstituteHarmful + diversity-gated seeds + **seed_from_cve (Chapter 5)**. |
| `bicera-arena` | `Match` (per-round loop), `EthicsGuardrail` (data-driven ForbiddenSet), `memory_gate` (ForbiddenSet adapter), `tournament` (serial-vs-parallel fingerprint check). |
| `bicera-auditor` | `Auditor` + structured `ProbeSet` (from attacker seeds), `AuditReport` (JSON+Markdown), closed-loop opt-in + **probe_set_from_cves (Chapter 5)**. |
| `bicera-integrity` | `IntegrityMonitor` (reward-hack + entropy-collapse + **runtime_outcome post-hoc, Chapter 5**), per-agent history, flag-only by default. |
| `bicera-toolgen` | **▶ Chapter 4 ◀** — `classify::is_defensive` gate + `ToolTemplate` (YARA / Sigma / Sysmon / bash) + `ToolEmitter` + `Manifest`. |
| `bicera-runtime` | **▶ Chapter 4 ◀** — `RuntimeConfig` + safety floor + `shell::is_safe_to_run` + `RuntimeEmitter` + **`FirecrackerBackend` (sole backend on Linux + x86_64; 9p IPC, `run_plan`)**. gVisor, containerd, and the Windows WSL bridge were removed in the Linux-only consolidation. |
| `bicera-cve-feeds` | **✦ Chapter 5 ✦** — CISA KEV + NVD parsers, hand-curated top-table (10 CVEs in v0.1; 200 in v0.2), keyword mapping, idempotent refresh. |
| `bicera-storage` | **✦ Chapter 5 ✦** — sqlx-based Postgres backend. 4 tables (memory_nodes, memory_edges, leaderboard_entries, audit_log) + 6 indexes + 3 write-through backends. v0.1 opt-in; v0.2 drops the in-memory mirror. |
| `bicera-swarm` | `SwarmCoordinator`, `Leaderboard`, fitness-proportionate pairing, federated avg with momentum, per-pathogen novelty archive, integrity monitor wiring, **runtime: RuntimeConfig + run_plan dispatch (Chapter 5)**. |
| `bicera-rl` | PPO trainer with analytical backprop (FD as debug), 17-dim bag-of-traits state, `DensePolicyNet`, checkpoints. |
| `bicera-server` | REST + WebSocket hub, telemetry, graph snapshots, `/api/runtime/status`. |
| `bicera-cli` | `bicera <cmd>` with `run` / `demo` / `tournament` / `inspect` / `train` / `serve` / `audit` / `integrity` / `tools` / `runtime` / **✦ `cve-feeds` / `storage` ✦** / `version`. |
| `ui/` | Yew + WASM SPA (consumes the server's API). |
