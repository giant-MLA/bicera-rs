# BICERA — Bio-Digital Co-Evolutionary Repurposing Architecture

> A research/simulation framework where many **pathogens** and many
> **immune agents** co-evolve over a symbolic intermediate
> representation, with optional reinforcement-learning training and a
> web UI for live inspection. No agent ever sees a real host; all
> "code" is abstract trait data scored by a deterministic sandbox.

[![Rust](https://img.shields.io/badge/Rust-stable-orange.svg)](https://www.rust-lang.org/)

---

## What this is

BICERA is a closed-loop simulation that mirrors the **Red Queen
hypothesis** from evolutionary biology: predator and prey must both
keep adapting just to stay in the same place. We instantiate this idea
in software:

* **Pathogens** generate genomes of abstract traits that look
  offensive (e.g. "scan files, persist, exfiltrate") and are
  rewarded for stealth and impact.
* An **immune** agent analyses each pathogen, strips the harmful
  traits, recombines the rest with a genetic algorithm, and emits
  benign **tools**.
* A **sandbox** (deterministic, no I/O) judges every genome and
  produces a structured **phenotype** with `benignity`, `impact`,
  `utility`, and `stealth` scores.
* A **memory graph** records lineage, similarity, and "social
  influence" so successful strategies pull future policies in their
  direction.
* A small set of **ethics guardrails** block any genome that crosses
  a configurable safety boundary.
* A **swarm** of N pathogens and M defenders competes each round
  through the shared memory, with periodic **federated averaging**
  of policies.
* An optional **RL trainer** learns base policies for both sides
  from bundled **MITRE ATT&CK + D3FEND** fingerprints.
* An optional **web UI** (Yew SPA) drives training, watches live
  swarm runs, and inspects the memory graph.

The output of a long run is a *repertoire* of derived tools with
documented provenance, and a population of co-evolved attacker /
defender policies.

## System overview

```
                 ┌───────────────────────────────┐
                 │  ui/  (Yew + WASM)            │  Browser SPA
                 │  - Training dashboard         │
                 │  - Live match viewer          │
                 │  - Memory graph inspector     │
                 │    (fingerprint + FR layout)  │
                 │  - Tournament leaderboard     │
                 │  - Saved-model list           │
                 └─────────────┬─────────────────┘
                               │ WebSocket (events)
                               │ REST   (start/stop/configure)
                 ┌─────────────▼─────────────────┐
                 │  bicera-server (Axum)         │  Single binary,
                 │  - REST API                   │  serves UI bundle
                 │  - WS event hub               │  + drives training
                 │  - Session / job manager      │  + matches.
                 │    (/api/swarm/:id/           │
                 │     leaderboard, /graph)      │
                 └─────────────┬─────────────────┘
                               │
       ┌────────────┬──────────┼──────────┬────────────┐
       ▼            ▼          ▼          ▼            ▼
  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
  │ arena  │  │ swarm  │  │  rl    │  │datasets│  │ memory │
  │        │  │        │  │(PPO)   │  │ATT&CK, │  │graph,  │
  │Match,  │  │coordi- │  │Env,    │  │D3FEND, │  │influ-  │
  │Tourney │  │nator,  │  │PPO,    │  │fingers │  │ence    │
  │        │  │N×M     │  │policy  │  │prints  │  │        │
  │        │  │rounds  │  │net,    │  │        │  │        │
  │        │  │        │  │replay  │  │        │  │        │
  └────────┘  └────────┘  └────────┘  └────────┘  └────────┘
```

## Crate map

| Crate | Purpose |
|---|---|
| `bicera-core` | Shared types: `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs, telemetry, **ValidatedGenome newtype** |
| `bicera-sandbox` | Deterministic symbolic sandbox + scoring policy + combination rules |
| `bicera-memory` | Long-term memory graph (lineage, similarity, social influence), **5-tier governance**, **HeuristicGate** |
| `bicera-wetware` | GA (selection/crossover/mutation/repair, **validator-aware**), ACO, PSO, **CMA-ES**, **diversity**, **novelty / NSGA-II** |
| `bicera-attacker` | `PathogenAgent` — RL-style policy over symbolic traits, **CMA-ES**-tuned, **diversity-gated seeds** |
| `bicera-defender` | `DefenderAgent` — CFG analysis + GA-driven repurposing, **diversity-gated seeds** |
| `bicera-arena` | `Match`, ethics guardrail, telemetry, summary report, tournament runner, **ForbiddenSet adapter** |
| `bicera-auditor` | **NEW** — structured fuzzing set (third population), JSON+Markdown audit reports, closed-loop opt-in |
| `bicera-integrity` | **NEW** — tournament integrity monitor (reward-hack + entropy-collapse canary), flag-only by default |
| `bicera-toolgen` | **NEW** — real tool emission: defender genomes → YARA / Sigma / Sysmon / bash artifacts |
| `bicera-runtime` | **NEW (Phase 3.7 done)** — gVisor / Firecracker / containerd execution sandbox: config, threat model, **`is_safe_to_run` gate`, **trait → shell registry**, `RuntimeEmitter`, **concrete backends** (`GvisorBackend` spawns `runsc run --bundle` with the BICERA rootfs and an OCI `config.json`; `FirecrackerBackend` boots a microVM on Linux + x86_64 with API-socket protocol, 9p IPC, SHA-256-verified assets, audit log, `run_plan` for one-boot N-commands; `ContainerdBackend` runs `ctr run --rm` with a vanilla Alpine image, OCI bundle from `tools/make-oci.sh`), **`detect_backend()`**, **`WslBridge` on Windows** |
| `bicera-datasets` | Bundled MITRE ATT&CK + D3FEND technique fingerprints |
| `bicera-rl` | PPO trainer, envs, policy net, checkpoint save/load |
| `bicera-swarm` | N×M coordinator, federated averaging, leaderboard, **per-pathogen novelty**, **integrity wiring**, **`runtime: RuntimeConfig`** |
| `bicera-server` | Axum REST + WebSocket backend for the web UI, **`/api/runtime/status`** |
| `bicera-cli` | `bicera` binary — `run`, `tournament`, `train`, `serve`, `demo`, `inspect`, `audit`, `integrity`, `tools`, **`runtime {config,check,emit,run}`** |
| `ui/` | Yew SPA: dashboard, swarm viewer, memory inspector (fingerprint + force-directed graph), live leaderboard, model list |

## Project status (Chapter 3)

* ✅ **ValidatedGenome** newtype — every hot-path genome is
  validator-approved; GA re-validates each mutation.
* ✅ **Diversity** enforcement at seeding — per-bucket cap on
  attacker and defender seed populations.
* ✅ **Auditor** population — structured fuzzing set, JSON +
  Markdown audit reports, `bicera audit` CLI.
* ✅ **Novelty search** + **NSGA-II** selection — per-pathogen
  behavioural embedding archive; multi-objective Pareto front
  exposed via `Leaderboard::top_pathogen_nsga2(k)`.
* ✅ **Memory tiering** — `ShortTerm` → `Episodic` → `Semantic`
  → `Restricted` → `Expired` with heuristic-gated + sampled-
  human promotion review.
* ✅ **Integrity monitor** — `bicera-integrity` crate with
  reward-hack + entropy-collapse canary; `bicera integrity`
  CLI; flag-only by default.

## Project status (Chapter 4 — "making the system real")

Four-phase plan, documented in
[`docs/runtime-sandbox.md`](docs/runtime-sandbox.md) and
[`SAFETY.md`](SAFETY.md):

* ✅ **Phase 1 — Real tool emission.** `bicera-toolgen`
  crate; defender emits YARA / Sigma / Sysmon / bash
  artifacts from its evolved genomes. The
  `classify::is_defensive` gate refuses genomes
  carrying the offensive tags. `bicera tools
  --in-path <file> --out-dir <dir>` CLI; 159 defender
  tools in a 15-round run rendered to 607 valid
  artifacts in the smoke test.
* ⏳ **Phase 2 — Real ML scoring.** Replace the
  hand-crafted `CombinationRules` with learned
  models. *Landed in this commit:* a hand-rolled
  MLP in `bicera-sandbox/src/ml.rs` learns the
  symbolic-sandbox oracle from synthetic data;
  `bicera sandbox train-ml` is the CLI entry
  point; `MlScoringSandbox` falls back to the
  hand-written rules on any failure.
* 🟡 **Phase 3 — Real execution sandbox (in
  progress).** `bicera-runtime` ships the trait → shell
  registry, the `RuntimeEmitter` that turns a clean
  genome into a staging directory of audited `*.sh`
  scripts plus a `manifest.json`, three concrete
  backends (`GvisorBackend` with real `runsc` PATH
  probing, `FirecrackerBackend` and `ContainerdBackend`
  as probe-only stubs), and the host-side wiring
  (`SwarmConfig::runtime`, `bicera runtime
  {config,check,emit,run}` CLI subcommands,
  `GET /api/runtime/status`). The
  `is_safe_to_run` gate refuses genomes carrying any
  of the seven offensive `BehaviourTag`s. Safety
  floor still enforced via
  `RuntimeConfig::meets_safety_floor`.
  **Phase 3.3 done.** `FirecrackerBackend::run()`
  actually boots a microVM on Linux + x86_64 (full
  API-socket protocol hand-rolled over
  `std::os::unix::net::UnixStream`; 9p share for
  host↔guest IPC; SHA-256-verified kernel + rootfs
  assets; `RunGuard` `Drop` for cleanup; JSON audit
  log entry per run). On Windows, `WslBridge`
  (`#[cfg(target_os = "windows")]`) takes the place
  of `FirecrackerBackend` and spawns `wsl.exe --
  bash -lc "..."` to host the actual VM. The project
  should live in the WSL2 VFS (`~/projects/bicera-rs`),
  not on DrvFs. The maintainer-side rootfs prep
  is `crates/bicera-runtime/tools/build-rootfs.sh`.
  **Phase 3.6 done.** The `RuntimeBackend` trait
  gained a `run_plan` method (one VM boot, N
  commands). `FirecrackerBackend::run_plan` is the
  v0.2 fast path; the default impl iterates
  `run × N` for backends that haven't shipped
  `run_plan` yet. `SwarmCoordinator::step` calls
  `backend.run_plan` per defender tool after the
  symbolic verdict; runtime errors fall back to the
  symbolic verdict. The audit log gets a
  per-`Command` `RunAuditEntry` with `genome_id`
  populated from the plan. The integrity monitor's
  new `runtime_outcome` signal is computed post-hoc
  via `bicera integrity replay <dir>`.
  **Phase 3.4 done.** `ContainerdBackend::run()`
  uses the `ctr` CLI shim (`ctr run --rm`) with a
  vanilla Alpine image; `tools/make-oci.sh` packs
  the BICERA-built ext4 into an OCI bundle for
  air-gapped dev hosts. v0.1 is one container per
  `Command`; v0.2 will use the CRI gRPC API for
  one-sandbox-many-commands.
  **Phase 3.7 done.** `GvisorBackend::run()` spawns
  `runsc run --bundle <dir> <id>` with the BICERA
  rootfs (the same ext4 as Firecracker) and a
  programmatically-generated OCI `config.json`.
  v0.1 is one container per `Command`; v0.2 will
  use `runsc exec` for the one-sandbox-many-
  commands fast path. The next per the reordered
  roadmap is Phase 2 (ML scoring).
* ✅ **Phase 4 done.** `bicera-cve-feeds` crate ships
  CISA KEV + NVD per-CVE parsers, a hand-curated
  top-table of 10 representative CVEs (EternalBlue,
  Log4Shell, BlueKeep, ProxyLogon, Spring4Shell,
  PrintNightmare, Heartbleed, SMBGhost, etc.),
  a keyword-mapping fallback for *new* CVEs, an
  idempotent refresh layer, and the consumer paths:
  `bicera-defender::seed_from_cve` and
  `bicera-auditor::probe_set_from_cves`. CLI:
  `bicera cve-feeds {list,stats,refresh}`. Refresh
  tooling: `crates/bicera-cve-feeds/tools/refresh.sh`.
  See `docs/next-phase-roadmap.md` "Phase 4" for the
  design record.

## Quick start

```bash
# Run the demo (12 rounds, deterministic).
cargo run -p bicera-cli -- demo

# Run a custom match.
cargo run -p bicera-cli -- run --seed 42 --rounds 25

# Run a tournament of N matches and emit a leaderboard + CSV.
cargo run -p bicera-cli -- tournament --matches 8 --rounds 25 \
    --out-json leaderboard.json --out-csv results.csv

# Train an attacker policy headlessly.
cargo run -p bicera-cli -- train --role attacker --episodes 32 --out-dir models

# Serve the web UI + REST/WS API on :8080.
cargo run -p bicera-server --bin bicera-server -- --bind 0.0.0.0:8080 --model-dir models
# Or, equivalently:
cargo run -p bicera-cli -- serve --bind 0.0.0.0:8080 --model-dir models

# Inspect the runtime sandbox config + auto-detect a backend.
cargo run -p bicera-cli -- runtime config
cargo run -p bicera-cli -- runtime check
# Render a genome to a directory of audited shell scripts
# (the `is_safe_to_run` gate refuses genomes carrying any
# of the seven offensive `BehaviourTag`s).
cargo run -p bicera-cli -- runtime emit --in-path <genome.json> --out-dir <dir>
# Hit the server's runtime endpoint from the same config.
curl http://localhost:8080/api/runtime/status

# Inspect the bundled CVE top-table (10 representative CVEs
# in v0.1; the v0.2 plan target is 200).
cargo run -p bicera-cli -- cve-feeds stats
cargo run -p bicera-cli -- cve-feeds list --min-cvss 9.0
# Refresh the CISA KEV corpus end-to-end. The HTTP fetch
# lives in `tools/refresh.sh`; the CLI is the
# parser/translator.
./crates/bicera-cve-feeds/tools/refresh.sh

# Postgres persistence (Meta: persistence). The env
# var is the connection URL; the CLI is offline-by-
# default so there's no implicit connect.
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage init
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage migrate \
        --input /tmp/leaderboard.json
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage stats
# See `docs/persistence.md` for the full operator guide.
```

### Examples

```bash
cargo run --example basic_match
cargo run --example coevolution_trend
cargo run --example tool_repertoire
cargo run --example tournament_smoke
```

## Architecture

```
                ┌─────────────────────────────────────┐
                │            ARENA  (match loop)      │
                │                                     │
   Pathogen ───►│   Genome ──► Sandbox ──► Phenotype  │──► Telemetry
   (attacker)   │                                     │
                │   Genome ──► Analyzer ──► Stripped  │──► Tool
   Immune   ───►│   Genome ──► GA repair/recombine   │
   (defender)   │                                     │
                │   Memory graph (lineage, influence)│
                └─────────────────────────────────────┘
                              │
                              ▼
                ┌─────────────────────────────────────┐
                │   Wetware (GA, ACO, PSO, CFG)       │
                └─────────────────────────────────────┘
```

A round of the match is:

1. The pathogen submits a `Genome` — an ordered list of symbolic
   `Trait`s.
2. The sandbox judges it into a `Phenotype` with `Scores`.
3. The immune agent analyses the same genome (ACO over its CFG),
   strips harmful traits, recombines the rest with a GA, and emits
   zero or more `Tool`s whose phenotype is benign.
4. Both agents update their policies: the pathogen uses
   `PathogenFitness`, the immune uses `DefenderFitness`.
5. The memory graph records lineage + similarity + repurposed
   edges. The arena appends a telemetry event.
6. The pathogen queries `memory.most_similar` for its next
   generation's seed (social influence). The immune queries
   `influence.top_sources_for_role(Immune, 3)` for its next seed.

## Why symbolic?

The framework's safety boundary is the `Trait` enum. The variants are
deliberately narrow and abstract: 15 variants from `ScanFile` to
`LogAlert`, all abstract operations. None of them compile to machine
code, shell commands, or network traffic. The sandbox interprets them
by *lookup* and produces scores from a configurable policy. This is
the same shape that any off-the-shelf security tool already operates
on, so the research is realistic without producing a deployable
payload.

## RL training

`bicera-rl` ships a from-scratch PPO trainer (clipped surrogate,
GAE, value loss, entropy bonus) over a tiny MLP. The trainer is
intentionally pure-Rust — Burn 0.13 had a `bincode` compatibility
break at the time of writing, so we kept the prototype
self-contained. The `PolicyNet` trait is shaped to match Burn's
`Module` so a future swap is one file. See `docs/training.md`.

The trainer learns to build *attacker* and *defender* genomes one
trait at a time, with reward = the corresponding `PathogenFitness`
or `DefenderFitness`. Checkpoints are saved as JSON to `models/`.

## Swarm

`bicera-swarm` runs N pathogens × M defenders each round, sharing
a `MemoryGraph` and an `InfluenceStore`. Pairings are round-robin
by default; `PairingMode::BestVsBest` runs a "king of the hill"
tournament. Every `aggregation_interval` rounds, the coordinator
broadcasts the federated average of all policies back to the swarm.
See `docs/swarm.md`.

## Web UI

The Yew SPA at `ui/` is built with `trunk`. The Axum server in
`bicera-server` serves the bundle from `ui/dist/` if present, and
exposes a REST + WebSocket API for live event streaming.

The SPA has five views, each in its own file under `ui/src/views/`:

* **Dashboard** — start a training job, watch the live loss / return
  curve.
* **Swarm / Match** — start a swarm run, watch the per-round verdicts.
* **Memory** — shows the latest `MemoryFingerprint` *and* a
  force-directed SVG render of the full `MemoryGraph` (Fruchterman-
  Reingold simplified, 200 iterations, no extra crate).
* **Leaderboard** — sortable table of per-agent stats, live-updated
  from `LeaderboardUpdate` events.
* **Models** — list saved checkpoints.

The server's REST surface includes the swarm read-back endpoints the
graph + leaderboard views consume:

```bash
# Latest per-agent entries for a swarm run.
curl http://localhost:8080/api/swarm/<job_id>/leaderboard
# Full graph snapshot (nodes + edges) for the force-directed render.
curl http://localhost:8080/api/swarm/<job_id>/graph
```

See `docs/web-ui.md` for the full event protocol and file tree.

## Tests

```bash
cargo test --workspace
```

**385 unit + integration tests** (on the WSL/Linux build;
**101** on the Windows build, where the `firecracker` and
`wsl_bridge` modules are `#[cfg]`-gated) covering the core
types (`ValidatedGenome`), the GA, the sandbox scoring, the
agents, the arena (with the new memory-gate adapter), the
auditor, the tiered memory + heuristic gate, the integrity
monitor (signals + monitor + policy entropy), the **real tool
emission (YARA, Sigma, Sysmon, bash)**, the **runtime sandbox
config + threat model + trait→shell registry + emitter +
concrete backends + host-side wiring + WSL2 bridge +
firecracker microVM execution** (Phase 3.2 + 3.3), the datasets,
the PPO trainer, the swarm coordinator (with novelty +
integrity + `SwarmConfig::runtime` wiring), the Axum server
(in-process, including `/api/runtime/status`), the CLI
(including the `runtime {config,check,emit,run}`
subcommands), and JSON serialisation. The `ui/` crate is
tested separately with `cargo check --target
wasm32-unknown-unknown` (no tests of its own; the SPA is
hand-validated).

## Safety boundary

BICERA is a research framework for the **co-evolution** of
attack and defence policies. The full safety posture
lives in [`SAFETY.md`](SAFETY.md); the short version:

* **No network-reachable attack code.** A trait that
  would dial out to a remote host is refused by the
  toolgen gate and the execution sandbox.
* **No working exploit code.** The detection rules
  the system emits *fire on* exploits; the system
  does not generate them.
* **No bypass of security controls on systems you
  don't own.** The execution sandbox runs against a
  test target the operator provides.
* **No privileged operations.** No `setuid`, no
  `CAP_*`, no raw sockets.

The system is moving through a four-phase plan that
lifts the *output* layer from symbolic to real
(detailed in `docs/runtime-sandbox.md`):

1. **Real tool emission** — the defender emits
   YARA / Sigma / Sysmon / bash artifacts from its
   evolved genomes. The `bicera-toolgen` crate
   enforces the defensive gate
   (`classify::is_defensive` refuses genomes
   carrying `Exfiltration`, `Impact`,
   `Persistence`, `PrivilegeEscalation`,
   `LateralMovement`, `CommandAndControl`, or
   `DefensiveEvasion`).
2. **Real ML scoring** — the hand-crafted
   scoring policy + combination rules are replaced
   with learned models. v2 work.
3. **Real execution sandbox** — gVisor / Firecracker
   with mandatory `no-network` / `no-persistence` /
   `no-privileged` / `CPU+mem+wall caps` / `audit
   log`. Phase 3 design doc in
   `docs/runtime-sandbox.md`.
4. **Real CVE / MITRE / ATT&CK feeds** — the
   vocabulary becomes real; the judgement stays
   symbolic.

The auditor's closed-loop mode (forbidden-set
updates, memory Restricted promotions) and the
integrity monitor's `flag_block` mode both remain
gated behind the `--experimental-closed-loop` flag.
The default is off.

## Honest scope notes

What this build is *not*:

* **Authenticated** — the server has no auth. Add OAuth2 at the
  reverse proxy.
* **Persistent (partial)** — v0.1 ships an
  opt-in Postgres backend (`bicera-storage`
  crate; CLI: `bicera storage
  {init,migrate,stats}`) for the memory
  graph, leaderboard, and audit log. v0.1 is
  a write-through shadow; v0.2 drops the
  in-memory mirror. See `docs/persistence.md`
  and `docs/plan-persistence.md`.
* **Distributed** — training and swarm runs are in a single
  process. Use a real queue + worker pool.
* **GPU-backed** — the trainer is CPU. Swap in a Burn/CUDA
  backend when the network allows.
* **TLS** — terminate at a reverse proxy.

The plan file at `docs/` and the plan snapshot list the
production-grade gaps in more detail.

## License

MIT OR Apache-2.0.
