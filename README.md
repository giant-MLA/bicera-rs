# BICERA — Bio-Digital Co-Evolutionary Repurposing Architecture

> A research framework where many **pathogens** and many **immune
> agents** co-evolve over a shared **memory graph**, with optional
> reinforcement-learning training, a real (sandboxed) execution
> backend, ML-scored sandboxes with isotonic calibration + drift
> monitoring, live MITRE ATT&CK (STIX 2.x) + CISA KEV / NVD
> ingestion, and a Yew WASM web UI for live inspection. The
> "code" is abstract trait data scored by a deterministic
> sandbox, but the *output* layer lifts to real YARA / Sigma /
> Sysmon / bash artefacts, real Firecracker execution
> (the sole runtime), and real-world CVE / ATT&CK fingerprints.

[![Rust](https://img.shields.io/badge/Rust-stable-orange.svg)](https://www.rust-lang.org/)

---

## What this is

BICERA is a closed-loop simulation that mirrors the **Red Queen
hypothesis** from evolutionary biology: predator and prey must both
keep adapting just to stay in the same place. We instantiate this
idea in software:

* **Pathogens** generate genomes of abstract traits that look
  offensive (e.g. "scan files, persist, exfiltrate") and are
  rewarded for stealth and impact.
* An **immune** agent analyses each pathogen, strips the harmful
  traits, recombines the rest with a genetic algorithm, and emits
  benign **tools**.
* A **sandbox** (deterministic, no I/O) judges every genome and
  produces a structured **phenotype** with `benignity`, `impact`,
  `utility`, and `stealth` scores. The default sandbox is
  hand-written rules; `MlScoringSandbox` swaps in a learned MLP
  with an optional **isotonic calibrator** that turns raw model
  scores into confidence buckets (`High` / `Borderline` / `Low`).
* A **memory graph** records lineage, similarity, and "social
  influence" so successful strategies pull future policies in their
  direction. Five-tier governance (`ShortTerm` → `Episodic` →
  `Semantic` → `Restricted` → `Expired`) gates promotions through
  a `HeuristicGate` and a sampled-human review.
* A small set of **ethics guardrails** block any genome that
  crosses a configurable safety boundary.
* A **swarm** of N pathogens and M defenders competes each round
  through the shared memory, with periodic **federated averaging**
  of policies and a per-pathogen NSGA-II Pareto front exposed
  via `GET /api/swarm/:id/pareto?k=N`.
* A **runtime sandbox** (`bicera-runtime`, Linux + x86_64 only)
  turns clean defender genomes into audited shell scripts and runs
  them under Firecracker (microVM, 9p IPC, SHA-256-verified assets)
  — the **sole backend**. gVisor, containerd, and the Windows WSL2
  bridge were removed in the Linux-only consolidation.
  CPU / mem / wall-clock caps, `no-network`, no-`setuid`,
  mandatory audit log, and an `is_safe_to_run` gate that refuses
  genomes carrying any of seven offensive `BehaviourTag`s.
* An optional **ML scoring** path (`bicera-sandbox::ml`) learns
  the symbolic-sandbox oracle from synthetic data; the
  `MlScoringSandbox` falls back to the hand-written rules on any
  failure. **Isotonic calibration** (`IsotonicCalibrator`,
  PAVA, ECE, MACE) can be applied to the `impact` axis; the
  auditor buckets Critical findings by `High` / `Borderline` /
  `Low` confidence.
* A **drift monitor** (`bicera-integrity`) tracks reward-hack
  + entropy-collapse canaries, **runtime-outcome** agreement
  with the symbolic verdict (post-hoc), and **model-drift**
  score from validation residuals. The first two fire live;
  model-drift is a forensic check that contributes to
  `is_flagged` via the combined-threshold `max` but does not
  fire `both_signals_fire` (it is post-hoc).
* An **integrity monitor** (`bicera-integrity`) is the tournament-
  level fraud detector; the **auditor** (`bicera-auditor`) is the
  per-finding severity classifier with structured JSON + Markdown
  reports, optionally with the calibrator-driven confidence
  buckets.
* Optional **CVE + MITRE feeds** (`bicera-cve-feeds`) ingest
  CISA KEV + NVD for the per-CVE seeds, and the MITRE ATT&CK
  STIX 2.x bundle for per-technique seeds + audit probes.
  CLI: `bicera cve-feeds {list,stats,refresh,mitre {refresh,diff}}`.
* Optional **Postgres persistence** (`bicera-storage`,
  opt-in via `--storage-url` / `BICERA_STORAGE_URL`) for the
  memory graph, the per-agent leaderboard, and the audit log.
  CLI: `bicera storage {init,migrate,stats,diff}`.
* An optional **web UI** (Yew SPA at `ui/`) drives training,
  watches live swarm runs (loss / round / leaderboard / Pareto),
  inspects the memory graph (fingerprint + force-directed SVG),
  and lists saved checkpoints.

The output of a long run is a *repertoire* of derived tools with
documented provenance, a population of co-evolved attacker /
defender policies, and (when the runtime is wired up) a
per-command audit trail from the real sandbox.

## System overview

```
                  ┌───────────────────────────────┐
                  │  ui/  (Yew + WASM)            │  Browser SPA
                  │  - Training dashboard         │
                  │  - Live swarm + leaderboard   │
                  │  - Pareto-front view          │
                  │  - Memory graph inspector     │
                  │    (fingerprint + FR layout)  │
                  │  - Saved-model list           │
                  │  - Runtime status panel       │
                  └─────────────┬─────────────────┘
                                │ WebSocket (events)
                                │ REST   (start/stop/read)
                  ┌─────────────▼─────────────────┐
                  │  bicera-server (Axum)         │  Single binary,
                  │  - REST + WS event hub        │  serves UI bundle
                  │  - /api/swarm/:id/            │  + drives jobs
                  │     leaderboard,pareto,graph  │
                  │  - /api/runtime/status        │
                  │  - Postgres shadow (opt-in)   │
                  └─────────────┬─────────────────┘
                                │
        ┌────────────┬──────────┼──────────┬────────────┐
        ▼            ▼          ▼          ▼            ▼
   ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐
   │ arena  │  │ swarm  │  │  rl    │  │cve-feeds│ │ runtime│
   │        │  │        │  │(PPO)   │  │KEV,NVD, │ │FC only │
   │Match,  │  │coordi- │  │Env,    │  │STIX 2.x│ │microVM │
   │Tourney │  │nator,  │  │PPO,    │  │→seeds+ │ │Linux + │
   │        │  │N×M     │  │policy  │  │probes  │ │x86_64  │
   │        │  │rounds  │  │net,    │  │        │ │        │
   │        │  │        │  │replay  │  │        │ │        │
   └────────┘  └────────┘  └────────┘  └────────┘  └────────┘
        │
        ├─ sandbox  (symbolic rules + ML+isotonic)
        ├─ auditor   (findings, confidence buckets)
        ├─ integrity (reward-hack, entropy, runtime, drift)
        └─ toolgen   (YARA / Sigma / Sysmon / bash emission)
```

## Crate map (17 crates)

| Crate | Purpose |
|---|---|
| `bicera-core` | Shared types: `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs, telemetry, `ValidatedGenome` newtype |
| `bicera-sandbox` | Deterministic symbolic sandbox + scoring policy + combination rules; **ML scoring (`bicera-sandbox::ml`)**; **`MlScoringSandbox` with optional `IsotonicCalibrator`** (PAVA, MACE, ECE); `per_tag_metrics` |
| `bicera-memory` | Long-term memory graph (lineage, similarity, social influence), 5-tier governance, `HeuristicGate` |
| `bicera-wetware` | GA (selection/crossover/mutation/repair, validator-aware), ACO, PSO, CMA-ES, diversity, novelty / NSGA-II |
| `bicera-attacker` | `PathogenAgent` — RL-style policy over symbolic traits, CMA-ES-tuned, diversity-gated seeds |
| `bicera-defender` | `DefenderAgent` — CFG analysis + GA-driven repurposing, diversity-gated seeds, **CVE-seeded** (`seed_from_cve`) and **MITRE-seeded** (`seed_from_mitre`) populations |
| `bicera-arena` | `Match`, ethics guardrail, telemetry, summary report, tournament runner, `ForbiddenSet` adapter |
| `bicera-auditor` | Structured fuzzing set, JSON+Markdown audit reports, **confidence buckets** (High / Borderline / Low) when a calibrator is wired up, closed-loop opt-in |
| `bicera-integrity` | Tournament integrity monitor: **reward-hack** + **entropy-collapse** live canaries, **runtime-outcome** agreement signal, **model-drift** post-hoc probe; flag-only by default |
| `bicera-toolgen` | Real tool emission: defender genomes → YARA / Sigma / Sysmon / bash artifacts; `classify::is_defensive` gate |
| `bicera-runtime` | **Linux + x86_64 only.** Firecracker execution sandbox: config, threat model, `is_safe_to_run` gate, trait → shell registry, `RuntimeEmitter`, `FirecrackerBackend` (sole backend: microVM via the Firecracker API-socket protocol + 9p IPC, SHA-256-verified assets, JSON audit log, `run_plan` one-boot N-commands, v0.5 `VmSession` reuse, v0.4 `run_plans_parallel` boot-semaphore), `ReusableBackend` + `WorkerPool` (N long-lived VMs), `host::detect_host()` probe, `detect_backend()`, `NoopBackend` fallback. **No gVisor / containerd / WSL bridge.** |
| `bicera-cve-feeds` | CISA KEV + NVD per-CVE parsers; **MITRE ATT&CK STIX 2.x** bundle download (`ureq 2.10`), parse, and `diff_mitre`; **10-entry hand-curated top-table**; keyword-mapping fallback; idempotent refresh; CLI: `bicera cve-feeds {list,stats,refresh,mitre {refresh,diff}}` |
| `bicera-datasets` | Bundled MITRE ATT&CK + D3FEND technique fingerprints |
| `bicera-rl` | PPO trainer, envs, policy net, checkpoint save/load |
| `bicera-swarm` | N×M coordinator, federated averaging, leaderboard, per-pathogen novelty, integrity wiring, `runtime: RuntimeConfig`, NSGA-II Pareto rank |
| `bicera-storage` | **NEW** — opt-in Postgres backend (sqlx) for memory graph + per-agent leaderboard + audit log; `PostgresMemoryGraph` / `PostgresLeaderboard` / `PostgresAuditLog`; CLI: `bicera storage {init,migrate,stats,diff}` |
| `bicera-server` | Axum REST + WebSocket backend; **routes** `/api/health`, `/api/models[/:role]`, `/api/train[/:id]`, `/api/swarm[/:id]`, `/api/swarm/:id/{leaderboard,pareto,graph}`, `/api/runtime/status`, `/api/jobs`, `/ws` |
| `bicera-cli` | `bicera` binary — `run`, `tournament`, `train`, `serve`, `demo`, `inspect`, `audit`, `integrity`, `tools`, `runtime {config,check,emit,run}`, `cve-feeds {list,stats,refresh,mitre {refresh,diff}}`, `storage {init,migrate,stats,diff}`, `version` |
| `ui/` | Yew WASM SPA: dashboard, swarm viewer, leaderboard, Pareto-front view, memory inspector (fingerprint + force-directed SVG), models, runtime status panel |

## Project status (Chapter 7 — "v0.2 concurrent runtime pool")

* ✅ **Bounded thread-pool** (`RuntimePool`,
  `bicera-runtime::pool`) wraps a `RuntimeBackend` with a
  configurable `max_concurrent` worker cap. The pool uses
  `std::thread::scope` (Rust 2024) and a per-worker
  `AtomicUsize` cursor; it never blocks the caller for
  longer than the slowest plan, and per-plan failures
  surface as `PoolOutcome::Err` without aborting the
  round. The pool's output is **order-preserving** so the
  swarm can pair `PoolOutcome`s back to defender tools.
* ✅ **Per-plan fast path** when `max_concurrent == 1`
  (the v0.1 default): the pool skips the thread-pool
  machinery entirely, preserving the v0.1 single-
  threaded contract for operators who haven't opted in.
* ✅ **`ResourceBudget`** derived from
  `RuntimeConfig::max_concurrent` and the per-plan
  `ResourceLimits` (`cpu_millicores_total`,
  `memory_mb_total`, `wall_clock_seconds`).
  `is_well_formed()` rejects malformed configs
  (`max_concurrent == 0` is a safety-floor violation
  that would deadlock the pool).
* ✅ **`SwarmCoordinator::step`** collects every
  defender-tool plan produced by the round, fires the
  pool once at the end of the round, and stashes the
  `PoolStats` (`plans_total`, `plans_ok`, `plans_err`,
  `peak_concurrency`) on the coordinator. The
  `on_round` callback in the server refreshes the
  per-job `last_pool_stats` and the cumulative
  counter.
* ✅ **Server endpoint** `GET /api/swarm/:id/runtime-plan`
  exposes the per-job runtime config, the derived
  `ResourceBudget`, the most recent `PoolStats`, and
  the cumulative stats. The Yew UI's **Runtime** view
  auto-fetches this endpoint on every `SwarmProgress`
  event so the per-round counters stay live.
* ✅ **Tests**: 11 new lib tests cover the
  pool's sequential fast path, the concurrent path
  with timing assertions, `peak_concurrency` cap,
  partial-failure tolerance, zero-concurrency
  rejection, the empty-plan-list edge case, and
  the `PoolOutcome` accessors. The runtime crate
  test count is **73** (was 62). v0.2.1 adds
  another **28** tests (host probe + bridge env
  reads + audit buffer cap + `take_audit_records`
  drain + RoundSummary + CLI/server clap parse);
  the runtime crate test count is **101** (was
  73). v0.3 adds another **8** tests
  (`ReusableBackend` defaults + lifecycle
  methods + `WorkerPool` prepare/shutdown
  counts + dead-worker replacement + empty
  plans + zero-max-workers rejection);
  the runtime crate test count is **109**
  (was 101). Workspace total: **566** (was
  525).
* **v0.2 caveat:** the pool's contract is
  bounded-concurrency + order-preservation +
  partial-failure tolerance. Real concurrent Firecracker
  (one VM per worker, KVM-accelerated) is the v0.3
  work — the v0.1 `run_plan` boots a single VM per
  plan call, and a 100-worker pool with 100 single-VM
  boots would still be 100 sequential Firecracker
  boots. The pool's *structure* is what v0.2 ships;
  the *real concurrent VM boots* land when Firecracker
  supports a per-worker VM (the v0.3 `JoinSet`-style
  fast path).

> **Note (v0.5.1).** The chapters below are the historical work
> record, written as each version shipped. v0.5.1 removed the
> now-dormant gVisor, containerd, and Windows/WSL2 backends —
> Firecracker is the sole runtime and `bicera-runtime` is
> Linux + x86_64 only. Where an earlier chapter still describes
> those backends as live, read it as history, not as current
> behaviour.

## Project status (Chapter 8 — "v0.2.1 host detection + concurrent WslBridge")

* ✅ **Cross-platform host probe**
  (`bicera-runtime::host::detect_host()`) returns a
  typed `HostInfo` with `kind`
  (`NativeLinux` / `Wsl2` / `NoVirtWindows`), KVM
  state, CPU/RAM counts, a
  `suggested_backend + reason`, and a
  Windows-side WSL2 availability probe (registry
  read). The suggestion picks Firecracker on
  native Linux + KVM, gVisor on native Linux
  without KVM, gVisor on WSL2 even with KVM
  (Hyper-V VSP caveats), and the WslBridge on
  Windows.
* ✅ **Concurrent WslBridge** (Windows side):
  the v0.2.1 layer adds `with_max_concurrent(n)`,
  `peak_concurrency()` (AtomicUsize + CAS loop),
  a `project_path()` four-step resolution
  (explicit pin → `BICERA_WSL_PROJECT_PATH` env
  var → `wsl.exe wslpath -a` → cwd verbatim), and
  a `run_plan` override with a sequential fast
  path and a `std::thread::scope` concurrent
  path. Per-`Command` JSONL audit on the Windows
  side (`wsl-bridge-audit.jsonl`, append-only).
* ✅ **Per-Command audit → Postgres** (v0.2.1):
  the WslBridge buffers each `WslAuditRecord` in
  memory (cap 10_000, drops oldest on overflow)
  and exposes them via the new
  `RuntimeBackend::take_audit_records` trait
  method. The server's per-round callback
  drains the buffer, converts each record to a
  `bicera_storage::AuditEntry`, and bulk-inserts
  into the `audit_log` Postgres table. The
  conversion is best-effort and doesn't fail the
  round on insert errors (matches the v0.1
  contract on `PostgresAuditLog::insert`).
* ✅ **CLI flags** (`bicera serve --wsl-project-path
  <path> --wsl-max-concurrent <N>`): both flags
  are forwarded to the spawned `bicera-server`
  child and have `BICERA_WSL_PROJECT_PATH` /
  `BICERA_WSL_MAX_CONCURRENT` env-var fallbacks
  via clap's `env =` attribute. The server
  injects the env vars on its own process
  before `detect_backend()` constructs the
  bridge; the values are stored on `AppState`
  and surfaced via `/api/host/status`.
* ✅ **Host endpoint** (`GET /api/host/status`):
  the Yew UI's **Runtime** view gained a
  "Host (v0.2.1)" panel — kind badge, online
  CPUs, total RAM, KVM state, wsl.exe status,
  in-container flag, auto-detected backend,
  suggested backend + reason, v0.2.1 bridge
  flag, and the operator-configured
  `wsl_max_concurrent`.
* **v0.2.1 caveat:** the audit log → Postgres
  path is write-through only (no read-through
  UI; no batched bulk-insert — one
  `PostgresAuditLog::insert` per record per
  round). For the 1×1×N small loops the tests
  exercise, this is fine; for a 100×100×30
  swarm, the per-record inserts dominate. The
  bridge's `audit_buffer_cap` (10_000) is the
  back-pressure valve: when the swarm outpaces
  the drain, the oldest entries are dropped
  with a `tracing::warn!`.

## Project status (Chapter 9 — "v0.3 per-worker VM pool")

* ✅ **`ReusableBackend` subtrait**
  (`bicera-runtime::backend::ReusableBackend`)
  adds the v0.3 lifecycle hooks —
  `prepare` (boot VM), `shutdown`
  (release VM), `is_alive` (liveness
  ping) — on top of `RuntimeBackend`.
  Default impls are no-op / `true`
  so backends that don't have a
  meaningful `prepare` step
  (WslBridge: WSL2 already has the
  distro running) opt out cleanly.
  v0.3 re-export: `bicera_runtime::ReusableBackend`.
* ✅ **`WorkerPool` type**
  (`bicera-runtime::pool::WorkerPool`)
  holds N long-lived `ReusableBackend`
  workers and dispatches plans to
  the next idle worker (round-robin
  cursor). Per-worker state
  (`Idle` / `Busy` / `Dead(String)`)
  is wrapped in `Arc<Mutex<…>>` so
  the pool can read+update state
  through `&self`. Operators call
  `replace_dead_workers(factory)`
  between rounds to swap in fresh
  backends for any worker that
  returned an `Err`. The pool's
  `peak_concurrency` in `PoolStats`
  is `1` in v0.3 (the outer
  dispatch lock serialises
  decisions; v0.3.1 will move the
  lock per-worker and report the
  real peak).
* ✅ **`worker_pool_size: Option<usize>`** on `RuntimeConfig` and
  `AppState`. `None` keeps the v0.2
  oneshot path; `Some(n)` activates
  the v0.3 worker pool. The safety
  floor rejects `0` at startup.
* ✅ **CLI flag** (`--worker-pool-size <N>`,
  env `BICERA_WORKER_POOL_SIZE`):
  same pattern as the v0.2.1
  WSL flags — clap `env =` fallback,
  the server injects the env var
  on its own process before the
  swarm coordinator constructs the
  pool, the value is stored on
  `AppState`.
* **v0.3 caveat:** the dispatch is
  serialised under the outer
  `dispatch_lock` in v0.3, so the
  pool's *structural* deliverable
  (long-lived workers,
  prepare/shutdown lifecycle,
  dead-worker replacement,
  per-call stats) is in, but the
  *real* VM-boot concurrency is
  pending v0.3.1 (per-worker
  locks + a work-stealing channel).
  The Linux backends
  (`FirecrackerBackend`,
  `GvisorBackend`, `ContainerdBackend`)
  also need v0.3.1's
  `prepare` / `shutdown` impls to
  actually boot VMs once per
  worker — today they inherit the
  no-op defaults, which is correct
  (the WslBridge is the only
  v0.3-active backend) but limits
  the pool to the oneshot path
  on Linux.

## Project status (Chapter 10 — "v0.4 concurrent microVM boots")

* ✅ **`run_plans_parallel` trait method**
  (`RuntimeBackend::run_plans_parallel`) with a
  default sequential impl. Backends that boot
  many microVMs in parallel from one call
  (Firecracker v0.4) override it. The return
  type is the new `RunPlansOutcome { results,
  peak_concurrency }` struct — order-preserving
  per-plan outcomes plus a measured peak
  concurrency number. The pool's
  `run_plans_concurrent` is a one-liner that
  dispatches to the backend's batch method and
  forwards `peak_concurrency` to `PoolStats`.
* ✅ **Firecracker override**
  (`FirecrackerBackend::run_plans_parallel`)
  with a boot-semaphore (`AtomicUsize` + CAS
  loop) that caps simultaneous boot attempts
  at `cfg.max_concurrent`. The fan-out uses
  `std::thread::scope` so a worker panic still
  tears down; per-thread `next_idx` cursors
  fill the result slots in round-robin order
  (input order is preserved on the way out).
  Empty / safety-floor / network-policy
  short-circuits return N identical errors
  without booting any VMs. The existing
  `run_plan` logic is reused unchanged — the
  parallel path is *only* a fan-out wrapper.
* ✅ **`RunPlansOutcome` metric (v0.4.1)** —
  the new struct carries the real
  `peak_concurrency` (the boot-semaphore
  high-water mark, tracked with a second CAS
  loop) so the `/api/swarm/:id/runtime-plan`
  payload reports a real measured value on
  Firecracker and the sequential peak on the
  default impl. The v0.4-era upper-bound
  expression is gone.
* ✅ **Tests**: 4 new contract tests in
  `firecracker.rs::tests` cover the
  empty-batch, safety-floor, network-policy,
  and default-impl-falls-back paths (Linux +
  x86_64 only — the firecracker module is
  `cfg`-gated). 3 new tests in
  `backend.rs::tests` cover the default-impl
  input-order iteration, empty-input no-op,
  and the sequential `peak_concurrency = 1`.
  v0.4.1 lifts the `peak_concurrency`
  assertion to 2 net new assertions (no new
  test functions). The pool's test-only
  `Backend` is updated to override
  `run_plans_parallel` with the same CAS-loop
  pattern so the timing assertion in
  `pool_concurrent_preserves_order_with_slow_backend`
  exercises real concurrent fan-out. The
  runtime crate test count is **111** (was
  109).
* **v0.4 caveat:** v0.4 is *concurrent* boots
  (N microVMs booting simultaneously), not
  *amortised* boots (one VM reused across many
  plan calls — the v0.3 per-VM
  `ReusableBackend` work, which is still
  pending for Firecracker). The two are
  orthogonal. The "100 microVMs in 12 seconds
  instead of 100 × 125 ms" headline is a
  v0.3+ result; v0.4 is the necessary but not
  sufficient step toward it. gVisor and
  containerd now override
  `run_plans_parallel` (v0.4.1) via the
  shared `run_plans_parallel_fanout` helper
  in `backend.rs`; both backends boot
  sandboxes in parallel with the same
  `cfg.max_concurrent` cap as Firecracker.

## Project status (Chapter 11 — "v0.5 per-VM reuse")

* ✅ **`VmSession` struct** in `firecracker.rs`
  (`pub(crate)`). Holds the long-lived
  microVM state (child, API socket, workdir,
  share sentinels, asset metadata) and
  exposes the lifecycle: `prepare` (boot),
  `run_command` (per-command work),
  `is_alive`, `shutdown`. `Drop` is the
  safety net (kill + remove workdir on
  every drop, even if `shutdown` was
  called).
* ✅ **`ReusableBackend for FirecrackerBackend`**
  (Linux + x86_64 only). `prepare` shuts
  down any existing session (best-effort)
  and boots a fresh one via...
  `VmSession::prepare`; `shutdown` is
  idempotent; `is_alive` returns `true`
  for oneshot mode (no session) or a
  live session, `false` for a dead child.
* ✅ **`FirecrackerBackend` struct gains
  the `session` and `boot_config` fields**
  (both `#[cfg]`-gated on Linux + x86_64
  so Windows + macOS compile unchanged).
  New constructors: `with_config(cfg)` for
  the `WorkerPool` factory; `set_boot_config`
  for in-place reconfiguration.
* ✅ **`run_plan` reuse path** — at the
  top, checks for a pre-prepared session.
  If `Some`, runs N commands on the live
  VM and returns (the VM stays alive for
  the next call). If the session dies
  mid-run, it's taken out of the slot +
  shut down + remaining commands marked
  as skipped. The one-shot path (no
  prepared session) is unchanged.
* ✅ **Tests**: 4 unit tests cover the
  `ReusableBackend` lifecycle (prepare
  returns `NotInstalled` on a host without
  firecracker, shutdown is idempotent,
  is_alive is true for oneshot mode +
  after `set_boot_config`). The 4 tests
  are gated on Linux + x86_64; the unit
  tests run on any Linux host regardless
  of KVM. A 5th test, `#[ignore]` and
  gated on KVM, asserts the actual v0.5
  speedup: 5 `run_plan` calls on one
  prepared VM complete in at least 1.5x
  less wall-clock than 5 oneshot calls.
  Real KVM hosts should see 4-5x. The
  runtime crate test count is **115** (was
  111 in v0.4.1; the 4 new tests + the
  KVM-gated one).
* **v0.5 caveat:** v0.5 is *amortised*
  boots, not *concurrent* boots (v0.4).
  They're orthogonal: v0.5 + v0.4 is the
  production deployment (a `WorkerPool`
  of N long-lived VMs, each with a
  `run_plans_parallel` fan-out for the
  cross-plan concurrency). v0.5 is also
  Linux + x86_64 only. After v0.5.1, the
  dormant gVisor / containerd / `WslBridge`
  backends are gone — `FirecrackerBackend`
  is the only implementor of
  `ReusableBackend`, so the `WorkerPool`
  lifecycle is Firecracker-only.

## Project status (Chapter 5 — "ML scoring + drift + calibration")

* ✅ **Hand-rolled MLP** learns the symbolic-sandbox oracle
  (`bicera-sandbox::ml`); `MlScoringSandbox` is the runtime swap;
  the hand-written rules are the fallback on any failure.
* ✅ **Isotonic calibration** (`IsotonicCalibrator`, PAVA, ECE,
  MACE) wraps the `impact` axis; the calibrator can be saved
  + loaded, and `MlScoringSandbox::set_calibrator` wires it
  into the live verdict.
* ✅ **Per-tag metrics** (`per_tag_metrics`) let the auditor
  show per-`BehaviourTag` precision / recall / F1 in the
  Markdown audit report.
* ✅ **Confidence buckets** in the auditor: `High` (`p >= 0.7`),
  `Borderline` (`0.3 ≤ p < 0.7`), `Low` (`p < 0.3`). Buckets
  apply to `Critical` findings only; `AuditReport` carries
  `confirmed_with_high_confidence` / `borderline_findings` /
  `low_confidence_findings` / `has_calibration`. The Markdown
  renderer adds a "Confidence buckets" section when the
  calibrator is present.
* ✅ **Model-drift monitor** (`bicera-integrity::signals`):
  `MonitorSignals` gains a 5th field `model_drift`;
  `SignalConfig::model_drift_threshold` (default 0.2);
  `model_drift_score(validation)` is the post-hoc probe
  (residual KL or Brier drift on a held-out validation
  set); `is_flagged` uses the `max` of all four thresholds;
  `both_signals_fire` is unchanged (drift is forensic, not
  live).
* ✅ **Runtime-outcome signal** (post-hoc): the integrity
  monitor learns whether the symbolic verdict agrees with
  the real Firecracker / gVisor / containerd result.
  Computed via `bicera integrity replay <dir>`.

## Project status (Chapter 6 — "MITRE ATT&CK as a real corpus")

* ✅ **MITRE STIX 2.x refresh** (`bicera-cve-feeds::stix`):
  `parse_stix_bundle` (filters `attack-pattern` objects,
  extracts `external_references[0].external_id` technique
  id, `kill_chain_phases[].phase_name` tactics, description);
  `download_stix_bundle` via `ureq 2.10` (sync, default-
  features=false, `tls` feature, declared as a workspace
  dep); `diff_mitre(local, remote)` for incremental
  refreshes; `DEFAULT_MITRE_URL`.
* ✅ **`MitreEntry`** (sibling of `CveEntry`): `technique_id`
  (e.g. `T1486`), `name`, `tactics`, `primary_tactic`,
  `description`, `trait_bag`, `stix_id`, plus `summary()`,
  `is_actionable()`, `to_genome(id)`.
* ✅ **Defender integration**: `seed_from_mitre` /
  `seeds_from_mitres` re-exported from `bicera-defender`;
  `seed_population` augments with both the CVE top-table
  and the MITRE corpus (label prefix `mitre.<id>`).
* ✅ **Auditor integration**: `Probe::from_mitre` /
  `probe_set_from_mitres` re-exported from
  `bicera-auditor`; the auditor's probe set can be
  augmented with MITRE techniques.
* ✅ **CLI**: `bicera cve-feeds mitre {refresh,diff}`.
  Maintainer-side tooling:
  `crates/bicera-cve-feeds/tools/refresh-mitre.sh` (the
  `BICERA_MITRE_BUNDLE` env var pre-stages an offline
  bundle).

## Project status (Chapter 4 — "making the system real")

Four-phase plan, documented in
[`docs/runtime-sandbox.md`](docs/runtime-sandbox.md) and
[`SAFETY.md`](SAFETY.md):

* ✅ **Phase 1 — Real tool emission.** `bicera-toolgen`
  crate; defender emits YARA / Sigma / Sysmon / bash
  artifacts from its evolved genomes. The
  `classify::is_defensive` gate refuses genomes
  carrying the offensive tags. `bicera tools
  --in-path <file> --out-dir <dir>` CLI.
* ✅ **Phase 2 — Real ML scoring.** `bicera-sandbox::ml`
  ships a hand-rolled MLP that learns the symbolic-
  sandbox oracle from synthetic data; `bicera sandbox
  train-ml` is the CLI entry point; `MlScoringSandbox`
  falls back to the hand-written rules on any failure.
  `IsotonicCalibrator` (PAVA, ECE, MACE) wraps the
  `impact` axis and feeds the auditor's confidence
  buckets.
* ✅ **Phase 3 — Real execution sandbox.** `bicera-runtime`
  ships the trait → shell registry, the `RuntimeEmitter`
  that turns a clean genome into a staging directory of
  audited `*.sh` scripts plus a `manifest.json`, and the
  host-side wiring (`SwarmConfig::runtime`, `bicera runtime
  {config,check,emit,run}` CLI subcommands,
  `GET /api/runtime/status`). `FirecrackerBackend` is the
  **sole backend** (Linux + x86_64): it boots a microVM
  over the hand-rolled Firecracker API-socket protocol,
  with 9p IPC, SHA-256-verified assets, a JSON audit log,
  a `run_plan` one-boot-N-commands fast path, the v0.5
  `VmSession` reuse path, and the v0.4 `run_plans_parallel`
  boot-semaphore. The `is_safe_to_run` gate refuses
  genomes carrying any of the seven offensive
  `BehaviourTag`s; the safety floor is still enforced via
  `RuntimeConfig::meets_safety_floor`. **Linux-only
  consolidation.** gVisor, containerd, and the Windows
  WSL bridge were removed — the runtime builds on Linux +
  x86_64 only. The opt-in
  `RuntimeConfig::quarantine_on_runtime_cap` flag
  quarantines a defender tool whose runtime run reports a
  resource-cap hit or non-zero exit.
* ✅ **Phase 4 — Real CVE / MITRE / ATT&CK feeds.**
  `bicera-cve-feeds` crate ships CISA KEV + NVD
  per-CVE parsers, a hand-curated top-table of 10
  representative CVEs (EternalBlue, Log4Shell, BlueKeep,
  ProxyLogon, Spring4Shell, PrintNightmare, Heartbleed,
  SMBGhost, etc.), a keyword-mapping fallback for *new*
  CVEs, an idempotent refresh layer, and the consumer
  paths: `bicera-defender::seed_from_cve` and
  `bicera-auditor::probe_set_from_cves`. The MITRE
  corpus lands in Chapter 6 (see above). CLI: `bicera
  cve-feeds {list,stats,refresh,mitre {refresh,diff}}`.
  Refresh tooling:
  `crates/bicera-cve-feeds/tools/refresh.sh` and
  `crates/bicera-cve-feeds/tools/refresh-mitre.sh`.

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
# in v0.1; the v0.2 plan target is 200) and the MITRE corpus
# derived from the STIX 2.x bundle.
cargo run -p bicera-cli -- cve-feeds stats
cargo run -p bicera-cli -- cve-feeds list --min-cvss 9.0
cargo run -p bicera-cli -- cve-feeds mitre diff \
    --left <local.json> --right <new.json>
# Refresh the CISA KEV corpus end-to-end. The HTTP fetch
# lives in `tools/refresh.sh`; the CLI is the
# parser/translator.
./crates/bicera-cve-feeds/tools/refresh.sh
# Refresh the MITRE STIX 2.x bundle end-to-end. The HTTP
# fetch lives in `tools/refresh-mitre.sh`; the CLI is the
# parser/serializer.
./crates/bicera-cve-feeds/tools/refresh-mitre.sh
# Or, offline:
BICERA_MITRE_BUNDLE=/path/to/enterprise-attack.json \
    cargo run -p bicera-cli -- cve-feeds mitre refresh \
        --output mitre.json

# Postgres persistence (opt-in). The env var is the
# connection URL; the CLI is offline-by-default so there's
# no implicit connect. The server picks it up automatically.
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage init
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage migrate \
        --input /tmp/leaderboard.json
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage stats
# Compare two snapshots offline (no DB required):
cargo run -p bicera-cli -- storage diff \
    --left snapshot-a.json --right snapshot-b.json
# See `docs/persistence.md` for the full operator guide.

# v0.2 concurrent runtime pool. The swarm's
# `runtime.max_concurrent` knob controls how many
# defender-tool plans the pool dispatches
# concurrently each round. Default is 1 (the v0.1
# sequential contract). The server's
# `/api/swarm/:id/runtime-plan` endpoint surfaces
# the per-job config, the derived resource budget,
# the most recent pool stats, and the cumulative
# counts. The Yew UI's Runtime view auto-fetches
# this on every SwarmProgress event.
curl -X POST http://localhost:8080/api/swarm \
    -H 'Content-Type: application/json' \
    -d '{"n_attackers":100,"n_defenders":100,"max_rounds":30,"runtime":{"max_concurrent":4}}'
# Hit the runtime-plan endpoint for the resulting
# job id; the response is the live pool state.
curl http://localhost:8080/api/swarm/<job_id>/runtime-plan

# Train the ML-scoring MLP on a synthetic dataset scored
# by the symbolic-sandbox oracle. The saved model is
# consumed by `MlScoringSandbox`; an optional isotonic
# calibrator can then be applied to the `impact` axis
# (see `bicera-sandbox::calibration::IsotonicCalibrator`).
cargo run -p bicera-cli -- sandbox train-ml \
    --samples 10000 --epochs 100 \
    --out models/ml-scoring.json
# (Calibrator-fit is currently a unit-test path; the
# CLI integration lands in a follow-up.)

# Replay the integrity monitor over a directory of audit
# logs to compute the runtime-outcome + model-drift
# signals post-hoc.
cargo run -p bicera-cli -- integrity replay <audit-log-dir>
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
   Pathogen ───► │   Genome ──► Sandbox ──► Phenotype  │ ──► Telemetry
   (attacker)   │  (symbolic  (rules or  (benignity,  │     + audit log
                 │   or ML)    MLP+cal.)  impact, ...) │
                 │                                     │
                 │   Genome ──► Analyzer ──► Stripped  │ ──► Tool
   Immune   ───► │   Genome ──► GA repair/recombine   │   (real YARA /
   (defender)   │                                     │    Sigma, etc.)
                 │   Memory graph (lineage, influence)│
                 │   + Runtime emitter (audited bash) │
                 │   + Runtime backend (Firecracker)  │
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
2. The sandbox judges it into a `Phenotype` with `Scores`. The
   `MlScoringSandbox` runs an MLP (or the hand-written rules
   on failure) and, if a calibrator is wired up, applies an
   `IsotonicCalibrator` to the `impact` axis so the auditor can
   bucket findings by confidence.
3. The immune agent analyses the same genome (ACO over its CFG),
   strips harmful traits, recombines the rest with a GA, and emits
   zero or more `Tool`s whose phenotype is benign. Each tool
   then either (a) is rendered into a directory of audited
   `*.sh` + `manifest.json` by `RuntimeEmitter` and run under
   the auto-detected backend (Firecracker — the sole runtime), or
   (b) is emitted as a YARA / Sigma / Sysmon /
   bash artifact by `bicera-toolgen`.
4. Both agents update their policies: the pathogen uses
   `PathogenFitness`, the immune uses `DefenderFitness`.
5. The memory graph records lineage + similarity + repurposed
   edges. The arena appends a telemetry event. The
   `on_round` callback in the server snapshots the per-agent
   leaderboard and writes per-agent rows to Postgres
   best-effort.
6. The pathogen queries `memory.most_similar` for its next
   generation's seed (social influence). The immune queries
   `influence.top_sources_for_role(Immune, 3)` for its next seed.
7. The integrity monitor reads the telemetry, the audit log,
   and (post-hoc) the runtime-outcome signal; reward-hack
   and entropy-collapse fire live, runtime-outcome and
   model-drift are recorded for forensic review.

## Why symbolic?

The framework's safety boundary is the `Trait` enum. The variants
are deliberately narrow and abstract: 15 variants from `ScanFile`
to `LogAlert`, all abstract operations. None of them compile to
machine code, shell commands, or network traffic at the trait
layer. The sandbox interprets them by *lookup* and produces
scores from a configurable policy (hand-written rules or
learned MLP). The **output** layer, however, *is* real — the
defender emits real YARA / Sigma / Sysmon / bash artifacts, the
runtime executes them under Firecracker (Linux + x86_64),
and the corpus comes from real CISA KEV + NVD + MITRE ATT&CK.
This is the same shape that any off-the-shelf security tool
already operates on, so the research is realistic without the
trait layer producing a deployable payload.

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

The Yew SPA at `ui/` is built with `trunk` (target
`wasm32-unknown-unknown`; outputs to `ui/dist/`). The Axum
server in `bicera-server` serves the bundle from `ui/dist/`
if present, and exposes a REST + WebSocket API for live event
streaming.

The SPA has six views, each in its own file under `ui/src/views/`:

* **Dashboard** — start a training job, watch the live loss /
  return curve.
* **Swarm / Match** — start a swarm run, watch the per-round
  verdicts.
* **Leaderboard** — sortable table of per-agent stats, live-
  updated from `LeaderboardUpdate` events. The entries are the
  same `AgentLeaderboardEntry` rows the server writes to
  Postgres on every round (best-effort, post-hoc).
* **Pareto** — scatter of (mean fitness, mean novelty) for the
  top-K pathogens by NSGA-II rank, fetched from
  `GET /api/swarm/:id/pareto?k=N`. Useful for "show me the
  fitness-vs-novelty frontier".
* **Memory** — shows the latest `MemoryFingerprint` *and* a
  force-directed SVG render of the full `MemoryGraph`
  (Fruchterman-Reingold simplified, 200 iterations, no extra
  crate).
* **Models** — list saved checkpoints.
* **Runtime** — the `GET /api/runtime/status` payload: active
  network / storage / audit-log policy, auto-detected backend
  (always `firecracker`; the runtime is Firecracker-only), and
  the CPU / mem / wall-clock caps. v0.2.1 adds the
  **Host (v0.2.1)** panel
  (`GET /api/host/status`): kind badge, online CPUs,
  total RAM, KVM state, wsl.exe status, in-container
  flag, auto-detected backend, suggested backend +
  reason, the v0.2.1 bridge flag, and the
  operator-configured `wsl_max_concurrent`.

The server's REST surface includes the swarm read-back endpoints
the graph, leaderboard, and Pareto views consume:

```bash
# Latest per-agent entries for a swarm run.
curl http://localhost:8080/api/swarm/<job_id>/leaderboard
# Top-K pathogens by NSGA-II rank in (fitness, novelty).
curl 'http://localhost:8080/api/swarm/<job_id>/pareto?k=10'
# Full graph snapshot (nodes + edges) for the force-directed
# render.
curl http://localhost:8080/api/swarm/<job_id>/graph
# Active runtime config + auto-detected backend.
curl http://localhost:8080/api/runtime/status
```

See `docs/web-ui.md` for the full event protocol and file tree.

## Tests

```bash
cargo test --workspace
```

**506 unit + integration tests** (on the Linux + x86_64 build)
covering the core types (`ValidatedGenome`), the GA, the
sandbox scoring (hand-written + MLP), the agents, the arena
(with the memory-gate adapter), the auditor (with confidence
buckets + the calibrator path), the tiered memory + heuristic
gate, the integrity monitor (reward-hack + entropy-collapse
live signals + runtime-outcome + model-drift + monitor +
policy entropy), the **isotonic calibrator** (PAVA, ECE, MACE,
save/load, MlScoringSandbox wrapper), the per-tag metrics
helper, the **real tool emission (YARA, Sigma, Sysmon, bash)**,
the **runtime sandbox** (config + threat model + trait → shell
registry + emitter + the Firecracker backend + host-side wiring +
`VmSession` reuse + `run_plans_parallel`), the CVE feeds
(KEV, NVD, **MITRE STIX 2.x** parse/diff + `download_stix_bundle`),
the datasets, the PPO trainer, the swarm coordinator (with
novelty + integrity + `SwarmConfig::runtime` wiring + NSGA-II
Pareto rank), the **Postgres storage** backends
(`PostgresMemoryGraph` / `PostgresLeaderboard` /
`PostgresAuditLog`), the Axum server (in-process, including
`/api/runtime/status`, `/api/swarm/:id/leaderboard`, and
`/api/swarm/:id/pareto`), the CLI (including the `runtime
{config,check,emit,run}` and `cve-feeds mitre {refresh,diff}`
and `storage {init,migrate,stats,diff}` subcommands), and
JSON serialisation. The `ui/` crate is tested separately
with `cargo check --target wasm32-unknown-unknown` (no tests
of its own; the SPA is hand-validated).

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

The runtime layer is **real but tightly fenced**:

* `NetworkPolicy::Disabled` (the default safety-floor
  setting) refuses any network egress.
* `StoragePolicy::Ephemeral` (the default) discards
  the working tree on exit.
* `is_safe_to_run` refuses any genome carrying
  `Exfiltration`, `Impact`, `Persistence`,
  `PrivilegeEscalation`, `LateralMovement`,
  `CommandAndControl`, or `DefensiveEvasion`.
* CPU / mem / wall-clock caps are mandatory; the
  `meets_safety_floor` check on `RuntimeConfig` refuses
  to start anything looser.
* The audit log is mandatory and JSON, with a per-
  `Command` `RunAuditEntry` (genome id, command
  index, exit code, wall-clock, timestamp).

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
  {init,migrate,stats,diff}`) for the memory
  graph, the per-agent leaderboard, and the audit
  log. v0.1 is a write-through shadow of the
  in-memory mirror; the per-round `on_round`
  callback inserts per-agent rows best-effort and
  logs failures. v0.2.1 wires the backend's
  per-Command audit log into the `audit_log`
  Postgres table (write-through, one
  `PostgresAuditLog::insert` per record per round;
  future work is batched bulk-insert +
  read-through caching + TLS). See
  `docs/persistence.md` and
  `docs/plan-persistence.md`.
* **Distributed** — training and swarm runs are in
  a single process. Use a real queue + worker pool.
* **GPU-backed** — the trainer is CPU. Swap in a
  Burn/CUDA backend when the network allows.
* **TLS** — terminate at a reverse proxy.

The plan file at `docs/` and the plan snapshot list the
production-grade gaps in more detail.

## License

MIT OR Apache-2.0.
