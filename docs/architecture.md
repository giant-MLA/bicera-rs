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
* **Post-hoc `runtime_outcome` (Phase 3.6+)** — a
  third signal computed from the runtime's audit log
  via `bicera integrity replay <dir>`. The score is
  the fraction of recent audit entries whose
  `exit_code != 0` or `hit_resource_cap = true`.
  Contributes to `is_flagged` (via the `combined`
  max) but not to the strict `both_signals_fire`
  conjunction — see the `lib.rs` doc-comment for
  the design rationale.

Tests: 213 → 271 passing (a +27 increase from Chapter 2).
The single pre-existing failure is the
`diversity::filter_by_bucket` doctest in
`bicera-wetware` — not caused by these changes.

## Recent changes (Chapter 4 — "making the system real")

This revision is "Chapter four" of the BICERA narrative,
building on the Chapter-three governance / integrity work.
The major changes:

* **Two new crates** — `bicera-toolgen` (real tool
  emission) and `bicera-runtime` (real execution sandbox).
  The four-phase plan in `docs/runtime-sandbox.md`
  progresses through these.
* **`bicera-toolgen` (Phase 1, ✅)** — `classify::is_defensive`
  is the gate that refuses genomes carrying any of the
  seven offensive `BehaviourTag`s. `ToolTemplate` is the
  trait; `YaraTemplate` / `SigmaTemplate` / `SysmonTemplate` /
  `BashTemplate` are the four default impls. `ToolEmitter`
  is the orchestrator. 159 defender tools in a 15-round
  run rendered to 607 valid artifacts in the smoke test.
* **`bicera-runtime` (Phases 3.2 + 3.3, ✅)** — the trait →
  shell translation layer. `shell::Command` +
  `is_safe_to_run` + `shell_for_trait` map each non-refused
  `Trait` to a shell-quoted program+args pair.
  `RuntimeEmitter` writes the staging dir with a
  `manifest.json` and an ahash fingerprint. The trait method
  `run(&self, &RuntimeConfig, &str, &[&str])` is now real
  on Linux + x86_64: it boots a Firecracker microVM,
  sets up a 9p host↔guest IPC share, runs the command
  inside, captures stdout/stderr/exit_code, and writes a
  JSON audit log line per run. The wire protocol is
  hand-rolled HTTP/1.1 over `std::os::unix::net::UnixStream`
  (no new HTTP dep); `RunGuard` ensures the child is killed
  and the temp share is removed on every `?` path. On
  Windows, `WslBridge` (a `#[cfg(target_os = "windows")]`
  `RuntimeBackend` impl) takes the place of
  `FirecrackerBackend` and spawns `wsl.exe -- bash -lc
  "..."` to host the actual VM. Asset packaging is
  download-on-first-use with SHA-256 verification
  (`crates/bicera-runtime/tools/build-rootfs.sh` builds the
  published rootfs out of band).
* **Host-side wiring (✅)** — `SwarmConfig::runtime:
  RuntimeConfig` (with `#[serde(default)]` for back-compat).
  `bicera runtime {config,check,emit,run}` CLI subcommands.
  `GET /api/runtime/status` surfaces the active config +
  auto-detected backend. The runtime is observable from
  the swarm, the server, and the CLI in three places.
* **Architecture diagrams** — `docs/architecture.mmd`
  (data flow) and `docs/architecture-simple.mmd` (class
  diagram) both gained the `EXECUTION` namespace (toolgen +
  runtime) and the data-flow arrows showing the
  tool-emission + runtime-emit paths. The `bicera-toolgen`
  crate was missing from the data-flow diagram in Chapter 3;
  Chapter 4 fixes that.

Tests: 271 → 385 passing (a +114 increase from Chapter 3;
+20 net new from Phase 3.2 + 3.3 alone; the rest is
pre-existing test hardening). The pre-existing
`diversity::filter_by_bucket` doctest in `bicera-wetware`
remains the only failure on the master branch — unrelated
to these changes.

Honest scope notes:
* v0.1 of the runtime is per-`RuntimePlan` (one boot,
  N commands via `run_plan`) on Firecracker; per-`Command`
  on containerd + gVisor. The v0.2 CRI gRPC + `runsc
  exec` fast path is shared between containerd and gVisor.
* v0.1 of `bicera-storage` is opt-in write-through;
  the in-memory mirror is the default. v0.2 drops the
  in-memory mirror and adds read-through caching,
  batched audit-log writes, and TLS.
* v0.1 of the CVE top-table is 10 representative CVEs;
  the v0.2 plan target is 200.
* Postgres tests are JSON-only (no DB needed); CI
  integration tests with a service container are
  v0.2 work.
* The pre-existing `diversity::filter_by_bucket`
  doctest in `bicera-wetware` is a known bug —
  independent of this work.

## Recent changes (Chapter 5 — "real backends + real data + durability")

This revision is "Chapter five" of the BICERA narrative,
building on the Chapter-four "making the system real" work.
The remaining main phases (3.6, 3.4, 3.7, 2, 4) and the
first meta-phase (Postgres persistence) all land here.

* **Per-`RuntimePlan` execution in the swarm match loop
  (Phase 3.6, ✅)** — the `RuntimeBackend` trait gains a
  `run_plan` method that boots once and runs N commands.
  `FirecrackerBackend::run_plan` implements it via a
  per-`Command` file layout in the 9p share (one script
  per trait, the guest's `/sbin/init` iterates them in
  `trait_index` order); `read_share_result` reads back
  N `(stdout, stderr, exit_code)` triples. The
  per-`Command` `RunAuditEntry` is written with the
  `genome_id` populated. The swarm coordinator's
  `step()` calls `backend.run_plan(...)` after the
  symbolic verdict and feeds the
  `MonitorSignals::runtime_outcome` signal (computed
  post-hoc via `bicera integrity replay <dir>`). If the
  runtime errors (assets missing, microVM boot fails),
  the symbolic verdict is the fallback.
* **`ContainerdBackend::run()` (Phase 3.4, ✅)** — uses
  the `ctr` CLI shim (`ctr run --rm`) on Linux with a
  vanilla Alpine image. `tools/make-oci.sh` packs the
  BICERA-built ext4 into an OCI Image Spec v1.1
  bundle for air-gapped dev hosts. v0.1 is one
  container per `Command`; the v0.2 CRI gRPC fast path
  (one sandbox, N commands) is shared with Phase 3.7.
* **`GvisorBackend::run()` (Phase 3.7, ✅)** — spawns
  `runsc run --bundle <dir> <id>` with the BICERA
  rootfs (the same ext4 as Firecracker) and a
  programmatically-generated OCI `config.json`. ptrace
  mode only in v0.1; the v0.2 KVM mode and the `runsc
  exec` fast path (analogous to Firecracker's
  `run_plan`) are deferred.
* **Real ML scoring (Phase 2, ✅)** — a hand-rolled
  MLP lives in `bicera-sandbox/src/ml.rs`; it learns
  the symbolic-sandbox oracle from synthetic data. The
  `bicera sandbox train-ml` CLI command generates a
  synthetic corpus, trains the MLP, and serialises it
  to JSON. `MlScoringSandbox` is the integration point:
  when `cfg.ml_scoring.enabled = true` and the model
  path is set, the wrapper uses the learned model; on
  any failure (file missing, schema mismatch,
  inference error), it transparently falls back to the
  symbolic sandbox. The model is a 3-layer, 64-hidden
  MLP, input 17-dim bag-of-traits, output the 6
  `Scores` fields; trained for 100 epochs on 10K
  synthetic genomes.
* **Real CVE / CISA KEV feeds (Phase 4, ✅)** — new
  `bicera-cve-feeds` crate. Hand-curated top-table of
  10 representative CVEs (EternalBlue, Log4Shell,
  BlueKeep, ProxyLogon, Spring4Shell, PrintNightmare,
  Heartbleed, SMBGhost, etc.) in
  `data/cve-to-traits.json`. CISA KEV + NVD per-CVE
  JSON parsers, keyword-mapping fallback for new CVEs,
  idempotent refresh layer. `CveEntry::to_genome()`
  materialises a BICERA `Genome` from the entry's
  trait bag. Consumer paths:
  `bicera-defender::seed_from_cve()` +
  `bicera-auditor::probe_set_from_cves()`. CLI:
  `bicera cve-feeds {list,stats,refresh}`. Maintainer
  tooling: `crates/bicera-cve-feeds/tools/refresh.sh`.
* **Postgres persistence (Meta: persistence, ✅
  v0.1)** — new `bicera-storage` crate wrapping
  `sqlx::PgPool`. Four tables (`memory_nodes`,
  `memory_edges`, `leaderboard_entries`, `audit_log`)
  with six indexes; schema in `tools/init-db.sql` +
  `bicera-storage/src/schema.rs::SCHEMA_SQL` (kept
  byte-equal by a `schema_sql_matches_tools_init_db_sql`
  test). Three backends:
  `PostgresMemoryGraph` (upsert_node / upsert_edge /
  read_all_*), `PostgresLeaderboard` (insert /
  insert_batch / recent / count_for_job),
  `PostgresAuditLog` (insert / recent_for_genome /
  count_for_genome). v0.1 is **opt-in write-through**;
  the in-memory mirror stays. CLI: `bicera storage
  {init,migrate,stats}`. Operator guide:
  `docs/persistence.md`.
* **Crate count: 14 → 16.** New:
  `bicera-cve-feeds` (CVE / KEV / NVD ingestion +
  trait mapping), `bicera-storage` (Postgres
  persistence).
* **CLI subcommand count: 9 → 13.** New: `cve-feeds
  {list,stats,refresh}` and `storage
  {init,migrate,stats}` (storage is async; the CLI
  builds a per-dispatch tokio runtime).

Tests: 385 → 445 passing. The pre-existing
`diversity::filter_by_bucket` doctest in `bicera-wetware`
remains the only failure on the master branch —
unrelated to these changes.

## Recent changes (Chapter 6 — "per-agent telemetry + Pareto viz")

This revision is the first sub-phase of the
Chapter-6 "expanding the surface area" work:
the per-agent leaderboard schema, the live
`GET /api/swarm/:job_id/leaderboard` endpoint,
the new `GET /api/swarm/:job_id/pareto?k=N`
endpoint, and the `bicera storage diff` CLI
command. The work unblocks the next two
sub-phases (ML calibration, MITRE STIX
refresh) by closing the per-agent data gap.

* **Per-agent leaderboard rows
  (✅ v0.2 of the storage layer)** —
  the v0.1 schema collapsed per-agent
  data into one `agent_id=0,
  role='match'` row; v0.2 stores the
  real `agent_id` + `role` (pathogen /
  immune) per row. The schema adds
  three columns (`novelty`,
  `rounds_played`, plus a
  `(job_id, role)` composite index).
  `PostgresLeaderboard::insert_agent`
  / `insert_agent_batch` /
  `recent_agents` are the new
  entry points. The v0.1 collapsed
  rows stay readable for back-compat
  with the existing migrate tool.
* **Live `GET /api/swarm/:job_id/leaderboard`**
  — the v0.1 endpoint returned an
  empty entries list (the live
  leaderboard was owned by the
  spawn_blocking task with no
  back-channel to the handler).
  v0.2 stores the per-round snapshot
  on the `SwarmJob` (the swarm's
  `on_round` callback updates it);
  the handler returns the live data.
* **`GET /api/swarm/:job_id/pareto?k=N`**
  — new endpoint. Returns the top-K
  pathogens by NSGA-II Pareto rank in
  (mean_fitness, mean_novelty) space.
  Uses the swarm's existing
  `Leaderboard::top_pathogen_nsga2`
  selector. Returns 400 (BadRequest)
  with a clear "leaderboard not
  ready" message when the snapshot
  isn't there yet (no round has
  completed).
* **`bicera storage diff --left <a> --right <b>`**
  — new CLI subcommand. Compares two
  `TournamentResult` JSONs (per-match
  entries by `graph_fingerprint`,
  plus the delta in mean pathogen /
  defender fitness). Sync, no DB
  required. Useful for "did the new
  code path regress the tournament
  output?"
* **Server-side storage wiring** —
  `bicera-server` now reads
  `BICERA_STORAGE_URL` (or the
  `--storage-url` CLI flag) at
  startup, connects via
  `bicera_storage::Storage::connect`,
  runs `init_schema()`, and stashes
  the handle in `AppState`. The
  swarm's `on_round` callback writes
  per-agent rows to Postgres when
  the handle is `Some`. The write is
  best-effort (errors are logged but
  don't fail the round). The server
  constructs a per-callback tokio
  runtime because the swarm task is
  spawned via `spawn_blocking`.

Tests: 445 → 456 passing (+11: 1 new storage
test for the per-agent JSON round-trip,
3 new server tests for the live
leaderboard + Pareto endpoint, the
server's existing 4 tests still pass,
plus 7 existing tests in the storage
+ server crates that exercise the new
shapes). The pre-existing
`diversity::filter_by_bucket` doctest
in `bicera-wetware` remains the only
failure on the master branch —
unrelated to these changes.

## Recent changes (Chapter 6 — "real MITRE ATT&CK corpus")

This revision is the third sub-phase of
the Chapter-6 work. The static MITRE
ATT&CK corpus in `bicera-datasets` is
replaced with a refreshable STIX 2.x
bundle pipeline. The defender and the
auditor now consume the new
MITRE-derived seeds + probes.

* **`bicera-cve-feeds::stix` (✅ new module)** —
  STIX 2.x bundle parser. Reads the
  upstream `enterprise-attack.json` (or
  any pre-staged bundle), filters to
  `attack-pattern` objects, extracts the
  canonical technique id (`T1486` etc.)
  from `external_references[0]`, the
  `kill_chain_phases[]` tactics, and the
  description. Each technique becomes a
  `MitreEntry` with a `TraitBag`
  populated by the same keyword mapper
  the CVE feeds use (so the
  consumer-side code path is the same).

* **`download_stix_bundle(...)`** — sync
  HTTP fetch via `ureq` (a 2.x
  dependency, ~10 MB build cost).
  Supports `--input <pre-staged>` for
  offline / air-gapped operators.
  The download goes to a temp file
  first (so a parse error doesn't leave
  us with a partial download).

* **`diff_mitre(local, remote)`** — symmetric
  difference between two MITRE corpus
  snapshots. The primary key is
  `technique_id`; the secondary key (for
  `changed`) is the description — a
  technique with the same id but a
  different description is reported as
  `changed` because the description is
  what feeds the keyword mapper.

* **CLI: `bicera cve-feeds mitre
  {refresh,diff}`** — `refresh`
  parses + writes the unified
  `Vec<MitreEntry>` JSON. `diff` is
  the cross-corpus comparison. Both
  subcommands work offline-capable.

* **`tools/refresh-mitre.sh` (✅ new)** —
  maintainer-side refresh script that
  downloads the STIX bundle (with
  `curl`) and calls the CLI to produce
  the unified JSON. Has the same
  `BICERA_MITRE_BUNDLE` offline
  pre-stage variable as the KEV refresh.

* **Defender: `seed_from_mitre(...)` +
  `seeds_from_mitres(...)`** — new
  functions on the defender side. The
  `seed_population` helper in `agent.rs`
  now augments the CVE top-table with
  the MITRE corpus (if the operator has
  run the refresh). The `mitre.<id>`
  label prefix keeps MITRE seeds
  traceable in the memory graph's
  lineage.

* **Auditor: `Probe::from_mitre(...)` +
  `probe_set_from_mitres(...)`** — new
  functions on the auditor side. The
  auditor's probe set can now be
  augmented with MITRE techniques (the
  audit report attributes findings back
  to the upstream technique id).

* **`bicera-cve-feeds::MitreEntry` (✅ new
  type)** — sibling of `CveEntry`. Same
  shape (technique_id / name / description
  / TraitBag), different provenance
  metadata. The defender's
  `seed_population` and the auditor's
  `probe_set_from_mitres` consume both
  types via the unified `TraitBag` path.

Tests: 483 → 504 passing (+21: 13 STIX
parser/diff tests, 5 defender MITRE seed
tests, 4 auditor MITRE probe tests, plus
the load_mitre_top_table test that
verifies the missing-file error path).
The pre-existing `diversity::filter_by_bucket`
doctest in `bicera-wetware` remains the
only failure on master; unrelated to
this work.

## Recent changes (Chapter 5 — "calibrated confidence + drift detection")

This revision is the second sub-phase of
the Chapter-6 work. The ML scoring model
now has a calibrated confidence layer
and a drift detector; the auditor's
`confirmed_exploits` metric splits into
high-confidence / borderline /
low-confidence buckets; the integrity
monitor gains a fifth `model_drift`
signal.

* **`IsotonicCalibrator` (✅ new
  `bicera-sandbox::calibration` module)** —
  PAVA (pool-adjacent-violators) isotonic
  regression. Maps a raw model output to a
  calibrated probability in `[0, 1]`.
  Monotone non-decreasing, supports
  `calibrate(x) → p`, `confidence(x) →
  {Low, Borderline, High}` bucketing, MACE
  + ECE diagnostics, save/load to JSON.
  The operator workflow: `bicera sandbox
  train-ml --calibrate-output <path>` fits
  a calibrator on a held-out validation
  set and writes it to disk.

* **`MlScoringSandbox::set_calibrator(...)`** —
  the wrapper applies the calibrator to
  the `impact` axis of the model's
  output (the auditor's exploit-
  probability). Other dimensions
  (stealth, utility, etc.) are kept raw
  — calibration is per-axis and the
  project only calibrates the decision-
  relevant axis. `set_calibrator(empty())`
  clears the calibrator (back-compat with
  the v0.1 un-calibrated behaviour).

* **`bicera-integrity::signals::model_drift_score`
  (✅ 5th signal)** — the rolling mean
  absolute error (MAE) of the ML model
  on a held-out validation set. `0.0` is
  "model still fits"; `1.0` is "model has
  completely diverged". Post-hoc like
  `runtime_outcome` (computed from a
  validation set, not the live monitor's
  histories). Default threshold `0.2`.
  Contributes to `is_flagged` (via the
  `combined` max) but not to
  `both_signals_fire` (it's a forensic
  check, not a real-time canary).

* **`bicera-sandbox::tag_metrics::per_tag_metrics(...)`**
  — per-`BehaviourTag` precision / recall /
  F1. The auditor (and any drift tool)
  can call this to compare the ML
  scorer's predicted tag set against the
  symbolic oracle's tag set, tag by tag.
  A model that gets `Exfiltration` 95%
  right but `Persistence` 50% right is
  more useful than a model that's 70%
  right on both — the operator knows
  where the model needs more training
  data.

* **Auditor confidence buckets
  (✅ `AuditReport` schema bump)** —
  the report gains four new fields:
  `confirmed_with_high_confidence`,
  `borderline_findings`,
  `low_confidence_findings`, and
  `has_calibration`. These are
  populated when the auditor is given
  a calibrator; the v0.1
  `confirmed_exploits` field is preserved
  for back-compat. The Markdown
  renderer surfaces the buckets in a
  new "Confidence buckets" section.

Tests: 449 → 477 passing (+28: 13 calibrator
tests, 4 MlScoringSandbox wrapper tests,
3 tag_metrics tests, 5 model_drift_score
tests, 3 auditor confidence-bucket tests).
The pre-existing `diversity::filter_by_bucket`
doctest in `bicera-wetware` and the
`bicera-auditor/src/report.rs` `Hostile::Hostile`
typo (pre-existing, fixed in passing) are the
only unrelated cleanups.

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
                          │  (seeds: ← bicera-cve-feeds│
                          │   top-table when shipped)  │
                          └─────────────┬──────────────┘
                                        │ 4. mint Tools
                                        ▼
                              Telemetry event ──► Log
                                        │
                                        ▼
                                 Memory graph (5-tier: ShortTerm →
                                        Episodic → Semantic →
                                        Restricted → Expired)
                                        │
                                        │ write-through
                                        ▼
                              bicera-storage ──► Postgres
                              (memory_nodes,   (4 tables,
                               memory_edges,    6 indexes)
                               leaderboard,
                               audit_log)
                                        ▲
                                        │ (each tier promotion runs
                                        │  through HeuristicGate +
                                        │  sampled human review)
                                        │
                                   Auditor (probes)         Integrity monitor
                                   (← bicera-cve-feeds       (reward-hack +
                                    top-table when          entropy-collapse +
                                    shipped; probes ×       runtime_outcome
                                    guardrail × sandbox)    post-hoc)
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
process tree (when a backend is wired up).
Phase 3.2 (trait → shell + host wiring) and
Phase 3.3 (real `FirecrackerBackend::run()` +
WSL2 bridge) are both shipped.

**Configuration + gates**
* `config::RuntimeConfig` — the safety properties
  (network, storage, resource caps, audit log,
  `assets_dir`). The default implements the floor
  in `SAFETY.md`.
* `config::meets_safety_floor` — the gate.
  Returns `true` only when `network = Disabled`,
  `storage = Ephemeral`, `audit_log = true`, and
  all resource caps are positive.
* `threat::ThreatModel` — the eight threats the
  runtime knows about, each with a severity.
  `Critical` threats are refused; `High` threats
  are opt-in; `Medium` and `Low` are logged.

**Trait → shell translation (Phase 3.2)**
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
  GenomeId, Vec<BehaviourTag>)`, `NoOutDir`, `Io`,
  `Json`.

**Backends (Phase 3.2 probes; Phase 3.3 Firecracker run)**
* `backend::BackendKind` — `Gvisor`, `Firecracker`,
  `Containerd` (in preference order), with
  `binary_name()` (the on-`$PATH` binary) and
  `name()` (the human-readable name).
* `backend::RuntimeBackend` — the trait every
  backend implements: `kind()`,
  `check_available(&RuntimeConfig) -> Result<(),
  BackendError>`, and `run(...) -> Result<
  RunOutcome, BackendError>` (the trait default
  for `run` is `NotImplemented`).
* `backend::BackendError` — `NotInstalled(
  BackendKind)`, `IncompatibleConfig(String)`,
  `NotImplemented`, `Io(io::Error)`,
  `WatchdogTimeout(u32)`, **`Spawn(String)`**,
  **`ApiSocket(String)`**, **`Asset(String)`**,
  **`AuditLog(String)`**. The four bolded variants
  were added in Phase 3.3 for the real
  `run()` pipeline's failure modes.
* `backend::GvisorBackend` — Phase 3.7's real
  backend (✅ in Chapter 5). `check_available`
  resolves the configured `runsc` path (or
  `probe_on_path("runsc")`) and returns `Ok(())`
  if the file exists,
  `BackendError::NotInstalled(Gvisor)` otherwise.
  `run()` spawns `runsc run --bundle <dir> <id>`
  with the BICERA rootfs and a programmatically-
  generated OCI `config.json`. ptrace mode only
  in v0.1; the v0.2 KVM mode and the `runsc
  exec` fast path are deferred.
* `backend::FirecrackerBackend` — Phase 3.3's
  real backend. The Linux-only `run()`
  implementation lives in
  `firecracker.rs` (`#[cfg(all(target_os = "linux",
  target_arch = "x86_64"))]`); the struct is
  here. On Windows, the `WslBridge` (see below)
  takes the place of `FirecrackerBackend`.
* `backend::ContainerdBackend` — Phase 3.4's
  real backend (✅ in Chapter 5). Same probe
  shape as `GvisorBackend`; `run()` uses the
  `ctr` CLI shim (`ctr run --rm`) on Linux with
  a vanilla Alpine image. The v0.1 contract is
  one container per `Command`; the v0.2 CRI
  gRPC fast path (one sandbox, N commands) is
  shared with Phase 3.7.
* `backend::NoopBackend` — the test stub and
  the fallback in `detect_backend()`. Always
  passes `check_available`; `run()` returns
  `NotImplemented`. Its `kind()` is `Containerd`
  so the auto-detection prefers a real backend.
* `backend::detect_backend() -> Box<dyn
  RuntimeBackend>` — walks the preference order
  (gVisor → Firecracker → containerd) and
  returns the first backend whose
  `check_available` succeeds. On Windows, an
  override returns a `WslBridge` directly
  (see below); the original walker compiles on
  every target but skips the `FirecrackerBackend`
  arm on Windows because its `RuntimeBackend`
  impl is `#[cfg]`-gated.

**Phase 3.3 — real execution: `firecracker.rs` + `wsl_bridge.rs`**
* `firecracker::FirecrackerAssets` — the kernel +
  rootfs + manifest triplet. `discover()` looks
  in `BICERA_FIRECRACKER_ASSETS` → the XDG cache
  dir (`$XDG_CACHE_HOME/bicera/firecracker-assets/`)
  → a `firecracker-assets/` relative to the
  binary. Each file is verified against the
  SHA-256 in `manifest.json` before use. The
  download is **out of band** (maintainer-side
  via `tools/build-rootfs.sh`); the runtime
  never hits the network.
* `firecracker::VmSpec` / `BootSource` / `Drive` /
  `Fs` — the Firecracker API config we PUT to
  the API socket. The 9p share `tag` is the
  literal string `"share"`; the kernel cmdline
  is `console=ttyS0 reboot=t panic=-1
  9pnet.virtio=1`; the rootfs is `is_read_only:
  true`. Unit-tested.
* `firecracker::wire::put_json` — hand-rolled
  HTTP/1.1 PUT over
  `std::os::unix::net::UnixStream`. No new HTTP
  dep. Tolerates a `BrokenPipe` /
  `ConnectionAborted` mid-response so the unit
  tests are race-free.
* `firecracker::RunGuard` — RAII newtype whose
  `Drop` kills the firecracker child and
  `remove_dir_all`s the temp share. Fires on
  every `?` path so failed runs don't leak KVM
  fds or temp dirs.
* `firecracker::write_cmd_share` /
  `read_share_result` — the 9p IPC. The
  guest's `/sbin/init` mounts the 9p share at
  `/etc/bicera/`, runs `cmd.sh` (a `#! /bin/sh`
  + `set -e` + the program+args line), and
  captures stdout / stderr / exit_code to
  files in the share for the host to read.
* `firecracker::RunAuditEntry` — the JSON
  audit log row. `run()` writes one per
  invocation to
  `cfg.audit_log_dir/<ts>-<id>.json` with the
  rendered `cmd.sh`, the kernel/rootfs SHA-256,
  the wall-clock duration, the exit code, the
  captured stdout/stderr, and the firecracker
  pid. This is the `SAFETY.md:82` "Mandatory
  audit log" property.
* `wsl_bridge::WslBridge` — the
  `#[cfg(target_os = "windows")]` Windows
  backend. `check_available` runs
  `wsl.exe --status` and asserts `Default
  Version: 2` + `Default Distribution`. `run`
  spawns `wsl.exe -- bash -lc "..."` to host the
  actual Firecracker invocation; the project
  should live in the WSL2 VFS
  (`~/projects/bicera-rs`), not on DrvFs
  (`/mnt/c/...`).
* `tools/build-rootfs.sh` — the maintainer-side
  script that builds the published rootfs.
  Downloads Alpine 3.19, replaces `/sbin/init`
  with the custom init (mounts 9p, runs
  `cmd.sh`, captures output, `poweroff -f`),
  packs an ext4 image, downloads the
  Firecracker-recommended `vmlinux-5.10`,
  writes a `manifest.json` with both SHA-256s.
  Linux host with sudo required.

**Host-side wiring (Phase 3.2 + 3.5)**
* The CLI exposes this via
  `bicera runtime {config,check,emit,run}`.
  `runtime config` prints the resolved config +
  the safety-floor verdict. `runtime check`
  probes the host for available backends (on
  Windows, reports the WSL2 bridge status,
  not the host's PATH — firecracker is never on
  Windows PATH). `runtime emit --in-path
  <genome.json> --out-dir <dir>` writes
  `<out_dir>/<genome_id>/<idx>.sh` per command
  plus a `manifest.json`. `runtime run
  --program <prog> [--args <a>...]` invokes
  the real `run()` — on Linux that boots a
  Firecracker microVM; on Windows the WSL
  bridge shells to WSL2 to host it.
* The server exposes the runtime config and
  auto-detected backend via
  `GET /api/runtime/status`, returning
  `{ network, storage, audit_log,
  meets_safety_floor, detected_backend,
  detected_backend_kind, audit_log_dir,
  cpu_millicores, memory_mb, wall_clock_seconds }`.
* The swarm coordinator carries
  `runtime: RuntimeConfig` on `SwarmConfig`
  (with `#[serde(default)]` for back-compat with
  older TOML/JSON). The coordinator logs the
  resolved config at startup and exposes it via
  `SwarmCoordinator::runtime_config()`. Per-step
  execution in the match loop is **live**
  (Phase 3.6, Chapter 5): `SwarmCoordinator::step`
  calls `backend.run_plan(...)` after the symbolic
  verdict; per-`Command` `RunAuditEntry`s are
  written with `genome_id` populated; runtime
  errors fall back to the symbolic verdict.

### `bicera-cli`

`bicera <cmd>` with subcommands `run`, `tournament`, `demo`, `inspect`, `train`, `serve`, `audit`, `integrity`, `tools`, **`runtime`**, **`cve-feeds`**, **`storage`**, `version`.

### `bicera-cve-feeds`

Chapter 5 — Phase 4 of `docs/runtime-sandbox.md`.
Real-world CVE data as seed material for the
defender's GA and the auditor's probe set.

* `parsers::parse_kev_catalog` / `parsers::parse_nvd_cve` —
  pure parsers for CISA KEV + NVD per-CVE JSON.
  KEV requires the `vulnerabilities` field
  (missing → `MissingVulnerabilities` error);
  NVD reads the `en` description and the
  v3.1/v3.0 CVSS in that order.
* `mapping::load_top_table` — load the bundled
  hand-curated top-table (10 representative
  CVEs in v0.1; the v0.2 plan target is 200).
  `TopTableEntry::to_cve_entry()` falls back to
  the keyword mapper when the maintainer hasn't
  classified the entry's trait bag.
* `refresh::refresh_kev_to` — idempotent
  write-through: `KEV JSON (text) → unified
  Vec<CveEntry> JSON (file)`. `RefreshReport`
  carries the timestamp + entry count for the
  CLI's summary.
* `keyword_mapping(&str) -> TraitBag` — the
  per-description mapping. The keyword set
  covers RCE, privilege escalation, persistence,
  exfiltration, lateral movement, encryption /
  ransomware, DoS / log clear, anti-analysis,
  and command & control. The v0.1 keyword set
  is conservative (empty bag = "skip"); v0.2
  adds the fuzzy-match fallback.
* `CveEntry::to_genome(GenomeId) -> Genome` —
  materialise the entry's trait bag as a BICERA
  `Genome`. This is the *only* function the
  defender and auditor need; both call it
  indirectly via `seed_from_cve` /
  `Probe::from_cve`.

### `bicera-storage`

Chapter 5 — Meta: persistence. v0.1 of the
Postgres backend for the memory graph,
leaderboard, and audit log. Opt-in
write-through; the in-memory mirror stays
the default until v0.2.

* `pool::Storage` — the top-level handle
  owning `sqlx::PgPool` (max 8 conns, 5s
  acquire timeout). Cheap to `clone`.
* `schema::init_db` — idempotent schema
  initialisation (4 tables, 6 indexes).
  `SCHEMA_SQL` is the source of truth;
  `tools/init-db.sql` is a byte-equal copy
  for operators (the
  `schema_sql_matches_tools_init_db_sql`
  test guards against drift).
* `memory::PostgresMemoryGraph` —
  `upsert_node` / `upsert_edge` (write-
  through), `read_all_nodes` /
  `read_all_edges` (server's
  `/api/swarm/:id/graph`), `node_count` /
  `edge_count`. The `node_from_observation`
  helper classifies tool / pathogen / other
  from an `Observation` (mirrors
  `bicera-memory::graph::classify_node`).
* `leaderboard::PostgresLeaderboard` —
  `insert` / `insert_batch` (single
  transaction), `recent` (per-job read),
  `count_for_job`. Idempotent via
  `ON CONFLICT (job_id, seed) DO UPDATE`.
* `audit::PostgresAuditLog` — `insert`
  (per-`Command` from the runtime's
  audit-log writer), `recent_for_genome`,
  `count_for_genome`.

### `bicera-cli` (updated)

The CLI is the operator-facing surface for the
new crates. v0.1 adds two new top-level
subcommands:

* `bicera cve-feeds {list,stats,refresh}` —
  the CVE-feeds operator interface. `refresh`
  is the parser/translator (the HTTP fetch
  lives in `tools/refresh.sh`); `list` and
  `stats` are read-side helpers.
* `bicera storage {init,migrate,stats}` —
  the persistence operator interface. The
  URL resolves `--url` flag >
  `BICERA_STORAGE_URL` env var. `init` is
  the idempotent schema initialiser;
  `migrate` reads a `TournamentResult` JSON
  file and inserts per-match rows into
  `leaderboard_entries`; `stats` is a row-
  count summary. The storage handlers are
  async (sqlx is async-only); the CLI builds
  a per-dispatch tokio runtime.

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
