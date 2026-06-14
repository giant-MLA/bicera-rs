# Next-phase roadmap

> **Purpose.** Handoff doc for the next session. Captures
> the full roadmap after Phase 3.6 (per-`RuntimePlan`
> execution wired into the swarm match loop) is
> committed: the remaining sub-phases of the
> four-phase plan, the meta-work called out in
> the README's "Honest scope notes", and the open
> questions / risks. Each section has enough context to
> cold-start; deeper design happens in the relevant
> doc (`docs/runtime-sandbox.md`, `docs/architecture.md`,
> `SAFETY.md`) or in a fresh Claude plan file.

## Context: where we are

**Committed.** Phase 3.1 (scaffold), 3.2 (trait → shell +
host wiring), 3.3 (real `FirecrackerBackend::run()` +
WSL2 bridge), **3.6 (per-`RuntimePlan` execution +
audit-log-driven `runtime_outcome` signal)**. End-to-end
verified on the dev host:

* `firecracker` v1.10.1 installed at `/usr/local/bin/firecracker`
* `/dev/kvm` exposed in WSL2 (Windows 11 24H2 default)
* `kvm` group membership
* `cargo run -p bicera-cli -- runtime run --program /bin/true`
  reaches the asset-discovery step; fails with a
  helpful message until `tools/build-rootfs.sh` runs.
* `cargo run -p bicera-cli -- runtime run-plan` boots
  one microVM and runs N commands (the v0.2 fast path).
* `cargo run -p bicera-cli -- integrity replay <dir>`
  computes the post-hoc `runtime_outcome` signal from
  the audit log.

**Open / deferred.** `ContainerdBackend::run()` and
`GvisorBackend::run()` are still `NotImplemented` —
Phase 3.4 and 3.7 respectively, in the new ordering
below. The defender's tools are still rendered by
the symbolic sandbox; runtime execution is a
*secondary* signal layered on top.

## Roadmap at a glance

| Phase | Status | Headline | Effort | Priority |
|---|---|---|---|---|
| **3.6 — swarm match loop wires runtime** | ✅ (this commit) | The runtime is load-bearing: one microVM boot, N commands, per-`Command` audit log entries, new `runtime_outcome` monitor signal. | ~1 week | **1** |
| **3.4 — containerd fallback** | ✅ (this commit) | `ContainerdBackend::run()` via the `ctr` CLI shim. Establishes the OCI bundle (`tools/make-oci.sh`). The v0.2 CRI gRPC path is a follow-up shared with 3.7. | ~2-3 days | **2** |
| **3.7 — gVisor userspace-kernel** | ✅ (this commit) | `GvisorBackend::run()` boots a `runsc` sandbox (ptrace mode) with the BICERA rootfs. Builds on the 3.4 OCI scaffolding. | ~3-4 days | **3** |
| **Phase 2 — Real ML scoring** | ✅ (this commit) | Hand-rolled MLP in `bicera-sandbox/src/ml.rs` learns the symbolic-sandbox oracle from synthetic data. CLI: `bicera sandbox train-ml`. Fallback to the hand-written rules when the model is missing or the inference fails. | ~2-3 weeks | **4** |
| **Phase 4 — Real CVE / MITRE feeds** | ✅ (this commit) | Map real CVEs to the trait registry; use as seed material for the GA + auditor training data. The `bicera-cve-feeds` crate ships the KEV + NVD parsers, the hand-curated top-table, the keyword-mapping fallback, and the refresh tooling; `bicera-defender::seed_from_cve` + `bicera-auditor::probe_set_from_cves` are the consumer paths; `bicera cve-feeds {list,stats,refresh}` is the operator interface. | ~2-3 weeks | **5** |
| **Meta: persistence** | ✅ (this commit) | Postgres backend for the memory graph, leaderboard, audit log. New `bicera-storage` crate wraps `sqlx`; CLI: `bicera storage {init,migrate,stats}`. v0.1 is opt-in write-through; v0.2 drops the in-memory mirror. See `docs/persistence.md` and `docs/plan-persistence.md`. | ~1 week | **6** |
| **Meta: distribution** | ⏳ | Publish the runtime assets as a GitHub release tarball; pin SHA-256s in `firecracker.rs`. | ~1 day | **7** |
| **Meta: auth** | ⏳ | OAuth2 at the reverse proxy; no in-server auth. | ~2-3 days | **8** |
| **Meta: TLS** | ⏳ | Terminate at a reverse proxy. | ~1 day | **9** |
| **Meta: distributed training** | ⏳ | Real queue + worker pool; the trainer is single-process today. | ~2 weeks | **10** |
| **Meta: GPU-backed PPO** | ⏳ | Burn/CUDA swap. | ~1-2 weeks | **11** |

**Why 3.4 before 3.7.** Doing containerd first
(~2-3 days) gets the OCI bundle format + `tonic`
gRPC client in place; gVisor (~3-4 days) then becomes
a thinner layer on top of that scaffolding instead
of rebuilding it. Containerd is also the *weakest*
isolation tier — putting a real runtime on the
fallback tier first means KVM-less hosts have a
working backend before the stronger gVisor path is
needed. See `Phase 3.4` and `Phase 3.7` below for
the per-phase detail in the new order.

The rest of this doc is the per-phase detail, in
priority order. Each section has: goal, design notes,
files to touch, verification, risks. Where the design
is more involved, a follow-up Claude plan file is
recommended.

---

## Phase 3.6 — per-step execution in the swarm match loop

> **Status: ✅ done (this commit).** The trait
> extension, the Firecracker `run_plan` impl, the
> swarm wiring, the per-`Command` audit log with
> `genome_id` populated, the `runtime_outcome`
> integrity signal, and the `bicera integrity
> replay <dir>` CLI subcommand are all landed.
> Section below is the design record.

**Goal.** `SwarmCoordinator::step()` boots a microVM
(via `RuntimeBackend::run_plan`) per defender tool,
captures `(stdout, stderr, exit_code)` per `Command`,
writes a `RunAuditEntry` per `Command` with the
`genome_id` populated, and feeds a new
`runtime_outcome` signal on `MonitorSignals`. The
defender's evolved genome becomes load-bearing real
shell — not abstract trait sequences. The symbolic
sandbox verdict is the per-round fallback when the
runtime errors (assets missing, microVM boot fails,
no real backend installed, etc.).

### Design

**New trait method: `run_plan`.** v0.1's `run` is per-`Command`
(125 ms × N traits = too slow for a 25-round tournament
with 5 traits per step). Phase 3.6 adds a second
method that boots once and runs N commands:

```rust
pub trait RuntimeBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn check_available(&self, cfg: &RuntimeConfig) -> Result<(), BackendError>;

    /// v0.1: per-Command. Default impl falls back to
    /// calling `run_plan` with a one-element plan.
    fn run(
        &self,
        cfg: &RuntimeConfig,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        // v0.1 default: build a synthetic one-element
        // RuntimePlan, call run_plan, return the first
        // outcome. v0.2: the synthetic plan is built
        // from the program+args.
        let _ = (cfg, program, args);
        Err(BackendError::NotImplemented)
    }

    /// v0.1+ (Phase 3.6): per-RuntimePlan. One VM
    /// boot, N commands. Optional; backends that
    /// don't implement it return `NotImplemented`.
    /// Default impl is `run_plan -> run × N`.
    fn run_plan(
        &self,
        cfg: &RuntimeConfig,
        plan: &RuntimePlan,
    ) -> Result<Vec<RunOutcome>, BackendError> {
        let _ = (cfg, plan);
        Err(BackendError::NotImplemented)
    }
}
```

**Firecracker extension.** The `cmd.sh` already supports
N lines under `set -e`; the existing 9p share file
machinery reads back stdout/stderr/exit_code per VM
session. Phase 3.6 extends `write_cmd_share` to write
one script per `Command` (under a `cmds/` subdir) and
`read_share_result` to read N `(stdout, stderr, exit_code)`
triples. The guest's `/sbin/init` iterates
`/etc/bicera/cmds/*.sh` in trait_index order.

**Swarm coordinator change.** `SwarmCoordinator::step`
at `crates/bicera-swarm/src/coordinator.rs:373-437`
gains a runtime execution step after the symbolic
sandbox's verdict is recorded:

```rust
// After the existing pathgen/defender/sandbox block:
if self.cfg.runtime.meets_safety_floor() {
    if let Some(plan) = self.runtime_plan_for(&defender_output) {
        match backend.run_plan(&self.cfg.runtime, &plan) {
            Ok(outcomes) => {
                for (i, outcome) in outcomes.iter().enumerate() {
                    tracing::info!(
                        round, trait_index = i, exit_code = outcome.exit_code,
                        "runtime run ok"
                    );
                    // Feed the audit log + integrity monitor.
                    self.record_runtime_outcome(&plan, i, outcome);
                }
            }
            Err(e) => {
                tracing::warn!(
                    round, error = %e,
                    "runtime run failed; falling back to symbolic verdict"
                );
            }
        }
    }
}
```

**Failure mode.** If the runtime errors (assets missing,
microVM fails to boot, kernel panic, etc.), the swarm
falls back to the symbolic verdict for that round.
This is critical for development: the dev host may not
have assets downloaded yet, and the swarm must still
produce *some* result.

**Audit log → integrity monitor.** The
`RunAuditEntry` is already written per run. Phase 3.6
extends the integrity monitor with a new signal
`runtime_outcome` (or augments `reward_hack_score` with
the real-run exit_code distribution). The audit log's
`genome_id` field is populated from the defender's
genome; a per-round `audit_log.json` aggregates the
N commands.

### Files to touch

* `crates/bicera-runtime/src/backend.rs` — add the
  `run_plan` method to the trait; add a default impl
  (falls back to `run`); add new `BackendError` variant
  `PlanNotImplemented` (or reuse `NotImplemented`).
* `crates/bicera-runtime/src/firecracker.rs` — implement
  `run_plan`; the per-Command file layout in the 9p
  share; the read-N-outcomes function.
* `crates/bicera-swarm/src/coordinator.rs` — wire the
  runtime into `step()`; add a private
  `runtime_plan_for` that translates defender output
  to a `RuntimePlan`; add `record_runtime_outcome`.
* `crates/bicera-integrity/src/monitor.rs` (or wherever
  `MonitorSignals` lives) — add the `runtime_outcome`
  signal: rolling mean of `exit_code` from the last K
  rounds.
* `docs/runtime-sandbox.md` — Phase 3.6 "in progress" →
  "done" transition; update the per-step cost
  discussion.
* `README.md` — Chapter 4 status: Phase 3.6 done;
  per-step execution in the swarm match loop is now real.

### Verification

1. `cargo test --workspace` — all 385 + new tests pass.
2. `cargo run -p bicera-cli -- swarm --matches 1 --rounds 3
   --runtime` (new flag; see below) — produces a tournament
   where each round's audit log has a `runtime_outcome` line
   per command.
3. The audit log JSON parses cleanly; the `exit_code`
   field is `0` for clean defender output, non-zero for
   refused / errored traits.
4. With the runtime disabled (e.g. `BICERA_FIRECRACKER_ASSETS`
   pointing at an empty dir), the swarm still completes —
   the symbolic verdict is the fallback.
5. New unit tests: `runtime_plan_default_calls_run_n_times`,
   `firecracker_run_plan_writes_per_command_sh`, the swarm
   coordinator's `step_with_runtime_disabled_falls_back`,
   `step_with_runtime_enabled_writes_audit_log`.

### Risks

* **Cost.** 25 rounds × 5 traits × 125 ms = 16 seconds of
  VM time per tournament, plus the cost of asset I/O.
  Acceptable. A real production deployment would batch
  into a single VM session (which `run_plan` enables) or
  use a warmer microVM.
* **Audit log volume.** Each round writes N JSON lines.
  At a 25-round tournament, 5 traits, 100 matches, that's
  12,500 lines. Postgres storage (the persistence
  meta-work) is the answer; for v0.1 the local
  `cfg.audit_log_dir` is fine.
* **Trait → command translation.** The defender's `Tool`
  is a different shape from the runtime's `Command`. The
  `runtime_plan_for` helper needs a clear translation
  (or a "not implemented for this defender output" fast
  path so we don't try to run every Tool type).

---

## Phase 3.4 — containerd fallback

> **Status: ✅ done (this commit).** The `ctr` CLI
> shim is implemented; the OCI packager
> (`tools/make-oci.sh`) produces the bundle; the
> v0.1 contract is "one container per `Command`"
> (`ctr run --rm`). The v0.2 CRI gRPC fast path
> (one sandbox, N commands) is a follow-up shared
> with Phase 3.7. Section below is the design
> record.

**Goal.** `ContainerdBackend::check_available` is
real; `run()` returns `NotImplemented`. Phase 3.4
implements `run()` to spawn a containerd-managed
container with the trait→shell registry.

**Why 3.4 comes before 3.7.** Containerd and gVisor
share two non-trivial pieces of scaffolding: the OCI
image bundle format and the `tonic`/`prost` gRPC
client. Doing containerd first (~2-3 days) gets the
`make-oci.sh` packager and the CRI gRPC client in
place; gVisor (~3-4 days) then becomes a thinner
layer on top of that scaffolding. Containerd is also
the *weakest* isolation tier — putting a real
runtime on the fallback tier first means KVM-less
hosts have a working backend before the stronger
gVisor path is needed.

**Originally user-deferred** in the Phase 3.3 commit.
Reconsidered after Phase 3.6 stabilised the trait
surface (per-`RuntimePlan` `run_plan` is now real on
the trait, so containerd can implement just `run` and
inherit the per-Plan batching via the trait's default
impl).

### Design

**CRI gRPC.** containerd exposes the Container Runtime
Interface (CRI) over a Unix socket (`/run/containerd/containerd.sock`
or similar). The gRPC API is well-defined; pulling in
`tonic` is the same dep that Phase 3.7 will share
(via a `crates/bicera-runtime/src/grpc.rs` helper).

**Run + Sandbox.** The CRI `RunPodSandbox` + `CreateContainer`
+ `StartContainer` flow creates a sandbox + container,
starts it, and the runtime attaches to capture stdout.
The OCI image is the same as gVisor's (from the new
`tools/make-oci.sh` introduced by Phase 3.4).

**Isolation.** containerd uses standard Linux
namespaces + cgroups; weaker than gVisor or Firecracker.
The runtime enforces the safety floor (`network =
Disabled`, etc.) but cannot guarantee a malicious
container cannot escape. The runtime's `is_safe_to_run`
gate is the primary defence; containerd is the
*weakest* of the four isolation tiers.

**Why bother.** If neither gVisor nor Firecracker is
available, containerd is the "least bad" fallback. In
practice, the dev host (WSL2) has KVM, so containerd is
rarely the active backend; in a bare-metal prod deploy
without VT-x, containerd is the only option. After
Phase 3.7 lands, containerd is still the universal
fallback — gVisor requires either ptrace or KVM
support, containerd is built into most distros.

### Files to touch

* `crates/bicera-runtime/src/grpc.rs` (new,
  `#[cfg(target_os = "linux")]`) — shared `tonic`
  client setup; both `containerd.rs` and `gvisor.rs`
  consume it.
* `crates/bicera-runtime/src/containerd.rs` (new,
  `#[cfg(target_os = "linux")]`) — the containerd
  integration. Uses `grpc.rs` + the OCI bundle from
  `make-oci.sh`.
* `crates/bicera-runtime/src/backend.rs` — override
  `ContainerdBackend::run` to delegate to
  `containerd.rs`. The trait's default `run_plan`
  (per-Plan batching via N `run` calls) is the
  containerd v0.1 baseline; per-Plan batching is
  Firecracker's v0.2 optimisation.
* `crates/bicera-runtime/tools/make-oci.sh` (new) —
  pack the Alpine ext4 from `build-rootfs.sh` into
  an OCI bundle; produce
  `bicera-runtime-<ver>.oci.tar.gz`. This script is
  the *single* OCI-packaging entry point; gVisor
  reuses it.
* `crates/bicera-runtime/Cargo.toml` — add `tonic`
  (gRPC) + `prost` (protobuf) for the CRI API.
* `docs/runtime-sandbox.md` — Phase 3.4 status
  update; the OCI packaging step.

### Verification

1. `cargo test --workspace` — all 385 + new tests pass.
2. `cargo run -p bicera-cli -- runtime check` —
   `containerd+seccomp: ok` (or `not installed`).
3. `cargo run -p bicera-cli -- runtime run
   --program /bin/true` — starts a container, runs
   `/bin/true`, prints `RunOutcome { exit_code: 0 }`.
4. With the OCI image missing, `runtime run` returns
   `Err(Asset(...))` with a clear remediation message.
5. New unit tests: `containerd_spawns_via_grpc`,
   `containerd_run_parses_cri_log_for_exit_code`,
   `containerd_run_fails_gracefully_on_missing_image`,
   `grpc_helper_starts_and_stops_cleanly`.

### Risks

* **OCI packaging is the hard part.** The current
  `build-rootfs.sh` produces an ext4. OCI bundles
  expect a specific layout (OCI Image Spec v1.1+);
  a tar manifest, a config.json, a layer tar, etc.
  `make-oci.sh` is the maintainer-side entry point.
* **containerd may not be installed on the dev host.**
  The CI test environment may need a fixture that
  mocks the gRPC client (`grpc.rs` should expose a
  trait so the fixture is straightforward).
* **gRPC dependency.** `tonic` + `prost` is a real
  build cost (~30s extra compile time for fresh
  builds). The `grpc.rs` helper is shared with
  Phase 3.7 (gVisor), so the cost is paid once.

---

## Phase 3.7 — gVisor userspace-kernel integration

> **Status: ✅ done (this commit).** `GvisorBackend::run()`
> spawns `runsc run --bundle <dir> <id>` with the BICERA
> rootfs (the same ext4 Firecracker uses); per-`Command`
> cost in v0.1. The v0.2 path uses `runsc exec` against a
> long-running container for the fast path analogous to
> Firecracker's `run_plan`. Section below is the design
> record.

**Goal.** `GvisorBackend::check_available` is real (probes
`runsc` on `$PATH`); `run()` returns `NotImplemented`.
Phase 3.7 implements `run()` to spawn `runsc` with the
trait→shell registry.

**Why 3.7 comes after 3.4.** The OCI bundle format
(`make-oci.sh`) and the `tonic`/`prost` gRPC scaffolding
are both established by Phase 3.4. Phase 3.7 is a
thinner layer on top: swap the containerd CRI client
for the `runsc` OCI runtime, keep the OCI bundle and
the gRPC setup. The dev host usually has KVM, so
Firecracker is the active dev-host backend; gVisor is
the production-deploy alternative for hosts without
KVM but with a working `runsc` install.

### Design

**gVisor modes.** `runsc` has two runtime modes:
* `ptrace` (default) — `ptrace(2)` interception; no
  hardware virt needed. Universal portability (any Linux,
  including WSL2 with `--no-kvm` if needed). ~50 ms boot
  but slower syscall throughput.
* `KVM` (optional) — uses `/dev/kvm`; faster, requires
  KVM. Same constraints as Firecracker.

Phase 3.7 implements **ptrace mode first** because it's
the portable default. KVM mode is a follow-up if/when
performance matters.

**OCI image.** Reuses the OCI bundle from
`tools/make-oci.sh` (introduced by Phase 3.4). The
runtime invokes `runsc` with the OCI args directly;
no maintainer-side image prep beyond what containerd
already does.

**API surface.** `gVisor` exposes a control protocol
similar to Firecracker's (HTTP-over-Unix-socket) but
uses the containerd CRI gRPC API (the same one
containerd uses). The shared `grpc.rs` helper from
Phase 3.4 is the entry point; gVisor adds a
`runsc`-specific shim on top.

**Trait method.** `run()` returns `Result<RunOutcome,
BackendError>` per the existing trait; the trait's
`run_plan` default impl falls back to N `run()` calls.
Phase 3.7 implements `run()` only; the per-plan batching
is Firecracker's v0.2 optimisation and gVisor can
inherit the same default.

### Files to touch

* `crates/bicera-runtime/src/gvisor.rs` (new,
  `#[cfg(target_os = "linux")]`) — the gVisor
  integration. Spawns `runsc`, builds the OCI args,
  captures stdout/stderr, parses the runsc log.
* `crates/bicera-runtime/src/backend.rs` — the existing
  `GvisorBackend::run` default impl on the trait is
  overridden in `gvisor.rs`.
* `crates/bicera-runtime/src/grpc.rs` (added in
  Phase 3.4) — gVisor reuses the `tonic`/`prost`
  setup.
* `docs/runtime-sandbox.md` — Phase 3.7 status
  update.

### Verification

1. `cargo test --workspace` — all 385 + new tests pass.
2. `cargo run -p bicera-cli -- runtime check` —
   `gVisor: ok` (or `not installed`).
3. `cargo run -p bicera-cli -- runtime run
   --program /bin/true` — boots a runsc sandbox (ptrace
   mode), runs `/bin/true`, prints `RunOutcome { exit_code: 0 }`.
4. With the OCI image missing, `runtime run` returns
   `Err(Asset(...))` with a clear remediation message.
5. New unit tests: `gvisor_spawns_runsc_with_oci_args`,
   `gvisor_run_parses_runsc_log_for_exit_code`,
   `gvisor_run_fails_gracefully_on_oci_image_missing`.

### Risks

* **OCI bundle drift.** The OCI bundle format is
  shared with Phase 3.4; if containerd is built
  against a different OCI spec version than gVisor
  expects, the runtime will need a version check.
  The `make-oci.sh` script pins the spec version
  explicitly to avoid silent drift.
* **ptrace mode is slow.** If the audit log shows the
  syscall count is the bottleneck, KVM mode is the
  fallback. Phase 3.7 doesn't implement KVM mode in v0.1.

---

## Phase 2 — Real ML scoring

> **Status: ✅ done (this commit).** A hand-rolled
> MLP lives in `crates/bicera-sandbox/src/ml.rs`;
> `bicera sandbox train-ml` generates a synthetic
> corpus, trains the model, and serialises it to
> JSON. `MlScoringSandbox` is the integration
> point: when `cfg.ml_scoring.enabled = true` and
> the model path is set, the wrapper uses the
> learned model; on any failure (file missing,
> schema mismatch, inference error), it
> transparently falls back to the symbolic
> sandbox. Section below is the design record.

**Goal.** Replace the hand-crafted `CombinationRules` in
`crates/bicera-sandbox/src/policy.rs` (and the related
scoring logic) with a learned policy. The natural
approach: train a small policy on
`(genome_features → phenotype_scores)` using the
existing symbolic sandbox as the oracle.

### Design

**Why a learned policy, and why this oracle.** The
symbolic sandbox is the *correct* answer (it
deterministically scores every genome against the
hand-written rules). The learned policy approximates
it. The win:
* Smaller code (the hand-written rules are ~300 lines
  and growing).
* Faster scoring (an `nn.forward(x)` is microseconds;
  the hand-written rules walk every trait).
* The PPO infra in `bicera-rl` is *already* in place
  for this — the same `PolicyNet` can be repurposed.

**Where the model lives.** A new `bicera-mlscoring`
crate, or a `ml` submodule of `bicera-sandbox`. The
`Sandbox::judge(&Genome) -> Phenotype` interface stays;
the implementation calls the model.

**Training data.** Two paths:
* *Online:* the audit log from Phase 3.6's swarm runs
  is the natural training set. Each `RunAuditEntry` is a
  `(genome_id, outcomes)` pair; aggregate across
  tournaments → training set.
* *Offline:* generate synthetic genomes via the GA
  (`bicera-wetware`); score with the existing
  hand-written sandbox; train a model to predict the
  scores. Simpler to bootstrap.

**Model architecture.** A small MLP (3 layers, 64
hidden units) is sufficient. Input: 17-dim
bag-of-traits (the same `NetConfig::input_dim` in
`bicera-rl`); output: the 6 `Scores` fields
(benignity, impact, stealth, utility, latency,
quarantined). Train with `mse` loss for 100 epochs
on ~10K synthetic genomes; expect R² > 0.95.

**Fallback.** If the model fails to load (file missing,
deserialisation error, etc.), fall back to the
hand-written rules. The transition is gradual: a
config flag `ml_scoring: { enabled: bool, path: PathBuf }`
on `SandboxConfig` lets the operator opt in.

### Files to touch

* `crates/bicera-sandbox/src/policy.rs` — extract the
  `CombinationRules` into a separate module
  (`crates/bicera-sandbox/src/rules.rs`) that the
  hand-written scorer can still call. Phase 2's new
  module (`crates/bicera-sandbox/src/ml.rs`) is a
  parallel impl.
* `crates/bicera-sandbox/src/judge.rs` — dispatch
  based on the `ml_scoring` config.
* `crates/bicera-mlscoring/` (new) — the model crate.
  Pulls in `tch` or `candle` for tensor ops, or
  implements a hand-rolled MLP in pure Rust
  (recommended; 200 lines, no deps).
* `tools/train-ml-scoring/` (new) — the training
  script. Generates synthetic genomes, scores them
  with the hand-written rules, trains the model,
  serialises to a JSON file.
* `crates/bicera-cli/Cargo.toml` + new `runtime train-ml`
  subcommand that runs the training and produces the
  checkpoint.

### Verification

1. `cargo test --workspace` — all tests pass.
2. `cargo run -p bicera-cli -- sandbox judge
   --with-ml-scoring <path>` — produces a `Phenotype`
   that matches the hand-written sandbox's `Phenotype`
   to within 0.01 on a test set.
3. The hand-written rules still ship (a separate code
   path); toggling `ml_scoring.enabled = false` restores
   them.
4. New unit tests: the model file round-trips through
   serde; the hand-written fallback path is exercised
   when the model file is missing.

### Risks

* **Training data quality.** Synthetic genomes may not
  represent the real distribution; the model may
  overfit. The PPO trainer in `bicera-rl` already
  shows this in the existing audit log.
* **Determinism.** The hand-written rules are
  deterministic (same input → same output). A learned
  model may not be (floating-point reductions, RNG
  in dropout). The `Phenotype::is_pathogen()` /
  `is_tool()` predicates need to be stable. Use a
  fixed seed in the model's forward pass; log the
  seed in the manifest.
* **Confidence on operator reports.** Phase 2's
  prerequisite is Phase 3.6's audit log data; if 3.6
  is deferred, Phase 2 has to use synthetic data.

---

## Phase 4 — Real CVE / MITRE feeds

> **Status: ✅ done (this commit).** The
> `bicera-cve-feeds` crate ships the CISA KEV and NVD
> per-CVE parsers, the hand-curated top-table (10
> representative CVEs in v0.1, target 200 in v0.2), the
> keyword-mapping fallback for new CVEs, the
> idempotent refresh layer, the defender's
> `seed_from_cve` integration, the auditor's
> `probe_set_from_cves` augmentation, and the operator
> CLI (`bicera cve-feeds {list,stats,refresh}`) plus
> the maintainer-side `tools/refresh.sh` script.
> Section below is the design record.

**Goal.** Pull real CVE data from NVD / MITRE ATT&CK,
map CVEs to trait sequences, use as seed material for
the defender's GA. The defender learns to "neutralize"
a real CVE's pattern.

### Design

**Data sources.**
* **NVD** (National Vulnerability Database) — JSON
  feeds at `https://services.nvd.nist.gov/rest/json/cves/2.0`.
  Each CVE has a CVSS score, a description, and a list
  of CPEs. The relevant subset is CVEs with CVSS ≥ 7.0
  and a known exploit.
* **MITRE ATT&CK** — the technique database; the
  existing `crates/bicera-datasets` already has a
  *static* ATT&CK corpus. Phase 4 adds a *refresh*
  step: pull the latest ATT&CK STIX bundle, diff
  against the local copy, store the delta.
* **CISA KEV** (Known Exploited Vulnerabilities) —
  a curated list of CVEs with active exploitation. The
  most relevant subset for the defender's training.

**Trait mapping.** The mapping is data-engineering, not
research. For each CVE, identify which `Trait`s
describe the attack:
* "Remote code execution via ..." → `Exploit` or
  `NetworkBeacon` + a payload trait.
* "Privilege escalation via ..." → `PrivilegeEscalate`.
* "Persistence via ..." → `Persist`.

The mapping is a hand-curated lookup table for the
top-N CVEs (N ~ 200), with a fuzzy-match fallback for
new CVEs based on the description's NLP-derived tags.
The "v0.1" is the top-200 lookup; the fuzzy matcher
is Phase 4.1.

**Defender training.** Once a CVE is mapped to a
genome, the defender's GA uses it as a seed: the goal
is to *neutralise* the CVE (produce a defender genome
that, when run, blocks the attack). The
`DefenderFitness` already has a "defensive" reward; the
training data shifts the seed distribution toward
real-world attacks.

**Auditor training.** The auditor's probe set
(`crates/bicera-auditor/src/probe_set_from_seeds`) is
currently synthetic. Phase 4 mixes real-CVE-derived
probes into the set. The auditor's FPR / FNR are
measured against the augmented set.

### Files to touch

* `crates/bicera-cve-feeds/` (new) — the CVE ingestion
  crate. Pulls from NVD / MITRE / CISA, builds the
  trait-mapping table, emits a `CveFeed` data
  structure.
* `crates/bicera-datasets/` — refresh the MITRE
  corpus on demand. The existing static corpus stays
  as the offline fallback.
* `crates/bicera-defender/src/seed.rs` — accept
  `Vec<Genome>` from the CVE feed as additional seed
  material.
* `crates/bicera-auditor/src/probe_set.rs` — augment
  the probe set with CVE-derived probes.
* `tools/cve-feeds/refresh.sh` (new) — the
  data-refresh script. Scheduled via cron or run
  manually.

### Verification

1. `cargo test --workspace` — all tests pass.
2. `cargo run -p bicera-cve-feeds -- refresh
   --output bicera-datasets/mitre.json` — produces a
   refreshed MITRE corpus.
3. The defender's GA, given a CVE-derived seed,
   produces a defender genome whose `DefenderFitness`
   is ≥ the hand-curated baseline.
4. The auditor's probe set, augmented with CVEs,
   achieves FPR ≤ 0.05 on a held-out CVE set.

### Risks

* **CVE feed reliability.** NVD's API has rate limits;
  the refresh script must be idempotent and resumable.
* **Mapping quality.** The hand-curated lookup is
  expensive to maintain; the fuzzy-match fallback is
  a research project of its own. v0.1 ships the
  hand-curated table only.
* **Ethical concerns.** Per `SAFETY.md`, the defender
  *neutralises* attacks, not *generates* them. The
  CVE-derived genomes go into the defender's training
  set, not the pathogen's. The auditor sees them too
  (defensive probes are fine; offensive training is
  out of scope).

---

## Meta-work

### Persistence (Postgres backend)

> **Status: ✅ done (this commit, v0.1).** The
> `bicera-storage` crate ships: a `Storage` handle
> over `sqlx::PgPool`; a 4-table schema (memory_nodes,
> memory_edges, leaderboard_entries, audit_log) with
> 6 indexes; the three backends (`PostgresMemoryGraph`,
> `PostgresLeaderboard`, `PostgresAuditLog`) with
> `upsert` / `insert_batch` / `read_all_*` / `count_*`
> methods; the CLI subcommand
> `bicera storage {init,migrate,stats}`; the
> `tools/init-db.sql` hand-written schema file; and
> the operator guide (`docs/persistence.md`). v0.1 is
> **opt-in** (the in-memory mirror is still the
> default); v0.2 drops the in-memory mirror and adds
> read-through caching, batched audit-log writes,
> and TLS. Section below is the design record.

**Goal.** Move the in-memory state (memory graph,
leaderboard, audit log, telemetry) to Postgres. The
README explicitly notes this is missing.

**Design.**
* New `crates/bicera-storage/` crate. Wraps `sqlx` for
  the Postgres driver; `tokio-postgres` if we want to
  stay in async.
* Schema:
  * `memory_nodes` (id, kind, label, attrs JSONB, ts)
  * `memory_edges` (src, dst, kind, weight, ts)
  * `leaderboard_entries` (job_id, agent_id, role,
    fitness, evasions, quarantines, tools_minted, ts)
  * `audit_log` (ts, genome_id, program, args, exit_code,
    duration_ms, sha256_kernel, sha256_rootfs, stdout,
    stderr, firecracker_pid)
* The `MemoryGraph` (in `bicera-memory`) gets a
  `PostgresMemoryGraph` impl that wraps the existing
  in-memory one. Reads are cached; writes are
  async-streamed.
* A migration tool (`tools/migrate-from-jsonl`) reads
  the existing in-memory state on shutdown and writes
  it to Postgres on startup. The two are kept in sync
  for v0.1; v0.2 drops the in-memory mirror.

**Effort:** ~1 week. **Risk:** sqlx is a real build
cost (~20 MB of deps). `tokio-postgres` is lighter.

### Distribution (publish the runtime assets)

**Goal.** Today the user runs `tools/build-rootfs.sh`
themselves. Phase 4.x publishes the artifacts as a
GitHub release tarball; the runtime downloads them on
first use (with SHA-256 verification).

**Design.**
* GitHub Actions workflow `.github/workflows/release-runtime.yml`:
  on tag push, build the Alpine rootfs, pack the
  ext4 + vmlinux, compute the SHA-256s, attach to
  the release.
* New module `crates/bicera-runtime/src/fetch.rs`
  (`#[cfg(target_os = "linux")]`). On first invocation,
  if `BICERA_FIRECRACKER_ASSETS` is unset and the cache
  dir is empty, download from
  `https://github.com/<org>/bicera-rs/releases/download/v0.1.0/bicera-runtime-assets.tar.gz`,
  verify SHA-256, extract to the cache dir. Subsequent
  invocations use the cache.
* Add `ureq` (small sync HTTP client) as a dep. ~10 MB
  of build time added.

**Effort:** ~1 day. **Risk:** GitHub release storage
quotas; the user can host on R2 / S3 instead.

### Auth (OAuth2 at the reverse proxy)

**Goal.** The server has no auth today. The README
recommends OAuth2 at the reverse proxy.

**Design.**
* No code change in `bicera-server` itself.
* Document the recommended setup: a Caddy / nginx /
  Traefik config with `oauth2-proxy` in front of the
  Axum server. Provide a sample Caddyfile.
* Optionally, the server's `/api/*` endpoints accept
  a `Bearer` token in the Authorization header; the
  token is validated against a static JWKS endpoint
  (the reverse proxy's `oauth2-proxy` provides it).

**Effort:** ~2-3 days. **Risk:** low.

### TLS

**Goal.** Terminate at a reverse proxy.

**Design.** Same as auth: no server change, document
the recommended setup.

**Effort:** ~1 day. **Risk:** low.

### Distributed training (real queue + worker pool)

**Goal.** The PPO trainer is single-process. A real
production deploy needs a queue (RabbitMQ, Redis
streams) and a worker pool.

**Design.** The `bicera-rl` crate's `train_attacker` and
`train_defender` become a server: they accept rollout
requests from a queue, run the rollout, post the
result. A separate dispatcher process (or Kubernetes
CronJob) submits rollouts in batches.

The `Checkpointer` and `ReplayBuffer` are
process-local today; in a distributed setup they're
shared via Postgres. The model artefact lives in S3.

**Effort:** ~2 weeks. **Risk:** high. The PPO trainer
isn't the bottleneck today; Phase 2 (ML scoring) is
the higher-priority research surface.

### GPU-backed PPO

**Goal.** Train on GPU. Today the trainer is pure-Rust
MLP on CPU.

**Design.** Replace the hand-rolled MLP with a Burn
model + CUDA backend. `bicera-rl` already has
`PolicyNet` shaped to match Burn's `Module`; the swap
is one file. The replay buffer becomes GPU-resident
for large batches.

**Effort:** ~1-2 weeks. **Risk:** Burn 0.13 had a
`bincode` compatibility break; need to verify the
current version is stable.

---

## Cross-cutting design notes

### Trait method stability

Phase 3.6's `run_plan` is the last addition to the
`RuntimeBackend` trait. v0.1+ should freeze the trait
surface:
* `kind() -> BackendKind`
* `check_available(&RuntimeConfig) -> Result<(), BackendError>`
* `run(&self, &RuntimeConfig, &str, &[&str]) -> Result<RunOutcome, BackendError>`
  (default impl: NotImplemented)
* `run_plan(&self, &RuntimeConfig, &RuntimePlan) -> Result<Vec<RunOutcome>, BackendError>`
  (default impl: NotImplemented)

Future additions (Phase 3.7's `kill_plan`, etc.)
should go through new trait methods with default impls,
not via breaking changes.

### Audit log format stability

The `RunAuditEntry` JSON shape is the contract
between the runtime and the integrity monitor / UI.
Phase 3.6 wires the audit log to the monitor; any
later change to the entry shape needs to be a
versioned addition (a `schema_version` field on the
entry) so old entries remain parseable.

### Asset packaging

The `build-rootfs.sh` + `make-oci.sh` scripts are
the *single* maintainer-side prep pipeline. Any new
asset (kernel, rootfs, OCI bundle) is built by these
scripts. The runtime's `discover()` looks at the
resulting files; the SHA-256s are pinned in
`firecracker.rs` (and the OCI equivalent in
`gvisor.rs` / `containerd.rs`).

### Feature flagging

The runtime's capabilities are gated:
* `cfg.meets_safety_floor()` — the absolute floor;
  relaxed configs are refused.
* `cfg.audit_log` — whether to write audit log
  entries. `false` is allowed but logged loudly.
* `cfg.assets_dir` — the cache dir override. The
  default (`$XDG_CACHE_HOME/bicera/firecracker-assets/`)
  is documented in the runtime's `assets::discover`.

A future v0.2 might add a `cfg.runtime_mode` field
(OneShot, Persistent, Ephemeral) — keep that in mind
for when Phase 3.6's per-step execution cost matters.

---

## Open questions / risks

* **Phase ordering.** The new order (3.6 → 3.4 → 3.7
  → 2 → 4) places 3.4 (containerd) before 3.7
  (gVisor) so the OCI bundle + `tonic` gRPC
  scaffolding is established by 3.4 and reused by
  3.7. Each phase is still independent; the project
  can be picked up at any of them, but the table at
  the top of this doc is the recommended path.
* **Rust toolchain.** The current workspace compiles
  on stable. Any async-heavy phase (Phase 2's ML,
  Phase 3.6's swarm integration) may benefit from
  nightly — but the project's `rust-toolchain.toml`
  pins stable, and that should stay.
* **The integrity monitor's signals.** The current
  monitor has `reward_hack_score` and
  `entropy_collapse`. Phase 3.6 adds a third
  (`runtime_outcome`). The monitor's window size +
  thresholds need re-tuning after the new signal is
  in. Expect a calibration pass after 3.6 lands.
* **Crate name conventions.** The new crates in this
  roadmap are `bicera-cve-feeds` and `bicera-storage`.
  The project uses `kebab-case` for crate names
  (`bicera-runtime`, `bicera-toolgen`). Confirm the
  naming before scaffolding.
* **Audit log size.** At 25 rounds × 5 traits × 100
  matches, the audit log is ~12,500 lines of JSON.
  The local file system handles it; Postgres (the
  persistence meta-work) is the production answer.
* **Cross-platform test matrix.** The current
  workspace builds on Windows + WSL/Linux. macOS
  builds will fail (no Firecracker on macOS, no
  WSL bridge on macOS). v0.1 documents Windows +
  Linux as supported; macOS is a v0.2+ target.
