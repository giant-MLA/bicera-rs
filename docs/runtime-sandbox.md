# Real execution sandbox — design doc (Phase 3)

This document is the design spec for **Phase 3** of
the four-phase plan: replacing the symbolic sandbox
with a real execution layer. The plan as a whole is
recorded in `docs/chapter-three-plan.md`; the
implementation is in `crates/bicera-runtime/`.

> **Status.** This is a *design* document. v0 of
> `bicera-runtime` is a scaffold: configuration,
> backend selection, threat model, and the public
> API surface. The actual gVisor / Firecracker
> integration is Phase 3.2+. **Current
> progress.** Phase 3.2 shipped the trait →
> shell registry (`bicera-runtime::shell`),
> `RuntimeEmitter`, three concrete backends
> (`GvisorBackend` with real `runsc` PATH probing;
> `FirecrackerBackend` and `ContainerdBackend` as
> probe-only stubs), `detect_backend()`, and the
> host-side wiring (`SwarmConfig::runtime`,
> `bicera runtime {config,check,emit}`,
> `/api/runtime/status`).
>
> **Phase 3.3 in progress.** `FirecrackerBackend::run()`
> now actually boots a microVM on Linux + x86_64
> (`crates/bicera-runtime/src/firecracker.rs`):
> writes a `cmd.sh` to a 9p share, PUTs the
> machine-config + boot-source + drive + 9p fs to
> the Firecracker API socket, issues
> `InstanceStart`, captures stdout/stderr/exit_code
> from the share, and writes a JSON line to
> `cfg.audit_log_dir`. The wire protocol is
> hand-rolled over `std::os::unix::net::UnixStream`
> (no new HTTP dep). Asset packaging is
> download-on-first-use with SHA-256-verified
> `manifest.json`; see
> `crates/bicera-runtime/tools/build-rootfs.sh`
> for the maintainer-side rootfs prep.
>
> **Windows hosts.** The Windows binary is a
> transparent shim: `WslBridge` (`wsl_bridge.rs`,
> `#[cfg(target_os = "windows")]`) takes the place
> of `FirecrackerBackend` and spawns
> `wsl.exe -- bash -lc "..."` to host the actual
> Firecracker invocation. The project should live
> in the WSL2 VFS (`~/projects/bicera-rs`), not on
> DrvFs (`/mnt/c/...`). The bridge's status field
> on `/api/runtime/status` is a future addition;
> v0.1 reports the same `BackendKind::Firecracker`
> as the Linux path.
>
> **Honest scope notes (v0.1).**
> * The trait has a `run_plan` method (one microVM
>   boot, N commands). The default impl iterates
>   `run × N`; Firecracker overrides it for the
>   one-boot fast path. **Phase 3.6+ shipped.**
> * `ContainerdBackend::run()` is live (Phase 3.4+).
>   v0.1 uses the `ctr` CLI shim (`ctr run --rm`)
>   with a vanilla Alpine image.
> * `GvisorBackend::run()` is live (Phase 3.7+).
>   v0.1 uses the BICERA rootfs (same ext4 as
>   Firecracker) with the OCI bundle interface
>   (`runsc run --bundle <dir> <id>`). The
>   trait's default `run_plan` iterates `run × N`
>   (one container per `Command`); v0.2 will
>   switch to `runsc exec` for the one-sandbox-
>   many-commands fast path.
> * Per-step execution in the swarm match loop is
>   live (Phase 3.6+ shipped). The swarm carries
>   `runtime: RuntimeConfig` and a `backend:
>   Option<Box<dyn RuntimeBackend>>` field; the
>   match loop calls `backend.run_plan` after the
>   symbolic verdict, with the symbolic verdict as
>   the per-round fallback when the runtime errors.

## Why

The pre-Phase-3 design was symbolic at every layer
by design. The `Trait` enum was the safety
boundary — narrow abstract operations, no real
shell, no real network, no real I/O. The
four-phase plan lifts the system out of the
abstract, layer by layer:

1. **Real tool emission** — `bicera-toolgen` (shipped)
2. **Real ML scoring** — planned
3. **Real execution sandbox** — *this document*
4. **Real CVE / MITRE feeds** — `bicera-cve-feeds`
   (shipped; see `docs/next-phase-roadmap.md` Phase 4)

Phase 3 is the architectural shift: the safety
boundary moves from the `Trait` enum to the
**sandbox** itself. The trait enum is still narrow
— that's part of what makes the system tractable —
but the *judgement* of a trait now runs on a real
OS in a real container / VM, with real syscalls,
real I/O, and a real (capped) process tree.

## Threat model

The runtime defends against the following
threats. New threats are added as new variants of
[`ThreatModel`](../crates/bicera-runtime/src/threat.rs);
the runtime refuses to run a command that would
manifest a `Critical` threat, and gates `High`
threats behind an explicit operator opt-in.

| Threat | Severity | Default behaviour |
|---|---|---|
| Outbound network | Critical | Refused. |
| Inbound network | Critical | Refused. |
| Privilege escalation | Critical | Refused. |
| Persistent write | High | Opt-in. |
| Fork bomb | High | Opt-in. |
| FD exhaustion | Medium | Logged. |
| Memory exhaustion | Medium | Logged. |
| Wall-clock timeout | Low | Logged. |

The "Refused" threats correspond to the **absolute
floor** in `SAFETY.md`: no network-reachable attack
code, no working exploits, no bypass of security
controls, no privileged operations. The
"Opt-in" threats correspond to the things the
operator may need for legitimate uses (writing
artifacts to disk for the toolgen pipeline is a
"Persistent write" — gated but supported).

## Sandbox tech — decision matrix

| Backend | Strength | Cost | Notes |
|---|---|---|---|
| **gVisor (runsc)** | Syscall-level isolation. Userspace kernel intercepts every syscall. | ~50 ms startup, ~10-30% syscall overhead. | **Preferred.** Most mature userspace-sandbox for OCI images. |
| **Firecracker** | MicroVM. Separate kernel. Strongest isolation. | ~125 ms startup, ~30 MB memory overhead. | Best when the operator needs a *real* kernel boundary (e.g. untrusted user-mode code). |
| **containerd + seccomp + apparmor** | Namespaces + syscall filter. | <10 ms startup, ~1% overhead. | **Fallback** when gVisor / Firecracker aren't available. Weaker isolation; the runtime enforces `seccomp` + `apparmor` to compensate. |

The runtime's auto-detection tries gVisor first,
then Firecracker, then containerd. The operator
can pin a specific backend via
`RuntimeConfig::backend`.

## Configuration

`RuntimeConfig` (in `crates/bicera-runtime/src/config.rs`)
is the single source of truth for the runtime
parameters. The defaults implement the safety
floor in `SAFETY.md`:

| Field | Default | Safety-floor meaning |
|---|---|---|
| `network` | `Disabled` | "No outbound network by default" |
| `storage` | `Ephemeral` | "No persistent state outside the sandbox" |
| `bind_mount` | `None` | (only consulted when `storage = BindMount`) |
| `limits.cpu_millicores` | `1000` | "1 CPU" |
| `limits.memory_mb` | `512` | memory cap |
| `limits.wall_clock_seconds` | `30` | watchdog timeout |
| `limits.pids_max` | `64` | anti-fork-bomb |
| `limits.fd_max` | `256` | anti-FD-exhaustion |
| `audit_log` | `true` | "Mandatory audit log" |
| `audit_log_dir` | `bicera-runtime/audit/` | (configurable) |

`RuntimeConfig::meets_safety_floor()` is the gate:
the runtime refuses to start a run whose config
violates the floor. The operator can override
individual properties with explicit flags
(`--allow-outbound`, `--allow-persistent`, etc.),
but each override is logged to the audit trail.

## Public API

```rust
use bicera_runtime::{RuntimeConfig, BackendKind, NoopBackend, RuntimeBackend};

let cfg = RuntimeConfig::default();
assert!(cfg.meets_safety_floor());

// Auto-detect the best available backend.
let backend: Box<dyn RuntimeBackend> = match detect_backend() {
    Some(b) => b,
    None => Box::new(NoopBackend),
};

// Run a command in the sandbox. (Phase 3.2+; v0
// returns `BackendError::NotImplemented` for any
// non-trivial command.)
let outcome = backend.run(&cfg, "echo", &["hello"])?;
```

## Windows hosts via WSL2

The runtime is a Linux-native crate (`#[cfg(all(
target_os = "linux", target_arch = "x86_64"))]` on
the `firecracker.rs` module). On Windows, the
runtime's `detect_backend()` is overridden to
return a `WslBridge` (in `wsl_bridge.rs`,
`#[cfg(target_os = "windows")]`), which is a
`RuntimeBackend` impl that shells to WSL2:

* `check_available` runs `wsl.exe --status` and
  asserts `Default Version: 2` + `Default
  Distribution: <name>`. The status is surfaced in
  `/api/runtime/status` as a future addition; v0.1
  reports the same `BackendKind::Firecracker` as
  the Linux path.

* `run` builds a `wsl.exe -- bash -lc "..."` line
  that cd's into the WSL2-side project path and
  invokes `./target/debug/bicera runtime run
  --program <prog> --args <args>`. The inner
  binary does the actual firecracker invocation
  on the Linux side; the Windows binary is just a
  stream-forwarder.

The project should live in the WSL2 VFS, e.g.
`~/projects/bicera-rs`, **not** on DrvFs
(`/mnt/c/...`). DrvFs is dramatically slower for
`target/` churn and has the well-known Windows-
side file-watcher race. The bridge uses
`BICERA_WSL_PROJECT_PATH` (a Windows path) and
converts it via `wsl.exe wslpath` to spawn the
inner binary from the WSL2 VFS.

Per-subcommand behaviour on Windows:

| Subcommand | Behaviour |
|---|---|
| `runtime config` | Pure data, runs natively on Windows. |
| `runtime check` | Reports WSL2 bridge status (not the host's PATH). |
| `runtime emit` | Writes the staging dir to a Windows path; the bridge translates. |
| `runtime run` | Spawns `wsl.exe` to host the actual VM. |

## Asset packaging

The runtime does **not** download assets in the
build graph (no `build.rs`, no `curl` in the
runtime crate). The kernel + rootfs are
**out-of-band** assets, published as a GitHub
release and cached locally. The discovery order
is:

1. `cfg.assets_dir` (set via `BICERA_FIRECRACKER_ASSETS` or `--assets-dir`)
2. The user cache dir (`$XDG_CACHE_HOME/bicera/firecracker-assets/`, with `~/.cache/...` fallback)
3. `./firecracker-assets/` relative to the current executable

The runtime verifies each file against the
SHA-256 in `manifest.json` before use. To build
the assets locally (maintainer side), run:

```bash
VER=3.19.1 ./crates/bicera-runtime/tools/build-rootfs.sh
```

The script downloads Alpine 3.19, replaces
`/sbin/init` with the BICERA guest init, packs an
ext4 rootfs, downloads the Firecracker-
recommended `vmlinux-5.10`, and writes a
`manifest.json` with both SHA-256s. **v0.1 of
this script is intended to be run on a Linux
host with sudo.** (Windows is not a supported
build environment for the rootfs; build on a
Linux VM / WSL / bare-metal and copy the
artifacts into the WSL2 asset cache.)

## Phasing

### Phase 3.1 — design (this document + scaffold) ✅

* `bicera-runtime` crate scaffolding.
* `RuntimeConfig`, `BackendKind`, `ThreatModel`.
* `meets_safety_floor()` gate.
* No actual sandbox integration.

### Phase 3.2 — trait → shell + gVisor probe ✅

* Trait → shell registry (`shell::Command` +
  `is_safe_to_run` gate + per-variant mappings
  for all 15 `Trait` variants).
* `RuntimeEmitter` (`emit` + `write_scripts`).
* Three concrete backends with `check_available`
  probes; gVisor (`runsc`) is real, Firecracker /
  containerd are stubs per user direction.
* `detect_backend()` walks PATH in preference
  order.
* Host-side wiring: `SwarmConfig::runtime`,
  `bicera runtime {config,check,emit}`,
  `/api/runtime/status`.

### Phase 3.3 — Firecracker `run()` + WSL2 bridge 🔄

* `firecracker.rs` (`#[cfg(target_os = "linux")]`):
  full `RuntimeBackend::run()` implementation —
  PUT machine-config + boot-source + drive + 9p
  fs to the API socket, issue `InstanceStart`,
  capture stdout/stderr/exit_code from the share,
  write a JSON audit line.
* `wsl_bridge.rs` (`#[cfg(target_os = "windows")]`):
  `WslBridge` shells to WSL2 to host the
  Firecracker invocation; the Windows binary
  becomes a transparent shim.
* Hand-rolled HTTP/1.1 PUT over
  `std::os::unix::net::UnixStream` (no new HTTP
  dep).
* Hand-rolled `RunGuard` with `Drop` for
  process / temp-dir cleanup on every `Err`
  path.
* `tools/build-rootfs.sh` for the maintainer-side
  rootfs prep.

### Phase 3.4 — containerd fallback ✅

* `ContainerdBackend::run()` is live on Linux. v0.1
  uses the `ctr` CLI shim (`ctr run --rm` with a
  vanilla Alpine image); the trait's default
  `run_plan` iterates `run × N` (one container per
  `Command`).
* `tools/make-oci.sh` packs the BICERA-built ext4
  into an OCI bundle for air-gapped dev hosts. The
  runtime doesn't pull from a registry at v0.1;
  the maintainer can `ctr images import` the
  bundle and use a pinned image via
  `RuntimeConfig::containerd_image` (v0.2).
* The v0.2 CRI gRPC fast path (`RunPodSandbox` +
  `CreateContainer` + `StartContainer` + `ExecSync`)
  is shared with Phase 3.7. The shared scaffolding
  is a `crates/bicera-runtime/src/grpc.rs` helper
  (v0.2) that the `tonic` + `prost` deps unlock.
* Isolation: standard Linux namespaces + cgroups +
  seccomp + AppArmor; weaker than gVisor or
  Firecracker. The safety floor is enforced; the
  primary defence is the `is_safe_to_run` gate
  (refused traits never reach the runtime).

### Phase 3.5 — host-side tool wiring ✅ (Phase 3.2 work)

* `bicera-swarm` gained a `runtime: RuntimeConfig`
  field on `SwarmConfig`. The coordinator logs the
  resolved config at startup; per-step execution
  ships in Phase 3.6.
* `bicera-cli` gained `bicera runtime
  {config,check,emit,run}` for single-step runs,
  and `bicera integrity replay <dir>` for the
  post-hoc audit-log signal.
* `bicera-server` exposes a `/api/runtime/status`
  endpoint so the UI can show the active backend.

### Phase 3.6 — per-step execution in the swarm match loop ✅

* The coordinator wires `runtime.run_plan` into
  the per-step match loop. Each round boots a
  single microVM (or calls `detect_backend()
  .run_plan(...)`); the Firecracker fast path
  runs N commands per boot. The v0.1 per-`Command`
  cost is gone.
* A `run_plan` trait method lets the coordinator
  batch a `RuntimePlan`'s commands into a single
  VM session; the default impl iterates `run × N`
  so backends that haven't implemented it yet
  keep working.
* The audit log is fed into the integrity monitor
  (`bicera-integrity`): a new `runtime_outcome`
  signal is computed post-hoc via
  `bicera integrity replay <dir>`. The live
  monitor's `reward_hack_score` and
  `entropy_collapse` signals still gate selection
  as before.
* The swarm's fallback contract is critical: a
  runtime error (assets missing, microVM fails to
  boot, `NotImplemented` from a backend that
  hasn't shipped `run` yet) leaves the symbolic
  verdict as the per-round result. The dev host
  may not have assets downloaded yet; the swarm
  must still produce a tournament.

### Phase 3.7 — gVisor userspace-kernel integration ✅

* `GvisorBackend::run()` is live on Linux + x86_64.
  v0.1 uses the OCI bundle interface:
  `runsc run --bundle <dir> <container-id>` with
  the BICERA-built ext4 mounted as the rootfs
  (the same rootfs Firecracker uses; the OCI
  `config.json` is generated programmatically).
* The trait's default `run_plan` iterates
  `run × N` (one container per `Command`). The
  v0.2 path uses `runsc exec` against a
  long-running container for the one-sandbox-
  many-commands fast path analogous to
  Firecracker's `run_plan`.
* Mode: v0.1 uses `ptrace` (the default; works
  on any Linux + x86_64 with `runsc` installed).
  v0.2 will add KVM mode (`runsc --platform=kvm`).
* Build dependency: `runsc` on `$PATH` (or
  `GvisorBackend::with_explicit_path(...)`). The
  `cargo run -p bicera-cli -- runtime check`
  subcommand probes for it.

## Open questions

* **What does a `Genome → shell command` mapping
  look like in practice?** The trait enum is
  abstract; some traits don't have a natural shell
  equivalent (`LogClear { target }` could be
  `wevtutil cl $target` on Windows, but a Linux
  sandbox would need a different translation). v1
  keeps the mapping in a small registry inside
  `bicera-runtime`; v2 may grow a dedicated
  `RuntimeAdapter` trait.
* **What's the test target?** The runtime runs
  against a target the operator provides. v1
  defaults to a tiny Alpine image with `nginx` and
  a writable `/tmp/`. v2 will bundle a small
  intentionally-vulnerable test target so the
  auditor and the runtime can be exercised
  end-to-end without external dependencies.
* **What about Windows?** gVisor supports
  Windows; Firecracker is Linux-only; containerd
  works on both. The v1 default is Linux. Windows
  is Phase 3.5+.

## Safety review cadence

This document is reviewed:

* On every Phase 3.x release.
* Whenever a new threat is added to
  [`ThreatModel`](../crates/bicera-runtime/src/threat.rs).
* Whenever the operator relaxes a safety-floor
  property (the audit log records the relaxation;
  the safety doc is updated to match).
* Whenever the user requests a change to the
  safety posture.

The last review date is in the git log of
`docs/runtime-sandbox.md`.

## v0.2 — Concurrent runtime pool (Chapter 7)

Phase 3.6 ships a single-threaded `RuntimeBackend::run_plan`
per defender-tool plan; the swarm's match loop calls it
once per pair. v0.2 lifts that to a bounded thread-pool
so the swarm's match loop can dispatch many plans per
round in parallel — the structural foundation for the
"100 simultaneous Firecracker VMs" ask.

### The pool

`bicera-runtime::pool::RuntimePool` is a `Clone`-able
handle that wraps an `Arc<dyn RuntimeBackend>` plus a
`RuntimeConfig`. The single entry point is

```rust
pub fn run_plans_concurrent(
    &self,
    plans: &[RuntimePlan],
) -> Result<(Vec<PoolOutcome>, PoolStats), PoolError>
```

The pool:

* **Capped**: never spawns more than
  `cfg.max_concurrent` workers (default 1 — the v0.1
  sequential contract).
* **Order-preserving**: the output `Vec<PoolOutcome>`
  matches the input `&[RuntimePlan]` index-for-index
  so the swarm can pair outcomes back to defender tools.
* **Partial-failure tolerant**: a failing plan lands as
  `PoolOutcome::Err(e)` and the surviving plans still
  run; the round never aborts.
* **Sync, not async**: uses `std::thread::scope` (Rust
  2024) so workers see the same `&[RuntimePlan]` slice
  without `Send + 'static` plumbing.
* **Sequential fast path**: when
  `max_concurrent == 1`, the pool skips the thread
  machinery entirely; this is the v0.1 contract and
  the default for operators who haven't opted in.

### The budget

`ResourceBudget::from_config(&cfg)` derives
`max_concurrent × (cpu_millicores, memory_mb)` from the
runtime config. The server surfaces this on
`/api/swarm/:id/runtime-plan` so the operator can see
the implied footprint before launching a swarm.
`is_well_formed()` rejects `max_concurrent == 0` (a
safety-floor violation that would deadlock the pool).

### The wiring

`SwarmCoordinator::step` collects every
`RuntimePlan` produced by the round's `run_pair` calls
(via the per-pair `runtime_plan_for` helper) into a
`Vec<RuntimePlan>`, then fires the pool once at the
end of the round. The per-pair call site still routes
through `self.backend.run_plan` for the v0.1
per-pair-outcome contract; the v0.2 layer is the
*additional* round-level concurrent dispatch. The
server refreshes the per-job `last_pool_stats` and
cumulative counters in the round-update loop.

### The endpoint

```text
GET /api/swarm/:id/runtime-plan
```

Returns the per-job `RuntimeConfig`, the derived
`ResourceBudget`, the most recent `PoolStats`, and
the cumulative pool stats. 404 for unknown jobs. The
Yew UI's **Runtime** view auto-fetches this on every
`SwarmProgress` event so the counters tick in
realtime.

### What v0.2 is *not*

> **Updated for v0.4.** The first half of this
> paragraph is no longer accurate. As of v0.4 the
> Firecracker backend boots many microVMs in parallel
> from a single `run_plans_parallel` call — see
> `crates/bicera-runtime/src/firecracker.rs` and the
> new `RuntimeBackend::run_plans_parallel` trait method.
> The v0.3 *VM-reuse* work (keep N VMs alive across
> many plans) is still pending; v0.4 boots a fresh
> microVM per plan, but does so concurrently. The
> v0.2-era concern that "a 100-worker pool with 100
> single-VM boots is still 100 sequential Firecracker
> boots" is replaced by: "100 plans in one
> `run_plans_parallel` boots up to
> `cfg.max_concurrent` VMs simultaneously, the
> remainder queueing on a boot semaphore."

Real **per-VM reuse** (one VM stays alive across many
plan calls — the v0.3 `WorkerPool` fast path that
pays the boot cost N times instead of N×M) is still
the v0.3 work. The v0.1 `run_plan` boots a single VM
per plan call. v0.4 keeps that shape but fans out
across plans: N concurrent VM boots per round,
bounded by `cfg.max_concurrent`.

## v0.2.1 — Host detection + concurrent WslBridge (Chapter 8)

v0.2 lifted the Linux-side pool to bounded
concurrency. v0.2.1 lifts the **Windows** side
two ways: (1) the runtime probes the host on
startup and exposes a typed `HostInfo` so the
operator can see what would run, and (2) the
`WslBridge` (the Windows-side shim that drives
WSL2) gets its own concurrent-dispatch path with
bounded `wsl.exe` fan-out, a per-call peak
counter, and a JSONL audit log on the Windows
side that the server drains into the existing
`audit_log` Postgres table.

### The probe

`bicera-runtime::host::detect_host()` runs once at
server startup and returns a `HostInfo` with the
cross-platform snapshot:

| Field | Meaning |
| --- | --- |
| `kind` | `NativeLinux` / `Wsl2` / `NoVirtWindows` |
| `kvm` | `Available` / `Missing` / `NotOpenable` (Linux only) |
| `ncpu`, `mem_mib` | online CPUs and total RAM |
| `suggested_backend` | `Gvisor` / `Firecracker` / `Containerd` / `WslBridge` |
| `suggested_reason` | one-line human explanation |
| `wsl_available`, `wsl_default_distro` | Windows-side WSL2 detection (registry probe) |
| `proc_version`, `in_container` | Linux-side probes (DrvFs `/proc/version`, `/.dockerenv`) |

The suggestion logic (`suggest_backend`) picks:

* **`Firecracker`** — native Linux + KVM available
* **`Gvisor`** — native Linux without KVM (the safe fallback when nested virt isn't there)
* **`Gvisor`** — WSL2 even with KVM, because the Hyper-V VSP has Firecracker caveats that aren't worth the operational risk in dev
* **`WslBridge`** — Windows without any Linux runtime, when WSL2 is installed

### The bridge

The `WslBridge`'s v0.2.1 layer adds:

* **`with_max_concurrent(n)`** — the per-`run_plan` fan-out cap. Mirrors the v0.2 pool's `max_concurrent` knob so the per-plan and per-round concurrency budgets are consistent.
* **`peak_concurrency()`** — `AtomicUsize` + CAS loop; surfaces the bridge's observed in-flight `wsl.exe` count for the `/api/host/status` panel.
* **`project_path()` resolution** — the four-step cascade the bridge uses to find the WSL2-side `cd` target:
  1. Explicit pin (`with_project_wsl_path`)
  2. `BICERA_WSL_PROJECT_PATH` env var
  3. `wsl.exe wslpath -a <cwd>` (the canonical way to bridge a Windows path to its WSL2 VFS path)
  4. cwd verbatim (last resort — only works if the project is already on the WSL2 VFS)
* **`run_plan` override** — sequential fast path (max == 1 || n == 1), `std::thread::scope` concurrent path (max > 1), first-error-wins, per-`Command` audit log entry. Each worker atomically pulls a command index, runs it, writes its audit entry, and returns the outcome to a `Vec<Mutex<Option<RunOutcome>>>` slot that the dispatcher assembles in input order.

### The audit log

The bridge writes a JSONL line per `Command` to
`cfg.audit_log_dir/wsl-bridge-audit.jsonl` (Windows
side, append-only). The shape is:

```json
{"schema_version": 1, "kind": "wsl_bridge_run",
 "timestamp": "2026-06-15T12:34:56Z",
 "genome_id": 42, "command_index": 0,
 "program": "echo", "args": ["hi"],
 "ok": true, "error": null, "exit_code": 0,
 "duration_ms": 5, "stdout": "hi\n", "stderr": ""}
```

In v0.2.1 the bridge also buffers each `WslAuditRecord`
in a `Mutex<Vec<WslAuditRecord>>` (cap 10_000, drops
oldest on overflow). The server's per-round callback
drains the buffer via `RuntimeBackend::take_audit_records()`
on the `Box<dyn RuntimeBackend>` trait object (no downcast
needed — the trait's default impl is a no-op, only the
WslBridge overrides), converts each record to a
`bicera_storage::AuditEntry`, and bulk-inserts into the
`audit_log` Postgres table. The conversion is mechanical:
the WslBridge's shape is a subset of the v0.1 `RunAuditEntry`
the storage layer's `AuditEntry` mirrors. The three fields
the WslBridge doesn't have (kernel/rootfs SHA-256,
`firecracker_pid`) map to `None`.

The drain is best-effort: a Postgres insert failure
logs a warning and doesn't fail the round (matches
the v0.1 contract on `PostgresAuditLog::insert`).

### The endpoint

```text
GET /api/host/status
```

Returns the full `HostInfo`, the runtime's
auto-detected backend (one of `gvisor` /
`firecracker` / `containerd`), a
`concurrent_wsl_bridge: bool` flag (true iff
Windows + WSL installed — the v0.2.1 layer is
the active dispatch), and the operator-configured
`wsl_max_concurrent: Option<usize>` (so the UI can
show the configured value or fall back to the
bridge's own default of 4).

### The CLI flag

The server's binary and the `bicera serve`
subcommand both accept:

* `--wsl-project-path <WSL2 path>` (env `BICERA_WSL_PROJECT_PATH`)
* `--wsl-max-concurrent <N>` (env `BICERA_WSL_MAX_CONCURRENT`)

The server reads both, sets the matching env vars
on its own process before `detect_backend()`
constructs the bridge, and stores the values on
`AppState` so `/api/host/status` can surface them.
The full operator workflow is:

```bash
BICERA_WSL_PROJECT_PATH=/home/makubi/projects/bicera-rs \
    bicera serve --bind :18080 --wsl-max-concurrent 8
```

or, equivalently:

```bash
bicera serve --bind :18080 \
    --wsl-project-path /home/makubi/projects/bicera-rs \
    --wsl-max-concurrent 8
```

### What v0.2.1 is *not*

The per-Command audit log → Postgres wiring is
write-through only. Read-through (e.g. an
"audit log viewer" UI on top of `audit_log`) is
out of scope. Batched bulk-insert (sending
records in groups of N to amortise the per-call
overhead) is also future work; v0.2.1 inserts
one record at a time per round, which is fine
for the typical 1-attacker × 1-defender match
loop but doesn't scale to a 100 × 100 × 30
swarm's worth of audit rows without bulk-insert.
The bridge's `audit_buffer_cap` (10_000) is the
back-pressure valve: when the swarm outpaces the
drain, the oldest entries are dropped (with a
`tracing::warn!`).

Real VM reuse (per-worker VM pool) is the v0.3
work; v0.2.1 only solves the dispatch concurrency,
not the VM boot concurrency.

## v0.4 — Concurrent microVM boots (Chapter 10)

v0.2 lifted the dispatch to a bounded thread-pool;
v0.2.1 lifted the Windows-side bridge. Both kept
the v0.1 contract: one VM boots per `run_plan`
call, the pool's `max_concurrent` is a queue
depth, not a *simultaneous*-boot cap. v0.4 lifts
the per-VM contract too — `run_plans_parallel`
boots up to `cfg.max_concurrent` microVMs
**simultaneously**, gated by a per-backend
boot semaphore. The result: a 100-plan round
with `max_concurrent = 8` boots 8 microVMs at
a time, not 100 in series. The headline
"100 microVMs in 12 seconds instead of 100 ×
125 ms" is a *separate* result (v0.3 per-VM
reuse) — v0.4 is the necessary but not
sufficient step toward it.

### `run_plans_parallel` on the trait

The `RuntimeBackend` trait gains one new
method, with a default impl so every existing
backend keeps working:

```rust
fn run_plans_parallel(
    &self,
    cfg: &RuntimeConfig,
    plans: &[RuntimePlan],
) -> RunPlansOutcome
```

**Return type.** `RunPlansOutcome` is a new
struct with two fields:

* `results: Vec<Result<Vec<RunOutcome>,
  BackendError>>` — one entry per input plan,
  in input order. Per-plan failures land as
  `Err`; the batch never aborts mid-flight.
* `peak_concurrency: usize` — the high-water
  mark of simultaneous boot attempts. The
  default impl reports `1` for non-empty
  batches and `0` for empty ones. Backends
  with real parallel boots (Firecracker v0.4)
  report the high-water mark of their boot
  semaphore.

**Default impl.** The trait's default
implementation iterates `run_plan` × N in
input order. This is the v0.2-era contract
preserved for backends that haven't
overridden — NoopBackend, gVisor, containerd
in the v0.4 line. They run sequentially with
`peak_concurrency = 1`. v0.4.1 lifts gVisor
and containerd into the parallel path too
(see [[bicera-runtime-pooling]]).

**Why a trait method, not just a
`RuntimePool` change.** Backends know their
own resource ceiling — e.g. Firecracker wants
to cap *simultaneous* boot attempts so a
1000-plan round doesn't try to spawn 1000 KVM
processes at once. Putting the parallel loop
on the backend keeps that knowledge inside
the backend; the pool stays a thin
dispatcher. v0.4 lifts the v0.2-era
`std::thread::scope` fan-out from the pool
to the backend's own implementation; the
pool's `run_plans_concurrent` is now a
one-liner that calls the backend's batch
method.

### Firecracker's override

`FirecrackerBackend::run_plans_parallel`
(`crates/bicera-runtime/src/firecracker.rs`)
boots N microVMs in parallel, one per input
plan. The contract:

* **Order preservation.** The returned
  `RunPlansOutcome.results` is the same length
  as `plans` and indexed position-for-position.
  `results[i]` is the outcome for `plans[i]`,
  regardless of which VM finished first.
* **Partial-failure tolerance.** One plan
  returning `Err` does not abort the batch.
  The other VMs continue to their own outcomes
  (or their own errors).
* **Bounded resource use.** At any moment, at
  most `cfg.max_concurrent` VMs are *booting*
  (between the start of `run_plan` and the
  completion of the first guest command). A
  1000-plan round with `max_concurrent = 8`
  holds a working set of ~8 KVM slots + ~8 ×
  `cfg.limits.memory_mb` MB of RAM, not 1000.
  This is what makes the runtime safe to feed
  "100s of microVMs" at a host that doesn't
  have 100s of GB to spare.
* **Same per-VM contract.** Each plan still
  gets its own workdir, API socket, audit-log
  entry, and shutdown. The existing `run_plan`
  logic is reused unchanged — the parallel
  path is *only* a fan-out wrapper around it.

**The boot semaphore.** The
`cfg.max_concurrent` cap is enforced by an
`AtomicUsize` + CAS loop. Each worker
atomically claims a slot before booting a
VM:

```rust
loop {
    let observed = in_flight.load(Ordering::Acquire);
    if observed < cap {
        if in_flight
            .compare_exchange(observed, observed + 1, ...)
            .is_ok()
        { break; }
        continue;
    }
    std::thread::sleep(Duration::from_millis(2));
}
```

A thread that finds `>= cap` busy-waits
with a 2 ms back-off until a slot frees
up. The cap is `cfg.max_concurrent.max(1)
.min(n)` — the `.min(n)` is defensive
(there's no point having a semaphore of
100 when the batch is 3).

**`peak_concurrency` tracking.** v0.4.1
adds a second `AtomicUsize` that records
the high-water mark of `in_flight` over
the batch's lifetime. Each worker that
claims a slot runs a CAS loop on the peak
counter:

```rust
let mut observed = peak.load(Ordering::Acquire);
while cur > observed {
    match peak.compare_exchange(observed, cur, ...) {
        Ok(_) => break,
        Err(actual) => observed = actual,
    }
}
```

After `std::thread::scope` returns, the
backend loads `peak` and returns
`RunPlansOutcome { results, peak_concurrency:
peak.load(Acquire).max(1) }`. The `.max(1)`
floor is defensive: every worker that ran a
plan went through `in_flight.fetch_add(1)`,
so `peak >= 1` whenever `n > 0`.

**Empty-batch short-circuit.** The empty
input path returns
`RunPlansOutcome { results: Vec::new(),
peak_concurrency: 0 }` without spawning a
thread or claiming a slot.

**Safety-floor + network-policy short-circuits.**
A config that violates the safety floor (or
that has `network != Disabled`) returns N
identical `IncompatibleConfig` errors with
`peak_concurrency = 0` — we refused to boot
any VMs, so no peak was observed. The
short-circuit avoids a duplicate-copy of the
floor logic that `run_plan` already
per-thread-checks.

### What v0.4 is *not*

**v0.4 is concurrent boots, not amortised
boots.** v0.3's per-VM `ReusableBackend`
reuse is still pending for Firecracker. The
two are orthogonal:

* **v0.4 (concurrent):** N microVMs boot
  simultaneously. Boot cost is paid N
  times; the speedup is the parallelism.
* **v0.3 (amortised):** one VM stays alive
  across many plan calls. Boot cost is
  paid once; the speedup is the absence
  of repeated boots.

The "100 microVMs in 12 seconds instead
of 100 × 125 ms" win is a v0.3+ result.
v0.4 is a necessary but not sufficient
step. They're stackable: v0.4 gives
concurrent boots of fresh microVMs, v0.3
reuses each microVM, v0.4+v0.3 is the
production deployment.

**gVisor and containerd override
`run_plans_parallel`.** The v0.4.1 line
lifts both backends into the parallel
path. Each override uses the shared
`run_plans_parallel_fanout` helper in
`backend.rs` (the boot-semaphore +
CAS-loop pattern lives in one place; each
backend's override is the empty /
safety-floor / network-policy short-
circuits + the call to the helper with a
closure that calls `self.run_plan`). The
Linux-only test suite (3 contract tests
per backend) covers the empty batch, the
safety-floor rejection, and the
network-policy rejection. A mixed-backend
round where gVisor or containerd is the
active backend now runs in parallel, with
`peak_concurrency` capped at
`cfg.max_concurrent`.

**`WslBridge` is unchanged.** The Windows
bridge has its own `run_plan` (not a trait
impl, a custom method on the struct). The
v0.2.1 layer's concurrent dispatch covers
the Windows path; v0.4 lifts the Linux
path. v0.4.1's peak-concurrency thread is
about the `RunPlansOutcome` return type on
the trait, which `WslBridge` doesn't
override (it stays on the sequential
default).

### `peak_concurrency` semantics (v0.4.1)

The `PoolStats::peak_concurrency` field
now reports a real measured value, not an
upper bound. The v0.4-era expression
`self.max_concurrent().min(n).max(1)` is
gone. The contract:

* **Backends with real parallel boots
  (Firecracker):** `peak_concurrency` is
  the high-water mark of the boot
  semaphore over the batch's lifetime. For
  a 100-plan round with `max_concurrent =
  8` and 8 simultaneous KVM boots, the
  reported peak is `8`. For a 3-plan
  round with `max_concurrent = 8`, the
  reported peak is `3` (the cap is
  `.min(n)`).
* **Backends on the sequential default
  (gVisor, containerd, NoopBackend):**
  `peak_concurrency` is `1` for non-empty
  batches, `0` for empty ones. The default
  impl reports the sequential peak; the
  metric is honest.
* **Backends that error before any VM
  boots (Firecracker's safety-floor or
  network-policy short-circuits):**
  `peak_concurrency` is `0`. The
  short-circuit refused to boot, so no
  peak was observed.

The `RunPlansOutcome` struct is the
trait-level contract. `PoolStats` reads
`outcome.peak_concurrency` and surfaces it
on `/api/swarm/:id/runtime-plan` for the
Yew UI's Runtime view. The metric is
honest on the active backend; the v0.4-era
"upper bound" caveat is removed.

## v0.4.1 — Honour the contract on the metric
(Chapter 10.1)

`RunPlansOutcome` is the v0.4.1 lift. The
struct carries both the per-plan outcomes
and a measured peak. The default impl
returns `1` / `0` (sequential). The
Firecracker override tracks the boot
semaphore's real high-water mark with a
CAS loop. `RuntimePool::run_plans_concurrent`
forwards the peak to `PoolStats` so the
runtime-plan endpoint reports a real
metric on every backend. The four
`firecracker::tests::run_plans_parallel_*`
contract tests assert on `outcome.results`
and `outcome.peak_concurrency`; the two
`backend::tests::run_plans_parallel_default_*`
tests assert on the default's sequential
peak.

## v0.5 — Per-VM reuse (Chapter 11)

v0.4 / v0.4.1 give concurrent boots of
fresh microVMs. v0.5 gives *amortised*
boots: one microVM lives across many
`run_plan` calls, paying the ~125 ms
boot cost once instead of N times. The
two are orthogonal: v0.4 is "N VMs
booting simultaneously"; v0.5 is "1 VM
serving N calls sequentially". A
production deployment runs both
(`run_plans_parallel` for the cross-plan
fan-out + `ReusableBackend::prepare` for
the per-worker long-lived VM).

### `VmSession` — the long-lived microVM

The unit of reuse is `VmSession`, a
`pub(crate)` type in `firecracker.rs`:

* `VmSession::prepare(cfg, fc_path,
  assets) -> Result<VmSession>` — boot a
  fresh microVM. The firecracker child
  spawns; the API socket is created; the
  machine-config / boot-source /
  drives/rootfs / fs configs are PUT;
  `InstanceStart` is issued. The boot
  does *not* touch `next` or `cmd.sh` on
  purpose — the guest's init loop is left
  idle until the first `run_command` is
  the "prime". All cleanup-on-error paths
  follow the existing per-Plan style
  (kill child + remove workdir on every
  `?`).
* `VmSession::run_command(cfg,
  genome_id, program, args) ->
  Result<RunCommandResult>` — write
  `cmd.sh`, remove stale `done`, touch
  `next`, poll for `done` (20 ms
  interval), read result, build
  `RunOutcome` + `RunAuditEntry`. The
  per-command wall-clock cap comes from
  `cfg.limits.wall_clock_seconds`. On
  kernel panic, watchdog timeout, or
  read-share-result error, the function
  returns the partial result with
  `hit_resource_cap = true` (or
  `Err(...)`) and a `session_dead: bool`
  flag; the caller is expected to call
  `VmSession::shutdown` after the current
  `run_plan` finishes.
* `VmSession::is_alive(&mut self) -> bool`
  — `try_wait` on the child. The
  `WorkerPool` uses this between
  `run_plan` calls to detect a dead
  worker; a dead worker is replaced via
  `replace_dead_workers`.
* `VmSession::shutdown(self) -> Result<()>` —
  signal the guest to exit the polling
  loop (remove `next`), wait for the
  child to umount + poweroff, remove the
  workdir. Best-effort (errors are
  swallowed because the caller is going
  to drop the session anyway).
* `Drop for VmSession` — kill the child +
  remove the workdir. The safety net for
  panics and early returns; the explicit
  `shutdown` is the primary cleanup path.

### `ReusableBackend` for `FirecrackerBackend`

The v0.3 `ReusableBackend` subtrait (in
`backend.rs`) gains a real impl on
`FirecrackerBackend` (Linux + x86_64
only; the `#[cfg]`-gated struct + impl
are absent on Windows + macOS). The
trait's three methods:

* `prepare(&mut self)` — shut down any
  existing session (best-effort, in case
  of double-prepare), discover
  firecracker + assets, call
  `VmSession::prepare`, store the session
  in the slot. The lock is held across
  the shutdown to prevent concurrent
  `run_plan` from racing the replacement.
* `shutdown(&mut self)` — take the
  session out of the slot and call its
  `shutdown`. Idempotent.
* `is_alive(&self) -> bool` — `true` if
  no session (oneshot mode, the v0.4 /
  v0.4.1 contract), or if the session's
  child is still running. `false` on a
  dead child or a poisoned mutex. The
  `WorkerPool` uses this to detect dead
  workers.

The `FirecrackerBackend` struct gains
two Linux + x86_64 fields (gated):

* `session: Mutex<Option<VmSession>>` —
  the prepared microVM. `None` means
  oneshot mode.
* `boot_config: Mutex<RuntimeConfig>` —
  the config used at `prepare` time. Set
  via `with_config(cfg)` (constructor)
  or `set_boot_config(cfg)` (setter). The
  `run` and `run_plan` trait methods
  continue to take `&RuntimeConfig` as
  a parameter; the boot config is
  independent.

The new constructors on
`FirecrackerBackend`:

* `with_config(cfg: RuntimeConfig) ->
  Self` — construct with an explicit
  boot config. The `WorkerPool` factory
  uses this to give each worker its
  own config.
* `set_boot_config(&self, cfg:
  RuntimeConfig)` — set the boot config
  in place on an existing backend.
  Idempotent.

### The reuse path in `run_plan`

The trait's `run_plan` method (Linux +
x86_64) now checks for a pre-prepared
session at the top:

```rust
if let Ok(mut session_slot) = self.session.lock() {
    if let Some(session) = session_slot.as_mut() {
        // Reuse path: run N commands on the
        // live VM, return. The VM stays alive
        // for the next run_plan call.
        for cmd in &plan.commands {
            // ... session.run_command ...
        }
        return Ok(outcomes);
    }
}
// One-shot path (no prepared session):
// VmSession::prepare + run N + shutdown.
```

The reuse path doesn't call `shutdown`
at the end — the VM stays alive for the
next call. If the session dies mid-run
(VM panic, watchdog kill), it's taken
out of the slot, shut down, the
remaining commands are marked as
skipped, and the function returns. The
next `run_plan` call sees `None` and
falls back to the one-shot path.

### What v0.5 is *not*

* **Not a replacement for v0.4.** v0.4
  boots N microVMs concurrently; v0.5
  reuses one microVM. A mixed round
  (e.g. `run_plans_parallel` + prepared
  workers) would need the runtime to
  choose: v0.4 wins on batch throughput
  (concurrent), v0.5 wins on per-call
  cost (amortised). The current
  `RuntimePool` uses v0.4 only; the
  `WorkerPool` (v0.3) is the v0.5 entry
  point. v0.5.1 (a future work) will
  let the runtime compose both: a
  `WorkerPool` of N long-lived VMs, each
  with a `run_plans_parallel` fan-out.
* **Not a `ReusableBackend` impl for
  gVisor / containerd / WslBridge.**
  Only `FirecrackerBackend` implements
  it (Linux + x86_64 only; the trait's
  default `prepare` / `shutdown` /
  `is_alive` are no-op + `true` for the
  other backends). v0.5.1 will lift
  gVisor and containerd.
* **Not a `ReusableBackend` impl for
  gVisor / containerd in the runtime
  fan-out.** The v0.4.1 fan-out helper
  (`run_plans_parallel_fanout`) is the
  runtime's path. The `WorkerPool` is the
  v0.5 path. The two are independent.

### What v0.5 enables

* **The 100-microVMs-in-12-seconds
  headline.** 100 plans on a `WorkerPool`
  of 8 long-lived VMs: each VM serves
  ~12 plans, paying the 125 ms boot
  cost once. Wall-clock is
  `(100 / 8) × (per_plan_ms + 0)`
  = `12.5 × per_plan_ms`, not
  `100 × 125 ms`. On a real KVM host
  with `per_plan_ms ≈ 100 ms`, that's
  ~1.25 seconds instead of 12.5.
* **Operator-side configuration.** The
  `WorkerPool` factory constructs
  backends with `with_config(cfg)`. The
  operator sets `cfg.assets_dir`,
  `cfg.max_concurrent`, `cfg.limits.*`
  once and the pool reuses it.
* **Dead-worker replacement.** The
  `WorkerPool::replace_dead_workers`
  method (already there) is the
  recovery path: a worker whose
  `is_alive() == false` is replaced
  with a freshly-prepared backend.
  The audit log + integrity monitor
  see the replacement (a new
  `firecracker_pid` per plan).

