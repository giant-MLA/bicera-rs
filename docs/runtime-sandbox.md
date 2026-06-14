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
