# Real execution sandbox — design doc (Phase 3)

This document is the design spec for **Phase 3** of
the four-phase plan: replacing the symbolic sandbox
with a real execution layer. The plan as a whole is
recorded in `docs/chapter-three-plan.md`; the
implementation is in `crates/bicera-runtime/`.

> **Status.** This is a *design* document. v0 of
> `bicera-runtime` is a scaffold: configuration,
> backend selection, threat model, and the public
> API surface. The actual Firecracker integration is
> Phase 3.2+. **Current progress.** Phase 3.2 shipped
> the trait → shell registry (`bicera-runtime::shell`),
> `RuntimeEmitter`, one concrete backend
> (`FirecrackerBackend` with real `firecracker` PATH
> probing), `detect_backend()`, and the host-side wiring
> (`SwarmConfig::runtime`, `bicera runtime
> {config,check,emit}`, `/api/runtime/status`).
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
> **Linux-only host.** The runtime is a Linux +
> x86_64 crate (`#[cfg(all(target_os = "linux",
> target_arch = "x86_64"))]` on the `firecracker.rs`
> module). Windows is **not** supported: there is no
> WSL bridge, no cross-compile, and the Firecracker
> binary is not available outside Linux. The
> recommended dev host is bare-metal Linux + KVM or
> a Linux VM with nested virtualisation enabled.
> The maintainer-side rootfs prep is
> `crates/bicera-runtime/tools/build-rootfs.sh`.
>
> **Honest scope notes (v0.1).**
> * The trait has a `run_plan` method (one microVM
>   boot, N commands). The default impl iterates
>   `run × N`; Firecracker overrides it for the
>   one-boot fast path. **Phase 3.6+ shipped.**
> * `FirecrackerBackend::run()` is the sole backend
>   (Phase 3.3+). `FirecrackerBackend::run_plan()` is
>   the v0.2 fast path; the default impl iterates
>   `run × N` for backends that haven't shipped
>   `run_plan` yet (the only test-time case is
>   `NoopBackend`).
> * Per-step execution in the swarm match loop is
>   live (Phase 3.6+ shipped). The swarm carries
>   `runtime: RuntimeConfig` and a `backend:
>   Option<Box<dyn RuntimeBackend>>` field; the
>   match loop calls `backend.run_plan` after the
>   symbolic verdict, with the symbolic verdict as
>   the per-round fallback when the runtime errors.
> * The `quarantine_on_runtime_cap` opt-in policy
>   is new (Linux-only consolidation). When `true`,
>   a tool whose runtime run reports a resource-cap
>   hit or a non-zero exit is marked quarantined and
>   skipped from the memory record + influence push
>   + repurposed edge. Off by default; the symbolic
>   verdict remains the per-round result.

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

## Sandbox tech

The runtime has a single backend:

| Backend | Strength | Cost | Notes |
|---|---|---|---|
| **Firecracker** | MicroVM. Separate kernel. Strongest isolation. | ~125 ms startup, ~30 MB memory overhead. | **Sole backend** (Linux + x86_64). One VM boot per `RuntimePlan`; each command runs in a fresh shell inside the guest. Asset packaging is download-on-first-use with SHA-256 verification. |

The runtime's auto-detection probes `firecracker` on
`$PATH`. The operator can pin a specific binary via
`FirecrackerBackend::with_explicit_path(...)`.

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

## Windows hosts

**Not supported.** Windows hosts have no Firecracker
binary, no microVM tooling equivalent, and no
cross-compile path in `bicera-runtime`. Use a Linux
host (bare-metal + KVM, or a Linux VM with nested
virtualisation enabled). The `#[cfg(target_os =
"linux", target_arch = "x86_64")]` gate on the
runtime's Firecracker module is a hard compile-time
requirement; the workspace will not build on Windows
or on non-x86_64 Linux.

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
host with sudo.** There is no Windows
build environment — build on a Linux VM or
bare-metal and ship the artifacts via your
distribution channel of choice.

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

### Phase 3.4 — containerd fallback ✅ (removed)

* The containerd fallback (`ContainerdBackend`,
  `tools/make-oci.sh`, the v0.2 CRI gRPC fast path)
  was removed in the Linux-only consolidation.
  Operators who need a containerd-tier backend should
  use Firecracker's stronger isolation guarantees
  instead. The runtime crate no longer has any
  `ContainerdBackend` symbols.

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

### Phase 3.7 — gVisor userspace-kernel integration ✅ (removed)

* The gVisor backend (`GvisorBackend`, `runsc run
  --bundle`, the v0.2 KVM-mode flag, the v0.2
  `runsc exec` one-sandbox-many-commands path) was
  removed in the Linux-only consolidation. Operators
  who need a userspace-kernel tier should use
  Firecracker's stronger isolation guarantees
  instead. The runtime crate no longer has any
  `GvisorBackend` symbols.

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
* **What about Windows?** Not supported — see the
  "Windows hosts" section above. The runtime is
  Linux + x86_64 only.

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
