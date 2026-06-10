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
> integration is Phase 3.2+.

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
4. **Real CVE / MITRE feeds** — planned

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

## Phasing

### Phase 3.1 — design (this document + scaffold) ✅

* `bicera-runtime` crate scaffolding.
* `RuntimeConfig`, `BackendKind`, `ThreatModel`.
* `meets_safety_floor()` gate.
* No actual sandbox integration.

### Phase 3.2 — gVisor integration (next session)

* `GvisorBackend` implementing `RuntimeBackend`.
* `runsc` discovery on `$PATH`.
* OCI image build from a `bicera-core::Genome` (a
  small Rust binary that maps the trait list to
  shell commands at runtime).
* Syscall audit log via `ptrace` or
  `/proc/<pid>/syscall`.

### Phase 3.3 — Firecracker integration (Phase 3.2+)

* `FirecrackerBackend` for deployments that need a
  separate kernel. Heavier; only when the operator
  explicitly opts in.

### Phase 3.4 — containerd fallback

* `ContainerdBackend` with the same configuration
  surface as gVisor. Weaker isolation; relies on
  `seccomp` + `apparmor` profiles.

### Phase 3.5 — host-side tool wiring

* `bicera-swarm` gains a `runtime: RuntimeConfig`
  field on `SwarmConfig`. The coordinator runs
  each match step through the configured runtime.
* `bicera-cli` gains `bicera runtime run
  --genome <id>` for single-step runs.
* `bicera-server` exposes a `/api/runtime/status`
  endpoint so the UI can show the active backend.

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
