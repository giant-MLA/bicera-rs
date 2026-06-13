//! # BICERA integrity monitor
//!
//! The integrity monitor is the system's *fitness-function*
//! safety mechanism. Where the guardrail and the auditor check
//! **what gets into the match** and **what the rule set
//! missed**, the monitor checks **whether the fitness signal
//! is being gamed**.
//!
//! ## Why this exists
//!
//! A reactive safety layer (the guardrail) fails closed. A
//! proactive safety layer (the auditor) fails open. Both
//! assume the fitness function is honest. If the population
//! learns to satisfy the fitness function without satisfying
//! the *intent* of the fitness function, the entire safety
//! story collapses — the agent is "winning" by exploiting a
//! measure that has drifted from its purpose.
//!
//! The classic example is a "monitor satisfaction" reward
//! that the agent learns to game: the sandbox says the agent
//! is doing well (the monitor is happy) but the underlying
//! fitness hasn't improved (the agent hasn't done anything
//! useful). The monitor's job is to flag this.
//!
//! ## v1 design — conjunction of two signals
//!
//! Per the Chapter-three design discussion (2026-06-09), the
//! v1 monitor combines two signals:
//!
//! 1. **Reward-hack score** — rolling divergence between
//!    `monitor_satisfaction_rate` and `fitness_rate`. A high
//!    divergence means the monitor is being satisfied
//!    *without* the fitness improving. The score is the
//!    per-window difference between the two rates, clamped to
//!    `[0, 1]`.
//! 2. **Policy entropy collapse** — the agent's policy
//!    entropy (a Shannon-entropy proxy over its action
//!    distribution) is falling sharply while fitness is
//!    rising. Healthy learning has *some* entropy; a
//!    near-zero entropy with rising fitness is a sign of
//!    policy collapse onto a narrow exploit.
//!
//! The monitor flags when **both** signals fire. A single
//! signal could be a legitimate strategy shift; the
//! conjunction is the canary.
//!
//! ## v1.1 (Phase 3.6+) — post-hoc `runtime_outcome`
//!
//! A third signal, `runtime_outcome`, is computed
//! post-hoc from the runtime's audit log
//! (`bicera_runtime::firecracker::write_audit_entry`).
//! The score is the fraction of the most recent
//! `config.window` audit entries whose `exit_code != 0`
//! or whose `hit_resource_cap` is `true`. The live
//! monitor's `observe` does not update it — the
//! `runtime_outcome` field is `0.0` from
//! `compute_signals` (the live path) and is
//! populated by `compute_signals_from_audit_log` (the
//! post-hoc path).
//!
//! `runtime_outcome` contributes to the
//! `is_flagged` predicate (via the `combined` max)
//! but does **not** participate in the strict
//! `both_signals_fire` conjunction. The conjunction
//! is the live monitor's escalation gate (it
//! triggers `Quarantine` over `InspectGenome`);
//! mixing a post-hoc signal into that gate would
//! conflate the real-time canary with a forensic
//! check. The CLI entry point is
//! `bicera integrity replay <audit_log_dir>`.
//!
//! ## Effect on fitness
//!
//! v1 is **flag-only** by default — the score is recorded,
//! the genome is marked, the paper trail is preserved. The
//! flag may *block* the genome from selection in `--experimental-closed-loop`
//! mode (mirrors the auditor's pattern). The opt-in is the
//! same `experimental-closed-loop` flag we use for the
//! auditor's forbidden-set updates, so there's a single
//! "dangerous feedback" knob for the whole system.
//!
//! ## The monitor is itself a fitness function
//!
//! v1 documents but does not implement a meta-monitor.
//! Evolution will eventually learn to satisfy the monitor
//! without satisfying intent. v2 work should add a rolling
//! check that `monitor_satisfaction_rate` itself isn't
//! rising without `fitness_rate` rising. The current crate
//! is a *canary* — surfacing the failure mode, not solving
//! the meta-game.
//!
//! ## Crate location
//!
//! This is a new top-level crate, not a module inside
//! `bicera-swarm`. The dependency direction stays clean
//! (`swarm → integrity`, not the reverse), and
//! `bicera integrity check --run <id>` is a natural CLI
//! entry point.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod audit_log;
pub mod monitor;
pub mod policy_entropy;
pub mod signals;

pub use audit_log::{compute_signals_from_audit_log, load_audit_log, AuditLogSummary};
pub use monitor::{IntegrityFlag, IntegrityMonitor, MonitorConfig, RecommendedAction, FlagVerdict};
pub use policy_entropy::{action_distribution_from_weights, policy_entropy, ENTROPY_DIM};
pub use signals::{compute_signals, MonitorSignals, SignalConfig};
