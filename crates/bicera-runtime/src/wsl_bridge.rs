//! Windows → WSL2 bridge. `#[cfg(target_os = "windows")]`-only.
//!
//! When the runtime detects it is running on Windows,
//! [`WslBridge`] takes the place of [`FirecrackerBackend`].
//! The Windows binary becomes a transparent shim: it
//! spawns `wsl.exe -- bash -lc "..."` and streams the
//! inner command's stdout/stderr back to the caller.
//! The actual firecracker invocation happens in WSL2.
//!
//! ## Project location
//!
//! The *project* should live in the WSL2 VFS, not on
//! DrvFs (`/mnt/c/...`). DrvFs is dramatically slower
//! for `target/` churn and has the well-known
//! Windows-side-file-watcher race. The bridge uses
//! `BICERA_WSL_PROJECT_PATH` (a Windows path) and
//! converts it via `wsl.exe wslpath` to spawn the inner
//! binary from the WSL2 VFS. `wslpath -w` is used to
//! translate *output* paths back to Windows for display.
//!
//! ## Per-subcommand behaviour
//!
//! On Windows:
//! * `runtime config` — pure data, runs natively.
//! * `runtime check` — reports WSL2 bridge status, not
//!   the host PATH. (Firecracker is never on Windows
//!   PATH; the bridge is what makes it reachable.)
//! * `runtime emit` — writes the staging dir to a
//!   Windows path; the bridge translates it.
//! * `runtime run` — spawns `wsl.exe -- bash -lc "..."`
//!   to host the actual VM.
//!
//! The bridge surfaces itself as `BackendKind::Firecracker`
//! (the user-facing tier is the same; the transport
//! detail is a `bridge: "wsl2"` field on the server's
//! `/api/runtime/status` response, not a new `BackendKind`).
//!
//! ## v0.2.1: concurrent `wsl.exe` invocations
//!
//! The v0.2 pool's `max_concurrent` knob is supposed
//! to dispatch N defender-tool plans in parallel. On
//! Windows the only way to do that is to spawn N
//! concurrent `wsl.exe` processes — the v0.1
//! `WslBridge::run` blocks on a single `Command::output`
//! call, which serialises everything.
//!
//! [`WslBridge`] overrides the v0.2 default
//! `run_plan` impl with one that spawns N concurrent
//! `wsl.exe` processes via [`std::thread::scope`]
//! (the same pattern as the v0.2 pool). Each worker
//! writes a per-plan `RunAuditEntry` to
//! `cfg.audit_log_dir` on the *Windows* side
//! (the audit log stays visible to the operator
//! without `wslpath` translation). Per-plan failures
//! are surfaced as `BackendError`; the round never
//! aborts (the runtime pool handles partial-failure
//! tolerance).

#![cfg(target_os = "windows")]

use crate::backend::{BackendError, BackendKind, RunOutcome, RuntimeBackend};
use crate::config::RuntimeConfig;
use crate::emitter::RuntimePlan;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The Windows → WSL2 bridge. Constructed with
/// v0.2.1: a single per-`Command` audit record
/// produced by [`WslBridge::write_audit_entry`].
/// Mirrors the JSONL shape the bridge writes
/// to `cfg.audit_log_dir/wsl-bridge-audit.jsonl`
/// so the two surfaces (the operator-visible
/// JSONL file on Windows + the
/// `audit_log` Postgres table the server writes
/// to) are interchangeable. The server's
/// per-round callback drains a `Vec<WslAuditRecord>`
/// from the bridge via
/// [`RuntimeBackend::take_audit_records`] and
/// converts each entry to a
/// `bicera_storage::AuditEntry` for
/// `PostgresAuditLog::insert`.
///
/// Fields the v0.1 Linux `RunAuditEntry` had
/// (kernel/rootfs SHA-256, `firecracker_pid`)
/// are *not* present here — the WslBridge
/// doesn't have a kernel image or a Firecracker
/// VM PID, only a per-`Command` shell-level
/// outcome. The Postgres conversion maps
/// these to `None`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WslAuditRecord {
    /// Wall-clock timestamp of the run.
    pub timestamp: chrono::DateTime<chrono::Utc>,
    /// Genome id that produced this run. The
    /// `GenomeId` newtype wraps a `u64`, but the
    /// bridge casts to `i64` for the JSONL /
    /// Postgres wire format (the storage
    /// layer's `audit_log.genome_id` column is
    /// `BIGINT` which sqlx maps to `i64`).
    pub genome_id: i64,
    /// 0-based index of the command within the
    /// plan.
    pub command_index: usize,
    /// Program the bridge executed inside WSL2.
    pub program: String,
    /// Args passed to the program.
    pub args: Vec<String>,
    /// `true` iff the command succeeded (exit
    /// code 0 + no spawn error).
    pub ok: bool,
    /// Error string when the command failed.
    pub error: Option<String>,
    /// Exit code when the command produced one
    /// (always 0 on success).
    pub exit_code: Option<i32>,
    /// Wall-clock duration of the command in ms.
    pub duration_ms: Option<u64>,
    /// Captured stdout.
    pub stdout: Option<String>,
    /// Captured stderr.
    pub stderr: Option<String>,
}

/// [`WslBridge::new`]; optionally configured with a
/// specific distro name and project path.
pub struct WslBridge {
    distro: Option<String>,
    project_wsl_path: Option<PathBuf>,
    /// v0.2.1: maximum number of concurrent
    /// `wsl.exe` processes per `run_plan` call.
    /// Mirrors the v0.2 pool's `max_concurrent`
    /// knob so the bridge honours the same cap.
    /// Defaults to 4 (the same default the v0.2
    /// pool uses when `max_concurrent` is 0 — the
    /// safety floor rejects 0 in `RuntimeConfig`,
    /// but the bridge is defence-in-depth).
    max_concurrent: usize,
    /// v0.2.1: in-flight counter for the current
    /// `run_plan` call. Used by the bridge to
    /// surface `peak_concurrency` on the
    /// `/api/host/status` panel.
    in_flight: AtomicUsize,
    peak_concurrency: AtomicUsize,
    /// v0.2.1: in-memory buffer of audit records
    /// written by `write_audit_entry`. The server's
    /// per-round callback drains this via
    /// [`RuntimeBackend::take_audit_records`] (which
    /// the bridge overrides) and bulk-inserts the
    /// drained records into the `audit_log`
    /// Postgres table. The buffer is bounded by
    /// `audit_buffer_cap` (default 10_000) — when
    /// the cap is hit, the oldest entry is dropped
    /// (and a `tracing::warn!` fires) so an
    /// operator who never reads the buffer can't
    /// leak memory.
    audit_buffer: std::sync::Mutex<Vec<WslAuditRecord>>,
    audit_buffer_cap: usize,
}

impl WslBridge {
    /// Default configuration: no distro pin, no
    /// project path override (the bridge derives the
    /// path from the current working directory at
    /// `run()` time).
    ///
    /// v0.2.1: honours the `BICERA_WSL_MAX_CONCURRENT`
    /// env var when the operator set it on the parent
    /// process (e.g. via the server's
    /// `--wsl-max-concurrent` flag, which sets the
    /// env var on the server process before
    /// `detect_backend()` constructs this bridge).
    /// Priority: explicit `with_max_concurrent(n)`
    /// pin → `BICERA_WSL_MAX_CONCURRENT` env var →
    /// default `4`. `0` and invalid values floor at
    /// `1` (defence in depth — a 0 cap would deadlock
    /// the bridge).
    pub fn new() -> Self {
        let max_concurrent = std::env::var("BICERA_WSL_MAX_CONCURRENT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.max(1))
            .unwrap_or(4);
        Self {
            distro: None,
            project_wsl_path: None,
            max_concurrent,
            in_flight: AtomicUsize::new(0),
            peak_concurrency: AtomicUsize::new(0),
            audit_buffer: std::sync::Mutex::new(Vec::new()),
            audit_buffer_cap: 10_000,
        }
    }

    /// Pin a specific WSL2 distro (e.g. `"Ubuntu-24.04"`).
    /// The `wsl.exe -d <distro>` form is used.
    pub fn with_distro(mut self, distro: impl Into<String>) -> Self {
        self.distro = Some(distro.into());
        self
    }

    /// Pin the WSL2-side project path. The runtime
    /// spawns the inner binary from this directory. The
    /// default is to convert the current working
    /// directory's Windows path via `wslpath`.
    pub fn with_project_wsl_path(mut self, path: PathBuf) -> Self {
        self.project_wsl_path = Some(path);
        self
    }

    /// v0.2.1: override the default `max_concurrent`
    /// cap. The bridge honours this in its
    /// `run_plan` override; per-`run` calls are
    /// always single-process.
    pub fn with_max_concurrent(mut self, n: usize) -> Self {
        self.max_concurrent = n.max(1);
        self
    }

    /// v0.2.1: peak observed concurrency across
    /// the bridge's lifetime. The server's
    /// `/api/host/status` surfaces this for the
    /// operator.
    pub fn peak_concurrency(&self) -> usize {
        self.peak_concurrency.load(Ordering::Relaxed)
    }

    /// v0.2.1: override the default
    /// `audit_buffer_cap` (10_000 entries). When
    /// the cap is hit, the oldest entry is
    /// dropped (and a `tracing::warn!` fires) on
    /// each subsequent `write_audit_entry` call.
    /// `n == 0` means "unbounded" — only use
    /// that in tests.
    pub fn with_audit_buffer_cap(mut self, n: usize) -> Self {
        self.audit_buffer_cap = n;
        self
    }

    /// v0.2.1: drain the in-memory audit buffer.
    /// The server's per-round callback calls
    /// [`RuntimeBackend::take_audit_records`]
    /// (which the bridge overrides to delegate
    /// here) after each round completes; the
    /// drained records are converted to
    /// `bicera_storage::AuditEntry` and
    /// bulk-inserted into the `audit_log`
    /// Postgres table.
    pub fn take_audit_records(&self) -> Vec<WslAuditRecord> {
        let mut buf = self.audit_buffer.lock().expect("audit_buffer poisoned");
        std::mem::take(&mut *buf)
    }

    /// v0.2.1: push a record into the
    /// in-memory buffer, honouring the
    /// `audit_buffer_cap` (drop the oldest
    /// entries past the cap; log a warning
    /// when overflow happens). The cap is
    /// `0`-sentinel for "unbounded" — only
    /// the test suite uses that.
    ///
    /// Public for tests so they can
    /// exercise the cap without going
    /// through the full
    /// `write_audit_entry` →
    /// JSONL + buffer path. The
    /// `write_audit_entry` callsite also
    /// uses this internally.
    pub fn push_audit_record(&self, rec: WslAuditRecord) {
        if let Ok(mut buf) = self.audit_buffer.lock() {
            if self.audit_buffer_cap > 0 && buf.len() >= self.audit_buffer_cap {
                let dropped = buf.len() - self.audit_buffer_cap + 1;
                buf.drain(..dropped);
                tracing::warn!(
                    "WslBridge: audit_buffer cap {} hit, dropped {dropped} oldest entries",
                    self.audit_buffer_cap
                );
            }
            buf.push(rec);
        }
    }

    /// Resolve the WSL2 project path. The
    /// resolution order is:
    /// 1. Explicit `project_wsl_path` pin (set
    ///    via `with_project_wsl_path`).
    /// 2. The `BICERA_WSL_PROJECT_PATH` env var.
    /// 3. Convert the current working directory
    ///    via `wsl.exe wslpath -a` (the canonical
    ///    way to bridge a Windows path to its
    ///    WSL2 VFS path).
    /// 4. The current working directory as-is
    ///    (last-resort — works only if the
    ///    Windows and WSL2 paths happen to be
    ///    identical, e.g. when the project is
    ///    already on the WSL2 VFS).
    fn project_path(&self) -> Result<String, BackendError> {
        if let Some(p) = self.project_wsl_path.as_ref() {
            return Ok(p.to_string_lossy().into_owned());
        }
        if let Ok(p) = std::env::var("BICERA_WSL_PROJECT_PATH") {
            if !p.is_empty() {
                return Ok(p);
            }
        }
        // Try `wslpath -a <windows-cwd>` so the
        // WSL2-side path is the canonical VFS
        // location (e.g. `Z:\sides\bicera-rs` →
        // `/mnt/z/sides/bicera-rs`).
        if let Ok(cwd) = std::env::current_dir() {
            if let Some(s) = cwd.to_str() {
                if let Ok(out) = Command::new("wsl.exe")
                    .args(["wslpath", "-a", s])
                    .output()
                {
                    if out.status.success() {
                        let v = String::from_utf8_lossy(&out.stdout)
                            .trim()
                            .to_string();
                        if !v.is_empty() {
                            return Ok(v);
                        }
                    }
                }
                // Fall through: return the Windows
                // path verbatim. `wsl.exe` will
                // translate it on its side, but the
                // inner `cd '<windows-path>'` will
                // fail because bash doesn't know
                // about the DrvFs mount.
                return Ok(s.to_string());
            }
        }
        Err(BackendError::Spawn(
            "could not determine WSL2 project path (set BICERA_WSL_PROJECT_PATH or pass --wsl-project-path)".into(),
        ))
    }

    /// Spawn one `wsl.exe` invocation for a single
    /// `Command` and return the `RunOutcome`. This
    /// is the per-plan worker the v0.2 pool's
    /// `run_plan_concurrent` override calls.
    fn run_one(
        &self,
        cfg: &RuntimeConfig,
        project: &str,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        // Track peak concurrency for the
        // `/api/host/status` panel. A CAS loop
        // ensures two concurrent workers don't
        // both write a stale lower value.
        let cur = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        let mut observed = self.peak_concurrency.load(Ordering::Relaxed);
        while cur > observed {
            match self.peak_concurrency.compare_exchange(
                observed,
                cur,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => observed = actual,
            }
        }
        let result = self.run_inner(cfg, project, program, args);
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// The actual `wsl.exe -- bash -lc "..."`
    /// invocation. Extracted from `run` so
    /// `run_one` and the per-`Command` fallback
    /// path can share it.
    fn run_inner(
        &self,
        _cfg: &RuntimeConfig,
        project: &str,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        let inner = build_inner_shell_line(project, program, args);
        let mut cmd = Command::new("wsl.exe");
        if let Some(d) = &self.distro {
            cmd.arg("-d").arg(d);
        }
        cmd.arg("--").arg("bash").arg("-lc").arg(&inner);
        cmd.stdin(Stdio::null());
        let started = Instant::now();
        let output = cmd
            .output()
            .map_err(|e| BackendError::Spawn(format!("spawn wsl.exe: {e}")))?;
        let duration_ms = started.elapsed().as_millis() as u64;
        if !output.status.success() {
            return Err(BackendError::Spawn(format!(
                "wsl.exe exited with {:?}; stderr: {}",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        // The inner binary writes a `RunOutcome` JSON
        // line to stdout (its own `runtime run` handler).
        // For v0.1 we treat all output as a single
        // outcome and return a best-effort
        // RunOutcome: stdout → stdout, exit 0.
        // (The inner binary's full JSON round-trip is
        // Phase 3.6+ — for now the Windows shim is
        // best-effort.)
        Ok(RunOutcome {
            exit_code: 0,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            duration_ms,
            hit_resource_cap: false,
        })
    }

    /// Write a per-plan audit log entry to the
    /// Windows-side audit dir. The v0.2.1 layer
    /// writes a JSON line per `Command` (matching
    /// the v0.1 `RunAuditEntry` shape the
    /// `bicera-runtime` crate produces on
    /// Linux). The audit log is **append-only**;
    /// the bridge never overwrites prior entries.
    fn write_audit_entry(
        &self,
        cfg: &RuntimeConfig,
        plan: &RuntimePlan,
        command_index: usize,
        command_program: &str,
        command_args: &[String],
        outcome: &Result<RunOutcome, BackendError>,
    ) {
        if !cfg.audit_log {
            return;
        }
        // Best-effort; the v0.1 fallback contract
        // is that audit failures never abort the
        // round.
        let dir = &cfg.audit_log_dir;
        if let Err(e) = std::fs::create_dir_all(dir) {
            tracing::warn!(
                "WslBridge: could not create audit dir {}: {e}",
                dir.display()
            );
            return;
        }
        // Build the record once. We write the
        // JSONL and push to the in-memory
        // buffer from the same record so the
        // two surfaces never disagree.
        let timestamp = chrono::Utc::now();
        let record = WslAuditRecord {
            timestamp,
            genome_id: plan.genome_id.0 as i64,
            command_index,
            program: command_program.to_string(),
            args: command_args.to_vec(),
            ok: outcome.is_ok(),
            error: outcome.as_ref().err().map(|e| e.to_string()),
            exit_code: outcome.as_ref().ok().map(|o| o.exit_code),
            duration_ms: outcome.as_ref().ok().map(|o| o.duration_ms),
            stdout: outcome.as_ref().ok().map(|o| o.stdout.clone()),
            stderr: outcome.as_ref().ok().map(|o| o.stderr.clone()),
        };
        let entry = serde_json::json!({
            "schema_version": 1,
            "kind": "wsl_bridge_run",
            "timestamp": record.timestamp.to_rfc3339(),
            "genome_id": record.genome_id,
            "command_index": record.command_index,
            "program": record.program,
            "args": record.args,
            "ok": record.ok,
            "error": record.error,
            "exit_code": record.exit_code,
            "duration_ms": record.duration_ms,
            "stdout": record.stdout,
            "stderr": record.stderr,
        });
        let line = format!("{}\n", entry);
        let path = dir.join("wsl-bridge-audit.jsonl");
        if let Err(e) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()))
        {
            tracing::warn!(
                "WslBridge: could not append audit entry to {}: {e}",
                path.display()
            );
        }
        // v0.2.1: also push to the in-memory
        // buffer so the server's per-round
        // callback can drain it for Postgres
        // insertion. The cap is enforced by
        // `push_audit_record` (the test-only
        // path uses the same helper).
        self.push_audit_record(record);
    }
}

impl Default for WslBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeBackend for WslBridge {
    fn kind(&self) -> BackendKind {
        // The bridge surfaces as Firecracker: the
        // user-facing tier is the same; the transport
        // is a server-side detail (`bridge: "wsl2"` on
        // the /api/runtime/status response).
        BackendKind::Firecracker
    }

    fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> {
        // Run `wsl.exe --status` and verify Default
        // Version: 2 + a default distribution. Both
        // conditions must hold for the bridge to work.
        let out = Command::new("wsl.exe")
            .arg("--status")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| {
                BackendError::Spawn(format!("spawn wsl.exe --status: {e}"))
            })?;
        if !out.status.success() {
            return Err(BackendError::Spawn(format!(
                "wsl.exe exited with {:?}; stderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let text_low = text.to_lowercase();
        let has_v2 = text_low.contains("default version: 2");
        let has_distro = text_low.contains("default distribution:");
        if !(has_v2 && has_distro) {
            return Err(BackendError::Spawn(format!(
                "wsl.exe reports v2={has_v2}, distro={has_distro}; both required for the WSL2 bridge"
            )));
        }
        Ok(())
    }

    fn run(
        &self,
        cfg: &RuntimeConfig,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        // The single-`Command` path. The v0.1
        // contract: one `wsl.exe` invocation per
        // `Command`. The v0.2 pool's default
        // `run_plan` iterates this N times per
        // plan, but the bridge *overrides*
        // `run_plan` to dispatch concurrently —
        // see below.
        let project = self.project_path()?;
        self.run_one(cfg, &project, program, args)
    }

    fn run_plan(
        &self,
        cfg: &RuntimeConfig,
        plan: &RuntimePlan,
    ) -> Result<Vec<RunOutcome>, BackendError> {
        // v0.2.1 override: dispatch each
        // `Command` concurrently via
        // `std::thread::scope`, capped at
        // `self.max_concurrent` workers. The
        // bridge honours the same cap as the
        // v0.2 pool so the per-plan and per-round
        // concurrency are consistent.
        let project = self.project_path()?;
        let max = self.max_concurrent.max(1);
        let n = plan.commands.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        // Sequential fast path: no concurrency
        // overhead when max == 1 or n == 1.
        if max == 1 || n == 1 {
            let mut outcomes = Vec::with_capacity(n);
            for cmd in &plan.commands {
                let args_ref: Vec<&str> = cmd.args.iter().map(String::as_str).collect();
                let outcome = self.run_one(cfg, &project, &cmd.program, &args_ref);
                self.write_audit_entry(
                    cfg,
                    plan,
                    outcomes.len(),
                    &cmd.program,
                    &cmd.args,
                    &outcome,
                );
                outcomes.push(outcome?);
            }
            return Ok(outcomes);
        }
        // Concurrent path: spawn up to
        // min(max, n) workers. Each worker
        // atomically pulls a command index,
        // runs it, writes the audit entry, and
        // returns the outcome. Output is
        // collected in a `Vec<Mutex<Option<...>>>`
        // and assembled in input order at the
        // end (preserves the v0.2 pool's
        // order-preservation contract).
        let next_idx = AtomicUsize::new(0);
        // The first error a worker sees wins; the
        // rest of the workers finish their current
        // command but their outcomes are dropped.
        let first_err: std::sync::Mutex<Option<BackendError>> =
            std::sync::Mutex::new(None);
        let slots: Vec<std::sync::Mutex<Option<RunOutcome>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let n_workers = max.min(n);
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| {
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n {
                            return;
                        }
                        // If a sibling worker already
                        // saw an error, skip work and
                        // let the dispatcher see the
                        // Err. The remaining slots
                        // stay `None`.
                        {
                            let guard = first_err.lock().unwrap();
                            if guard.is_some() {
                                return;
                            }
                        }
                        let cmd = &plan.commands[idx];
                        let args_ref: Vec<&str> =
                            cmd.args.iter().map(String::as_str).collect();
                        let outcome = self.run_one(
                            cfg,
                            &project,
                            &cmd.program,
                            &args_ref,
                        );
                        // Audit log entry on the
                        // Windows side (best-effort
                        // even on failure).
                        self.write_audit_entry(
                            cfg,
                            plan,
                            idx,
                            &cmd.program,
                            &cmd.args,
                            &outcome,
                        );
                        match outcome {
                            Ok(ro) => {
                                if let Ok(mut slot) = slots[idx].lock() {
                                    *slot = Some(ro);
                                }
                            }
                            Err(e) => {
                                // First error wins.
                                let mut g = first_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                            }
                        }
                    }
                });
            }
        });
        // Surface the first error if any worker
        // saw one.
        if let Some(err) = first_err.lock().unwrap().take() {
            return Err(err);
        }
        // No errors: assemble in input order. A
        // `None` slot means a worker panicked
        // mid-run; surface that as a Spawn error
        // (the v0.2 pool's `PoolError::IndexOverflow`
        // fallback already handles this case at
        // a higher layer).
        let mut outcomes = Vec::with_capacity(n);
        for (i, slot) in slots.into_iter().enumerate() {
            let outcome = slot
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .ok_or_else(|| {
                    BackendError::Spawn(format!(
                        "WslBridge: worker for command {i} produced no outcome (panic?)"
                    ))
                })?;
            outcomes.push(outcome);
        }
        Ok(outcomes)
    }

    /// v0.2.1: drain the in-memory audit
    /// buffer. The server's per-round callback
    /// calls this (via the trait, so it works
    /// through `Box<dyn RuntimeBackend>` without
    /// a downcast) after each round completes;
    /// the drained records are converted to
    /// `bicera_storage::AuditEntry` and
    /// bulk-inserted into the `audit_log`
    /// Postgres table. The default trait
    /// impl is a no-op (Linux backends don't
    /// buffer); only the WslBridge overrides.
    fn take_audit_records(&self) -> Vec<crate::WslAuditRecord> {
        // Delegate to the inherent
        // `WslBridge::take_audit_records` so
        // tests can also call it directly. The
        // trait method exists for the
        // dispatcher's `Box<dyn RuntimeBackend>`
        // path; the inherent method exists for
        // tests and the per-`Command` code path.
        self.take_audit_records()
    }
}

/// Build the inner shell line for the WSL2 invocation.
/// Extracted from `run` for testability.
fn build_inner_shell_line(project: &str, program: &str, args: &[&str]) -> String {
    let mut line = String::from("cd '");
    line.push_str(&project.replace('\'', "'\\''"));
    line.push_str("' && ./target/debug/bicera runtime run --program '");
    line.push_str(&program.replace('\'', "'\\''"));
    line.push('\'');
    for a in args {
        line.push_str(" --args '");
        line.push_str(&a.replace('\'', "'\\''"));
        line.push('\'');
    }
    line.push_str(" 2>&1");
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// `BICERA_WSL_MAX_CONCURRENT` is process-global, so
    /// tests that read it via `WslBridge::new` need to
    /// hold this lock for the entire test. `parking_lot`
    /// would be one fewer allocation, but `std::sync`
    /// keeps the runtime crate's test deps minimal.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn wsl_bridge_kind_is_firecracker() {
        // The bridge surfaces itself as Firecracker;
        // the transport is a server-side detail.
        let b = WslBridge::new();
        assert_eq!(b.kind(), BackendKind::Firecracker);
    }

    #[test]
    fn wsl_bridge_builder_stores_distro_and_path() {
        let b = WslBridge::new()
            .with_distro("Ubuntu-24.04")
            .with_project_wsl_path(PathBuf::from("/home/makubi/bicera-rs"));
        assert_eq!(b.distro.as_deref(), Some("Ubuntu-24.04"));
        assert_eq!(
            b.project_wsl_path,
            Some(PathBuf::from("/home/makubi/bicera-rs"))
        );
    }

    #[test]
    fn wsl_bridge_max_concurrent_default_is_4() {
        // 4 is the v0.2 pool's typical default; the
        // bridge picks the same cap. We hold ENV_LOCK
        // so a sibling test that mutates
        // `BICERA_WSL_MAX_CONCURRENT` can't race us.
        let _g = ENV_LOCK.lock().unwrap();
        // Ensure the env var isn't set from an
        // outer process or a prior test in this
        // module that leaked.
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
        assert_eq!(WslBridge::new().max_concurrent, 4);
    }

    #[test]
    fn wsl_bridge_max_concurrent_reads_env_var() {
        // The server's `--wsl-max-concurrent` flag
        // sets `BICERA_WSL_MAX_CONCURRENT` on the
        // server process; the bridge reads it at
        // construction time. Lock the test mutex
        // so other tests don't observe (or
        // overwrite) the env var mid-flight.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", "12");
        assert_eq!(WslBridge::new().max_concurrent, 12);
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
    }

    #[test]
    fn wsl_bridge_max_concurrent_env_zero_floors_at_1() {
        // A 0 cap would deadlock; `new` floors it
        // to 1 (defence in depth) just like
        // `with_max_concurrent` does.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", "0");
        assert_eq!(WslBridge::new().max_concurrent, 1);
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
    }

    #[test]
    fn wsl_bridge_max_concurrent_env_garbage_falls_back_to_default() {
        // An unparseable env var (e.g. `"foo"`) is
        // treated as "no override" — the bridge
        // falls back to the default `4`. The
        // operator's broken env var must not
        // crash the server.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", "foo");
        assert_eq!(WslBridge::new().max_concurrent, 4);
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
    }

    #[test]
    fn wsl_bridge_explicit_pin_beats_env_var() {
        // `with_max_concurrent(n)` is the
        // explicit pin (priority 1) and beats
        // the env var (priority 2). A test that
        // constructs with an explicit value
        // should observe the explicit value
        // regardless of the env var.
        let _g = ENV_LOCK.lock().unwrap();
        std::env::set_var("BICERA_WSL_MAX_CONCURRENT", "12");
        let b = WslBridge::new().with_max_concurrent(7);
        // The pin is applied *after* `new()`,
        // so we only verify the pin worked
        // (the env var is read once in `new`,
        // not on the pin call).
        assert_eq!(b.max_concurrent, 7);
        std::env::remove_var("BICERA_WSL_MAX_CONCURRENT");
    }

    #[test]
    fn wsl_bridge_max_concurrent_zero_floors_at_1() {
        // 0 would deadlock; the builder floors at 1
        // even if the caller passes 0.
        let b = WslBridge::new().with_max_concurrent(0);
        assert_eq!(b.max_concurrent, 1);
    }

    #[test]
    fn wsl_bridge_peak_concurrency_starts_at_zero() {
        let b = WslBridge::new();
        assert_eq!(b.peak_concurrency(), 0);
    }

    #[test]
    fn inner_shell_line_quotes_arguments() {
        // The inner line must single-quote both the
        // project path and every argument, and escape
        // embedded single quotes via the POSIX
        // 'X'\''X' trick.
        let line = build_inner_shell_line(
            "/home/makubi/bicera-rs",
            "echo",
            &["hello", "it's me"],
        );
        assert!(line.contains("cd '/home/makubi/bicera-rs'"));
        assert!(line.contains("--program 'echo'"));
        assert!(line.contains("--args 'hello'"));
        assert!(line.contains("--args 'it'\\''s me'"));
    }

    #[test]
    fn inner_shell_line_handles_empty_args() {
        let line = build_inner_shell_line("/home/x", "true", &[]);
        assert!(line.contains("--program 'true'"));
        assert!(!line.contains("--args"));
    }

    #[test]
    fn run_plan_with_zero_commands_returns_empty() {
        // The v0.2.1 layer must short-circuit on
        // empty plans (no `wsl.exe` invocation,
        // no audit entry).
        let b = WslBridge::new().with_project_wsl_path(PathBuf::from("/tmp"));
        let plan = RuntimePlan {
            genome_id: bicera_core::GenomeId(1),
            commands: vec![],
            manifest: crate::emitter::RuntimeManifest {
                n_commands: 0,
                n_refused: 0,
                refused_tags: vec![],
                timestamp: "1970-01-01T00:00:00Z".into(),
                config: RuntimeConfig::default(),
                fingerprint: 0,
            },
        };
        let res = b.run_plan(&RuntimeConfig::default(), &plan);
        assert!(res.is_ok());
        assert!(res.unwrap().is_empty());
    }

    // -- v0.2.1: audit-buffer / take_audit_records ---

    /// v0.2.1 helper: build a `WslAuditRecord`
    /// for tests that need to push to the
    /// buffer without going through the full
    /// `write_audit_entry` path. Mirrors the
    /// field set the bridge writes to JSONL.
    fn mk_record(genome_id: i64, command_index: usize) -> WslAuditRecord {
        WslAuditRecord {
            timestamp: chrono::Utc::now(),
            genome_id,
            command_index,
            program: "echo".to_string(),
            args: vec!["hi".to_string()],
            ok: true,
            error: None,
            exit_code: Some(0),
            duration_ms: Some(5),
            stdout: Some("hi\n".to_string()),
            stderr: Some(String::new()),
        }
    }

    #[test]
    fn wsl_audit_record_round_trips_through_json() {
        // The same `WslAuditRecord` that lives in
        // memory is also the shape the bridge
        // serialises to JSONL. A round-trip
        // through `serde_json` must preserve
        // every field — the Postgres path
        // depends on this.
        let rec = mk_record(42, 7);
        let j = serde_json::to_string(&rec).expect("serialize");
        let back: WslAuditRecord = serde_json::from_str(&j).expect("deserialize");
        assert_eq!(rec, back);
    }

    #[test]
    fn wsl_audit_record_serialises_args_as_array() {
        // The Postgres column is `JSONB`; the
        // server's `PostgresAuditLog::insert`
        // expects `args` to be a JSON array, not
        // a string. Guard against accidental
        // serialisation regressions.
        let rec = mk_record(1, 0);
        let v: serde_json::Value = serde_json::to_value(&rec).expect("value");
        assert!(v["args"].is_array(), "args must be a JSON array");
        assert_eq!(v["args"][0].as_str(), Some("hi"));
    }

    #[test]
    fn take_audit_records_drains_buffer() {
        // After three `take_audit_records`
        // pushes, the first `take` returns all
        // three; the second `take` returns 0.
        // This is the contract the server's
        // per-round callback relies on.
        let b = WslBridge::new();
        b.push_audit_record(mk_record(1, 0));
        b.push_audit_record(mk_record(1, 1));
        b.push_audit_record(mk_record(1, 2));
        let drained = b.take_audit_records();
        assert_eq!(drained.len(), 3);
        assert_eq!(drained[0].command_index, 0);
        assert_eq!(drained[1].command_index, 1);
        assert_eq!(drained[2].command_index, 2);
        // The second take is empty.
        assert!(b.take_audit_records().is_empty());
    }

    #[test]
    fn audit_buffer_cap_drops_oldest_entries() {
        // An unbounded audit buffer would leak
        // memory if no one ever calls
        // `take_audit_records`. The cap is 10_000
        // by default; a 3-cap forces the
        // overflow path quickly.
        let b = WslBridge::new().with_audit_buffer_cap(3);
        for i in 0..5 {
            b.push_audit_record(mk_record(1, i));
        }
        let drained = b.take_audit_records();
        assert_eq!(drained.len(), 3, "cap=3 means we keep at most 3");
        // The two oldest (indices 0 and 1) were
        // dropped; the newest three survive.
        assert_eq!(drained[0].command_index, 2);
        assert_eq!(drained[1].command_index, 3);
        assert_eq!(drained[2].command_index, 4);
    }

    #[test]
    fn audit_buffer_cap_zero_is_unbounded() {
        // `with_audit_buffer_cap(0)` opts out
        // of the cap (useful for tests). Pushing
        // 1000 entries must not drop any.
        let b = WslBridge::new().with_audit_buffer_cap(0);
        for i in 0..1000 {
            b.push_audit_record(mk_record(1, i));
        }
        assert_eq!(b.take_audit_records().len(), 1000);
    }

    #[test]
    fn write_audit_entry_skipped_when_audit_log_disabled() {
        // v0.2.1: when the operator turns off
        // the audit log, `write_audit_entry` is
        // a no-op entirely (no JSONL write,
        // no buffer push). This is the contract
        // the existing v0.1 tests rely on; the
        // buffer-push side is new in v0.2.1.
        let dir = std::env::temp_dir().join(format!(
            "bicera-wslbridge-audit-off-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let cfg = RuntimeConfig {
            audit_log: false,
            audit_log_dir: dir.clone(),
            ..RuntimeConfig::default()
        };
        let b = WslBridge::new();
        let plan = RuntimePlan {
            genome_id: bicera_core::GenomeId(1),
            commands: vec![crate::shell::Command {
                program: "echo".into(),
                args: vec!["hi".into()],
                env: vec![],
                safety_note: String::new(),
                trait_index: 0,
            }],
            manifest: crate::emitter::RuntimeManifest {
                n_commands: 1,
                n_refused: 0,
                refused_tags: vec![],
                timestamp: "1970-01-01T00:00:00Z".into(),
                config: RuntimeConfig::default(),
                fingerprint: 0,
            },
        };
        let outcome: Result<RunOutcome, BackendError> = Ok(RunOutcome {
            exit_code: 0,
            stdout: "hi\n".into(),
            stderr: String::new(),
            duration_ms: 5,
            hit_resource_cap: false,
        });
        b.write_audit_entry(&cfg, &plan, 0, "echo", &["hi".into()], &outcome);
        // Buffer is still empty; the JSONL file
        // does not exist.
        assert!(b.take_audit_records().is_empty());
        assert!(!dir.join("wsl-bridge-audit.jsonl").exists());
    }

    #[test]
    fn write_audit_entry_pushes_to_buffer_and_jsonl() {
        // v0.2.1: when the audit log is on,
        // `write_audit_entry` writes the JSONL
        // line AND pushes the in-memory record
        // to the buffer. The two surfaces never
        // disagree.
        let dir = std::env::temp_dir().join(format!(
            "bicera-wslbridge-audit-on-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let cfg = RuntimeConfig {
            audit_log: true,
            audit_log_dir: dir.clone(),
            ..RuntimeConfig::default()
        };
        let b = WslBridge::new();
        let plan = RuntimePlan {
            genome_id: bicera_core::GenomeId(7),
            commands: vec![crate::shell::Command {
                program: "echo".into(),
                args: vec!["hi".into()],
                env: vec![],
                safety_note: String::new(),
                trait_index: 0,
            }],
            manifest: crate::emitter::RuntimeManifest {
                n_commands: 1,
                n_refused: 0,
                refused_tags: vec![],
                timestamp: "1970-01-01T00:00:00Z".into(),
                config: RuntimeConfig::default(),
                fingerprint: 0,
            },
        };
        let outcome: Result<RunOutcome, BackendError> = Ok(RunOutcome {
            exit_code: 0,
            stdout: "hi\n".into(),
            stderr: String::new(),
            duration_ms: 5,
            hit_resource_cap: false,
        });
        b.write_audit_entry(&cfg, &plan, 0, "echo", &["hi".into()], &outcome);
        let drained = b.take_audit_records();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].genome_id, 7);
        assert_eq!(drained[0].program, "echo");
        assert!(dir.join("wsl-bridge-audit.jsonl").exists());
    }
}
