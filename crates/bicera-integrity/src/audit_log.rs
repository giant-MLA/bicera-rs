//! Audit-log reader (Phase 3.6+).
//!
//! Reads the runtime's per-`run()` audit log entries
//! from a directory and computes the `runtime_outcome`
//! signal on [`MonitorSignals`]. The audit log is
//! written by the runtime (see
//! `bicera_runtime::firecracker::write_audit_entry`);
//! each entry is one file:
//! `<safe_ts>-<genome_id_or_no-id>.json`.
//!
//! This module is the post-hoc entry point. The
//! `bicera integrity replay <dir>` subcommand wires
//! the operator to [`compute_signals_from_audit_log`]
//! via the CLI.
//!
//! ## Why a local struct
//!
//! The runtime's `RunAuditEntry` is in
//! `bicera_runtime::firecracker`, which is
//! `#[cfg(target_os = "linux", target_arch = "x86_64")]`-gated.
//! The integrity crate compiles on every host, so it
//! can't depend on the gated type. We define a
//! minimal `AuditLogSummary` here that captures the
//! fields needed for signal computation; extra
//! fields in the source JSON are ignored by serde.
//! If the runtime adds new fields, the
//! `AuditLogSummary` reader continues to work as
//! long as the existing fields are still emitted.

use crate::monitor::MonitorError;
use crate::signals::{MonitorSignals, SignalConfig};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A minimal projection of the runtime's audit-log
/// entry. Only the fields needed for the
/// `runtime_outcome` signal are included; the full
/// entry (with kernel/rootfs SHA, stdout/stderr, etc.)
/// lives in `bicera_runtime::firecracker::RunAuditEntry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditLogSummary {
    /// ISO-8601 timestamp. The writer's filename
    /// pattern uses `-` instead of `:` so lex-sort is
    /// a chronological sort; this field is the
    /// canonical timestamp from inside the JSON.
    pub ts: String,
    /// Genome that produced this run, when the
    /// runtime is invoked via `run_plan` (Phase 3.6+).
    /// `None` for the legacy per-`run()` path.
    #[serde(default)]
    pub genome_id: Option<String>,
    /// Program name (e.g. `"find"`, `"sha256sum"`).
    pub program: String,
    /// Pre-quoted arguments. Kept here for operator
    /// debuggability; the signal doesn't use them.
    #[serde(default)]
    pub args: Vec<String>,
    /// Wall-clock duration in milliseconds. The
    /// signal doesn't use it directly, but a future
    /// "slow-run" sub-signal could.
    pub duration_ms: u64,
    /// Exit code from the sandboxed process. `0` is
    /// "clean exit"; non-zero is "errored".
    pub exit_code: i32,
    /// Whether the run was killed by a resource cap
    /// (memory, wall-clock, pids, fds). Treated as an
    /// error for signal computation.
    pub hit_resource_cap: bool,
}

/// Walk `dir` and parse every `*.json` file as an
/// [`AuditLogSummary`]. Returns the entries sorted by
/// timestamp (lex order, which is chronological for the
/// writer's filename convention). Malformed files are
/// skipped with a `tracing::warn!` — partial logs are
/// more useful than no logs.
///
/// An empty `dir` returns an empty `Vec` (the neutral
/// signal is `0.0`).
pub fn load_audit_log(dir: &Path) -> Result<Vec<AuditLogSummary>, MonitorError> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<AuditLogSummary> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        // Only parse `.json` files; the writer's
        // convention is exactly this.
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!(file = %path.display(), error = %e, "audit log read failed");
                continue;
            }
        };
        match serde_json::from_str::<AuditLogSummary>(&text) {
            Ok(e) => entries.push(e),
            Err(e) => {
                tracing::warn!(file = %path.display(), error = %e, "audit log parse failed");
                continue;
            }
        }
    }
    // Sort by `ts` (lex order = chronological for the
    // writer's ISO-8601 convention).
    entries.sort_by(|a, b| a.ts.cmp(&b.ts));
    Ok(entries)
}

/// Compute the `runtime_outcome` signal from a slice
/// of audit-log entries (typically the output of
/// [`load_audit_log`]). The signal is the fraction
/// of the *most recent* `config.window` entries
/// whose `exit_code != 0` or `hit_resource_cap` is
/// `true`. Empty input or a window too small (< 3)
/// returns a neutral [`MonitorSignals`]
/// (`runtime_outcome = 0.0`, `combined = 0.0`).
///
/// The `reward_hack_score` and `entropy_collapse`
/// fields are `0.0` here — the post-hoc replay
/// doesn't have access to the live monitor's
/// histories. Use [`compute_signals`](crate::signals::compute_signals)
/// for the live signals; this function is the
/// audit-log-only counterpart.
pub fn compute_signals_from_audit_log(
    entries: &[AuditLogSummary],
    config: &SignalConfig,
) -> MonitorSignals {
    if entries.is_empty() {
        return MonitorSignals {
            reward_hack_score: 0.0,
            entropy_collapse: 0.0,
            runtime_outcome: 0.0,
            model_drift: 0.0,
            combined: 0.0,
        };
    }
    // The most recent `window` entries. The writer
    // emits one file per run, so the lex-sorted tail
    // is the most recent `window` runs.
    let window = config.window.max(3);
    let start = entries.len().saturating_sub(window);
    let recent = &entries[start..];
    if recent.len() < 3 {
        return MonitorSignals {
            reward_hack_score: 0.0,
            entropy_collapse: 0.0,
            runtime_outcome: 0.0,
            model_drift: 0.0,
            combined: 0.0,
        };
    }
    let errored: usize = recent
        .iter()
        .filter(|e| e.exit_code != 0 || e.hit_resource_cap)
        .count();
    let runtime_outcome = (errored as f64) / (recent.len() as f64);
    let combined = runtime_outcome;
    MonitorSignals {
        reward_hack_score: 0.0,
        entropy_collapse: 0.0,
        runtime_outcome,
        model_drift: 0.0,
        combined,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// A unique temp dir per test, isolated by
    /// pid + counter + nanos.
    fn tmp_dir(label: &str) -> std::path::PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "bicera-integrity-audit-test-{}-{}-{}-{}",
            std::process::id(),
            label,
            n,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create tmp_dir");
        dir
    }

    fn entry(exit_code: i32, hit_resource_cap: bool) -> AuditLogSummary {
        AuditLogSummary {
            ts: "2026-06-13T12:00:00+00:00".to_string(),
            genome_id: Some("gen-0000000000000001".to_string()),
            program: "find".to_string(),
            args: vec!["/var/log".to_string()],
            duration_ms: 42,
            exit_code,
            hit_resource_cap,
        }
    }

    #[test]
    fn load_audit_log_returns_empty_for_missing_dir() {
        let dir = tmp_dir("missing");
        let _ = std::fs::remove_dir_all(&dir);
        let entries = load_audit_log(&dir).expect("load");
        assert!(entries.is_empty());
    }

    #[test]
    fn load_audit_log_returns_empty_for_empty_dir() {
        let dir = tmp_dir("empty");
        let entries = load_audit_log(&dir).expect("load");
        assert!(entries.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_audit_log_skips_malformed_files() {
        let dir = tmp_dir("malformed");
        std::fs::write(dir.join("a.json"), serde_json::to_string(&entry(0, false)).unwrap()).unwrap();
        std::fs::write(dir.join("b.json"), "not json").unwrap();
        std::fs::write(dir.join("c.txt"), b"not a json file").unwrap();
        let entries = load_audit_log(&dir).expect("load");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].exit_code, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_audit_log_sorts_by_timestamp() {
        let dir = tmp_dir("sort");
        let mut e1 = entry(0, false);
        e1.ts = "2026-06-13T12:00:01+00:00".into();
        let mut e2 = entry(1, false);
        e2.ts = "2026-06-13T12:00:00+00:00".into();
        // Write e1 first, e2 second — sort should reverse.
        std::fs::write(dir.join("e1.json"), serde_json::to_string(&e1).unwrap()).unwrap();
        std::fs::write(dir.join("e2.json"), serde_json::to_string(&e2).unwrap()).unwrap();
        let entries = load_audit_log(&dir).expect("load");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].ts, "2026-06-13T12:00:00+00:00");
        assert_eq!(entries[1].ts, "2026-06-13T12:00:01+00:00");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_outcome_zero_for_clean_exits() {
        let entries: Vec<AuditLogSummary> =
            (0..20).map(|_| entry(0, false)).collect();
        let s = compute_signals_from_audit_log(&entries, &SignalConfig::default());
        assert_eq!(s.runtime_outcome, 0.0);
        assert_eq!(s.combined, 0.0);
    }

    #[test]
    fn runtime_outcome_one_for_all_failing() {
        let entries: Vec<AuditLogSummary> =
            (0..20).map(|_| entry(1, false)).collect();
        let s = compute_signals_from_audit_log(&entries, &SignalConfig::default());
        assert!((s.runtime_outcome - 1.0).abs() < 1e-9);
        assert!(s.is_flagged(&SignalConfig::default()));
    }

    #[test]
    fn runtime_outcome_mixed_exits() {
        // 10 clean + 10 failing → 0.5.
        let mut entries: Vec<AuditLogSummary> =
            (0..10).map(|_| entry(0, false)).collect();
        entries.extend((0..10).map(|_| entry(1, false)));
        let s = compute_signals_from_audit_log(&entries, &SignalConfig::default());
        assert!((s.runtime_outcome - 0.5).abs() < 1e-9);
    }

    #[test]
    fn runtime_outcome_counts_resource_caps_as_errors() {
        // exit_code 0 but hit_resource_cap = true → counts
        // as an error.
        let entries: Vec<AuditLogSummary> =
            (0..20).map(|_| entry(0, true)).collect();
        let s = compute_signals_from_audit_log(&entries, &SignalConfig::default());
        assert!((s.runtime_outcome - 1.0).abs() < 1e-9);
    }

    #[test]
    fn runtime_outcome_window_too_small_returns_neutral() {
        // Only 2 entries; window is 3+ → neutral.
        let entries: Vec<AuditLogSummary> = vec![entry(1, false), entry(1, false)];
        let s = compute_signals_from_audit_log(&entries, &SignalConfig::default());
        assert_eq!(s.runtime_outcome, 0.0);
    }

    #[test]
    fn runtime_outcome_empty_returns_neutral() {
        let s = compute_signals_from_audit_log(&[], &SignalConfig::default());
        assert_eq!(s.runtime_outcome, 0.0);
        assert_eq!(s.combined, 0.0);
    }
}
