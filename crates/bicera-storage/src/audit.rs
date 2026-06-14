//! Audit-log persistence.
//!
//! One row per `Command` run inside a
//! microVM. The schema mirrors the
//! `RunAuditEntry` shape in
//! `bicera-runtime::firecracker`; the
//! `stdout` / `stderr` fields are large
//! blobs (the per-`Command` 9p share
//! reader captures them verbatim) and
//! live in their own columns so a query
//! by `genome_id` doesn't have to
//! de-serialise them.
//!
//! See `docs/plan-persistence.md` for the
//! design rationale.

use crate::pool::StorageError;
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPool;

/// The on-disk shape of an audit-log row.
/// Mirrors the in-memory `AuditLogSummary`
/// shape (the read-side type used by the
/// integrity monitor) so the two are
/// interchangeable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuditEntry {
    /// Wall-clock timestamp of the run.
    pub ts: chrono::DateTime<chrono::Utc>,
    /// The genome that produced this run.
    pub genome_id: i64,
    /// The program executed
    /// (e.g. `/bin/ls`).
    pub program: String,
    /// The arguments.
    pub args: Vec<String>,
    /// Exit code from the program.
    pub exit_code: i32,
    /// Duration in milliseconds.
    pub duration_ms: i64,
    /// Optional SHA-256 of the kernel.
    #[serde(default)]
    pub sha256_kernel: Option<String>,
    /// Optional SHA-256 of the rootfs.
    #[serde(default)]
    pub sha256_rootfs: Option<String>,
    /// Captured stdout (may be large).
    #[serde(default)]
    pub stdout: Option<String>,
    /// Captured stderr (may be large).
    #[serde(default)]
    pub stderr: Option<String>,
    /// The Firecracker process id.
    #[serde(default)]
    pub firecracker_pid: Option<i32>,
}

/// The audit-log backend. Borrows the
/// pool; cheap to call. `Clone` is not
/// derived (the borrow is the point).
pub struct PostgresAuditLog<'a> {
    pool: &'a PgPool,
}

impl<'a> PostgresAuditLog<'a> {
    /// Build an audit-log backend that
    /// borrows the given pool.
    pub fn new(pool: &'a PgPool) -> Self {
        Self { pool }
    }

    /// Insert a single audit entry. Used
    /// by the runtime's per-`Command`
    /// write path; the v0.1 contract is
    /// best-effort (errors are logged but
    /// don't fail the run). v0.2 batches
    /// these.
    pub async fn insert(
        &self,
        entry: &AuditEntry,
    ) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO audit_log
                (ts, genome_id, program, args, exit_code,
                 duration_ms, sha256_kernel, sha256_rootfs,
                 stdout, stderr, firecracker_pid)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            "#,
        )
        .bind(entry.ts)
        .bind(entry.genome_id)
        .bind(&entry.program)
        .bind(serde_json::to_value(&entry.args)?)
        .bind(entry.exit_code)
        .bind(entry.duration_ms)
        .bind(&entry.sha256_kernel)
        .bind(&entry.sha256_rootfs)
        .bind(&entry.stdout)
        .bind(&entry.stderr)
        .bind(entry.firecracker_pid)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Read the most recent N entries for a
    /// `genome_id`. Used by the integrity
    /// monitor's post-hoc
    /// `runtime_outcome` signal.
    pub async fn recent_for_genome(
        &self,
        genome_id: i64,
        limit: i64,
    ) -> Result<Vec<AuditEntry>, StorageError> {
        let rows: Vec<(
            chrono::DateTime<chrono::Utc>,
            i64,
            String,
            serde_json::Value,
            i32,
            i64,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<String>,
            Option<i32>,
        )> = sqlx::query_as(
            r#"
            SELECT ts, genome_id, program, args, exit_code,
                   duration_ms, sha256_kernel, sha256_rootfs,
                   stdout, stderr, firecracker_pid
            FROM audit_log
            WHERE genome_id = $1
            ORDER BY ts DESC
            LIMIT $2
            "#,
        )
        .bind(genome_id)
        .bind(limit)
        .fetch_all(self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(
                |(ts, genome_id, program, args, exit_code, duration_ms,
                  sha256_kernel, sha256_rootfs, stdout, stderr,
                  firecracker_pid)| {
                    let args: Vec<String> = serde_json::from_value(args)
                        .unwrap_or_default();
                    AuditEntry {
                        ts,
                        genome_id,
                        program,
                        args,
                        exit_code,
                        duration_ms,
                        sha256_kernel,
                        sha256_rootfs,
                        stdout,
                        stderr,
                        firecracker_pid,
                    }
                },
            )
            .collect())
    }

    /// Count the rows for a `genome_id`.
    pub async fn count_for_genome(
        &self,
        genome_id: i64,
    ) -> Result<i64, StorageError> {
        let (n,): (i64,) =
            sqlx::query_as("SELECT COUNT(*) FROM audit_log WHERE genome_id = $1")
                .bind(genome_id)
                .fetch_one(self.pool)
                .await?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_entry_round_trips_through_json() {
        let entry = AuditEntry {
            ts: chrono::Utc::now(),
            genome_id: 42,
            program: "/bin/ls".into(),
            args: vec!["-la".into(), "/var/log".into()],
            exit_code: 0,
            duration_ms: 123,
            sha256_kernel: Some("abc".into()),
            sha256_rootfs: Some("def".into()),
            stdout: Some("total 12\n".into()),
            stderr: None,
            firecracker_pid: Some(1234),
        };
        let json = serde_json::to_string(&entry).expect("serialise");
        let back: AuditEntry = serde_json::from_str(&json).expect("parse");
        assert_eq!(entry, back);
    }

    #[test]
    fn audit_entry_serialises_args_as_array() {
        // The `args` field is `Vec<String>`
        // in memory and `JSONB` in Postgres.
        // The on-the-wire JSON must be a
        // JSON array (not a string). This
        // guards against a regression where
        // someone adds a serde wrapper that
        // stringifies the array.
        let entry = AuditEntry {
            ts: chrono::Utc::now(),
            genome_id: 1,
            program: "x".into(),
            args: vec!["a".into(), "b".into()],
            exit_code: 0,
            duration_ms: 0,
            sha256_kernel: None,
            sha256_rootfs: None,
            stdout: None,
            stderr: None,
            firecracker_pid: None,
        };
        let v: serde_json::Value =
            serde_json::to_value(&entry).expect("serialise");
        assert!(v["args"].is_array(), "args should be a JSON array");
        assert_eq!(v["args"][0], "a");
    }
}
