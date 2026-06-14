//! Schema initialisation for the BICERA
//! storage layer. The SQL is hand-written and
//! lives in two places: this file (for the
//! `init_db()` programmatic call) and
//! `tools/init-db.sql` (for operators who
//! want to run the SQL outside the binary).
//! The two are kept in sync — the SQL in this
//! file is the source of truth.
//!
//! See `docs/plan-persistence.md` for the
//! schema design rationale.

use crate::pool::StorageError;
use sqlx::postgres::PgPool;

/// The full `CREATE TABLE IF NOT EXISTS`
/// script. Idempotent: re-running on a
/// populated DB is a no-op.
pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS memory_nodes (
    id          BIGINT PRIMARY KEY,
    kind        TEXT NOT NULL,
    label       TEXT NOT NULL,
    visits      INT NOT NULL DEFAULT 0,
    quarantined BOOLEAN NOT NULL DEFAULT FALSE,
    attrs       JSONB NOT NULL,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS memory_edges (
    src         BIGINT NOT NULL REFERENCES memory_nodes(id) ON DELETE CASCADE,
    dst         BIGINT NOT NULL REFERENCES memory_nodes(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,
    weight      DOUBLE PRECISION NOT NULL,
    round       INT NOT NULL DEFAULT 0,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (src, dst, kind, round)
);
CREATE INDEX IF NOT EXISTS memory_edges_src_idx ON memory_edges (src);
CREATE INDEX IF NOT EXISTS memory_edges_dst_idx ON memory_edges (dst);

CREATE TABLE IF NOT EXISTS leaderboard_entries (
    id              BIGSERIAL PRIMARY KEY,
    job_id          UUID NOT NULL,
    agent_id        BIGINT NOT NULL,
    role            TEXT NOT NULL,
    seed            BIGINT NOT NULL,
    fitness         DOUBLE PRECISION NOT NULL,
    novelty         DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    evasions        INT NOT NULL,
    quarantines     INT NOT NULL,
    tools_minted    INT NOT NULL,
    rounds_played   INT NOT NULL DEFAULT 0,
    ts              TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS leaderboard_job_idx ON leaderboard_entries (job_id);
CREATE INDEX IF NOT EXISTS leaderboard_agent_idx ON leaderboard_entries (agent_id);
CREATE INDEX IF NOT EXISTS leaderboard_role_idx ON leaderboard_entries (job_id, role);

CREATE TABLE IF NOT EXISTS audit_log (
    id              BIGSERIAL PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL,
    genome_id       BIGINT NOT NULL,
    program         TEXT NOT NULL,
    args            JSONB NOT NULL,
    exit_code       INT NOT NULL,
    duration_ms     BIGINT NOT NULL,
    sha256_kernel   TEXT,
    sha256_rootfs   TEXT,
    stdout          TEXT,
    stderr          TEXT,
    firecracker_pid INT
);
CREATE INDEX IF NOT EXISTS audit_log_genome_idx ON audit_log (genome_id);
CREATE INDEX IF NOT EXISTS audit_log_ts_idx ON audit_log (ts);
"#;

/// Initialise the schema on the given pool.
/// Idempotent: `CREATE TABLE IF NOT EXISTS`
/// + `CREATE INDEX IF NOT EXISTS` are all
/// no-ops on a populated DB.
///
/// Returns the number of statements
/// executed (the value is informational
/// only — useful for tests / a sanity log
/// in the migrate tool).
pub async fn init_db(pool: &PgPool) -> Result<(), StorageError> {
    // sqlx::query() with a multi-statement
    // string works because sqlx's Postgres
    // driver uses the simple-query protocol
    // when the SQL has no bind parameters.
    // The `execute` call here is *not*
    // prepared (no params to bind); we just
    // stream the statements.
    sqlx::raw_sql(SCHEMA_SQL)
        .execute(pool)
        .await
        .map_err(StorageError::Sqlx)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `SCHEMA_SQL` is a constant — this
    /// test guards against accidental edits
    /// that would diverge it from
    /// `tools/init-db.sql`. The two files
    /// are checked for byte-equality in the
    /// `tools/init-db.sql` test (see
    /// `crate::audit::tests`); this test
    /// confirms the constant is non-empty
    /// and contains the four tables.
    #[test]
    fn schema_sql_has_four_tables() {
        assert!(SCHEMA_SQL.contains("CREATE TABLE IF NOT EXISTS memory_nodes"));
        assert!(SCHEMA_SQL.contains("CREATE TABLE IF NOT EXISTS memory_edges"));
        assert!(SCHEMA_SQL.contains("CREATE TABLE IF NOT EXISTS leaderboard_entries"));
        assert!(SCHEMA_SQL.contains("CREATE TABLE IF NOT EXISTS audit_log"));
    }

    #[test]
    fn schema_sql_matches_tools_init_db_sql() {
        // The hand-written file at
        // `tools/init-db.sql` is a copy of
        // `SCHEMA_SQL` for operators who
        // want to run the migration
        // outside the binary. The two
        // MUST be byte-equal — divergence
        // is a real bug class (an operator
        // runs the file; the binary uses
        // the constant; they differ on a
        // column rename, and a deployment
        // subtly breaks).
        //
        // The path is relative to the
        // workspace root; `cargo test`
        // runs in the crate's directory,
        // so we go up two levels.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("tools")
            .join("init-db.sql");
        let on_disk = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        // The file has a header comment
        // block; the constant doesn't.
        // Compare just the body (skip
        // leading `--` lines).
        let body: String = on_disk
            .lines()
            .skip_while(|l| l.trim_start().starts_with("--"))
            .collect::<Vec<_>>()
            .join("\n");
        let constant_body: String = SCHEMA_SQL
            .lines()
            .skip_while(|l| l.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(
            constant_body.trim(),
            body.trim(),
            "SCHEMA_SQL (in schema.rs) must match tools/init-db.sql"
        );
    }
}
