-- tools/init-db.sql — BICERA Postgres schema (Meta: persistence).
--
-- This is the same SQL that `bicera_storage::schema::init_db`
-- runs programmatically. Keep them in sync. The source of
-- truth is `crates/bicera-storage/src/schema.rs`; this file
-- is for operators who want to run the migration outside the
-- binary (e.g. via `psql` in a CI job or a one-shot init
-- container).
--
-- Usage:
--   psql "$BICERA_STORAGE_URL" -f tools/init-db.sql
--
-- The script is idempotent: every statement is `IF NOT
-- EXISTS`. Re-running on a populated DB is a no-op.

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
