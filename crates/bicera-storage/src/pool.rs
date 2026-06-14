//! [`Storage`] — the crate's top-level handle.
//!
//! A `Storage` owns a [`sqlx::PgPool`] and
//! exposes the three persistence backends
//! (memory, leaderboard, audit) as method
//! calls. The `Storage` is `Clone` (the
//! underlying `PgPool` is `Arc`-shaped), so
//! it can be cheaply shared across threads /
//! async tasks.

use crate::audit::PostgresAuditLog;
use crate::leaderboard::PostgresLeaderboard;
use crate::memory::PostgresMemoryGraph;
use sqlx::postgres::PgPool;
use thiserror::Error;

/// Errors produced by the storage layer.
#[derive(Debug, Error)]
pub enum StorageError {
    /// SQLx error (connection, query, etc.).
    #[error("sqlx: {0}")]
    Sqlx(#[from] sqlx::Error),
    /// Serialisation error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// Schema initialisation error (typically a
    /// missing extension or a permissions
    /// issue).
    #[error("schema: {0}")]
    Schema(String),
    /// The pool is not connected.
    #[error("storage: not connected")]
    NotConnected,
}

/// The top-level storage handle. Cheap to
/// `clone` (the underlying `PgPool` is
/// internally `Arc`'d).
#[derive(Clone)]
pub struct Storage {
    pool: PgPool,
}

impl Storage {
    /// Connect to Postgres. The URL is the
    /// standard `postgres://user:pass@host/db`
    /// form. The connection is lazy — the pool
    /// is built but no connection is opened
    /// until the first query.
    pub async fn connect(url: &str) -> Result<Self, StorageError> {
        let pool = sqlx::postgres::PgPoolOptions::new()
            // v0.1: small pool. The runtime's
            // per-`Command` audit log is the
            // hot path; the workspace is
            // single-host (no replicas), so a
            // pool of 8 covers the v0.1 worst
            // case (one tournament running +
            // the server's /api/swarm queries).
            .max_connections(8)
            .acquire_timeout(std::time::Duration::from_secs(5))
            .connect(url)
            .await?;
        Ok(Self { pool })
    }

    /// Build a `Storage` from an existing
    /// `PgPool`. Useful for tests (sqlx's
    /// `PgPool` test fixture) and for
    /// operators who want to customise the
    /// pool (e.g. `max_connections`,
    /// `acquire_timeout`).
    pub fn from_pool(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Initialise the schema (idempotent —
    /// uses `CREATE TABLE IF NOT EXISTS`).
    /// See `crate::schema::init_db` and
    /// `tools/init-db.sql` for the SQL.
    pub async fn init_schema(&self) -> Result<(), StorageError> {
        crate::schema::init_db(&self.pool).await
    }

    /// The memory-graph backend. Borrows the
    /// pool; cheap to call.
    pub fn memory(&self) -> PostgresMemoryGraph<'_> {
        PostgresMemoryGraph::new(&self.pool)
    }

    /// The leaderboard backend. Borrows the
    /// pool; cheap to call.
    pub fn leaderboard(&self) -> PostgresLeaderboard<'_> {
        PostgresLeaderboard::new(&self.pool)
    }

    /// The audit-log backend. Borrows the
    /// pool; cheap to call.
    pub fn audit(&self) -> PostgresAuditLog<'_> {
        PostgresAuditLog::new(&self.pool)
    }

    /// The raw `PgPool`. Useful for
    /// `migrate-from-jsonl` and for ad-hoc
    /// queries in the server's
    /// `/api/swarm/:id/graph` endpoint.
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("pool_size", &self.pool.size())
            .field("pool_num_idle", &self.pool.num_idle())
            .finish()
    }
}
