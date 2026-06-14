//! Postgres persistence for BICERA (Meta: persistence).
//!
//! ## Goal
//!
//! Move BICERA's in-memory state to Postgres so
//! the audit log, the memory graph, and the
//! tournament leaderboard survive process
//! restarts. The v0.1 behaviour (in-memory
//! only) is the default; the Postgres backend
//! is opt-in via a config flag. The two are
//! kept in sync in v0.1 (write-through); v0.2
//! will drop the in-memory mirror.
//!
//! ## What gets persisted
//!
//! Three subsystems have durable state worth
//! persisting (the rest — telemetry, the
//! in-process `tracing` JSON — is the operator's
//! tracing backend's problem, not ours):
//!
//! 1. **Memory graph** — `bicera-memory::MemoryGraph`
//!    nodes (one per `GenomeId` with an
//!    `Observation`) and edges (ancestor /
//!    similar / influences / repurposed).
//! 2. **Leaderboard** — per-match results
//!    from `bicera-arena::tournament`.
//! 3. **Audit log** — per-`Command`
//!    `RunAuditEntry`s from the runtime.
//!
//! ## Driver
//!
//! `sqlx` with the `runtime-tokio` and
//! `postgres` features. Compile-time SQL
//! verification is a real win for the
//! long-lived schema; the ~20 MB build cost
//! is paid once and fits the workspace's
//! existing dependency footprint.
//!
//! We do **not** use the `migrate` feature of
//! sqlx; the migration is small (4 tables) and
//! kept as a hand-written `tools/init-db.sql`
//! file the operator runs once.
//!
//! ## API
//!
//! The crate's public API is a single
//! [`Storage`] struct that owns a
//! [`sqlx::PgPool`] and exposes the three
//! persistence backends as methods. See
//! `docs/plan-persistence.md` for the design
//! record.
//!
//! ## Integration
//!
//! The crate is opt-in: every consumer has a
//! `storage: Option<Arc<Storage>>` config
//! field that defaults to `None` (the v0.1
//! in-memory behaviour). When `Some`, the
//! consumer write-throughs to Postgres in
//! addition to the in-memory store. v0.2
//! drops the in-memory mirror.

#![deny(rust_2018_idioms)]
#![warn(missing_docs)]

pub mod audit;
pub mod leaderboard;
pub mod memory;
pub mod pool;
pub mod schema;

pub use audit::{AuditEntry, PostgresAuditLog};
pub use leaderboard::{AgentLeaderboardEntry, LeaderboardEntry, PostgresLeaderboard};
pub use memory::PostgresMemoryGraph;
pub use pool::{Storage, StorageError};
pub use schema::init_db;

/// Re-export of the SQLx Postgres types so
/// consumers don't have to add `sqlx` as a
/// direct dep just to talk to the pool.
pub use sqlx::postgres::PgPool;
