//! Leaderboard persistence (one row per
//! match).
//!
//! The leaderboard table mirrors the shape
//! of [`bicera_arena::tournament::TournamentEntry`]
//! (per-match aggregate). v0.1 doesn't have
//! per-agent rows; the schema is designed
//! to be extended in v0.2 with an
//! `agent_id` column once the per-agent
//! score breakdown is in the
//! `TournamentResult`.
//!
//! See `docs/plan-persistence.md` for the
//! design rationale.

use crate::pool::StorageError;
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPool;
use uuid::Uuid;

/// One leaderboard row. Mirrors the
/// `TournamentEntry` shape so the
/// `migrate-from-jsonl` tool can
/// `serde_json::from_value` the existing
/// JSONL log lines directly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    /// Stable per-tournament id. One
    /// `TournamentRun` produces many rows
    /// (one per match).
    pub job_id: Uuid,
    /// Per-match seed (the
    /// `TournamentConfig::base_seed + i`
    /// from the tournament config).
    pub seed: u64,
    /// Per-match id (currently `seed`).
    pub match_id: u64,
    /// Rounds actually run.
    pub rounds: u32,
    /// Average pathogen fitness.
    pub avg_pathogen_fitness: f64,
    /// Average defender fitness.
    pub avg_defender_fitness: f64,
    /// Evasions.
    pub evasions: u32,
    /// Quarantines.
    pub quarantines: u32,
    /// Tools minted.
    pub tools_minted: usize,
    /// Fingerprint of the final memory graph.
    pub graph_fingerprint: u64,
    /// Fingerprint of the final influence store.
    pub influence_fingerprint: u64,
    /// Wall-clock timestamp (set by
    /// `insert`; the operator can override
    /// for replays).
    #[serde(default = "default_now")]
    pub ts: chrono::DateTime<chrono::Utc>,
}

fn default_now() -> chrono::DateTime<chrono::Utc> {
    chrono::Utc::now()
}

/// The leaderboard backend. Borrows the
/// pool; cheap to call. `Clone` is not
/// derived (the borrow is the point).
pub struct PostgresLeaderboard<'a> {
    pool: &'a PgPool,
}

impl<'a> PostgresLeaderboard<'a> {
    /// Build a leaderboard backend that
    /// borrows the given pool.
    pub fn new(pool: &'a PgPool) -> Self {
        Self { pool }
    }

    /// Insert a single leaderboard entry.
    /// The `(job_id, seed)` is unique — a
    /// duplicate insert updates the row in
    /// place (the migrate tool uses
    /// `INSERT ... ON CONFLICT DO UPDATE`
    /// semantics so re-running on the same
    /// input is idempotent).
    pub async fn insert(&self, entry: &LeaderboardEntry) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO leaderboard_entries
                (job_id, agent_id, role, seed, fitness,
                 evasions, quarantines, tools_minted, ts)
            VALUES ($1, 0, 'match', $2, $3, $4, $5, $6, COALESCE($7, now()))
            ON CONFLICT (job_id, seed) DO UPDATE SET
                rounds = EXCLUDED.rounds,
                fitness = EXCLUDED.fitness,
                evasions = EXCLUDED.evasions,
                quarantines = EXCLUDED.quarantines,
                tools_minted = EXCLUDED.tools_minted
            "#,
        )
        // The schema is per-agent (the
        // `LeaderboardEntry` shape is a
        // per-match aggregate), so we
        // collapse into one row with
        // `agent_id=0`, `role='match'`,
        // and `fitness=avg_pathogen_fitness`
        // (the most-actionable single
        // number for the leaderboard
        // view). v0.2 will split this into
        // per-agent rows.
        .bind(entry.job_id)
        .bind(entry.seed as i64)
        .bind(entry.avg_pathogen_fitness)
        .bind(entry.evasions as i32)
        .bind(entry.quarantines as i32)
        .bind(entry.tools_minted as i32)
        .bind(entry.ts)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Insert a batch of leaderboard entries
    /// in a single transaction. Faster than
    /// per-row inserts for a tournament
    /// (the runtime's per-`Command` audit
    /// log is the hot path; the leaderboard
    /// is the cold path).
    pub async fn insert_batch(
        &self,
        entries: &[LeaderboardEntry],
    ) -> Result<usize, StorageError> {
        let mut tx = self.pool.begin().await?;
        let mut n = 0_usize;
        for entry in entries {
            sqlx::query(
                r#"
                INSERT INTO leaderboard_entries
                    (job_id, agent_id, role, seed, fitness,
                     evasions, quarantines, tools_minted, ts)
                VALUES ($1, 0, 'match', $2, $3, $4, $5, $6, COALESCE($7, now()))
                ON CONFLICT (job_id, seed) DO UPDATE SET
                    rounds = EXCLUDED.rounds,
                    fitness = EXCLUDED.fitness,
                    evasions = EXCLUDED.evasions,
                    quarantines = EXCLUDED.quarantines,
                    tools_minted = EXCLUDED.tools_minted
                "#,
            )
            .bind(entry.job_id)
            .bind(entry.seed as i64)
            .bind(entry.avg_pathogen_fitness)
            .bind(entry.evasions as i32)
            .bind(entry.quarantines as i32)
            .bind(entry.tools_minted as i32)
            .bind(entry.ts)
            .execute(&mut *tx)
            .await?;
            n += 1;
        }
        tx.commit().await?;
        Ok(n)
    }

    /// Read the most recent N entries for a
    /// `job_id`. Used by the
    /// `bicera-server`'s `/api/leaderboard`
    /// endpoint.
    pub async fn recent(
        &self,
        job_id: Uuid,
        limit: i64,
    ) -> Result<Vec<LeaderboardEntry>, StorageError> {
        // The schema is per-agent; v0.1
        // collapses into one row per
        // match. The read reconstructs a
        // `LeaderboardEntry` from the row
        // (we don't have `rounds` in the
        // schema yet; set it to 0 — the
        // v0.2 schema will add it).
        let rows: Vec<(Uuid, i64, f64, i32, i32, i32, chrono::DateTime<chrono::Utc>)> =
            sqlx::query_as(
                r#"
                SELECT job_id, seed, fitness,
                       evasions, quarantines, tools_minted, ts
                FROM leaderboard_entries
                WHERE job_id = $1
                ORDER BY ts DESC
                LIMIT $2
                "#,
            )
            .bind(job_id)
            .bind(limit)
            .fetch_all(self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .map(|(job_id, seed, fitness, evasions, quarantines, tools_minted, ts)| {
                LeaderboardEntry {
                    job_id,
                    seed: seed as u64,
                    match_id: seed as u64,
                    rounds: 0,
                    avg_pathogen_fitness: fitness,
                    avg_defender_fitness: 0.0,
                    evasions: evasions as u32,
                    quarantines: quarantines as u32,
                    tools_minted: tools_minted as usize,
                    graph_fingerprint: 0,
                    influence_fingerprint: 0,
                    ts,
                }
            })
            .collect())
    }

    /// Count the rows for a `job_id`. Useful
    /// for the migrate tool's
    /// "did the insert actually do
    /// something" sanity check.
    pub async fn count_for_job(&self, job_id: Uuid) -> Result<i64, StorageError> {
        let (n,): (i64,) =
            sqlx::query_as("SELECT COUNT(*) FROM leaderboard_entries WHERE job_id = $1")
                .bind(job_id)
                .fetch_one(self.pool)
                .await?;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaderboard_entry_serialises_to_json() {
        // The migrate-from-jsonl tool reads
        // TournamentEntry JSON. The
        // LeaderboardEntry ↔ TournamentEntry
        // conversion is straightforward
        // (same field names, same types) —
        // we test the round-trip here
        // without a DB.
        let entry = LeaderboardEntry {
            job_id: Uuid::nil(),
            seed: 42,
            match_id: 42,
            rounds: 25,
            avg_pathogen_fitness: 0.85,
            avg_defender_fitness: 0.72,
            evasions: 3,
            quarantines: 5,
            tools_minted: 8,
            graph_fingerprint: 0xDEAD,
            influence_fingerprint: 0xBEEF,
            ts: chrono::Utc::now(),
        };
        let json = serde_json::to_string(&entry).expect("serialise");
        let back: LeaderboardEntry = serde_json::from_str(&json).expect("parse");
        assert_eq!(entry, back);
    }
}
