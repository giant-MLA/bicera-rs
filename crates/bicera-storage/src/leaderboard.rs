//! Leaderboard persistence (one row per agent per match).
//!
//! v0.1 collapsed per-agent data into a single
//! `agent_id=0, role='match'` row; v0.2 stores the
//! real per-agent breakdown so the
//! `GET /api/swarm/:job_id/leaderboard` endpoint can
//! return per-agent rows.
//!
//! ## Schema
//!
//! `leaderboard_entries` columns:
//! * `job_id` — one tournament run
//! * `agent_id` — the per-agent id (`GenomeId.0`)
//! * `role` — `pathogen` or `immune`
//! * `seed` — the per-match seed
//! * `fitness` — the per-agent fitness
//! * `novelty` — the per-agent novelty score
//!   (0.0 for defenders; only pathogens have a
//!   novelty term today)
//! * `evasions`, `quarantines`, `tools_minted` —
//!   the per-agent counters
//! * `rounds_played` — the per-agent round count
//!
//! See `docs/plan-persistence.md` and
//! `docs/architecture.md` "Recent changes
//! (Chapter 5)" for the design rationale.

use crate::pool::StorageError;
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPool;
use uuid::Uuid;

/// One leaderboard row — per-agent view
/// (v0.2). The v0.1 collapsed `LeaderboardEntry`
/// (per-match aggregate) is preserved below as a
/// back-compat shim; new callers should use this
/// type.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentLeaderboardEntry {
    /// Tournament run id.
    pub job_id: Uuid,
    /// Agent id.
    pub agent_id: i64,
    /// Role — `pathogen` or `immune`.
    pub role: String,
    /// Per-match seed.
    pub seed: i64,
    /// Per-agent fitness.
    pub fitness: f64,
    /// Per-agent novelty score (0.0 for defenders).
    pub novelty: f64,
    /// Per-agent evasion count.
    pub evasions: i32,
    /// Per-agent quarantine count.
    pub quarantines: i32,
    /// Per-agent tools minted.
    pub tools_minted: i32,
    /// Per-agent rounds played.
    pub rounds_played: i32,
    /// Wall-clock timestamp (set by `insert`;
    /// the operator can override for replays).
    #[serde(default = "default_now")]
    pub ts: chrono::DateTime<chrono::Utc>,
}

fn default_now() -> chrono::DateTime<chrono::Utc> {
    chrono::Utc::now()
}

/// Per-match aggregate (the v0.1 shape).
/// Preserved for back-compat with the existing
/// `migrate` tool + the `TournamentEntry`
/// `serde_json::from_value` round-trip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    /// Tournament run id.
    pub job_id: Uuid,
    /// Per-match seed.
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
    /// Wall-clock timestamp.
    #[serde(default = "default_now")]
    pub ts: chrono::DateTime<chrono::Utc>,
}

/// The leaderboard backend. Borrows the pool;
/// cheap to call. `Clone` is not derived (the
/// borrow is the point).
pub struct PostgresLeaderboard<'a> {
    pool: &'a PgPool,
}

impl<'a> PostgresLeaderboard<'a> {
    /// Build a leaderboard backend that borrows
    /// the given pool.
    pub fn new(pool: &'a PgPool) -> Self {
        Self { pool }
    }

    /// Insert a per-agent leaderboard row
    /// (v0.2). Idempotent: re-running on the
    /// same `(job_id, agent_id, role, seed)`
    /// updates the row in place. The
    /// `(job_id, agent_id, role, seed)`
    /// uniqueness is the natural key for
    /// per-agent per-match data.
    pub async fn insert_agent(
        &self,
        entry: &AgentLeaderboardEntry,
    ) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO leaderboard_entries
                (job_id, agent_id, role, seed, fitness, novelty,
                 evasions, quarantines, tools_minted, rounds_played, ts)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, COALESCE($11, now()))
            ON CONFLICT (job_id, agent_id, role, seed) DO UPDATE SET
                fitness = EXCLUDED.fitness,
                novelty = EXCLUDED.novelty,
                evasions = EXCLUDED.evasions,
                quarantines = EXCLUDED.quarantines,
                tools_minted = EXCLUDED.tools_minted,
                rounds_played = EXCLUDED.rounds_played
            "#,
        )
        .bind(entry.job_id)
        .bind(entry.agent_id)
        .bind(&entry.role)
        .bind(entry.seed)
        .bind(entry.fitness)
        .bind(entry.novelty)
        .bind(entry.evasions)
        .bind(entry.quarantines)
        .bind(entry.tools_minted)
        .bind(entry.rounds_played)
        .bind(entry.ts)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Batch insert per-agent leaderboard
    /// rows in a single transaction. The
    /// hot-path for a tournament with N
    /// agents × M matches.
    pub async fn insert_agent_batch(
        &self,
        entries: &[AgentLeaderboardEntry],
    ) -> Result<usize, StorageError> {
        let mut tx = self.pool.begin().await?;
        let mut n = 0_usize;
        for entry in entries {
            sqlx::query(
                r#"
                INSERT INTO leaderboard_entries
                    (job_id, agent_id, role, seed, fitness, novelty,
                     evasions, quarantines, tools_minted, rounds_played, ts)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, COALESCE($11, now()))
                ON CONFLICT (job_id, agent_id, role, seed) DO UPDATE SET
                    fitness = EXCLUDED.fitness,
                    novelty = EXCLUDED.novelty,
                    evasions = EXCLUDED.evasions,
                    quarantines = EXCLUDED.quarantines,
                    tools_minted = EXCLUDED.tools_minted,
                    rounds_played = EXCLUDED.rounds_played
                "#,
            )
            .bind(entry.job_id)
            .bind(entry.agent_id)
            .bind(&entry.role)
            .bind(entry.seed)
            .bind(entry.fitness)
            .bind(entry.novelty)
            .bind(entry.evasions)
            .bind(entry.quarantines)
            .bind(entry.tools_minted)
            .bind(entry.rounds_played)
            .bind(entry.ts)
            .execute(&mut *tx)
            .await?;
            n += 1;
        }
        tx.commit().await?;
        Ok(n)
    }

    /// Insert a per-match aggregate row
    /// (v0.1, back-compat). Idempotent via
    /// `ON CONFLICT (job_id, agent_id) DO UPDATE`
    /// with `agent_id=0, role='match'`. This is
    /// the migrate tool's row shape.
    pub async fn insert(
        &self,
        entry: &LeaderboardEntry,
    ) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO leaderboard_entries
                (job_id, agent_id, role, seed, fitness, novelty,
                 evasions, quarantines, tools_minted, rounds_played, ts)
            VALUES ($1, 0, 'match', $2, $3, 0.0, $4, $5, $6, $7, COALESCE($8, now()))
            ON CONFLICT (job_id, agent_id, role, seed) DO UPDATE SET
                fitness = EXCLUDED.fitness,
                evasions = EXCLUDED.evasions,
                quarantines = EXCLUDED.quarantines,
                tools_minted = EXCLUDED.tools_minted,
                rounds_played = EXCLUDED.rounds_played
            "#,
        )
        .bind(entry.job_id)
        .bind(entry.seed as i64)
        .bind(entry.avg_pathogen_fitness)
            .bind(entry.evasions as i32)
            .bind(entry.quarantines as i32)
            .bind(entry.tools_minted as i32)
            .bind(entry.rounds as i32)
        .bind(entry.ts)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Insert a batch of per-match rows in a
    /// single transaction (the v0.1 migrate
    /// tool's path).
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
                    (job_id, agent_id, role, seed, fitness, novelty,
                     evasions, quarantines, tools_minted, rounds_played, ts)
                VALUES ($1, 0, 'match', $2, $3, 0.0, $4, $5, $6, $7, COALESCE($8, now()))
                ON CONFLICT (job_id, agent_id, role, seed) DO UPDATE SET
                    fitness = EXCLUDED.fitness,
                    evasions = EXCLUDED.evasions,
                    quarantines = EXCLUDED.quarantines,
                    tools_minted = EXCLUDED.tools_minted,
                    rounds_played = EXCLUDED.rounds_played
                "#,
            )
            .bind(entry.job_id)
            .bind(entry.seed as i64)
            .bind(entry.avg_pathogen_fitness)
            .bind(entry.evasions as i32)
            .bind(entry.quarantines as i32)
            .bind(entry.tools_minted as i32)
            .bind(entry.rounds as i32)
            .bind(entry.ts)
            .execute(&mut *tx)
            .await?;
            n += 1;
        }
        tx.commit().await?;
        Ok(n)
    }

    /// Read the most recent N per-agent rows
    /// for a `job_id`, filtered by role.
    /// Used by `GET /api/swarm/:job_id/leaderboard`.
    pub async fn recent_agents(
        &self,
        job_id: Uuid,
        role: Option<&str>,
        limit: i64,
    ) -> Result<Vec<AgentLeaderboardEntry>, StorageError> {
        // The v0.2 schema query — the
        // (job_id, role) index makes the
        // role filter cheap.
        let rows: Vec<(
            Uuid, i64, String, i64, f64, f64,
            i32, i32, i32, i32, chrono::DateTime<chrono::Utc>,
        )> = if let Some(role) = role {
            sqlx::query_as(
                r#"
                SELECT job_id, agent_id, role, seed, fitness, novelty,
                       evasions, quarantines, tools_minted, rounds_played, ts
                FROM leaderboard_entries
                WHERE job_id = $1 AND role = $2
                ORDER BY ts DESC
                LIMIT $3
                "#,
            )
            .bind(job_id)
            .bind(role)
            .bind(limit)
            .fetch_all(self.pool)
            .await?
        } else {
            sqlx::query_as(
                r#"
                SELECT job_id, agent_id, role, seed, fitness, novelty,
                       evasions, quarantines, tools_minted, rounds_played, ts
                FROM leaderboard_entries
                WHERE job_id = $1
                ORDER BY ts DESC
                LIMIT $2
                "#,
            )
            .bind(job_id)
            .bind(limit)
            .fetch_all(self.pool)
            .await?
        };
        Ok(rows
            .into_iter()
            .map(
                |(job_id, agent_id, role, seed, fitness, novelty,
                  evasions, quarantines, tools_minted, rounds_played, ts)| {
                    AgentLeaderboardEntry {
                        job_id,
                        agent_id,
                        role,
                        seed,
                        fitness,
                        novelty,
                        evasions,
                        quarantines,
                        tools_minted,
                        rounds_played,
                        ts,
                    }
                },
            )
            .collect())
    }

    /// Read the most recent N per-match rows
    /// (the v0.1 shape, back-compat).
    pub async fn recent(
        &self,
        job_id: Uuid,
        limit: i64,
    ) -> Result<Vec<LeaderboardEntry>, StorageError> {
        let rows: Vec<(
            Uuid, i64, f64, f64, i32, i32, i32, i32, chrono::DateTime<chrono::Utc>,
        )> = sqlx::query_as(
            r#"
            SELECT job_id, seed, fitness,
                   0.0,        -- v0.1 column was avg_defender_fitness; not stored
                   evasions, quarantines, tools_minted, rounds_played, ts
            FROM leaderboard_entries
            WHERE job_id = $1 AND role = 'match'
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
            .map(
                |(job_id, seed, fitness, avg_defender_fitness,
                  evasions, quarantines, tools_minted, rounds_played, ts)| {
                    LeaderboardEntry {
                        job_id,
                        seed: seed as u64,
                        match_id: seed as u64,
                        rounds: rounds_played as u32,
                        avg_pathogen_fitness: fitness,
                        avg_defender_fitness,
                        evasions: evasions as u32,
                        quarantines: quarantines as u32,
                        tools_minted: tools_minted as usize,
                        graph_fingerprint: 0,
                        influence_fingerprint: 0,
                        ts,
                    }
                },
            )
            .collect())
    }

    /// Count the rows for a `job_id`.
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

    #[test]
    fn agent_leaderboard_entry_serialises_to_json() {
        // The SwarmCoordinator's per-round
        // callback pushes AgentStats;
        // AgentLeaderboardEntry is the
        // on-disk shape. Round-trip without
        // a DB.
        let entry = AgentLeaderboardEntry {
            job_id: Uuid::nil(),
            agent_id: 42,
            role: "pathogen".into(),
            seed: 7,
            fitness: 0.85,
            novelty: 0.12,
            evasions: 1,
            quarantines: 0,
            tools_minted: 0,
            rounds_played: 5,
            ts: chrono::Utc::now(),
        };
        let json = serde_json::to_string(&entry).expect("serialise");
        let back: AgentLeaderboardEntry = serde_json::from_str(&json).expect("parse");
        assert_eq!(entry, back);
    }
}
