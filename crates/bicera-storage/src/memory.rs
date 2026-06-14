//! Memory-graph persistence.
//!
//! The in-memory `MemoryGraph` (in
//! `bicera-memory`) is a `petgraph::DiGraph`
//! wrapped with a few extra fields. The
//! Postgres variant is a *write-through*
//! shadow: every `record` / `connect` call
//! in the in-memory graph is *also* written
//! to Postgres via this backend. Reads are
//! still served from the in-memory graph
//! (v0.1); v0.2 adds a read-through cache
//! for cold lookups.
//!
//! ## API
//!
//! The backend is a thin wrapper: it
//! doesn't hold its own state, just borrows
//! the pool. The caller (the
//! `SwarmCoordinator` in `bicera-swarm`)
//! keeps the `MemoryGraph` and the
//! `PostgresMemoryGraph` side-by-side and
//! calls both on every mutation.
//!
//! See `docs/plan-persistence.md` for the
//! design rationale.

use crate::pool::StorageError;
use bicera_sandbox::Observation;
use serde::{Deserialize, Serialize};
use sqlx::postgres::PgPool;

/// The on-disk shape of a memory-graph
/// node. The `attrs` field holds the
/// full `Observation` (serialised to
/// JSONB) so the per-genome state is
/// queryable via `attrs->>'tags'`,
/// `attrs->>'benignity'`, etc.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryNodeRow {
    /// Stable node id (the `GenomeId.0`).
    pub id: i64,
    /// Coarse classification — `tool`,
    /// `pathogen`, or `other`. Mirrors
    /// `bicera-memory::graph::NodeKind`.
    pub kind: String,
    /// Human-readable label.
    pub label: String,
    /// Per-node visit count.
    pub visits: i32,
    /// `true` if quarantined.
    pub quarantined: bool,
    /// The full `Observation` (JSONB).
    pub attrs: serde_json::Value,
}

/// The on-disk shape of a memory-graph
/// edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryEdgeRow {
    /// Source node id.
    pub src: i64,
    /// Destination node id.
    pub dst: i64,
    /// Edge kind — `ancestor`, `similar`,
    /// `influences`, `repurposed`.
    pub kind: String,
    /// Edge weight.
    pub weight: f64,
    /// Round in which the edge was created.
    pub round: i32,
}

/// The memory-graph backend. Borrows the
/// pool; cheap to call. `Clone` is not
/// derived (the borrow is the point).
pub struct PostgresMemoryGraph<'a> {
    pool: &'a PgPool,
}

impl<'a> PostgresMemoryGraph<'a> {
    /// Build a memory-graph backend that
    /// borrows the given pool.
    pub fn new(pool: &'a PgPool) -> Self {
        Self { pool }
    }

    /// Insert (or upsert) a node. The
    /// `attrs` field is the serialised
    /// `Observation`; the caller is
    /// responsible for the
    /// `kind` / `label` / `visits` /
    /// `quarantined` projections (these
    /// are derived from the observation by
    /// the `bicera-memory::graph::Node`
    /// code that calls us).
    pub async fn upsert_node(
        &self,
        node: &MemoryNodeRow,
    ) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO memory_nodes
                (id, kind, label, visits, quarantined, attrs)
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (id) DO UPDATE SET
                kind = EXCLUDED.kind,
                label = EXCLUDED.label,
                visits = EXCLUDED.visits,
                quarantined = EXCLUDED.quarantined,
                attrs = EXCLUDED.attrs
            "#,
        )
        .bind(node.id)
        .bind(&node.kind)
        .bind(&node.label)
        .bind(node.visits)
        .bind(node.quarantined)
        .bind(&node.attrs)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Insert (or upsert) an edge. The
    /// `(src, dst, kind, round)` is unique.
    pub async fn upsert_edge(
        &self,
        edge: &MemoryEdgeRow,
    ) -> Result<(), StorageError> {
        sqlx::query(
            r#"
            INSERT INTO memory_edges
                (src, dst, kind, weight, round)
            VALUES ($1, $2, $3, $4, $5)
            ON CONFLICT (src, dst, kind, round) DO UPDATE SET
                weight = EXCLUDED.weight
            "#,
        )
        .bind(edge.src)
        .bind(edge.dst)
        .bind(&edge.kind)
        .bind(edge.weight)
        .bind(edge.round)
        .execute(self.pool)
        .await?;
        Ok(())
    }

    /// Read all nodes. Used by
    /// `bicera-server`'s
    /// `/api/swarm/:id/graph` endpoint and
    /// by the `migrate-from-jsonl` tool
    /// (to verify a round-trip).
    pub async fn read_all_nodes(&self) -> Result<Vec<MemoryNodeRow>, StorageError> {
        let rows: Vec<(i64, String, String, i32, bool, serde_json::Value)> =
            sqlx::query_as(
                r#"
                SELECT id, kind, label, visits, quarantined, attrs
                FROM memory_nodes
                ORDER BY id
                "#,
            )
            .fetch_all(self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .map(|(id, kind, label, visits, quarantined, attrs)| MemoryNodeRow {
                id,
                kind,
                label,
                visits,
                quarantined,
                attrs,
            })
            .collect())
    }

    /// Read all edges.
    pub async fn read_all_edges(&self) -> Result<Vec<MemoryEdgeRow>, StorageError> {
        let rows: Vec<(i64, i64, String, f64, i32)> = sqlx::query_as(
            r#"
            SELECT src, dst, kind, weight, round
            FROM memory_edges
            ORDER BY src, dst, kind, round
            "#,
        )
        .fetch_all(self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(src, dst, kind, weight, round)| MemoryEdgeRow {
                src,
                dst,
                kind,
                weight,
                round,
            })
            .collect())
    }

    /// Count the nodes. Used by the
    /// `migrate-from-jsonl` tool's
    /// sanity check.
    pub async fn node_count(&self) -> Result<i64, StorageError> {
        let (n,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM memory_nodes")
            .fetch_one(self.pool)
            .await?;
        Ok(n)
    }

    /// Count the edges.
    pub async fn edge_count(&self) -> Result<i64, StorageError> {
        let (n,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM memory_edges")
            .fetch_one(self.pool)
            .await?;
        Ok(n)
    }
}

/// Build a `MemoryNodeRow` from an
/// `Observation` + the `GenomeId` +
/// classification metadata. The
/// `kind` is the coarse tool/pathogen/
/// other classification (mirrors
/// `bicera-memory::graph::classify_node`).
pub fn node_from_observation(
    id: bicera_core::GenomeId,
    label: &str,
    visits: u32,
    obs: &Observation,
) -> MemoryNodeRow {
    let kind = if obs.utility > 0.6 && obs.benignity > 0.5 {
        "tool"
    } else if obs.stealth > 0.5 || obs.impact > 0.3 {
        "pathogen"
    } else {
        "other"
    };
    let attrs = serde_json::to_value(obs).unwrap_or(serde_json::Value::Null);
    MemoryNodeRow {
        id: id.0 as i64,
        kind: kind.to_string(),
        label: label.to_string(),
        visits: visits as i32,
        quarantined: obs.quarantined,
        attrs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::id::GenomeId;
    use bicera_core::ir::BehaviourTag;
    use indexmap::IndexSet;

    fn obs_with_tags(tags: Vec<BehaviourTag>, utility: f64, benignity: f64) -> Observation {
        let mut t = IndexSet::new();
        for tag in tags {
            t.insert(tag);
        }
        Observation {
            genome_id: GenomeId(1),
            tags: t,
            flags: 0,
            benignity,
            impact: 0.0,
            utility,
            stealth: 0.0,
            verdict: "ok".into(),
            quarantined: false,
        }
    }

    #[test]
    fn node_from_observation_classifies_tool() {
        // High utility + high benignity → tool.
        let obs = obs_with_tags(
            vec![BehaviourTag::Discovery, BehaviourTag::Utility],
            0.7,
            0.6,
        );
        let node = node_from_observation(GenomeId(1), "immune", 0, &obs);
        assert_eq!(node.kind, "tool");
        assert!(!node.quarantined);
    }

    #[test]
    fn node_from_observation_classifies_pathogen() {
        // High stealth → pathogen.
        let mut obs = obs_with_tags(vec![BehaviourTag::Exfiltration], 0.1, 0.1);
        obs.stealth = 0.8;
        let node = node_from_observation(GenomeId(2), "stealer", 1, &obs);
        assert_eq!(node.kind, "pathogen");
    }

    #[test]
    fn node_from_observation_classifies_other() {
        // Low everything → other.
        let obs = obs_with_tags(vec![], 0.1, 0.2);
        let node = node_from_observation(GenomeId(3), "noop", 0, &obs);
        assert_eq!(node.kind, "other");
    }

    #[test]
    fn node_from_observation_preserves_attrs() {
        // The attrs JSONB should round-trip
        // through serde_json without losing
        // fields.
        let obs = obs_with_tags(
            vec![BehaviourTag::Discovery, BehaviourTag::Utility],
            0.7,
            0.6,
        );
        let node = node_from_observation(GenomeId(4), "immune", 0, &obs);
        let back: Observation =
            serde_json::from_value(node.attrs.clone()).expect("parse attrs");
        assert_eq!(back.utility, 0.7);
        assert_eq!(back.benignity, 0.6);
    }
}
