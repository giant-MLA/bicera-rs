//! Thin REST + WebSocket helpers shared by all views.
//!
//! Three small async fns cover the only calls the UI makes:
//! `start_train`, `start_swarm`, `list_models`. WebSocket
//! subscription is left to each view (the boilerplate is small
//! and inlined for clarity).

use crate::wire::{StartResponse, StartSwarmRequest, StartTrainRequest};
use serde::{Deserialize, Serialize};

/// `POST` a JSON body and decode the JSON response.
pub async fn post_json<T: Serialize, R: for<'de> Deserialize<'de>>(
    path: &str,
    body: &T,
) -> Result<R, String> {
    let body_json = serde_json::to_string(body).map_err(|e| e.to_string())?;
    let resp = gloo_net::http::Request::post(path)
        .header("Content-Type", "application/json")
        .body(body_json)
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    if !(200..300).contains(&status) {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {}: {text}", status));
    }
    resp.json::<R>().await.map_err(|e| e.to_string())
}

/// `GET` a path and return the body as plain text.
pub async fn get_text(path: &str) -> Result<String, String> {
    let resp = gloo_net::http::Request::get(path)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status();
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {}", status));
    }
    resp.text().await.map_err(|e| e.to_string())
}

/// Start a training job. Returns the new job id.
pub async fn start_train(role: &str, episodes: usize) -> Result<String, String> {
    let req = StartTrainRequest { role: role.into(), episodes };
    let r: StartResponse = post_json("/api/train", &req).await?;
    Ok(r.job_id)
}

/// Start a swarm run. Returns the new job id.
pub async fn start_swarm(
    n_attackers: u32,
    n_defenders: u32,
    max_rounds: u32,
) -> Result<String, String> {
    let req = StartSwarmRequest { n_attackers, n_defenders, max_rounds };
    let r: StartResponse = post_json("/api/swarm", &req).await?;
    Ok(r.job_id)
}

/// List the saved checkpoint filenames. Convenience wrapper
/// around `GET /api/models`.
pub async fn list_models() -> Result<Vec<String>, String> {
    let text = get_text("/api/models").await?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

/// Read a full `MemoryGraph` snapshot for a swarm job. The
/// `GraphSnapshot` shape lives on the server; we decode it
/// into a permissive struct here.
pub async fn fetch_graph(job_id: &str) -> Result<GraphSnapshot, String> {
    let path = format!("/api/swarm/{job_id}/graph");
    get_text(&path)
        .await
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
}

/// Minimal wire shape for `GET /api/swarm/:id/graph` — the
/// server returns the same `GraphSnapshot` it uses internally.
/// We only need `nodes` and `edges` for the force-directed
/// renderer; the rest is ignored.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphSnapshot {
    /// All nodes in the graph.
    pub nodes: Vec<GraphNode>,
    /// All directed edges.
    pub edges: Vec<GraphEdge>,
}

/// One node in a `GraphSnapshot`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphNode {
    /// Stable serial id (1-indexed).
    pub id: u64,
    /// The original `GenomeId` this node wraps.
    pub genome_id: u64,
    /// Role classification: `tool`, `pathogen`, or `other`.
    pub kind: String,
    /// Human-readable label for the UI.
    pub label: String,
    /// How many times this genome has been observed.
    pub visits: u32,
    /// Whether the last observation was quarantined.
    pub quarantined: bool,
}

/// One edge in a `GraphSnapshot`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct GraphEdge {
    /// Source node id (matches a `GraphNode::id`).
    pub from: u64,
    /// Target node id.
    pub to: u64,
    /// Edge kind as a string.
    pub kind: String,
    /// Edge weight.
    pub weight: f64,
}
