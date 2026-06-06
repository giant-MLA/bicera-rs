//! Wire types shared between REST requests and WebSocket events.
//!
//! Kept in their own module so the views and the API helpers
//! can import them without pulling in the rest of the UI.

use serde::{Deserialize, Serialize};

/// `POST /api/train` body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartTrainRequest {
    /// `"attacker"` or `"defender"`.
    pub role: String,
    /// Number of episodes to train for.
    pub episodes: usize,
}

/// `POST /api/{train,swarm}` response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartResponse {
    /// The newly allocated job id.
    pub job_id: String,
}

/// `POST /api/swarm` body.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StartSwarmRequest {
    /// Number of pathogens in the swarm.
    pub n_attackers: u32,
    /// Number of defenders in the swarm.
    pub n_defenders: u32,
    /// Rounds to run.
    pub max_rounds: u32,
}

/// Wire format for a `MemoryGraph` fingerprint, as pushed by
/// `ServerEvent::MemoryFingerprint` and consumed by the
/// `MemoryInspector` view.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryFingerprint {
    /// Hash of the graph.
    pub graph_fp: u64,
    /// Hash of the influence store.
    pub influence_fp: u64,
    /// Node count.
    pub nodes: usize,
    /// Edge count.
    pub edges: usize,
}

/// All events a client can receive from the server. Tagged
/// enum, dispatched by `kind` on the wire. Mirrors the server's
/// `bicera_server::events::ServerEvent`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ServerEvent {
    /// Emitted when a new training job starts.
    TrainingStarted {
        /// Job id.
        job_id: String,
        /// Role being trained.
        role: String,
        /// Number of rollouts to run.
        episodes: usize,
    },
    /// Periodic progress event from a training job.
    TrainingProgress {
        /// Job id.
        job_id: String,
        /// Episode index (0-based).
        episode: usize,
        /// Mean return over completed episodes in the rollout.
        mean_return: f64,
        /// Mean policy loss.
        mean_policy_loss: f64,
        /// Mean value loss.
        mean_value_loss: f64,
        /// Mean entropy.
        mean_entropy: f64,
    },
    /// Emitted when a training job finishes successfully.
    TrainingCompleted {
        /// Job id.
        job_id: String,
        /// Path to the saved checkpoint.
        checkpoint_path: String,
        /// Total rollouts.
        rollouts: usize,
    },
    /// Emitted when a training job fails.
    TrainingFailed {
        /// Job id.
        job_id: String,
        /// Error message.
        error: String,
    },
    /// Emitted when a new swarm job starts.
    SwarmStarted {
        /// Job id.
        job_id: String,
        /// Number of pathogens.
        n_attackers: usize,
        /// Number of defenders.
        n_defenders: usize,
        /// Rounds to run.
        max_rounds: u32,
    },
    /// Periodic progress event from a swarm run.
    SwarmProgress {
        /// Job id.
        job_id: String,
        /// Current round.
        round: u32,
        /// Total matches run so far.
        matches: u32,
    },
    /// Emitted when a swarm job finishes.
    SwarmCompleted {
        /// Job id.
        job_id: String,
        /// Total rounds.
        rounds: u32,
        /// Total matches.
        matches: u32,
    },
    /// A `MemoryGraph` fingerprint.
    MemoryFingerprint {
        /// Job id.
        job_id: String,
        /// Hash of the graph.
        graph_fp: u64,
        /// Hash of the influence store.
        influence_fp: u64,
        /// Node count.
        nodes: usize,
        /// Edge count.
        edges: usize,
    },
    /// Periodic leaderboard snapshot from a swarm job.
    LeaderboardUpdate {
        /// Job id.
        job_id: String,
        /// Round this snapshot was taken after.
        round: u32,
        /// All agents and their per-round stats.
        entries: Vec<LeaderboardEntry>,
    },
    /// Generic note / error from any job.
    Note {
        /// Job id.
        job_id: String,
        /// Free-form message.
        message: String,
    },
}

/// One row of a leaderboard snapshot. Mirrors the server's
/// `bicera_server::events::LeaderboardEntry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    /// Agent id (e.g. `1` for an attacker, `101` for a defender).
    pub id: u32,
    /// `"pathogen"` or `"immune"`.
    pub role: String,
    /// Rounds this agent has played.
    pub rounds_played: u32,
    /// Pathogen evasions (always 0 for defenders).
    pub evasions: u32,
    /// Defender quarantines (always 0 for pathogens).
    pub quarantines: u32,
    /// Tools minted (always 0 for pathogens).
    pub tools_minted: u32,
    /// Mean fitness for this agent's role.
    pub mean_fitness: f64,
}
