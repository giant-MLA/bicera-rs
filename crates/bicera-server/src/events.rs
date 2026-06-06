//! Server events broadcast over the WebSocket and the `/api/train`
//! status endpoint.

use serde::{Deserialize, Serialize};

/// All events a client can receive from the server.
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
    /// A `MemoryGraph` fingerprint (used by the UI's memory
    /// inspector).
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
    /// Periodic leaderboard snapshot from a swarm job. Pushed
    /// after each `aggregation_interval` rounds (and on
    /// completion). The UI's `Leaderboard` view subscribes to
    /// this; a fuller snapshot is also available from
    /// `GET /api/swarm/:job_id/leaderboard`.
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

/// One row of a leaderboard snapshot — a flattened view of
/// `bicera_swarm::leaderboard::AgentStats` for the wire.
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
    /// Mean fitness for this agent's role (0.0 for the other).
    pub mean_fitness: f64,
}

impl ServerEvent {
    /// Job id this event belongs to.
    pub fn job_id(&self) -> &str {
        match self {
            ServerEvent::TrainingStarted { job_id, .. }
            | ServerEvent::TrainingProgress { job_id, .. }
            | ServerEvent::TrainingCompleted { job_id, .. }
            | ServerEvent::TrainingFailed { job_id, .. }
            | ServerEvent::SwarmStarted { job_id, .. }
            | ServerEvent::SwarmProgress { job_id, .. }
            | ServerEvent::SwarmCompleted { job_id, .. }
            | ServerEvent::MemoryFingerprint { job_id, .. }
            | ServerEvent::LeaderboardUpdate { job_id, .. }
            | ServerEvent::Note { job_id, .. } => job_id,
        }
    }
}
