//! Telemetry: a structured event log emitted by the arena.

use crate::id::{MatchId, RoundId};
use crate::phenotype::Phenotype;
use crate::tool::Tool;
use serde::{Deserialize, Serialize};

/// Discriminator for [`Event`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EventKind {
    /// A new match has started.
    MatchStarted {
        /// The match id.
        match_id: MatchId,
        /// The RNG seed.
        seed: u64,
    },
    /// A round has been completed.
    RoundCompleted {
        /// The round id.
        round: RoundId,
        /// The pathogen's phenotype.
        pathogen_phenotype: Phenotype,
        /// Tools the immune agent produced.
        tools: Vec<Tool>,
    },
    /// A match has ended with a summary.
    MatchEnded {
        /// The match id.
        match_id: MatchId,
        /// Summary text.
        summary: String,
    },
    /// The ethics guardrail blocked a forbidden genome.
    GuardrailTriggered {
        /// The round id.
        round: RoundId,
        /// Reason.
        reason: String,
    },
    /// Informational note.
    Note {
        /// Note text.
        message: String,
    },
}

/// One telemetry event.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Logical timestamp in rounds since match start.
    pub step: u64,
    /// Discriminated payload.
    pub body: EventKind,
}

/// In-memory log of telemetry events.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetryLog {
    events: Vec<Event>,
}

impl TelemetryLog {
    /// Construct an empty log.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an event.
    pub fn push(&mut self, event: Event) {
        self.events.push(event);
    }

    /// Borrow events.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Number of events.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether the log is empty.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Serialise to a pretty JSON string.
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_and_iterate() {
        let mut log = TelemetryLog::new();
        log.push(Event { step: 0, body: EventKind::Note { message: "hello".into() } });
        assert_eq!(log.len(), 1);
        let _ = log.to_json_pretty().unwrap();
    }
}
