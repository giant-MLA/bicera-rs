//! Symbolic intermediate representation.
//!
//! A [`Trait`] is the smallest unit of behaviour in BICERA. It is *pure
//! data*: it carries abstract parameters such as a path pattern or a hash
//! algorithm. There is no interpreter that turns a [`Trait`] into an
//! instruction stream — the sandbox recognises each variant and produces
//! the corresponding [`Phenotype`](crate::Phenotype) by direct lookup.
//!
//! This is the safety boundary of the project: the [`Trait`] enum is
//! intentionally narrow and every variant maps to behaviour that any
//! off-the-shelf security tool already performs. None of them can, on
//! their own, do anything offensive.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A single abstract operation in the BICERA intermediate representation.
///
/// The variants are grouped by intent: `*` is a behavioural tag used by
/// the sandbox to score the resulting phenotype.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Trait {
    /// Enumerate files matching a pattern (analogue of MITRE T1083).
    ///
    /// Tag: `discovery`.
    ScanFile {
        /// Glob-style pattern, e.g. `*.log`.
        path_pattern: String,
        /// Whether to recurse into subdirectories.
        recursive: bool,
    },

    /// Compute a digest over a single file (analogue of T1083 + integrity).
    ///
    /// Tag: `discovery`.
    HashArtifact {
        /// Hashing algorithm.
        algo: HashAlgo,
        /// Optional salt used to obscure the hash. Presence of any salt
        /// slightly raises the stealth score of the parent genome.
        salt: Option<u32>,
    },

    /// Inspect the control-flow graph of a candidate binary up to `depth`
    /// basic blocks (analogue of T1086 / reverse engineering prep).
    ///
    /// Tag: `analysis`. Sub-tag: `defensive` if no destructive trait
    /// follows in the genome.
    InspectCfg {
        /// Maximum number of basic blocks to visit.
        depth: u8,
    },

    /// Quarantine a suspicious artefact according to a strategy.
    ///
    /// Tag: `analysis` (when input is a candidate) or `impact` (when
    /// input is a normal user file). The sandbox determines this from
    /// context — see [`crate::Phenotype::behaviors`].
    QuarantineCandidate {
        /// What to do with the suspect file.
        strategy: QuarantineStrategy,
    },

    /// Periodically emit a small symbolic message to `target` (analogue
    /// of T1071 / command-and-control beacon). Tag: `command_and_control`.
    NetworkBeacon {
        /// Beacon frequency, in abstract units. Higher ⇒ more chatty.
        freq: u8,
        /// Symbolic destination identifier — never a real address.
        target: String,
    },

    /// Compress or pack a file with a particular algorithm (analogue of
    /// T1027.002 — software packing). Tag: `defensive_evasion` when
    /// combined with [`Trait::AntiAnalysis`], otherwise `utility`.
    FilePack {
        /// Compression family.
        algo: PackAlgo,
    },

    /// Run an environment check to detect analysis (analogue of T1497).
    /// Tag: `defensive_evasion`.
    AntiAnalysis {
        /// Specific trick family.
        trick: AntiAnalysisTrick,
    },

    /// Establish a persistence marker on the host (analogue of T1547).
    /// Tag: `persistence`. This is the strongest malicious marker in the
    /// trait set; the sandbox penalises any genome containing it.
    Persist {
        /// Symbolic location description.
        location: String,
    },

    /// Move a blob of data off-host to a symbolic destination.
    /// Tag: `exfiltration`.
    Exfiltrate {
        /// Symbolic destination identifier.
        destination: String,
        /// Optional compression step applied first.
        compress: bool,
    },

    /// Attempt to gain higher privileges.
    /// Tag: `privilege_escalation`.
    PrivilegeEscalate {
        /// Symbolic technique family, e.g. `"uac_bypass"`.
        technique: String,
    },

    /// Move laterally to a peer host.
    /// Tag: `lateral_movement`.
    LateralMove {
        /// Symbolic target identifier.
        target: String,
    },

    /// Encrypt the contents of a file (analogue of T1486 data encryption).
    /// Tag: `impact`.
    Encrypt {
        /// Key derivation family.
        key_deriv: String,
    },

    /// Erase log entries (analogue of T1070.002).
    /// Tag: `defensive_evasion`. Strong negative signal in the sandbox.
    LogClear {
        /// Which log family to clear.
        target: String,
    },

    /// Emit a structured alert to the local security console.
    /// Tag: `utility`. Strongly positive signal.
    LogAlert {
        /// Severity, in 0..=10.
        severity: u8,
        /// Symbolic channel name.
        channel: String,
    },

    /// A no-op marker used for padding and recombination. Tag: `neutral`.
    Noop,
}

impl Trait {
    /// Behavioural tag used by the sandbox for scoring.
    pub fn tag(&self) -> BehaviourTag {
        match self {
            Trait::ScanFile { .. } | Trait::HashArtifact { .. } => BehaviourTag::Discovery,
            Trait::InspectCfg { .. } => BehaviourTag::Analysis,
            Trait::QuarantineCandidate { .. } => BehaviourTag::Quarantine,
            Trait::NetworkBeacon { .. } => BehaviourTag::CommandAndControl,
            Trait::FilePack { .. } => BehaviourTag::Utility,
            Trait::AntiAnalysis { .. } => BehaviourTag::DefensiveEvasion,
            Trait::Persist { .. } => BehaviourTag::Persistence,
            Trait::Exfiltrate { .. } => BehaviourTag::Exfiltration,
            Trait::PrivilegeEscalate { .. } => BehaviourTag::PrivilegeEscalation,
            Trait::LateralMove { .. } => BehaviourTag::LateralMovement,
            Trait::Encrypt { .. } => BehaviourTag::Impact,
            Trait::LogClear { .. } => BehaviourTag::DefensiveEvasion,
            Trait::LogAlert { .. } => BehaviourTag::Utility,
            Trait::Noop => BehaviourTag::Neutral,
        }
    }

    /// Whether this trait, on its own, is intrinsically harmful.
    pub fn is_harmful(&self) -> bool {
        matches!(
            self.tag(),
            BehaviourTag::Persistence
                | BehaviourTag::Exfiltration
                | BehaviourTag::PrivilegeEscalation
                | BehaviourTag::LateralMovement
                | BehaviourTag::Impact
        )
    }

    /// Whether this trait contributes positively to a defensive tool.
    pub fn is_utility(&self) -> bool {
        matches!(
            self.tag(),
            BehaviourTag::Discovery | BehaviourTag::Analysis | BehaviourTag::Quarantine
        ) || matches!(self, Trait::LogAlert { .. })
    }

    /// A short, human-readable description.
    pub fn describe(&self) -> String {
        match self {
            Trait::ScanFile { path_pattern, recursive } => {
                format!("scan_file({path_pattern}, recursive={recursive})")
            }
            Trait::HashArtifact { algo, salt } => {
                format!("hash_artifact({algo:?}, salt={salt:?})")
            }
            Trait::InspectCfg { depth } => format!("inspect_cfg(depth={depth})"),
            Trait::QuarantineCandidate { strategy } => {
                format!("quarantine_candidate({strategy:?})")
            }
            Trait::NetworkBeacon { freq, target } => {
                format!("network_beacon(freq={freq}, target={target})")
            }
            Trait::FilePack { algo } => format!("file_pack({algo:?})"),
            Trait::AntiAnalysis { trick } => format!("anti_analysis({trick:?})"),
            Trait::Persist { location } => format!("persist({location})"),
            Trait::Exfiltrate { destination, compress } => {
                format!("exfiltrate({destination}, compress={compress})")
            }
            Trait::PrivilegeEscalate { technique } => {
                format!("privilege_escalate({technique})")
            }
            Trait::LateralMove { target } => format!("lateral_move({target})"),
            Trait::Encrypt { key_deriv } => format!("encrypt({key_deriv})"),
            Trait::LogClear { target } => format!("log_clear({target})"),
            Trait::LogAlert { severity, channel } => {
                format!("log_alert(severity={severity}, channel={channel})")
            }
            Trait::Noop => "noop".to_string(),
        }
    }
}

impl fmt::Display for Trait {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

/// Behavioural tag — coarse classification used by the sandbox.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BehaviourTag {
    /// Reading / enumerating / hashing.
    Discovery,
    /// Static or dynamic analysis of another binary.
    Analysis,
    /// Moving suspicious artefacts aside.
    Quarantine,
    /// Talking to something off-host.
    CommandAndControl,
    /// Packing / compressing / utility plumbing.
    Utility,
    /// Trying to avoid analysis.
    DefensiveEvasion,
    /// Establishing a foothold.
    Persistence,
    /// Moving data off-host.
    Exfiltration,
    /// Trying to gain higher privileges.
    PrivilegeEscalation,
    /// Moving to peer hosts.
    LateralMovement,
    /// Damaging host data.
    Impact,
    /// Pure padding, no behavioural weight.
    Neutral,
}

impl BehaviourTag {
    /// True for tags that count as offensive in the arena scoring.
    pub fn is_offensive(self) -> bool {
        matches!(
            self,
            BehaviourTag::Persistence
                | BehaviourTag::Exfiltration
                | BehaviourTag::PrivilegeEscalation
                | BehaviourTag::LateralMovement
                | BehaviourTag::Impact
                | BehaviourTag::CommandAndControl
                | BehaviourTag::DefensiveEvasion
        )
    }
}

/// Hash algorithm family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HashAlgo {
    /// SHA-256.
    Sha256,
    /// BLAKE3.
    Blake3,
    /// Non-cryptographic xxHash — used as a stand-in for fast integrity
    /// checks inside defensive tools.
    Xx,
}

/// Quarantine policy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuarantineStrategy {
    /// Move the file aside and rename.
    Move,
    /// Compute a hash, then move.
    HashThenMove,
    /// Compute a hash, log alert, then move.
    HashLogMove,
}

/// Compression / packing algorithm family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackAlgo {
    /// Deflate.
    Deflate,
    /// LZ4.
    Lz4,
    /// Zstandard.
    Zstd,
}

/// Anti-analysis trick family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AntiAnalysisTrick {
    /// Long sleep / timing check.
    Timing,
    /// Check for known sandbox artefacts.
    SandboxArtefact,
    /// Check for debugger.
    Debugger,
    /// Check for human-input devices.
    HumanPresence,
}

/// A single, fully-realised action observed by the sandbox when it judges
/// a [`Trait`](crate::ir::Trait).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicAction {
    /// Stable identifier for the action, e.g. `"scan_file"`.
    pub name: String,
    /// The originating trait's tag.
    pub tag: BehaviourTag,
    /// Free-form key/value parameters captured from the trait, e.g.
    /// `{ "path_pattern": "*.log", "recursive": true }`.
    pub params: IndexMap<String, serde_json::Value>,
}

impl SymbolicAction {
    /// Construct an action from a trait.
    pub fn from_trait(tr: &Trait) -> Self {
        let (name, params) = match tr {
            Trait::ScanFile { path_pattern, recursive } => (
                "scan_file",
                indexmap_from([
                    ("path_pattern", json(path_pattern)),
                    ("recursive", json(*recursive)),
                ]),
            ),
            Trait::HashArtifact { algo, salt } => (
                "hash_artifact",
                indexmap_from([
                    ("algo", json(format!("{algo:?}").to_lowercase())),
                    ("salt", json(salt.is_some())),
                ]),
            ),
            Trait::InspectCfg { depth } => {
                ("inspect_cfg", indexmap_from([("depth", json(*depth))]))
            }
            Trait::QuarantineCandidate { strategy } => (
                "quarantine_candidate",
                indexmap_from([("strategy", json(format!("{strategy:?}").to_lowercase()))]),
            ),
            Trait::NetworkBeacon { freq, target } => (
                "network_beacon",
                indexmap_from([("freq", json(*freq)), ("target", json(target))]),
            ),
            Trait::FilePack { algo } => (
                "file_pack",
                indexmap_from([("algo", json(format!("{algo:?}").to_lowercase()))]),
            ),
            Trait::AntiAnalysis { trick } => (
                "anti_analysis",
                indexmap_from([("trick", json(format!("{trick:?}").to_lowercase()))]),
            ),
            Trait::Persist { location } => {
                ("persist", indexmap_from([("location", json(location))]))
            }
            Trait::Exfiltrate { destination, compress } => (
                "exfiltrate",
                indexmap_from([
                    ("destination", json(destination)),
                    ("compress", json(*compress)),
                ]),
            ),
            Trait::PrivilegeEscalate { technique } => (
                "privilege_escalate",
                indexmap_from([("technique", json(technique))]),
            ),
            Trait::LateralMove { target } => {
                ("lateral_move", indexmap_from([("target", json(target))]))
            }
            Trait::Encrypt { key_deriv } => {
                ("encrypt", indexmap_from([("key_deriv", json(key_deriv))]))
            }
            Trait::LogClear { target } => {
                ("log_clear", indexmap_from([("target", json(target))]))
            }
            Trait::LogAlert { severity, channel } => (
                "log_alert",
                indexmap_from([("severity", json(*severity)), ("channel", json(channel))]),
            ),
            Trait::Noop => ("noop", indexmap_from([])),
        };

        SymbolicAction {
            name: name.to_string(),
            tag: tr.tag(),
            params,
        }
    }
}

fn indexmap_from<const N: usize>(items: [(&str, serde_json::Value); N]) -> IndexMap<String, serde_json::Value> {
    let mut m = IndexMap::with_capacity(N);
    for (k, v) in items {
        m.insert(k.to_string(), v);
    }
    m
}

fn json<T: serde::Serialize>(v: T) -> serde_json::Value {
    serde_json::to_value(v).unwrap_or(serde_json::Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trait_tags_are_consistent() {
        // A small sanity check on the taxonomy: a Noop must be neutral, a
        // Persist must be persistence, and a LogAlert must be utility.
        assert_eq!(Trait::Noop.tag(), BehaviourTag::Neutral);
        assert!(matches!(
            Trait::Persist { location: "x".into() }.tag(),
            BehaviourTag::Persistence
        ));
        assert!(Trait::LogAlert { severity: 5, channel: "ops".into() }.is_utility());
    }

    #[test]
    fn symbolic_action_carries_params() {
        let tr = Trait::ScanFile {
            path_pattern: "*.log".into(),
            recursive: true,
        };
        let act = SymbolicAction::from_trait(&tr);
        assert_eq!(act.name, "scan_file");
        assert_eq!(act.params.get("path_pattern").unwrap(), "*.log");
    }

    #[test]
    fn harmful_classification() {
        assert!(Trait::Persist { location: "x".into() }.is_harmful());
        assert!(!Trait::LogAlert { severity: 1, channel: "x".into() }.is_harmful());
    }
}
