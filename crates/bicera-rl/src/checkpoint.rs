//! Save / load [`PolicyNet`](crate::net::PolicyNet) weights to disk.
//!
//! The on-disk format is a tiny JSON document:
//!
//! ```json
//! { "version": 2, "input_dim": 17, "hidden_dim": 16, "action_dim": 15, "params": [...] }
//! ```
//!
//! Production-grade code would use Burn's `Recorder` for typed
//! checkpoints; we keep the prototype's format simple so the file
//! can be inspected with `jq`.
//!
//! ## Versioning
//!
//! `version` is the schema version, not the on-disk layout's mtime.
//! v1 used a 4-dim state (last-3-traits + length). v2 uses a 17-dim
//! state (bag-of-traits + length + running fitness). v1 checkpoints
//! load with the old `input_dim` and would silently mismatch the
//! current env's state vector, so [`load_policy`] rejects anything
//! other than the current version with a clear error.

use crate::net::{DensePolicyNet, NetConfig, PolicyNet};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Current checkpoint schema version. Bump when the state layout
/// (and therefore the net's `input_dim`) or the param ordering
/// changes.
pub const CURRENT_VERSION: u32 = 2;

/// A serialisable snapshot of a `DensePolicyNet`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyCheckpoint {
    /// Input dimension.
    pub input_dim: usize,
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// Action dimension.
    pub action_dim: usize,
    /// Flat parameter vector.
    pub params: Vec<f64>,
    /// Schema version. Bumped if the on-disk layout changes.
    pub version: u32,
}

impl PolicyCheckpoint {
    /// Build a checkpoint from any `PolicyNet` whose shape matches
    /// `DensePolicyNet` (input/hidden/action dim + flat params).
    pub fn from_net(net: &DensePolicyNet) -> Self {
        Self {
            input_dim: net.input_dim(),
            hidden_dim: net.hidden_dim(),
            action_dim: net.action_dim(),
            params: net.params().to_vec(),
            version: CURRENT_VERSION,
        }
    }

    /// Materialise a `DensePolicyNet` from this checkpoint.
    pub fn into_net(self) -> DensePolicyNet {
        let cfg = NetConfig {
            input_dim: self.input_dim,
            hidden_dim: self.hidden_dim,
            action_dim: self.action_dim,
            // Seed is irrelevant for a loaded network.
            seed: 0,
        };
        DensePolicyNet::from_params(cfg, self.params)
    }
}

/// Errors produced when reading/writing a checkpoint.
#[derive(Debug, Error)]
pub enum CheckpointError {
    /// I/O error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parse/serialise error.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    /// Checkpoint was written by an incompatible schema version.
    /// v1 had a 4-dim state; v2 has a 17-dim state. Loading v1 would
    /// silently mismatch the env.
    #[error("checkpoint version {found} is not supported (expected {expected}); re-train to migrate")]
    UnsupportedVersion {
        /// Version found on disk.
        found: u32,
        /// Version the current build expects.
        expected: u32,
    },
}

/// Save a network to `path` as a JSON checkpoint.
pub fn save_policy<P: AsRef<Path>>(net: &DensePolicyNet, path: P) -> Result<(), CheckpointError> {
    let cp = PolicyCheckpoint::from_net(net);
    let json = serde_json::to_string_pretty(&cp)?;
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, json)?;
    Ok(())
}

/// Load a network from a JSON checkpoint file.
pub fn load_policy<P: AsRef<Path>>(path: P) -> Result<DensePolicyNet, CheckpointError> {
    let json = fs::read_to_string(path)?;
    let cp: PolicyCheckpoint = serde_json::from_str(&json)?;
    if cp.version != CURRENT_VERSION {
        return Err(CheckpointError::UnsupportedVersion {
            found: cp.version,
            expected: CURRENT_VERSION,
        });
    }
    Ok(cp.into_net())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::NetConfig;

    #[test]
    fn round_trip_checkpoint() {
        let net = DensePolicyNet::new(NetConfig {
            input_dim: 17,
            hidden_dim: 4,
            action_dim: 3,
            seed: 1,
        });
        let dir = std::env::temp_dir().join(format!("bicera-rl-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("policy.bin.json");
        save_policy(&net, &path).unwrap();
        let loaded = load_policy(&path).unwrap();
        assert_eq!(loaded.params().len(), net.params().len());
        for (a, b) in loaded.params().iter().zip(net.params().iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn load_rejects_old_version() {
        // Hand-craft a v1-style checkpoint on disk (4-dim input).
        // v1 didn't write a `version` field; serde will fail to
        // deserialise it as `PolicyCheckpoint` and that's also an
        // error — covered by the JSON error arm. We test the
        // explicit version-mismatch arm by writing a v2 with the
        // wrong version number.
        let dir = std::env::temp_dir().join(format!("bicera-rl-test-ver-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("policy.bin.json");
        // v1 with old 4-dim input dim.
        let stale = serde_json::json!({
            "input_dim": 4,
            "hidden_dim": 16,
            "action_dim": 16,
            "params": vec![0.0_f64; 4 * 16 + 16 + 16 * 16 + 16 + 16 + 1],
            "version": 1,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&stale).unwrap()).unwrap();
        let err = load_policy(&path).expect_err("should reject v1");
        match err {
            CheckpointError::UnsupportedVersion { found: 1, expected: CURRENT_VERSION } => {}
            other => panic!("expected UnsupportedVersion, got {other:?}"),
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
