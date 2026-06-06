//! High-level `train_attacker` and `train_defender` entry points.
//!
//! These functions wire the env, the network, and the PPO trainer
//! together. They accept a [`TrainConfig`] and write the resulting
//! checkpoint to a path of the caller's choice. Both functions
//! return a [`TrainOutcome`] with the final [`PpoStats`] and the
//! path the checkpoint was written to.

use crate::checkpoint::{save_policy, CheckpointError};
use crate::env::{AnyBiceraEnv, GenomeAssemblyEnv, TraitSelectionEnv};
use crate::net::{DensePolicyNet, NetConfig};
use crate::ppo::{PpoConfig, PpoStats, PpoTrainer};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Which side we're training.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainRole {
    /// Attacker / pathogen.
    Attacker,
    /// Defender / immune.
    Defender,
}

/// Top-level training configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Which role.
    pub role: TrainRole,
    /// Number of rollouts to run.
    pub episodes: usize,
    /// PPO hyperparameters.
    pub ppo: PpoConfig,
    /// Network configuration.
    pub net: NetConfig,
    /// RNG seed.
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            role: TrainRole::Attacker,
            episodes: 32,
            ppo: PpoConfig::default(),
            net: NetConfig::for_attacker(),
            seed: 0xC0DE_FACE,
        }
    }
}

/// Result of a training run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainOutcome {
    /// Role that was trained.
    pub role: TrainRole,
    /// Path the checkpoint was written to.
    pub checkpoint_path: PathBuf,
    /// Per-rollout stats.
    pub stats: Vec<PpoStats>,
    /// Wall-clock rollout count.
    pub rollouts: usize,
}

/// Errors produced by training.
#[derive(Debug, Error)]
pub enum TrainError {
    /// PPO inner error.
    #[error("ppo: {0}")]
    Ppo(String),
    /// Checkpoint I/O error.
    #[error("checkpoint: {0}")]
    Checkpoint(#[from] CheckpointError),
}

/// Train an attacker.
pub fn train_attacker(cfg: TrainConfig, out_dir: &Path) -> Result<TrainOutcome, TrainError> {
    train_role(cfg, out_dir)
}

/// Train a defender.
pub fn train_defender(cfg: TrainConfig, out_dir: &Path) -> Result<TrainOutcome, TrainError> {
    train_role(cfg, out_dir)
}

fn train_role(cfg: TrainConfig, out_dir: &Path) -> Result<TrainOutcome, TrainError> {
    std::fs::create_dir_all(out_dir).map_err(CheckpointError::Io)?;
    // The trainer is monomorphised on a single env type, so we wrap
    // the attacker / defender envs in a single `AnyBiceraEnv` and
    // pick the right one at construction time.
    let env: AnyBiceraEnv = match cfg.role {
        TrainRole::Attacker => AnyBiceraEnv::Attacker(TraitSelectionEnv::new(cfg.seed)),
        TrainRole::Defender => AnyBiceraEnv::Defender(GenomeAssemblyEnv::new(cfg.seed)),
    };
    let mut trainer = PpoTrainer::new(
        cfg.ppo.clone(),
        DensePolicyNet::new(cfg.net.clone()),
        env,
    );
    let mut stats = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        match trainer.step() {
            Ok(s) => stats.push(s),
            Err(e) => return Err(TrainError::Ppo(e.to_string())),
        }
    }
    let name = match cfg.role {
        TrainRole::Attacker => "attacker",
        TrainRole::Defender => "defender",
    };
    let path = out_dir.join(format!("{name}.bin.json"));
    save_policy(trainer.net(), &path)?;
    Ok(TrainOutcome {
        role: cfg.role,
        checkpoint_path: path,
        rollouts: stats.len(),
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::NetConfig;

    #[test]
    fn train_attacker_smoke() {
        // Tiny smoke test: 3 rollouts with a 32-step rollout each.
        let cfg = TrainConfig {
            role: TrainRole::Attacker,
            episodes: 3,
            ppo: PpoConfig {
                rollout_len: 32,
                minibatch_size: 8,
                num_epochs: 1,
                ..PpoConfig::default()
            },
            net: NetConfig {
                input_dim: 17,
                hidden_dim: 4,
                action_dim: 15,
                seed: 1,
            },
            seed: 7,
        };
        let dir = std::env::temp_dir().join(format!("bicera-rl-train-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = train_attacker(cfg, &dir).expect("train");
        assert_eq!(out.rollouts, 3);
        assert!(out.checkpoint_path.exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
