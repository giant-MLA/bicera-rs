//! `swarm_smoke` — run a small BICERA swarm and print the leaderboard.
//!
//! Run with:
//!
//! ```text
//! cargo run --example swarm_smoke
//! ```

use bicera_core::AgentId;
use bicera_swarm::{PairingMode, SwarmConfig, SwarmCoordinator};

fn main() {
    let cfg = SwarmConfig {
        pairing: PairingMode::RoundRobin,
        max_rounds: 12,
        aggregation_interval: 4,
        ..Default::default()
    };
    let attackers: Vec<AgentId> = (1..=3).map(|i| AgentId(i)).collect();
    let defenders: Vec<AgentId> = (1..=2).map(|i| AgentId(100 + i)).collect();
    let swarm = SwarmCoordinator::new(cfg, attackers, defenders);
    let outcome = swarm.run();
    println!("swarm:");
    println!("  rounds   : {}", outcome.rounds);
    println!("  matches  : {}", outcome.matches);
    println!("  graph nodes: {}", outcome.memory.node_count());
    println!("  graph edges: {}", outcome.memory.edge_count());
    println!("  graph fp   : 0x{:016x}", outcome.memory.fingerprint());
    println!("top pathogens:");
    for s in outcome.leaderboard.top_pathogen(3) {
        println!("  agent-{:04} mean_fit={:.3} rounds={} evasions={}",
            s.id.0, s.mean_pathogen_fitness(), s.rounds_played, s.evasions);
    }
    println!("top defenders:");
    for s in outcome.leaderboard.top_defender(3) {
        println!("  agent-{:04} mean_fit={:.3} rounds={} tools={}",
            s.id.0, s.mean_defender_fitness(), s.rounds_played, s.tools_minted);
    }
}
