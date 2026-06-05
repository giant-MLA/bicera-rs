//! `tool_repertoire` — runs a match and dumps every tool the immune
//! agent produced into a JSON array.

use bicera_arena::run_match;
use bicera_arena::MatchConfig;
use bicera_core::telemetry::EventKind;
use serde_json::json;

fn main() -> anyhow::Result<()> {
    let cfg = MatchConfig { seed: 0xBEEF, max_rounds: 15, ..Default::default() };
    let out = run_match(cfg);

    let mut tools = Vec::new();
    for ev in out.telemetry.events() {
        if let EventKind::RoundCompleted { tools: ts, .. } = &ev.body {
            for t in ts {
                tools.push(json!({
                    "id": t.id.to_string(),
                    "purpose": t.intended_use.purpose,
                    "benignity": t.phenotype.scores.benignity,
                    "utility": t.phenotype.scores.utility,
                    "verdict": t.phenotype.verdict,
                    "repurposed_from": t.repurposed_from.map(|g| g.to_string()),
                    "genome_traits": t.genome.traits.iter().map(|t| t.describe()).collect::<Vec<_>>(),
                }));
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&tools)?);
    Ok(())
}
