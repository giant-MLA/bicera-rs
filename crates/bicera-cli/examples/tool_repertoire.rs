//! `tool_repertoire` — runs a match and dumps every tool the immune
//! agent produced as a `Vec<Tool>` JSON document.
//!
//! The output is the canonical input to `bicera tools --in-path <file>`
//! — pipe this through the toolgen CLI to render real YARA / Sigma /
//! Sysmon / bash artifacts.

use bicera_arena::run_match;
use bicera_arena::MatchConfig;
use bicera_core::telemetry::EventKind;

fn main() -> anyhow::Result<()> {
    let cfg = MatchConfig { seed: 0xBEEF, max_rounds: 15, ..Default::default() };
    let out = run_match(cfg);

    let mut tools = Vec::new();
    for ev in out.telemetry.events() {
        if let EventKind::RoundCompleted { tools: ts, .. } = &ev.body {
            for t in ts {
                tools.push(t.clone());
            }
        }
    }
    // Emit the canonical Tool JSON so the output can
    // be piped directly into `bicera tools --in-path`.
    println!("{}", serde_json::to_string_pretty(&tools)?);
    Ok(())
}
