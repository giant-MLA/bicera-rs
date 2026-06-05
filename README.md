# BICERA — Bio-Digital Co-Evolutionary Repurposing Architecture

> A research/simulation framework where a **pathogen** and an
> **immune agent** co-evolve over a symbolic intermediate representation.
> Neither agent ever sees a real host. All "code" is abstract trait data
> scored by a deterministic, side-effect-free sandbox.

[![Rust](https://img.shields.io/badge/Rust-stable-orange.svg)](https://www.rust-lang.org/)

---

## What this is

BICERA is a closed-loop simulation that mirrors the **Red Queen
hypothesis** from evolutionary biology: predator and prey must both
keep adapting just to stay in the same place. We instantiate this idea
in software:

* a **pathogen** generates genomes of abstract traits that look
  offensive (e.g. "scan files, persist, exfiltrate") and is rewarded
  for stealth and impact;
* an **immune** agent analyses each pathogen, strips the harmful
  traits, recombines the rest with a genetic algorithm, and emits
  benign **tools**;
* a **sandbox** (deterministic, no I/O) judges every genome and
  produces a structured **phenotype** with `benignity`, `impact`,
  `utility`, and `stealth` scores;
* a **memory graph** records lineage, similarity, and "social
  influence" so successful strategies pull future policies in their
  direction;
* a small set of **ethics guardrails** block any genome that crosses
  a configurable safety boundary (e.g. `Encrypt + Exfiltrate + LogClear`
  is denied).

The output of a long match is a *repertoire* of derived tools with
documented provenance.

## Crate map

| Crate | Purpose |
|---|---|
| `bicera-core` | Shared types: `Trait`, `Genome`, `Phenotype`, `Tool`, `Fitness`, IDs, telemetry |
| `bicera-sandbox` | Deterministic symbolic sandbox + scoring policy + combination rules |
| `bicera-memory` | Long-term memory graph (lineage, similarity, social influence) |
| `bicera-wetware` | GA (selection/crossover/mutation/repair), ACO, PSO, symbolic CFG |
| `bicera-attacker` | `PathogenAgent` — RL-style policy over symbolic traits, PSO-tuned |
| `bicera-defender` | `DefenderAgent` — CFG analysis + GA-driven repurposing |
| `bicera-arena` | `Match`, ethics guardrail, telemetry, summary report |
| `bicera-cli` | `bicera` binary — `run`, `demo`, `inspect`, `version` |

## Quick start

```bash
# Run the demo (12 rounds, deterministic).
cargo run -p bicera-cli -- demo

# Run a custom match.
cargo run -p bicera-cli -- run --seed 42 --rounds 25

# Dump telemetry as JSON.
cargo run -p bicera-cli -- run --seed 42 --rounds 25 --telemetry out.json

# Inspect a single trait sequence.
cargo run -p bicera-cli -- inspect
```

### Examples

```bash
cargo run --example basic_match
cargo run --example coevolution_trend
cargo run --example tool_repertoire
```

## Architecture

```
                ┌─────────────────────────────────────┐
                │            ARENA  (match loop)      │
                │                                     │
   Pathogen ───►│   Genome ──► Sandbox ──► Phenotype  │──► Telemetry
   (attacker)   │                                     │
                │   Genome ──► Analyzer ──► Stripped  │──► Tool
   Immune   ───►│   Genome ──► GA repair/recombine   │
   (defender)   │                                     │
                │   Memory graph (lineage, influence)│
                └─────────────────────────────────────┘
                              │
                              ▼
                ┌─────────────────────────────────────┐
                │   Wetware (GA, ACO, PSO, CFG)       │
                └─────────────────────────────────────┘
```

A round of the match is:

1. The pathogen submits a `Genome` — an ordered list of symbolic
   `Trait`s.
2. The sandbox judges it into a `Phenotype` with `Scores`.
3. The immune agent analyses the same genome (ACO over its CFG),
   strips harmful traits, recombines the rest with a GA, and emits
   zero or more `Tool`s whose phenotype is benign.
4. Both agents update their policies: the pathogen uses
   `PathogenFitness`, the immune uses `DefenderFitness`.
5. A telemetry event is appended.

## Why symbolic?

The framework's safety boundary is the `Trait` enum. The variants are
deliberately narrow and abstract:

* `ScanFile { path_pattern, recursive }` — file enumeration.
* `HashArtifact { algo, salt }` — integrity check.
* `InspectCfg { depth }` — binary inspection.
* `QuarantineCandidate { strategy }` — moving a suspect file aside.
* `NetworkBeacon { freq, target }` — symbolic C2.
* `FilePack { algo }` — compression.
* `AntiAnalysis { trick }` — environment check.
* `Persist { location }` — symbolic persistence marker.
* `Exfiltrate { destination, compress }` — symbolic data movement.
* `PrivilegeEscalate { technique }` — symbolic privilege change.
* `LateralMove { target }` — symbolic peer contact.
* `Encrypt { key_deriv }` — symbolic encryption.
* `LogClear { target }` — symbolic log tampering.
* `LogAlert { severity, channel }` — symbolic alert emission.
* `Noop` — filler.

None of these compile to machine code, shell commands, or network
traffic. The sandbox interprets them by *lookup* and produces scores
from a configurable policy. This is the same shape that any
off-the-shelf security tool already operates on, so the research is
realistic without producing a deployable payload.

## Scoring

* **`Policy`** — per-trait `(impact, stealth, utility, benignity,
  latency, flags)` deltas.
* **`CombinationRules`** — bonuses/penalties for trait *combinations*:
  discovery + exfiltration = stealer, discovery + encrypt = ransomware,
  discovery + persist = trojan, anti-analysis + offensive = stealthier,
  discovery + quarantine + no offensive = defender tool.
* **`SandboxConfig::detection_threshold`** — when a genome's
  detection score crosses this, it is "quarantined".

## Tests

```bash
cargo test --workspace
```

66 unit + integration tests covering the core types, the GA, the
sandbox scoring, the agents, the arena, and JSON serialisation.

## Safety boundary

The current implementation does **not** generate executable malware,
exploit code, shellcode, persistence logic, or evasion
implementations. The `Trait` enum is the *only* surface the agents can
operate on, and every variant is an abstract operation that any
defensive tool already performs. The ethics guardrail additionally
denies specific high-risk combinations.

## License

MIT OR Apache-2.0.
