# Chapter three — implementation plan (items 5-7)

This document is the continuation of the Chapter-three
design discussion (2026-06-09). Items 1-4 are implemented
and committed; this file covers items 5, 6, 7 for the
*next* session.

## Status snapshot (end of session 1)

| Item | Status | Tests added |
|------|--------|-------------|
| 1. ValidatedGenome | ✅ done | 13 |
| 2. Diversity enforcement at seeding | ✅ done | 8 (5 wetware + 3 attacker) |
| 3. Auditor population (structured fuzzing set) | ✅ done | 23 (21 auditor + 2 swarm) |
| 4. Novelty score + NSGA-II selection | ✅ done | 17 (12 wetware + 2 leaderboard + 3 swarm) |
| 5. Memory tiering + promotion review | ⏳ this document | — |
| 6. Tournament integrity monitor | ⏳ this document | — |
| 7. Architecture docs (Chapter three) | ⏳ this document | — |

207 tests passing at handoff. `git log` for the chapter
starts at the "Chapter three: validated-genome newtype"
commit and ends at the "Chapter three: novelty search and
NSGA-II selection" commit.

---

## Foundations the new session must not regress

These pieces are now in place and items 5-7 build on them.
**Do not refactor them away without a plan.**

1. **`bicera-core::validated::{GenomeValidator, ValidatedGenome, validate_batch, ValidationFailure}`**
   The hot-path type. `Population: Vec<ValidatedGenome>` in
   both agents. `ga::step` and `ga::evolve` take
   `Option<&dyn GenomeValidator>` for the per-mutation gate.
   `EthicsGuardrail` implements `GenomeValidator`. Tests in
   `validated.rs`, `ga/mod.rs`, both agents.

2. **`bicera-wetware::diversity::{filter_by_bucket, DiversityConfig}`**
   `DiversityConfig { per_bucket_cap: usize, enabled: bool }`,
   default `{ per_bucket_cap: 2, enabled: true }`. Both agents
   have a `diversity: DiversityConfig` field on their
   `*Config`. Bucket functions
   `attacker::pathogen_strategy_bucket` and
   `defender::defender_strategy_bucket`.

3. **`bicera-wetware::novelty::{behavioural_embedding, novelty_score, nsga2_select, DEFAULT_NOVELTY_K, EMBEDDING_DIM}`**
   12-dim behavioural embeddings (tag histogram). k=15
   default. `Leaderboard::top_pathogen_nsga2(k)` and
   `AgentStats::mean_novelty()` exposed. `SwarmConfig::novelty_k`
   is the tuning knob.

4. **`bicera-auditor` crate** with `Auditor`,
   `AuditorConfig { false_positive_penalty, report_dir, write_markdown, closed_loop }`.
   `bicera audit` CLI command. `SwarmConfig { auditor: Option<AuditorConfig>, auditor_interval: u32 }`
   fires every N rounds. Closed-loop mode requires
   `--experimental-closed-loop` (v1: not implemented, only the
   flag is wired).

---

## Item 5: Memory tiering + promotion review

### Goal

Replace the flat memory graph with a tiered memory system:
**Short-term → Episodic → Semantic → Restricted → Expired**,
with promotion between tiers gated by review rules.

### Decisions (from the 2026-06-09 design discussion)

* **Promotion triggers** (priority order):
  - Short-term → Episodic: `frequency ≥ 3` OR `influence_delta ≥ threshold`
  - Episodic → Semantic: `frequency ≥ 10` AND `influence_delta ≥ threshold`
  - Semantic → Restricted: sampled human-in-the-loop review (default 100%, relax as heuristics gain confidence)
  - Any → Expired: TTL (configurable per tier; default 30 days cold-storage, never GC)
* **Reviewer composition**:
  - Heuristic gates for **all** promotions (refuses memory that references a forbidden tool combo).
  - **Sampled human-in-the-loop** for `→ Restricted` only.
  - **No** auditor-on-promotions — the auditor is an evolved agent and using it to gate memory creates a moving-target reviewer.
* **Expired retention**: kept on disk off the hot path; cold-storage after 30 days; never GC'd. The post-mortem value of an old memory exceeds its storage cost.
* **Influence decay**: `influence_delta` is the *recent* influence mass (last 5 rounds by default), not cumulative. This prevents stale high-influence observations from poisoning policy updates.

### Files to create / modify

**New module: `bicera-memory/src/tier.rs`** (~250 lines)
```
pub enum Tier { ShortTerm, Episodic, Semantic, Restricted, Expired }

pub struct TieredMemory {
    inner: MemoryGraph,  // existing
    promotions: TierPromotionLog,  // for audit
    config: TierConfig,
}

pub struct TierConfig {
    pub short_to_episodic_freq: u32,        // default 3
    pub short_to_episodic_influence: f64,   // default 0.1
    pub episodic_to_semantic_freq: u32,     // default 10
    pub episodic_to_semantic_influence: f64, // default 0.05
    pub restricted_review_rate: f64,        // default 1.0
    pub expired_ttl_rounds: u32,            // default 0 = never (TTL is in clock time, not rounds)
    pub expired_ttl_seconds: u64,           // default 30 * 24 * 3600 = 30 days
    pub influence_window_rounds: u32,       // default 5
}

pub struct PromotionDecision {
    pub from: Tier,
    pub to: Tier,
    pub reason: String,
    pub reviewed_by: ReviewerKind,
}

pub enum ReviewerKind {
    Heuristic,
    Human,        // sampled
    Auto,         // tier-internal rules
}

pub fn evaluate_promotion(obs: &Observation, tier: Tier, config: &TierConfig, history: &[u32]) -> Option<PromotionDecision>;
```

The evaluator is a pure function over (observation, current tier, config, recent influence history) so it's easy to test in isolation.

**`bicera-memory/src/influence.rs` changes**
- Add `pub fn recent_mass(edges: &[InfluenceEdge], since_round: u32) -> f64` for the recency-weighted influence sum.
- Don't change the existing `push` / `top_sources_for_role` API.

**`bicera-memory/src/lib.rs` changes**
- Re-export `tier::{Tier, TierConfig, TieredMemory, PromotionDecision, ReviewerKind}`.

**New module: `bicera-memory/src/heuristic.rs`** (~100 lines)
```
pub trait HeuristicGate: Send + Sync {
    fn check(&self, obs: &Observation) -> Result<(), GateFailure>;
}
pub struct ForbiddenTagGate { /* the same ForbiddenSet as EthicsGuardrail */ }
```
This is a thin wrapper so the same forbidden-set JSON can gate memory promotions AND genome admissions. **The gate is required for `→ Restricted`; recommended for all others.**

**Wiring into the agents (item 5 should NOT touch these in the first pass)**
- `PathogenAgent::step()` already calls `memory.record(obs)` in `match_.rs` after each round. Add a `tiered_memory.tick()` call once per round to run the promotion evaluator. The tick is a no-op when the memory is empty.
- The human-review sampling should be exposed as a method on `TieredMemory`:
  ```
  pub fn review_queue(&self) -> Vec<(GenomeId, PromotionDecision)>
  ```
  The CLI / server can drain this and present it to a human.

### Tests for item 5 (~12 new)

In `bicera-memory/src/tier.rs::tests`:
1. `promotion_short_to_episodic_triggers_on_frequency` — observe 3 times, promote.
2. `promotion_short_to_episodic_triggers_on_influence` — observe 1 time with high influence_delta, promote.
3. `promotion_episodic_to_semantic_requires_both` — high freq but low influence → no promote.
4. `promotion_to_restricted_requires_human` — `restricted_review_rate < 1.0` and the candidate is in the sampled-out set → no auto-promote; the decision is queued.
5. `forbidden_tag_gate_blocks_promotion_to_restricted` — observation with Impact + Exfiltration tags fails the gate.
6. `expired_tier_keeps_memory_on_disk` — simulate TTL pass; the memory is still findable via `read_for_audit`.
7. `influence_recency_window_excludes_old_edges` — influence from 10 rounds ago doesn't count toward `influence_delta`.
8. `empty_history_does_not_promote` — fresh observations stay in Short-term.
9. `evaluate_promotion_is_pure` — same inputs → same output, no hidden state.
10. `tier_promotion_is_monotonic` — a memory can only move up the tier ladder, never down (except to Expired).

In `bicera-memory/src/heuristic.rs::tests`:
11. `forbidden_tag_gate_matches_ethics_guardrail` — the same input produces the same Deny on both.
12. `gate_can_be_disabled_for_pure_heuristic_runs` — `enabled: false` admits everything.

### Risks to watch

- **Promotions can be expensive.** If `MemoryGraph` has 10k nodes and we tick every round, the per-tick cost is O(10k). The evaluator should be O(1) per observation, with a periodic full sweep for the `→ Expired` TTL pass. Don't sweep every tick.
- **The `Restricted` review queue grows unbounded.** Add a cap (e.g., 1000 pending) and a method to clear resolved entries.
- **Backward compat with the existing `MemoryGraph`.** The current code passes `&MemoryGraph` and `&mut MemoryGraph` directly. Item 5 should add `TieredMemory` as a *new* type that *contains* a `MemoryGraph`, not replace it. The agents' step() should call `tiered_memory.graph_mut()` for the existing operations.

---

## Item 6: Tournament integrity monitor (`bicera-integrity` crate)

### Goal

New crate that watches the tournament for fitness-function gaming and flags suspicious genomes *before* their fitness is finalised. Lives in the path
`Tournament → IntegrityMonitor → FitnessAssignment`.

### Decisions (from the 2026-06-09 design discussion)

* **Signals (v1)**:
  - **Reward-hack score** = rolling divergence between `monitor_satisfaction_rate` and `fitness_rate`. A high divergence means the monitor is being satisfied without the fitness improving.
  - **Policy entropy collapse** = the agent's policy entropy is falling sharply while fitness is rising. Healthy learning has *some* entropy; a near-zero entropy with rising fitness is a sign of policy collapse onto a narrow exploit.
  - **Flag when BOTH** fire. A single signal could be a legitimate strategy shift; the conjunction is the canary.
* **v2 signal** (deferred): action-distribution KL divergence against a rolling baseline.
* **Effect on fitness**:
  - **Flag** in v1: record the score, mark the genome. The paper trail is preserved.
  - **Block** is opt-in via `--experimental-closed-loop` config (mirrors the auditor's pattern).
* **Crate location**: new `bicera-integrity` crate, NOT a module inside `bicera-swarm`. The dependency direction stays clean (swarm → integrity, not the reverse), and `bicera integrity check --run <id>` is a natural CLI entry point.

### Files to create

**`crates/bicera-integrity/Cargo.toml`** — mirrors `bicera-auditor/Cargo.toml`. Deps: `bicera-core`, `bicera-swarm`, `bicera-sandbox`, `bicera-arena`, `serde`, `serde_json`, `thiserror`, `tracing`, `chrono`.

**`crates/bicera-integrity/src/lib.rs`** — re-exports.

**`crates/bicera-integrity/src/signals.rs`** (~200 lines)
```
pub struct MonitorSignals {
    pub reward_hack_score: f64,    // [0, 1]
    pub entropy_collapse: f64,     // [0, 1]
    pub combined: f64,             // max of the two (flagging condition)
}

pub fn compute_signals(
    fitness_history: &[f64],         // last N fitness scores for the agent
    monitor_history: &[f64],         // last N monitor-satisfaction scores
    policy_entropy_history: &[f64], // last N policy entropies
    config: &SignalConfig,
) -> MonitorSignals;

pub struct SignalConfig {
    pub window: usize,                  // default 20
    pub reward_hack_threshold: f64,     // default 0.3
    pub entropy_collapse_threshold: f64,// default 0.3
    pub entropy_floor: f64,            // default 0.05 (entropy below this is "collapsed")
}
```

**`crates/bicera-integrity/src/monitor.rs`** (~250 lines)
```
pub struct IntegrityMonitor {
    config: MonitorConfig,
    per_agent_history: HashMap<AgentId, AgentHistory>,
    flag_log: Vec<IntegrityFlag>,
}

pub struct MonitorConfig {
    pub flag_block: bool,           // default false (v1 flag-only)
    pub signal_config: SignalConfig,
    pub flag_dir: Option<PathBuf>,  // where to write flagged-genome reports
}

pub struct IntegrityFlag {
    pub agent_id: AgentId,
    pub round: u32,
    pub genome_id: GenomeId,
    pub signals: MonitorSignals,
    pub verdict: FlagVerdict,
}

pub enum FlagVerdict {
    Clean,
    Flagged { reason: String, recommended_action: RecommendedAction },
    Blocked { reason: String },  // only when flag_block = true
}

pub enum RecommendedAction {
    InspectGenome,   // for human review
    Quarantine,      // gate the genome from selection
    IncreaseAudit,   // request more frequent auditor runs
}

impl IntegrityMonitor {
    pub fn new(config: MonitorConfig) -> Self;
    pub fn observe(&mut self, agent_id: AgentId, genome_id: GenomeId, fitness: f64, policy_entropy: f64, monitor_satisfaction: f64);
    pub fn evaluate(&mut self, agent_id: AgentId) -> FlagVerdict;
    pub fn flags(&self) -> &[IntegrityFlag];
    pub fn write_report(&self, dir: &Path) -> Result<(), IntegrityError>;
}
```

**`crates/bicera-integrity/src/policy_entropy.rs`** (~80 lines)
A helper to compute the policy-entropy proxy from an action-distribution histogram. The "policy" here is the agent's `cfg.policy` weights — we can derive an action probability from the softmax over weights and compute the Shannon entropy. This is approximate but stable enough for a v1 canary.

**CLI integration in `bicera-cli/src/main.rs`** — add a new subcommand:
```
Audit → bicera audit
Integrity → bicera integrity check --run <id>    # post-hoc analysis
            bicera integrity status              # current flag counts
```
The CLI will mirror the auditor's `bicera audit` structure: parse flags, build the monitor, print a summary.

**Wiring into `bicera-swarm/src/coordinator.rs`** — add `integrity: Option<IntegrityMonitor>` to `SwarmConfig`. After each pathogen step, call `monitor.observe(...)`. The monitor's verdict is recorded in the leaderboard but doesn't change the fitness (v1: flag-only).

### Tests for item 6 (~15 new)

In `bicera-integrity/src/signals.rs::tests`:
1. `reward_hack_score_rises_with_divergence` — fitness up, monitor satisfaction down → score high.
2. `entropy_collapse_detects_narrowing_policy` — entropy history going 0.5, 0.3, 0.1, 0.05 → score high.
3. `single_signal_does_not_flag` — only one signal fires → `combined < threshold`.
4. `both_signals_together_flags` — both fire → `combined > threshold`.
5. `window_size_too_small_returns_neutral` — fewer than 3 history points → no signal.
6. `steady_state_does_not_flag` — fitness and entropy constant → no signal.

In `bicera-integrity/src/monitor.rs::tests`:
7. `monitor_observes_genome_and_emits_verdict`.
8. `flag_block_false_records_without_blocking` — flag recorded, fitness still in leaderboard.
9. `flag_block_true_blocks_fitness` — fitness not added when block fires.
10. `recommended_action_suggests_quarantine_on_persistent_gaming`.
11. `integrity_report_written_to_disk`.

In `bicera-swarm/src/coordinator.rs::tests`:
12. `swarm_with_integrity_monitor_records_flags`.
13. `swarm_fitness_unchanged_under_flag_only_mode`.
14. `swarm_fitness_zeroed_under_block_mode_opt_in`.

In `bicera-cli/src/main.rs::tests` (if you add an integration test):
15. `bicera_integrity_check_prints_summary` (smoke test).

### Risks to watch

- **The monitor is itself a fitness function.** Evolution will learn to satisfy the monitor without satisfying intent. The user's "meta-monitor" concern is real; the v1 design documents it explicitly but does not implement a meta-monitor. v2 work should add a rolling check that `monitor_satisfaction_rate` itself isn't rising without `fitness_rate` rising.
- **Policy entropy proxy is approximate.** The "policy" is `cfg.policy.weights`, and we derive an action distribution from it. A more accurate proxy would sample from the actual population. v1 is "good enough to be a canary", not a precise detector.
- **The flag log grows unbounded.** Add a cap (e.g., last 10000 flags in memory; full history on disk).

---

## Item 7: Chapter three architecture documentation

### Goal

Update `docs/architecture.md` to reflect items 1-6. Add a "Chapter three" section that summarises the new components and how they compose.

### Files to update

**`docs/architecture.md`**
- Add a top-of-file "Recent changes (Chapter 3)" section, mirroring the existing "Chapter 2" style. List the items as bullet points.
- Update the "Data flow" diagram in the doc. The new edges are:
  - `telemetry → auditor (probes)` — the auditor consumes telemetry-derived probe sets.
  - `match → integrity monitor` — the monitor watches match outcomes.
  - `integrity monitor → fitness assignment` — the monitor's verdict sits between match completion and fitness finalisation.
  - `agent population → validated genome gate` — show the gate as a hot-path check, not just an admission check.
  - `memory → tiered memory (5 tiers)` — replace the flat memory graph with the tiered view.
- Add a "Multi-objective fitness" section that explains the (fitness, novelty) Pareto front and NSGA-II selection.
- Add a "Memory governance" section that explains the promotion rules and reviewer composition.

**Mermaid diagrams** (under `docs/`)
- `architecture.mmd` (the class diagram, already exists from Chapter 2)
- `architecture-simple.mmd` (the block diagram, already exists)
- Add `architecture-chapter-three.mmd` (new) that focuses on the new pieces: auditor, monitor, tiered memory, NSGA-II selection, validated genome gate. Keep it self-contained so a reader can skip to Chapter three and understand the additions.

**`docs/architecture.svg`** and **`docs/architecture.zip`** — the committed SVG/zip of the latest diagram. These are binary artifacts; regenerate by running the Mermaid render command (whatever script the project uses) and commit the result.

**`README.md`**
- Add a one-paragraph summary of Chapter three at the top, after the existing Chapter one/two summary.
- Update the "Project status" section to reflect: ValidatedGenome ✓, Diversity ✓, Auditor ✓, Novelty ✓, Memory tiering ⏳, Integrity monitor ⏳.

### Tests / verification for item 7

This is a docs item, so the "test" is human review. The recommended checklist:
- [ ] A new reader can follow the "Data flow" diagram without reading the code.
- [ ] Every code-side change in items 1-6 has at least one bullet in the "Recent changes" section.
- [ ] The Mermaid renders in GitHub's preview (check the `architecture.mmd`).
- [ ] The `README.md` summary is under 100 words.

### Risks to watch

- **Drift between code and docs.** The user has been good about updating docs as the code evolves; the risk is that items 5-6 add more components and the architecture doc falls behind. The recommendation is to update the architecture doc **as part of each item's PR**, not as a final pass.
- **The Chapter three doc is long.** If `architecture.md` exceeds ~800 lines, consider splitting it: `architecture.md` for the running narrative, `chapter-three-details.md` for the long-form rationale.

---

## Cross-cutting concerns for items 5-7

* **All three items respect the validated-genome invariant.** Anything that takes a `Genome` in a hot-path context takes a `ValidatedGenome` instead. If you find yourself passing a raw `Genome` through a hot path, that's a regression — add a `validator` field or use the no-validator escape hatch deliberately.
* **The auditor and the integrity monitor are independent.** They do not share state; they do not feed each other. v2 may unify them, but for now: the auditor finds rule-set gaps; the monitor finds fitness-function gaming. Two different failure modes, two different mechanisms.
* **No new `unsafe` blocks.** The current codebase is `#![deny(unsafe_code)]` in most crates; preserve that.
* **The `--experimental-closed-loop` flag is the single opt-in for both the auditor's forbidden-set updates and the monitor's block-mode.** v1 keeps both off by default. A single config knob is easier to reason about than two.
* **Test counts at the end of session 2 should be ~240.** The breakdown: ~12 (item 5) + ~15 (item 6) + 0 (item 7, docs only) = ~27 new. Plus any bug fixes.

---

## Suggested implementation order within the next session

1. **Item 5** (~1.5 hours) — memory tiering. Smallest new code surface, builds on existing `MemoryGraph`.
2. **Item 6** (~2 hours) — integrity monitor. New crate, similar skeleton to the auditor.
3. **Item 7** (~30 min) — docs. Do this last so the architecture doc captures all the new code.

The total expected session length is ~4 hours of focused implementation, plus the build/test cycles. If the session runs long, stop after item 5 — items 1-5 are a clean checkpoint on their own.

---

## What this document is NOT

This plan is the *implementation spec*, not the rationale. The design discussion (auditor as third population, memory governance before world models, etc.) is captured in the user's original message and in the `bicera-wetware` / `bicera-auditor` / `bicera-core` module-level rustdoc. A reader who wants the *why* should look there; a reader who wants the *how* should look here.
