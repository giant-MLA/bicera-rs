# Swarm intelligence

This document covers `bicera-swarm`: the N×M coordinator that
replaces the 1v1 match with many parallel attackers and many
parallel defenders, all sharing a memory graph and a federated
influence store.

## Why N×M?

A single match between a hard-coded pathogen and a hard-coded
immune agent converges in a few dozen rounds; thereafter both
sides are stuck. The swarm replaces this with:

* **N pathogens** (the attacker population)
* **M defenders** (the immune population)
* A **shared** `MemoryGraph` + `InfluenceStore`
* Per-round **pairing** (round-robin or "best vs best")
* Periodic **federated averaging** of policies

The result is a small ecosystem where successful strategies
*propagate* through the population via the shared memory, while
federated averaging ensures no single agent gets stuck in a local
optimum.

## Pairing modes

`SwarmConfig::pairing` is one of:

* `PairingMode::RoundRobin` (default) — every attacker plays a
  defender each round, with the assignment shifting so the same
  two agents don't play every time.
* `PairingMode::BestVsBest` — only the highest-fitness attacker
  and defender play. Useful for "king of the hill" tournaments.

## Federated averaging

Every `aggregation_interval` rounds, the coordinator:

1. Snapshots every agent's `PathogenPolicy` / `DefenderPolicy`.
2. Averages the weights and rates (element-wise arithmetic mean
   for weights, mean for mutation / crossover rates, mean for
   `alpha`).
3. Writes the averaged policy back to the *policy store*.

The agents themselves are not mutated in place — the swarm keeps
a separate `HashMap<AgentId, PolicyEntry>` that is the live view
of the swarm's policies. Callers that want to *deploy* a new
policy to a specific agent reconstruct that agent with the new
config.

> The plan called for averaging Burn tensors; since the
> `PolicyNet` is pure-Rust in the prototype, the policy store is
> serialisable and trivially averaged. A Burn-backed deployment
> would do the same arithmetic mean on a `ParameterStore`.

## Per-agent leaderboard

`Leaderboard` accumulates per-agent stats:

* `rounds_played` — rounds this agent was in
* `evasions` (pathogen) — pathogen evaded detection
* `quarantines` (defender) — defender caught a pathogen
* `tools_minted` (defender) — tools produced
* `total_pathogen_fitness` / `total_defender_fitness`

`top_pathogen(k)` and `top_defender(k)` return the top-k by
mean fitness. The leaderboard is exposed via the `SwarmOutcome`.

## CLI

The current CLI doesn't have a `swarm` subcommand; use
`bicera-server`'s REST API:

```bash
# Start a 3x2 swarm for 10 rounds.
curl -X POST -H 'content-type: application/json' \
     -d '{"n_attackers":3,"n_defenders":2,"max_rounds":10}' \
     http://localhost:8080/api/swarm
```

Live progress arrives on the WebSocket:

```text
→ { "kind": "swarm_started", "job_id": "...", "n_attackers": 3, "n_defenders": 2, "max_rounds": 10 }
→ { "kind": "swarm_progress", "job_id": "...", "round": 1, "matches": 3 }
→ { "kind": "memory_fingerprint", "job_id": "...", "graph_fp": 0x..., "nodes": 12, "edges": 5 }
→ { "kind": "swarm_completed", "job_id": "...", "rounds": 10, "matches": 30 }
```

## File map

| File | What it does |
|---|---|
| `coordinator.rs` | `SwarmCoordinator`, the main loop, policy store |
| `pairing.rs` | `PairingMode`, `SwarmPair`, `pairs_for_round` |
| `aggregator.rs` | `federated_average_policies` (and the per-side wrappers) |
| `leaderboard.rs` | `Leaderboard`, `AgentStats`, top-k queries |

## Upgrading to a real production deployment

* **Distribution** — the prototype runs the swarm in a single
  process. The cleanest production swap is a real queue (NATS /
  Kafka / RabbitMQ) plus a worker pool.
* **Persistence** — `SwarmOutcome` is in-memory. Persist the
  per-round `ServerEvent` stream to a database (Postgres) and
  reconstruct on demand.
* **Telemetry** — the `MemoryFingerprint` event is a hash; for
  debugging you'd want the full graph JSON dumped to a sink.
* **Auth** — see the `bicera-server` `docs/web-ui.md`.
