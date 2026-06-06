# Web UI

This document covers the Yew SPA in `ui/` and the Axum backend
in `bicera-server` that serves it.

## Architecture

```text
Browser (Yew SPA, WASM)
        │
        │  REST + WebSocket over HTTP
        ▼
bicera-server (Axum)
   ├── /api/*  (REST)
   ├── /ws     (WebSocket event stream)
   └── /       (serves ui/dist/ if present)
        │
        ▼
bicera-rl + bicera-swarm + bicera-arena (in-process tokio tasks)
```

## Building the UI

The UI lives outside the Cargo workspace at `ui/`. To build it
you need the WASM target + `trunk`:

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
cd ui
trunk build --release
# Outputs to ui/dist/ — served by bicera-server if --ui-dir ui/dist
```

The server is also happy to start without the UI: just omit
`--ui-dir` and use the REST API directly.

## REST API

| Method | Path | Body | Purpose |
|---|---|---|---|
| `GET`  | `/api/health` | – | Liveness probe |
| `GET`  | `/api/models` | – | List checkpoint filenames |
| `GET`  | `/api/models/:role` | – | Download a checkpoint (JSON) |
| `POST` | `/api/models/:role` | raw JSON | Upload a checkpoint |
| `POST` | `/api/train` | `{role, episodes}` | Start a training job, returns `{job_id}` |
| `GET`  | `/api/train/:job_id` | – | Poll status |
| `DELETE` | `/api/train/:job_id` | – | Mark as cancelled |
| `POST` | `/api/swarm` | `{n_attackers, n_defenders, max_rounds}` | Start a swarm run |
| `GET`  | `/api/swarm/:job_id` | – | Poll status |
| `DELETE` | `/api/swarm/:job_id` | – | Mark as cancelled |
| `GET`  | `/api/swarm/:job_id/leaderboard` | – | Current leaderboard snapshot for a swarm job |
| `GET`  | `/api/swarm/:job_id/graph` | – | Latest `GraphSnapshot` (full node/edge data) |
| `GET`  | `/api/jobs` | – | List all jobs |
| `GET`  | `/ws` | – | WebSocket event stream |

## WebSocket protocol

The server pushes a single `ServerEvent` JSON envelope. Tagged
enum with `kind` discriminator. See
`crates/bicera-server/src/events.rs` for the full schema.

```json
{ "kind": "training_progress", "job_id": "...", "episode": 0,
  "mean_return": 0.3, "mean_policy_loss": 0.1, "mean_value_loss": 0.05, "mean_entropy": 1.2 }

{ "kind": "memory_fingerprint", "job_id": "...", "graph_fp": 12345, "influence_fp": 67890,
  "nodes": 12, "edges": 5 }

{ "kind": "leaderboard_update", "job_id": "...", "round": 3,
  "entries": [
    { "id": 1, "role": "pathogen", "rounds_played": 6, "evasions": 2, "quarantines": 0,
      "tools_minted": 0, "mean_fitness": 0.42 },
    { "id": 101, "role": "immune", "rounds_played": 6, "evasions": 0, "quarantines": 4,
      "tools_minted": 7, "mean_fitness": 0.65 }
  ] }
```

Subscribers receive *all* events; the UI filters by `job_id`.

The `leaderboard_update` event is pushed after each
`aggregation_interval` rounds (and on completion) by the
swarm coordinator's `on_round` callback. The
`GET /api/swarm/:job_id/leaderboard` REST endpoint serves
the same data on demand for clients that joined mid-run.

The `GET /api/swarm/:job_id/graph` endpoint returns the
*full* `GraphSnapshot` (nodes + edges) consumed by the
Memory view's force-directed renderer. It's a heavier
payload than `memory_fingerprint` and is fetched
on-demand rather than pushed over the WebSocket.

## Yew SPA layout

The UI is a single page with five views:

* **Dashboard** — start training, watch the live curve
* **Swarm / Match** — start a swarm run, watch the round table
* **Memory** — display the latest `MemoryFingerprint` *and*
  a force-directed render of the full `MemoryGraph`
* **Leaderboard** — sortable table of per-agent stats,
  live-updated from `LeaderboardUpdate` events
* **Models** — list saved checkpoints

The Yew app lives in a small file tree under `ui/src/`:

```
ui/src/
├── lib.rs              # module decls + run_app entry
├── app.rs              # App component, View enum, class_for
├── api.rs              # REST helpers + GraphSnapshot types
├── wire.rs             # ServerEvent + request/response types
├── helpers.rs          # location_host() + other small fns
├── charts/
│   ├── mod.rs
│   └── line_chart.rs   # charts::LineChart (inline-SVG)
└── views/
    ├── mod.rs          # re-exports
    ├── dashboard.rs    # views::Dashboard
    ├── match_view.rs   # views::MatchView
    ├── memory.rs       # views::MemoryInspector + ForceDirectedGraph
    ├── leaderboard.rs  # views::Leaderboard
    └── models.rs       # views::ModelsList
```

The `ForceDirectedGraph` component in `views/memory.rs` is
a simplified Fruchterman-Reingold layout: nodes are placed
on a circle, then for 200 iterations each node is pulled
toward the barycentre of its neighbours and pushed away
from every other node by 1/dist². No extra graph crate.

## Caveats — what this UI is *not*

The current server has no:

* **Authentication** — anyone on the network can train models.
* **Rate limiting** — a malicious client can flood `POST /api/train`.
* **Persistent storage** — `MemoryGraph` and `InfluenceStore`
  are in-process. Reload the server and they're gone.
* **TLS** — terminate at a reverse proxy.
* **Burn integration** — see `docs/training.md` for the upgrade
  path; the server is fully decoupled from the trainer
  implementation, so swapping in a Burn-backed trainer only
  touches `bicera-rl`.

In production:

* Add OAuth2/OIDC (Keycloak, Auth0) at the reverse proxy.
* Add a token-bucket per session for `/api/train`.
* Persist training runs to a database (Postgres + sled for the
  embedded case).
* Run the server as a thin frontend; the PPO trainer runs on a
  GPU worker pool.
* Serve the UI from a CDN, not the same process as the trainer.
