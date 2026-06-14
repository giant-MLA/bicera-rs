# Meta: persistence (Postgres backend) — plan

> **Status.** Plan only. Handoff doc for the
> implementation phase. Builds on the design
> record in `docs/next-phase-roadmap.md` §
> "Persistence (Postgres backend)" and on
> the in-memory state that ships in v0.1.

## Goal

Move BICERA's in-memory state to Postgres so
the audit log, the memory graph, and the
tournament leaderboard survive process restarts.
The v0.1 behaviour (in-memory only) is the
default; the Postgres backend is opt-in via a
config flag. The two are kept in sync in v0.1
(write-through); v0.2 will drop the in-memory
mirror.

## What gets persisted

Three subsystems have durable state worth
persisting:

1. **Memory graph** (`bicera-memory::MemoryGraph`)
   — nodes (one per `GenomeId` with an
   `Observation`) and edges (ancestor / similar /
   influences / repurposed). Snapshot-able via
   `MemoryGraph::snapshot()` →
   `GraphSnapshot { nodes, edges }`.
2. **Leaderboard** (`bicera-arena::tournament::TournamentResult`)
   — per-match results; the `entries: Vec<LeaderboardEntry>`
   field has `agent_id`, `role`, `fitness`,
   `evasions`, `quarantines`, `tools_minted`.
3. **Audit log** (`bicera-integrity::audit_log`)
   — one `RunAuditEntry` per `Command`, written
   by the runtime's per-`Command` 9p share reader.
   The format is documented in
   `crates/bicera-runtime/src/firecracker.rs`'s
   `RunAuditEntry`.

Telemetry (the `tracing-subscriber` JSON
emitter) is *not* in scope — it's a one-way
log stream and the operator's tracing
backend (Loki, Datadog, etc.) is the
production answer.

## Driver choice: `sqlx` vs `tokio-postgres`

The plan offers both. Trade-off:

- **`sqlx`** (~20 MB deps, async, compile-time
  SQL verification via `query!` macros, broad
  ecosystem). The "right" choice for a
  long-lived async server (bicera-server is
  Axum + tokio).
- **`tokio-postgres`** (~5 MB deps, async, no
  compile-time SQL verification, no built-in
  migration story).

**Decision: `sqlx` with the `runtime-tokio` and
`postgres` features only.** The compile-time SQL
verification is a real win for a long-lived
schema with 4 tables and 20+ columns; the
up-front ~20 MB build cost is paid once and
fits the workspace's existing dependency
footprint (tokio, axum, tower, petgraph are
already in the tree).

We do **not** use the `migrate` feature of
sqlx; the migration is small (4 tables) and
kept as a hand-written `tools/init-db.sql`
file the operator runs once. The plan's
`migrate-from-jsonl` tool is a one-shot
binary, not a runtime dep.

## Schema

The schema below mirrors the v0.1 in-memory
shape so the round-trip is lossless. All
`ts` columns are `TIMESTAMPTZ`. JSON
columns use `JSONB` (not `JSON`) for
indexability.

```sql
-- Memory graph nodes (one per GenomeId).
CREATE TABLE memory_nodes (
    id          BIGINT PRIMARY KEY,            -- GenomeId.0
    kind        TEXT NOT NULL,                 -- 'tool' | 'pathogen' | 'other'
    label       TEXT NOT NULL,
    visits      INT NOT NULL DEFAULT 0,
    quarantined BOOLEAN NOT NULL DEFAULT FALSE,
    attrs       JSONB NOT NULL,                -- full Observation
    ts          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Memory graph edges.
CREATE TABLE memory_edges (
    src         BIGINT NOT NULL REFERENCES memory_nodes(id) ON DELETE CASCADE,
    dst         BIGINT NOT NULL REFERENCES memory_nodes(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL,                 -- 'ancestor' | 'similar' | 'influences' | 'repurposed'
    weight      DOUBLE PRECISION NOT NULL,
    round       INT NOT NULL DEFAULT 0,
    ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (src, dst, kind, round)
);
CREATE INDEX memory_edges_src_idx ON memory_edges (src);
CREATE INDEX memory_edges_dst_idx ON memory_edges (dst);

-- Leaderboard entries (one row per match).
CREATE TABLE leaderboard_entries (
    id           BIGSERIAL PRIMARY KEY,
    job_id       UUID NOT NULL,
    agent_id     BIGINT NOT NULL,              -- AgentId.0
    role         TEXT NOT NULL,                -- 'pathogen' | 'immune'
    seed         BIGINT NOT NULL,              -- the per-match RNG seed
    fitness      DOUBLE PRECISION NOT NULL,
    evasions     INT NOT NULL,
    quarantines  INT NOT NULL,
    tools_minted INT NOT NULL,
    ts           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX leaderboard_job_idx ON leaderboard_entries (job_id);
CREATE INDEX leaderboard_agent_idx ON leaderboard_entries (agent_id);

-- Audit log (one row per Command).
CREATE TABLE audit_log (
    id              BIGSERIAL PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL,
    genome_id       BIGINT NOT NULL,           -- GenomeId.0
    program         TEXT NOT NULL,
    args            JSONB NOT NULL,            -- Vec<String>
    exit_code       INT NOT NULL,
    duration_ms     BIGINT NOT NULL,
    sha256_kernel   TEXT,
    sha256_rootfs   TEXT,
    stdout          TEXT,
    stderr          TEXT,
    firecracker_pid INT
);
CREATE INDEX audit_log_genome_idx ON audit_log (genome_id);
CREATE INDEX audit_log_ts_idx ON audit_log (ts);
```

## Crate layout

New crate `crates/bicera-storage/`:

```
crates/bicera-storage/
├── Cargo.toml
├── src/
│   ├── lib.rs          # re-exports
│   ├── schema.rs       # init_db(): idempotent CREATE TABLE IF NOT EXISTS
│   ├── memory.rs       # PostgresMemoryGraph: wraps MemoryGraph, write-through
│   ├── leaderboard.rs  # PostgresLeaderboard: append-only
│   ├── audit.rs        # PostgresAuditLog: append-only, indexed by ts
│   ├── migrate.rs      # migrate_from_jsonl: one-shot tool
│   └── pool.rs         # Pool: thin wrapper over sqlx::PgPool
```

The crate's public API is a single
`Storage` struct that owns the `PgPool` and
exposes the three persistence backends as
methods:

```rust
pub struct Storage { pool: PgPool }

impl Storage {
    pub async fn connect(url: &str) -> Result<Self, StorageError>;
    pub async fn init_schema(&self) -> Result<(), StorageError>;

    pub fn memory(&self) -> PostgresMemoryGraph<'_>;
    pub fn leaderboard(&self) -> PostgresLeaderboard<'_>;
    pub fn audit(&self) -> PostgresAuditLog<'_>;
}
```

`PostgresMemoryGraph<'_>` borrows the `Storage`
so the three backends can share a connection
pool cheaply. Each backend implements a
`Persist` trait that the in-memory type also
implements (for tests + the v0.1 default).

## Integration

### `bicera-memory`

The `MemoryGraph::record()` and
`MemoryGraph::connect()` methods are
infallible today. The Postgres variant
returns `Result`; the call site in
`SwarmCoordinator::step` already returns
`Result<...>`, so the only change is to
thread the `&Persist` impl through. The
plan calls this out as a *minor* API
breakage; we mitigate with a feature flag:

```rust
// bicera-memory/Cargo.toml
[features]
default = []
postgres = ["bicera-storage"]
```

When `postgres` is enabled, `record` /
`connect` take an `Option<&dyn Persist>`
parameter. v0.1 keeps the no-op default
(`None` → pure in-memory). v0.2 flips the
default to `Some(persist)`.

### `bicera-arena`

The `TournamentConfig` gains:

```rust
pub storage: Option<Arc<Storage>>,
```

When `Some`, the tournament's
`LeaderboardEntry` rows are written to
`leaderboard_entries` after each match.
The `TournamentResult` is unchanged; the
`Storage` is a *side effect* of the
tournament, not part of the result.

### `bicera-runtime` / `bicera-integrity`

The runtime's per-`Command` audit-log
emitter (in `firecracker.rs`'s
`write_audit_entry`) gains an
`Option<&Storage>` field on `RuntimeConfig`.
When `Some`, the entry is *also* written
to `audit_log` (in addition to the
9p-share file). The file is the source of
truth for the integrity monitor's
post-hoc `replay`; the Postgres copy is
the long-term store.

The plan calls this out as **opt-in
double-write**, not a replacement, for v0.1.
The 9p share file is the local source of
truth; the Postgres copy is the durable
shadow. v0.2 will make the Postgres copy
the primary path.

### `bicera-server`

The `bicera-server` `Config` gains
`storage_url: Option<String>`. When `Some`,
the server's `/api/swarm/:id/graph`
endpoint reads from `memory_nodes` /
`memory_edges` directly (so the UI's
force-directed renderer doesn't have to
load the in-memory graph from the swarm
process). When `None`, the existing
in-process path is used.

## Migration tool

`tools/migrate-from-jsonl/main.rs` is a
one-shot binary that:

1. Reads `datasets/leaderboard-*.jsonl` (the
   per-match log emitted by the
   `TournamentConfig::output_json` path)
2. Connects to Postgres
3. Inserts each row into
   `leaderboard_entries`
4. Reports a count + a per-file SHA-256

The tool is **idempotent**: re-running with
the same input produces the same row count
(`INSERT ... ON CONFLICT (job_id, agent_id)
DO NOTHING`).

The in-memory graph and the audit log are
*not* migratable from JSONL today — they
have no on-disk serialisation. v0.2 adds a
`MemoryGraph::to_jsonl` /
`from_jsonl` for that.

## Tests

The crate ships with 12 new tests:

- 3 in `schema.rs`: idempotent CREATE,
  missing-extension error, re-run on a
  populated DB is a no-op.
- 4 in `memory.rs`: round-trip a small graph
  (3 nodes, 2 edges) and assert the
  `GraphSnapshot` is lossless; ON DELETE
  CASCADE removes the edges when a node is
  deleted; concurrent `record` calls
  serialise correctly.
- 2 in `leaderboard.rs`: insert + read; the
  `(job_id, agent_id)` unique constraint
  rejects duplicates.
- 2 in `audit.rs`: insert + query by
  `genome_id`; the `ts` index is used
  (verified via `EXPLAIN`).

Tests use `sqlx::test` with an ephemeral
Postgres container (the `testcontainers`
crate) OR — for CI without Docker — a
`BICERA_TEST_PG_URL` env var the developer
points at a local Postgres. The
`sqlx::test` macro skips the test if no DB
is available, so a CI without Postgres
just sees those tests as `ignored`.

The integration is also tested at the
*behaviour* level: the `MemoryGraph`'s
in-memory and Postgres backends produce
the same `GraphSnapshot` after the same
sequence of `record` / `connect` calls
(verified by a property test in
`PostgresMemoryGraph::parity_with_in_memory`).

## Files to touch

* `crates/bicera-storage/` (new, ~600 lines)
* `crates/bicera-storage/Cargo.toml`
* `crates/bicera-memory/Cargo.toml` —
  optional `postgres` feature
* `crates/bicera-memory/src/graph.rs` —
  `record` / `connect` take
  `Option<&dyn Persist>` (v0.1 = None
  default)
* `crates/bicera-arena/src/tournament.rs` —
  `TournamentConfig::storage: Option<Arc<Storage>>`,
  write after each match
* `crates/bicera-runtime/src/firecracker.rs` —
  `RuntimeConfig::storage: Option<Arc<Storage>>`,
  double-write the audit entry
* `crates/bicera-server/src/config.rs` —
  `storage_url: Option<String>`
* `tools/migrate-from-jsonl/main.rs` (new,
  ~80 lines)
* `tools/init-db.sql` (new, the schema above)
* `docs/persistence.md` (new, the operator
  guide: install Postgres, init the schema,
  set the env var, run the migrate tool)
* `README.md` — "Honest scope notes" link to
  the new doc
* `docs/next-phase-roadmap.md` — meta-persistence
  row in the roadmap table marked ✅

## Verification

1. `cargo test --workspace` — all existing
   tests still pass + 12 new storage tests.
2. `docker run --rm -p 5432:5432 -e POSTGRES_PASSWORD=test postgres:16`
   + `psql -h localhost -U postgres -f tools/init-db.sql`
   produces the four tables.
3. `cargo run -p bicera-cli -- tournament --matches 4 --rounds 5 --out-json /tmp/lb.json`
   with `BICERA_STORAGE_URL=postgres://postgres:test@localhost/postgres`
   writes 4 rows to `leaderboard_entries`.
4. `cargo run --bin migrate-from-jsonl -- /tmp/lb.json`
   is idempotent (re-run shows 0 inserts).
5. `cargo run -p bicera-server --bin bicera-server -- --bind 0.0.0.0:8080 --model-dir models`
   with the storage URL set serves
   `/api/swarm/:id/graph` from Postgres
   (verified by `psql` showing the rows
   and `curl` showing the JSON).

## Risks

* **Build cost.** `sqlx` adds ~20 MB of
  compile-time deps. Mitigated by feature-
  gating the `bicera-memory::postgres`
  feature; the default workspace build
  doesn't pay the cost.
* **Async boundaries.** `sqlx` is
  async-only; the call sites in
  `SwarmCoordinator` are already async
  (the v0.1 swarm is a tokio task). The
  `PostgresMemoryGraph::record` is
  `async fn`; the in-memory `record`
  stays sync. The `Persist` trait has
  both shapes via two trait methods.
* **Schema drift.** The `init_db()`
  function is idempotent (`CREATE TABLE
  IF NOT EXISTS`) but doesn't track
  schema version. v0.2 will add a
  `schema_version` row + a migration
  framework; v0.1 is "first install"
  only.
* **Backpressure.** The audit log writes
  on every `Command` (high frequency
  during a tournament). v0.1 uses
  `INSERT` directly; v0.2 will batch
  via a `COPY` protocol or a background
  flush task. The 9p share file is the
  source of truth in v0.1; the Postgres
  write is best-effort (errors are
  logged but don't fail the run).
* **No DB in CI.** The `sqlx::test` macro
  skips tests without a DB. The
  `bicera-memory` integration tests
  (which use the in-memory graph)
  cover the *behaviour*; the Postgres
  tests cover the *persistence*
  contract. CI is split: the existing
  `cargo test --workspace` covers all
  non-Postgres paths, and a separate
  job runs `cargo test -p bicera-storage
  --features postgres` against a
  service container.

## Effort

~1 week. The schema + crate skeleton is
half a day. The three backends
(memory, leaderboard, audit) are the bulk
— 1 day each. The migration tool + tests
are 1 day. The doc + final verification
is half a day.

## Out of scope (deferred to v0.2+)

* **`MemoryGraph::to_jsonl` /
  `from_jsonl`.** The in-memory graph
  has no on-disk serialisation today
  (it's `petgraph::graph::DiGraph`
  wrapped); the migrate tool can only
  handle the leaderboard in v0.1.
* **Batched audit-log writes.** v0.1
  is per-`Command` `INSERT`; v0.2
  batches via `COPY` or a background
  flush task.
* **Read-through cache for `MemoryGraph`.**
  v0.1 is write-through only; reads
  are pure in-memory. v0.2 caches
  Postgres reads in a small LRU.
* **TLS for the Postgres connection.**
  v0.1 assumes `sslmode=disable`
  (local dev). v0.2 requires
  `sslmode=require` for prod.
* **Schema migrations.** v0.1 is
  first-install only. v0.2 adds a
  `schema_version` row + a migration
  framework (the `sqlx::migrate!`
  macro is the obvious choice).
