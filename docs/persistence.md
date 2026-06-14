# Persistence (Postgres backend)

> **Status.** Operator guide for v0.1 of the
> `bicera-storage` crate. The design
> rationale lives in
> `docs/plan-persistence.md`; the design
> record (in `docs/next-phase-roadmap.md`
> "Persistence (Postgres backend)") is the
> upstream plan this implementation is
> built on.

## What this is

A Postgres-backed persistence layer for
BICERA's memory graph, tournament
leaderboard, and runtime audit log. v0.1
is **opt-in**: the in-memory state is
still the default; the Postgres backend
runs alongside it as a write-through
shadow. v0.2 will drop the in-memory
mirror and read directly from Postgres.

## What gets persisted

| Table | Source | What |
|---|---|---|
| `memory_nodes` | `bicera-memory::MemoryGraph` | One row per `GenomeId` (id, kind, label, visits, quarantined, attrs JSONB, ts) |
| `memory_edges` | `bicera-memory::MemoryGraph` | One row per edge (src, dst, kind, weight, round) |
| `leaderboard_entries` | `bicera-arena::tournament::TournamentResult` | One row per match (job_id, seed, fitness, evasions, quarantines, tools_minted) |
| `audit_log` | `bicera-runtime::firecracker::RunAuditEntry` | One row per `Command` (ts, genome_id, program, args, exit_code, duration_ms, sha256_*, stdout, stderr, firecracker_pid) |

Telemetry (the `tracing-subscriber` JSON
emitter) is **not** in scope — that's the
operator's tracing backend's job.

## Quick start

### 1. Install Postgres

The simplest path is a local Docker
container:

```bash
docker run --rm --name bicera-pg \
    -e POSTGRES_PASSWORD=dev \
    -e POSTGRES_USER=postgres \
    -e POSTGRES_DB=bicera \
    -p 5432:5432 \
    -d postgres:16
```

For a production deploy, use a managed
Postgres (RDS, Cloud SQL, Neon, Supabase)
or a self-hosted cluster with TLS
(`sslmode=require`). v0.1 assumes
`sslmode=disable`; v0.2 will require TLS.

### 2. Initialise the schema

```bash
# Option A: via the CLI.
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage init

# Option B: via psql (idempotent).
psql "postgres://postgres:dev@localhost:5432/bicera" \
    -f tools/init-db.sql
```

The script creates the four tables and
their indexes. Re-running on a populated
DB is a no-op (every statement is
`IF NOT EXISTS`).

### 3. Migrate a tournament result

```bash
# Run a tournament (the existing CLI).
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- tournament --matches 4 --rounds 5 \
        --out-json /tmp/leaderboard.json

# Migrate the result into Postgres.
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage migrate --input /tmp/leaderboard.json
```

The migration is **idempotent**: re-running
on the same file produces the same row
count (`ON CONFLICT (job_id, seed) DO
UPDATE`).

### 4. Inspect

```bash
BICERA_STORAGE_URL=postgres://postgres:dev@localhost:5432/bicera \
    cargo run -p bicera-cli -- storage stats
```

Output:

```
storage stats (Meta: persistence):
  url          : postgres://postgres:***@localhost:5432/bicera
  memory_nodes : 0
  memory_edges : 0
```

(The leaderboard and audit counts are
unfiltered in v0.1; v0.2 adds a global
count column.)

## Environment variables

| Variable | Used by | Default | Notes |
|---|---|---|---|
| `BICERA_STORAGE_URL` | `bicera storage {init,migrate,stats}` | none (required) | Standard `postgres://user:pass@host/db` form. |

The `--url` flag on each subcommand
overrides the env var on a per-call basis.

## v0.1 scope

* ✅ Crate skeleton + `Storage` handle
* ✅ Schema (4 tables, 6 indexes) +
  `init_db()`
* ✅ Three backends: `PostgresMemoryGraph`,
  `PostgresLeaderboard`, `PostgresAuditLog`
  — all with `insert` / `upsert` /
  `read_all_*` / `count_*` methods
* ✅ CLI: `bicera storage {init,migrate,stats}`
* ✅ Migration tool: `storage migrate
  --input <tournament.json>`
* ✅ Operator guide: this document
* ✅ Idempotency tests (the
  `SCHEMA_SQL_matches_tools_init_db_sql`
  test guards against drift between
  the Rust constant and the SQL file)
* ✅ Per-table round-trip tests (no DB
  needed — they're JSON-only)

## v0.2 — per-agent leaderboard + Pareto viz (Phase 5.1)

> **Status.** v0.2 of the storage layer
> shipped in commit `…` (Phase 5.1).
> The per-agent leaderboard rows, the
> `GET /api/swarm/:job_id/pareto` server
> endpoint, the live `GET /api/swarm/:job_id/
> leaderboard` (which used to return an
> empty stub), and the
> `bicera storage diff` cross-tournament
> comparison command are all live.

* ✅ Per-agent `leaderboard_entries`
  rows. v0.1 collapsed per-agent data
  into a single `agent_id=0, role='match'`
  row; v0.2 stores the real
  `agent_id` + `role` (pathogen /
  immune) per row. The schema adds
  three columns: `novelty` (per-agent
  novelty score, 0.0 for defenders),
  `rounds_played` (per-agent round
  count), and a `(job_id, role)`
  composite index. The migrate tool
  stays back-compat (its collapsed
  rows still parse correctly).
* ✅ `PostgresLeaderboard::insert_agent`
  / `insert_agent_batch` for the
  per-agent writes.
* ✅ `PostgresLeaderboard::recent_agents`
  reads per-agent rows for a `job_id`,
  with an optional `role` filter
  (the `(job_id, role)` index makes
  the role filter cheap).
* ✅ Server: `GET /api/swarm/:job_id/leaderboard`
  now returns the live per-agent
  entries (the v0.1 endpoint was
  stubbed to return an empty list;
  the v0.2 endpoint reads from the
  per-round snapshot that the swarm's
  `on_round` callback stores on the
  job).
* ✅ Server: `GET /api/swarm/:job_id/pareto?k=10`
  new endpoint. Returns the top-K
  pathogens by NSGA-II Pareto rank in
  (mean_fitness, mean_novelty) space.
  Useful for the UI's "fitness-vs-
  novelty frontier" view.
* ✅ CLI: `bicera storage diff
  --left <a.json> --right <b.json>`
  compares two `TournamentResult`
  JSONs. Reports the symmetric
  difference in per-match entries
  (by `graph_fingerprint`) and the
  delta in summary metrics (mean
  pathogen / defender fitness). Sync
  (no DB required).
* ✅ The server's on_round callback
  writes per-agent rows to Postgres
  when storage is configured. The
  write is best-effort (errors are
  logged but don't fail the round).
  Constructed at startup via
  `BICERA_STORAGE_URL` env var (or
  the `--storage-url` CLI flag on
  `bicera-server`).

## v0.2 scope (deferred)

> **Status.** v0.1 of the storage layer shipped in
> commit `2233ff5`. The v0.2 items below
> document what's *not yet* in the binary — each
> is a small, well-bounded piece of work.

* `MemoryGraph::to_jsonl` /
  `from_jsonl` so the in-memory graph
  can be migrated (the v0.1 migrate
  tool only handles the leaderboard).
* Batched audit-log writes (v0.1 is
  per-`Command` `INSERT`; v0.2 uses
  `COPY` or a background flush).
* Read-through cache for `MemoryGraph`
  (v0.1 is in-memory only; v0.2 caches
  Postgres reads in a small LRU).
* TLS for the Postgres connection
  (`sslmode=require` for prod).
* Schema migrations (v0.1 is
  first-install only; v0.2 adds a
  `schema_version` row + the
  `sqlx::migrate!` macro).
* Integration with `bicera-runtime`'s
  per-`Command` audit-log writer (the
  9p share is the v0.1 source of truth;
  the Postgres copy is best-effort in
  v0.1).
* Integration with `bicera-server`'s
  `/api/swarm/:id/graph` endpoint (the
  server reads from the in-process
  `MemoryGraph` in v0.1; v0.2 reads
  directly from Postgres).
* **Per-agent leaderboard rows** —
  *(DONE in v0.2 — see "v0.2 — per-agent
  leaderboard + Pareto viz (Phase 5.1)"
  above.)*
* **Cross-tournament comparison** —
  *(DONE in v0.2 — see Phase 5.1 above;
  `bicera storage diff --left
  <a.json> --right <b.json>`.)*
* **Pareto-front visualisation** —
  *(DONE in v0.2 — see Phase 5.1 above;
  `GET /api/swarm/:job_id/pareto?k=N`.)*

* `MemoryGraph::to_jsonl` /
  `from_jsonl` so the in-memory graph
  can be migrated (the v0.1 migrate
  tool only handles the leaderboard).
* Batched audit-log writes (v0.1 is
  per-`Command` `INSERT`; v0.2 uses
  `COPY` or a background flush).
* Read-through cache for `MemoryGraph`
  (v0.1 is in-memory only; v0.2 caches
  Postgres reads in a small LRU).
* TLS for the Postgres connection
  (`sslmode=require` for prod).
* Schema migrations (v0.1 is
  first-install only; v0.2 adds a
  `schema_version` row + the
  `sqlx::migrate!` macro).
* Integration with `bicera-runtime`'s
  per-`Command` audit-log writer (the
  9p share is the v0.1 source of truth;
  the Postgres copy is best-effort in
  v0.1).
* Integration with `bicera-server`'s
  `/api/swarm/:id/graph` endpoint (the
  server reads from the in-process
  `MemoryGraph` in v0.1; v0.2 reads
  directly from Postgres).

## CI / test environment

The `bicera-storage` tests are JSON-only
(they don't require a live Postgres).
The integration tests against a real DB
are run in a separate CI job that spins
up a Postgres service container.

To run the integration tests locally:

```bash
docker run --rm -p 5432:5432 \
    -e POSTGRES_PASSWORD=test \
    -d postgres:16

BICERA_TEST_PG_URL=postgres://postgres:test@localhost:5432/postgres \
    cargo test -p bicera-storage --features postgres -- --include-ignored
```

(In v0.1 the `--features postgres` flag
is a placeholder; the integration tests
land in v0.2 with the read-through cache
work.)

## Troubleshooting

**"no Postgres URL: set --url or the
BICERA_STORAGE_URL env var"** — the env
var isn't set in your shell. Export it
and re-run.

**"connection refused"** — Postgres
isn't running on the host/port in the
URL. Check `docker ps` (if Docker) or
`pg_isready` (if local install).

**"permission denied for table ..."** —
the connecting user doesn't have
`CREATE` permission. v0.1 requires
superuser; v0.2 adds a least-privilege
role.

**"relation already exists"** — the
schema was created by a previous run
with a non-idempotent script. Run
`tools/init-db.sql` (the v0.1 script
*is* idempotent) or `DROP TABLE` the
existing four tables and re-run.

## See also

* `docs/plan-persistence.md` — the
  design plan
* `crates/bicera-storage/src/schema.rs`
  — the `SCHEMA_SQL` constant
* `crates/bicera-storage/src/pool.rs`
  — the `Storage` handle
* `crates/bicera-storage/src/{memory,
  leaderboard,audit}.rs` — the three
  backends
* `tools/init-db.sql` — the hand-written
  schema file
* `docs/next-phase-roadmap.md` "Persistence
  (Postgres backend)" — the upstream
  design record
