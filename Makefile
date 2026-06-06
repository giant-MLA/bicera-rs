# BICERA-rs developer targets.
#
# Most contributors will just run `cargo test` and `cargo build`. The
# targets below are the explicit CI entry points — the test names are
# stable, so a CI job can call them directly.

.PHONY: help test ci ci-tournament-det ci-ethics ci-memory

help:
	@echo "BICERA-rs make targets:"
	@echo "  make test           — run the full workspace test suite"
	@echo "  make ci             — run all CI determinism + safety checks"
	@echo "  make ci-tournament-det — tournament serial-vs-parallel fingerprint check"
	@echo "  make ci-ethics      — ethics-guardrail forbidden-set behaviour"
	@echo "  make ci-memory      — memory graph + embeddings regression"

test:
	cargo test --workspace

ci: ci-tournament-det ci-ethics ci-memory
	@echo "All CI checks passed."

# Tournament serial-vs-parallel determinism. Catches refactors that
# introduce shared mutable state in the rayon path. See
# `tournament::tests::tournament_serial_vs_parallel_fingerprints_match`.
# `cargo test` only accepts one TESTNAME filter, so we use a
# substring that matches all three tournament-determinism tests.
ci-tournament-det:
	cargo test -p bicera-arena --lib tournament -- --nocapture

# Ethics guardrail behaviour. The `custom_*` tests exercise the
# data-driven `ForbiddenSet` trait and the JSON config round-trip.
ci-ethics:
	cargo test -p bicera-arena --lib ethics::

# Memory graph + learned embeddings. The cosine-similarity test
# (replacing the old tag-Jaccard path) and the embedding-training
# determinism check live in `bicera-memory` and `bicera-datasets`.
ci-memory:
	cargo test -p bicera-memory --lib
	cargo test -p bicera-datasets --lib
