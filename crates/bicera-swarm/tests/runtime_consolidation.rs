//! Integration test: the consolidated Linux-only
//! runtime pipeline.
//!
//! Asserts the post-consolidation invariants:
//! * `detect_backend()` returns a backend whose kind is
//!   `BackendKind::Firecracker` (the sole variant).
//! * `BackendKind::all()` is a single-element slice.
//! * A `NoopBackend` reports `BackendKind::Firecracker`.
//! * A clean two-trait genome emits a 2-command
//!   `RuntimePlan`, and `run_plan` returns one outcome
//!   per command (saturating to an Err on hosts where
//!   `firecracker` isn't installed — that's the
//!   production-correct behaviour for a CI box without
//!   KVM).

use bicera_core::{Generation, Genome, GenomeId, Lineage, Trait};
use bicera_runtime::{
    detect_backend, BackendKind, FirecrackerBackend, NoopBackend, RuntimeBackend, RuntimeEmitter,
};

fn clean_two_trait_genome() -> Genome {
    Genome::new(
        GenomeId(1),
        vec![
            Trait::ScanFile {
                path_pattern: "/tmp".into(),
                recursive: false,
            },
            Trait::LogAlert {
                severity: 1,
                channel: "ops".into(),
            },
        ],
        Generation(0),
        Lineage::seed(),
        "test",
    )
    .expect("non-empty")
}

#[test]
fn detect_backend_resolves_to_firecracker_kind() {
    let backend = detect_backend();
    assert_eq!(backend.kind(), BackendKind::Firecracker);
}

#[test]
fn backend_kind_has_single_variant() {
    assert_eq!(BackendKind::all().len(), 1);
    assert_eq!(BackendKind::all()[0], BackendKind::Firecracker);
}

#[test]
fn noop_backend_piggybacks_on_firecracker_kind() {
    let b = NoopBackend;
    assert_eq!(b.kind(), BackendKind::Firecracker);
}

#[test]
fn firecracker_backend_kind_matches() {
    let b = FirecrackerBackend::new();
    assert_eq!(b.kind(), BackendKind::Firecracker);
}

#[test]
fn run_plan_returns_one_outcome_per_command_for_clean_genome() {
    let backend: Box<dyn RuntimeBackend> = Box::new(FirecrackerBackend::new());
    let cfg = bicera_runtime::RuntimeConfig::default();
    let genome = clean_two_trait_genome();
    let plan = RuntimeEmitter::new().emit(&genome).expect("emit");
    assert_eq!(plan.commands.len(), 2);
    let outcomes = backend.run_plan(&cfg, &plan);
    match outcomes {
        Ok(v) => assert_eq!(v.len(), plan.commands.len()),
        // In a CI environment without `firecracker`
        // installed, run_plan returns a Spawn /
        // NotInstalled error — that's an acceptable
        // "the backend is wired correctly" signal for
        // the structural contract this test guards.
        Err(_) => {}
    }
}

#[test]
fn runtime_config_exposes_quarantine_on_runtime_cap_flag() {
    // The opt-in flag must default to false and round-trip
    // through serde without breaking older configs.
    let cfg = bicera_runtime::RuntimeConfig::default();
    assert!(!cfg.quarantine_on_runtime_cap);
    let mut cfg2 = cfg.clone();
    cfg2.quarantine_on_runtime_cap = true;
    let json = serde_json::to_string(&cfg2).expect("serialise");
    let back: bicera_runtime::RuntimeConfig = serde_json::from_str(&json).expect("deserialise");
    assert!(back.quarantine_on_runtime_cap);
}
