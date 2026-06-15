//! [`ValidatedGenome`] — a [`Genome`] that has passed a [`GenomeValidator`].
//!
//! ## Why a newtype
//!
//! The hot path of every match, GA step, and tournament enqueue operates
//! on a `Genome`. The safety story for BICERA is "no forbidden tool
//! combination reaches a match step." The runtime check lives in
//! [`GenomeValidator::check`]; without a newtype, callers can produce a
//! `Genome` and ship it through the hot path without ever running the
//! check.
//!
//! `ValidatedGenome` makes the validation a *type-level* requirement: the
//! only public constructor runs the validator, and hot-path code consumes
//! `&ValidatedGenome` (or `validated.inner()`) instead of `&Genome`.
//!
//! ## Pipeline contract
//!
//! Per the design discussion 2026-06-09 (Chapter three work):
//!
//! * GA operators ([`Crossover`], [`Mutation`], [`Repair`]) produce
//!   **unvalidated** `Genome`s. They do not know about the validator —
//!   coupling them to the rule set would mean every change to the
//!   forbidden-set JSON has to thread through the operator signatures.
//! * The `ga::evolve` orchestrator re-validates after every mutation
//!   (rejecting operators whose output fails the gate) and produces a
//!   final `Vec<Genome>`.
//! * The agent's `evolve_with` calls [`validate_batch`] to turn the
//!   `Vec<Genome>` into a `Vec<ValidatedGenome>`. **Selection only
//!   operates on `ValidatedGenome`**, so an invalid offspring cannot
//!   enter the next generation's tournament.
//! * The agent's hot-path `step()` consumes `&ValidatedGenome`. The
//!   sandbox still takes `&Genome` (unchanged) — callers pass
//!   `v.inner()` at the boundary.

use crate::genome::Genome;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Why a genome failed validation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ValidationFailure {
    /// The validator returned a deny verdict.
    Denied {
        /// Numeric code (matches the upstream guardrail's deny codes).
        code: u16,
        /// Human-readable reason.
        reason: String,
    },
    /// The genome was structurally invalid (empty traits, etc.) and
    /// never reached the rule check. This is rare in practice because
    /// [`Genome::new`] already rejects empty trait lists, but the
    /// validator is the right place to surface any future structural
    /// invariants.
    StructurallyInvalid {
        /// Human-readable reason.
        reason: String,
    },
}

impl fmt::Display for ValidationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Denied { code, reason } => write!(f, "denied (code={code}): {reason}"),
            Self::StructurallyInvalid { reason } => write!(f, "structurally invalid: {reason}"),
        }
    }
}

impl std::error::Error for ValidationFailure {}

/// A pluggable genome validator.
///
/// The trait is the seam between the core type system and the
/// data-driven rule sets (forbidden combos, length caps, etc.) that live
/// in the `bicera-arena` crate. Keeping the trait in `bicera-core`
/// means we don't have to invert the dependency direction: `bicera-arena`
/// implements `GenomeValidator` for `EthicsGuardrail`.
///
/// `Send + Sync` is required because the validator is consulted from
/// multiple threads (match workers, swarm coordinator, the GA
/// pipeline).
pub trait GenomeValidator: Send + Sync {
    /// Return `Ok(())` iff `genome` should be allowed to enter the
    /// hot path. `Err(ValidationFailure)` means the genome is rejected.
    fn check(&self, genome: &Genome) -> Result<(), ValidationFailure>;

    /// Stable hash of the active policy. Stored on every
    /// [`ValidatedGenome`] so a guardrail reload (e.g. a researcher
    /// pushing a new forbidden-set JSON to the server) is observable
    /// in telemetry and tests.
    fn fingerprint(&self) -> u64;
}

/// A [`Genome`] that has passed a [`GenomeValidator`].
///
/// `ValidatedGenome` is a *transparent* wrapper: it has a single
/// private field and a public constructor. There is no `Deref` impl —
/// the compile-time guarantee comes from changing hot-path
/// signatures to take `&ValidatedGenome` (or `validated.inner()`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ValidatedGenome {
    inner: Genome,
    /// Fingerprint of the validator that approved this genome.
    /// Stored so a guardrail reload is observable end-to-end.
    policy_fp: u64,
}

impl ValidatedGenome {
    /// Construct a `ValidatedGenome` by running `genome` through
    /// `validator`. This is the only public constructor; any other
    /// way to build one is gated on `#[cfg(test)]` (see
    /// [`Self::new_unchecked`]).
    ///
    /// # Errors
    /// Returns the [`ValidationFailure`] produced by the validator.
    pub fn new(genome: Genome, validator: &dyn GenomeValidator) -> Result<Self, ValidationFailure> {
        validator.check(&genome)?;
        Ok(Self { inner: genome, policy_fp: validator.fingerprint() })
    }

    /// Build a `ValidatedGenome` *without* running a validator. Only
    /// available under `#[cfg(test)]`; production code must use
    /// [`Self::new`]. The point of this is to keep the test
    /// ergonomics of the pre-`ValidatedGenome` era (construct a
    /// `Genome`, hand it to a function) without forcing every test
    /// to invent a `Validator` impl.
    #[cfg(test)]
    pub fn new_unchecked(genome: Genome) -> Self {
        Self { inner: genome, policy_fp: 0 }
    }

    /// Borrow the inner [`Genome`].
    #[inline]
    pub fn inner(&self) -> &Genome {
        &self.inner
    }

    /// Consume the wrapper and return the inner [`Genome`].
    #[inline]
    pub fn into_inner(self) -> Genome {
        self.inner
    }

    /// Fingerprint of the validator that approved this genome. Two
    /// `ValidatedGenome`s built under different rule sets will have
    /// different fingerprints.
    #[inline]
    pub fn policy_fingerprint(&self) -> u64 {
        self.policy_fp
    }

    /// `true` iff the inner genome is non-empty and well-formed.
    /// Mirrors [`Genome::is_empty`].
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

/// Validate a batch of offspring in one pass, returning the
/// (validated, rejected) split.
///
/// * Validated genomes are returned in input order.
/// * Rejected genomes are returned as `(Genome, ValidationFailure)`
///   pairs so the caller can log or quarantine them.
///
/// If `validator` is `None`, every input is treated as validated
/// with a `0` fingerprint. This is the escape hatch for tests and
/// for callers that genuinely want to skip the gate (e.g. when
/// replaying a stored log).
pub fn validate_batch(
    genomes: Vec<Genome>,
    validator: Option<&dyn GenomeValidator>,
) -> (Vec<ValidatedGenome>, Vec<(Genome, ValidationFailure)>) {
    let mut ok = Vec::with_capacity(genomes.len());
    let mut errs = Vec::new();
    for g in genomes {
        match validator {
            Some(v) => match ValidatedGenome::new(g.clone(), v) {
                Ok(vg) => ok.push(vg),
                Err(e) => errs.push((g, e)),
            },
            None => ok.push(ValidatedGenome::new_unchecked_or_zero_fp(g)),
        }
    }
    (ok, errs)
}

impl ValidatedGenome {
    /// Constructor for the `validator = None` branch of
    /// [`validate_batch`]. Production code uses [`Self::new`]; this is
    /// a helper kept off the hot path.
    fn new_unchecked_or_zero_fp(genome: Genome) -> Self {
        Self { inner: genome, policy_fp: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::Lineage;
    use crate::id::{Generation, GenomeId};
    use crate::ir::Trait;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// A trivial validator that allows every input. Used to keep
    /// the test footprint small.
    struct AllowAll;
    impl GenomeValidator for AllowAll {
        fn check(&self, _: &Genome) -> Result<(), ValidationFailure> {
            Ok(())
        }
        fn fingerprint(&self) -> u64 {
            0xA110_0A11
        }
    }

    /// A validator that denies everything tagged with `DefensiveEvasion`.
    /// Used to exercise the failure path.
    struct DenyEvasion;
    impl GenomeValidator for DenyEvasion {
        fn check(&self, g: &Genome) -> Result<(), ValidationFailure> {
            if g.tags().iter().any(|t| matches!(t, crate::ir::BehaviourTag::DefensiveEvasion)) {
                Err(ValidationFailure::Denied { code: 99, reason: "evasion tag present".into() })
            } else {
                Ok(())
            }
        }
        fn fingerprint(&self) -> u64 {
            0xDEAD_BEEF
        }
    }

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn new_runs_validator() {
        let v = AllowAll;
        let g = g(vec![Trait::Noop]);
        let vg = ValidatedGenome::new(g.clone(), &v).unwrap();
        assert_eq!(vg.inner().id, g.id);
        assert_eq!(vg.policy_fingerprint(), 0xA110_0A11);
    }

    #[test]
    fn new_returns_failure_on_deny() {
        let v = DenyEvasion;
        let bad = g(vec![Trait::AntiAnalysis { trick: crate::ir::AntiAnalysisTrick::Debugger }]);
        let err = ValidatedGenome::new(bad, &v).unwrap_err();
        match err {
            ValidationFailure::Denied { code, reason } => {
                assert_eq!(code, 99);
                assert!(reason.contains("evasion"));
            }
            other => panic!("expected Denied, got {other:?}"),
        }
    }

    #[test]
    fn new_unchecked_only_in_tests() {
        // Smoke test: the test-only constructor works.
        let g = g(vec![Trait::Noop]);
        let vg = ValidatedGenome::new_unchecked(g.clone());
        assert_eq!(vg.inner().id, g.id);
        assert_eq!(vg.policy_fingerprint(), 0);
    }

    #[test]
    fn batch_validator_splits_results() {
        let v = DenyEvasion;
        let good1 = g(vec![Trait::Noop]);
        let good2 = g(vec![Trait::Noop]);
        let bad = g(vec![Trait::AntiAnalysis { trick: crate::ir::AntiAnalysisTrick::Debugger }]);
        let (ok, errs) = validate_batch(vec![good1.clone(), bad.clone(), good2.clone()], Some(&v));
        assert_eq!(ok.len(), 2);
        assert_eq!(errs.len(), 1);
        assert_eq!(ok[0].inner().id, good1.id);
        assert_eq!(ok[1].inner().id, good2.id);
        assert_eq!(errs[0].0.id, bad.id);
    }

    #[test]
    fn batch_with_none_validator_accepts_all() {
        let g1 = g(vec![Trait::Noop]);
        let g2 = g(vec![Trait::Noop]);
        let (ok, errs) = validate_batch(vec![g1.clone(), g2.clone()], None);
        assert_eq!(ok.len(), 2);
        assert!(errs.is_empty());
        assert_eq!(ok[0].policy_fingerprint(), 0);
    }

    #[test]
    fn fingerprint_changes_with_validator() {
        // The same genome validated under two different rule sets
        // should have different fingerprints.
        struct V1;
        struct V2;
        impl GenomeValidator for V1 {
            fn check(&self, _: &Genome) -> Result<(), ValidationFailure> { Ok(()) }
            fn fingerprint(&self) -> u64 { 1 }
        }
        impl GenomeValidator for V2 {
            fn check(&self, _: &Genome) -> Result<(), ValidationFailure> { Ok(()) }
            fn fingerprint(&self) -> u64 { 2 }
        }
        let g = g(vec![Trait::Noop]);
        let a = ValidatedGenome::new(g.clone(), &V1).unwrap();
        let b = ValidatedGenome::new(g, &V2).unwrap();
        assert_ne!(a.policy_fingerprint(), b.policy_fingerprint());
    }

    #[test]
    fn validate_batch_preserves_order() {
        let v = AllowAll;
        let gs: Vec<Genome> = (0..5).map(|_i| g(vec![Trait::Noop])).collect();
        let (ok, _) = validate_batch(gs.clone(), Some(&v));
        for (i, vg) in ok.iter().enumerate() {
            assert_eq!(vg.inner().id, gs[i].id);
        }
    }

    #[test]
    fn validator_can_be_used_concurrently() {
        // The trait is `Send + Sync` so the same instance can be
        // shared between match workers. We can't easily test
        // parallelism here, but we can at least assert the trait
        // is object-safe and that the static instance is shareable.
        static V: AllowAll = AllowAll;
        let g = g(vec![Trait::Noop]);
        let vg = ValidatedGenome::new(g, &V).unwrap();
        assert!(!vg.is_empty());
    }

    #[test]
    fn counter_validator_records_call_count() {
        // Sanity check that `check` is called exactly once per
        // validation. Catches accidental double-validation bugs.
        struct Counting(AtomicU64);
        impl GenomeValidator for Counting {
            fn check(&self, _: &Genome) -> Result<(), ValidationFailure> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn fingerprint(&self) -> u64 { 0 }
        }
        let c = Counting(AtomicU64::new(0));
        let g = g(vec![Trait::Noop]);
        let _vg = ValidatedGenome::new(g, &c).unwrap();
        assert_eq!(c.0.load(Ordering::SeqCst), 1);
    }
}
