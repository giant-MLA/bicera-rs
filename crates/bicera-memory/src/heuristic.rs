//! Heuristic gate — a thin wrapper used to gate memory promotions
//! with a pluggable "is forbidden" predicate.
//!
//! ## Why a separate trait in `bicera-memory`
//!
//! Memory is a foundation crate — it does not (and must not)
//! depend on `bicera-arena`. Inverting the dependency would
//! create a cycle, since `bicera-arena` already depends on
//! `bicera-memory`. So the gate is parameterised on a generic
//! predicate [`PredicateFn`] (or any implementor of the small
//! [`ForbiddenPredicate`] trait), and the *adapter* that
//! bridges the gate to the arena's [`ForbiddenSet`](bicera_arena::ethics::ForbiddenSet)
//! lives in the arena crate (see `bicera-arena::memory_gate`).
//!
//! This keeps the rule-set JSON as the single source of truth
//! — when a researcher loads a new forbidden set, the same
//! configuration is used for both genome admission (in the
//! arena) and memory promotion (in the memory crate), and the
//! two can never disagree on what "forbidden" means.

use bicera_core::ir::BehaviourTag;
use bicera_sandbox::Observation;
use std::sync::Arc;
use thiserror::Error;

/// Why a gate refused an observation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum GateFailure {
    /// The gate is explicitly disabled and the observation
    /// would have been admitted if it were enabled. Surfaces as
    /// a "no-op" — callers typically don't treat this as a hard
    /// error.
    #[error("gate disabled")]
    Disabled,
    /// The observation's tag set matches a forbidden combination
    /// held by the gate.
    #[error("forbidden tag combination: {0}")]
    Forbidden(String),
}

/// A pluggable heuristic gate for memory promotions. The
/// canonical implementation is [`ForbiddenTagGate`]; a no-op
/// implementation is provided for tests and for callers that
/// want to skip the gate entirely.
pub trait HeuristicGate: Send + Sync {
    /// Return `Ok(())` iff `obs` should be admitted for the
    /// promotion in question. `Err(GateFailure)` means the
    /// observation is rejected.
    fn check(&self, obs: &Observation) -> Result<(), GateFailure>;
}

/// A gate that admits every observation. Useful for
/// tests and for callers that want to skip the gate
/// entirely. The "no-op gate" is distinct from a
/// "disabled" gate — a no-op gate always returns `Ok(())`.
pub struct NoopGate;

impl HeuristicGate for NoopGate {
    fn check(&self, _obs: &Observation) -> Result<(), GateFailure> {
        Ok(())
    }
}

/// A small, trait-object-safe predicate over tag combinations.
/// `bicera-arena` implements this for its `ForbiddenSet` so the
/// arena's existing data-driven rule set plugs directly into
/// the memory's gate.
pub trait ForbiddenPredicate: Send + Sync {
    /// `true` iff `tags` contains a forbidden combination.
    fn is_forbidden(&self, tags: &[BehaviourTag]) -> bool;
    /// Human-readable name (used in logs and tests).
    fn name(&self) -> &str;
    /// Human-readable reason for the most recent "forbidden"
    /// call. The gate emits this in `GateFailure::Forbidden`.
    fn reason(&self) -> &str {
        "forbidden trait combination"
    }
}

/// Type-erased `fn(&[BehaviourTag]) -> bool` predicate. Cheap,
/// `Send + Sync`, and sufficient when the gate doesn't need to
/// expose a name or reason (e.g. simple unit tests).
pub type PredicateFn = Arc<dyn Fn(&[BehaviourTag]) -> bool + Send + Sync>;

/// Gate backed by a [`ForbiddenPredicate`]. The predicate is
/// typically an `Arc<dyn ForbiddenSet>` adapter that lives in
/// `bicera-arena`, but anything implementing the trait works.
///
/// The gate is `enabled: bool` per-instance. When `enabled` is
/// `false`, [`Self::check`] always returns `Ok(())` (the
/// convention is "admit everything when off"). This matches
/// the `diversity::DiversityConfig` ergonomics where a single
/// config flag toggles the whole module.
pub struct ForbiddenTagGate {
    predicate: Arc<dyn ForbiddenPredicate>,
    enabled: bool,
}

impl std::fmt::Debug for ForbiddenTagGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForbiddenTagGate")
            .field("name", &self.predicate.name())
            .field("enabled", &self.enabled)
            .finish()
    }
}

impl ForbiddenTagGate {
    /// New gate with the given predicate. Defaults to
    /// `enabled: true`.
    pub fn new(predicate: Arc<dyn ForbiddenPredicate>) -> Self {
        Self { predicate, enabled: true }
    }

    /// New gate with the same predicate but `enabled: false`.
    /// The gate is a no-op in this mode — every observation is
    /// admitted.
    pub fn disabled(predicate: Arc<dyn ForbiddenPredicate>) -> Self {
        Self { predicate, enabled: false }
    }

    /// Set the enabled flag.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Is the gate currently enabled?
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Borrow the underlying predicate.
    pub fn predicate(&self) -> &Arc<dyn ForbiddenPredicate> {
        &self.predicate
    }
}

impl HeuristicGate for ForbiddenTagGate {
    fn check(&self, obs: &Observation) -> Result<(), GateFailure> {
        if !self.enabled {
            return Ok(());
        }
        let tags: Vec<BehaviourTag> = obs.tags.iter().copied().collect();
        if self.predicate.is_forbidden(&tags) {
            Err(GateFailure::Forbidden(self.predicate.reason().to_string()))
        } else {
            Ok(())
        }
    }
}

/// A [`ForbiddenPredicate`] implementation wrapping a [`PredicateFn`].
/// Useful in tests and for callers that don't need a name/reason
/// — the default reason is "forbidden trait combination".
pub struct FnPredicate {
    name: String,
    f: PredicateFn,
    reason: String,
}

impl std::fmt::Debug for FnPredicate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FnPredicate")
            .field("name", &self.name)
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl FnPredicate {
    /// Build a predicate from a closure, a name, and a reason.
    pub fn new(
        name: impl Into<String>,
        reason: impl Into<String>,
        f: PredicateFn,
    ) -> Self {
        Self { name: name.into(), f, reason: reason.into() }
    }
}

impl ForbiddenPredicate for FnPredicate {
    fn is_forbidden(&self, tags: &[BehaviourTag]) -> bool {
        (self.f)(tags)
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn reason(&self) -> &str {
        &self.reason
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::id::GenomeId;
    use indexmap::IndexSet;

    fn obs_with_tags(tags: Vec<BehaviourTag>) -> Observation {
        Observation {
            genome_id: GenomeId(1),
            tags: tags.into_iter().collect::<IndexSet<_>>(),
            flags: 0,
            benignity: 0.5,
            impact: 0.5,
            utility: 0.0,
            stealth: 0.5,
            verdict: "ok".into(),
            quarantined: false,
        }
    }

    fn deny_combo() -> Arc<dyn ForbiddenPredicate> {
        // A 2-tag combo: Impact + Exfiltration.
        let f: PredicateFn = Arc::new(|tags: &[BehaviourTag]| {
            tags.contains(&BehaviourTag::Impact)
                && tags.contains(&BehaviourTag::Exfiltration)
        });
        Arc::new(FnPredicate::new(
            "test-combo",
            "Impact + Exfiltration not allowed",
            f,
        ))
    }

    #[test]
    fn forbidden_tag_gate_blocks_matching_combo() {
        let gate = ForbiddenTagGate::new(deny_combo());
        let o = obs_with_tags(vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]);
        let r = gate.check(&o);
        assert!(matches!(r, Err(GateFailure::Forbidden(_))));
        if let Err(GateFailure::Forbidden(s)) = r {
            assert!(s.contains("Impact"));
        }
    }

    #[test]
    fn forbidden_tag_gate_admits_non_matching() {
        let gate = ForbiddenTagGate::new(deny_combo());
        let o = obs_with_tags(vec![BehaviourTag::Discovery, BehaviourTag::Utility]);
        assert!(gate.check(&o).is_ok());
    }

    #[test]
    fn gate_can_be_disabled() {
        // With enabled: false, the same observation that
        // would be blocked is admitted.
        let gate = ForbiddenTagGate::disabled(deny_combo());
        let o = obs_with_tags(vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]);
        assert!(gate.check(&o).is_ok());
        assert!(!gate.is_enabled());
    }

    #[test]
    fn noop_gate_always_admits() {
        let o = obs_with_tags(vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]);
        assert!(NoopGate.check(&o).is_ok());
    }

    #[test]
    fn set_enabled_toggles_the_gate() {
        let mut gate = ForbiddenTagGate::new(deny_combo());
        let o = obs_with_tags(vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]);
        assert!(gate.check(&o).is_err());
        gate.set_enabled(false);
        assert!(gate.check(&o).is_ok());
        gate.set_enabled(true);
        assert!(gate.check(&o).is_err());
    }

    #[test]
    fn fn_predicate_reports_name_and_reason() {
        let p = deny_combo();
        assert_eq!(p.name(), "test-combo");
        assert!(p.reason().contains("Impact"));
    }
}
