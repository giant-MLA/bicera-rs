//! Adapter — bridges [`ForbiddenSet`] (this crate) to
//! [`ForbiddenPredicate`](bicera_memory::heuristic::ForbiddenPredicate) (the
//! memory crate).
//!
//! ## Why this lives here
//!
//! `bicera-memory` is a foundation crate: it must not depend on
//! `bicera-arena`. Inverting the dependency would create a
//! cycle (the arena already depends on memory). So the
//! memory-side gate is parameterised on a small
//! [`ForbiddenPredicate`](bicera_memory::heuristic::ForbiddenPredicate)
//! trait, and this module is the adapter that implements the
//! trait for the arena's existing [`ForbiddenSet`].
//!
//! The net effect: a single JSON forbidden set is used for
//! both genome admission (in the arena) and memory promotion
//! (in the memory crate), and the two can never disagree on
//! what "forbidden" means.

use crate::ethics::ForbiddenSet;
use bicera_core::ir::BehaviourTag;
use bicera_memory::heuristic::ForbiddenPredicate;
use std::sync::Arc;

/// Newtype that implements
/// [`ForbiddenPredicate`](bicera_memory::heuristic::ForbiddenPredicate)
/// by delegating to an existing [`ForbiddenSet`]. Cheap to
/// construct (it's a single `Arc` clone) and cheap to call
/// (the `is_forbidden` check is the same one the
/// [`EthicsGuardrail`](crate::EthicsGuardrail) uses).
pub struct ForbiddenSetAdapter {
    inner: Arc<dyn ForbiddenSet>,
}

impl std::fmt::Debug for ForbiddenSetAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForbiddenSetAdapter")
            .field("name", &self.inner.name())
            .finish()
    }
}

impl ForbiddenSetAdapter {
    /// Wrap an existing forbidden set.
    pub fn new(inner: Arc<dyn ForbiddenSet>) -> Self {
        Self { inner }
    }
}

impl ForbiddenPredicate for ForbiddenSetAdapter {
    fn is_forbidden(&self, tags: &[BehaviourTag]) -> bool {
        self.inner.is_forbidden(tags)
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn reason(&self) -> &str {
        self.inner.reason()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ethics::TagComboForbiddenSet;
    use bicera_core::id::GenomeId;
    use bicera_core::ir::BehaviourTag;
    use bicera_memory::heuristic::{ForbiddenTagGate, HeuristicGate};
    use bicera_sandbox::Observation;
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

    #[test]
    fn adapter_propagates_forbidden_check() {
        let set: Arc<dyn ForbiddenSet> = Arc::new(TagComboForbiddenSet::new(
            "test",
            vec![vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]],
        ));
        let adapter = Arc::new(ForbiddenSetAdapter::new(set));
        let gate = ForbiddenTagGate::new(adapter.clone());
        let bad = obs_with_tags(vec![BehaviourTag::Impact, BehaviourTag::Exfiltration]);
        let good = obs_with_tags(vec![BehaviourTag::Discovery]);
        assert!(gate.check(&bad).is_err());
        assert!(gate.check(&good).is_ok());
    }

    #[test]
    fn adapter_exposes_set_name_and_reason() {
        let set: Arc<dyn ForbiddenSet> = Arc::new(
            TagComboForbiddenSet::new("named", vec![vec![BehaviourTag::Impact]])
                .with_reason("per IRB"),
        );
        let adapter = ForbiddenSetAdapter::new(set);
        assert_eq!(adapter.name(), "named");
        assert_eq!(adapter.reason(), "per IRB");
    }
}
