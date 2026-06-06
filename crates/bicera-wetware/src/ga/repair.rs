//! Repair operators — used by the immune agent to neutralise
//! harmful traits in evolved genomes.
//!
//! Two strategies are provided:
//!
//! * [`StripHarmful`] — delete every harmful trait, keeping the
//!   rest. Simple and safe, but pure deletion shrinks genomes over
//!   time, biasing the population toward short tools regardless of
//!   fitness pressure.
//! * [`SubstituteHarmful`] — replace each harmful trait with the
//!   nearest benign alternative (by tag Jaccard, with a curated
//!   fallback map for harmful tags that have no benign
//!   same-tagged neighbour). Preserves genome length and the
//!   population's structural diversity.
//!
//! Use them in combination by selecting the operator per
//! generation, or mix them in a heterogeneous population.

use bicera_core::genome::{Genome, Lineage, Operator};
use bicera_core::id::GenomeId;
use bicera_core::ir::{BehaviourTag, HashAlgo, QuarantineStrategy, Trait};

/// Common interface.
pub trait Repair {
    /// Apply the repair pass and return the (possibly modified) child.
    fn apply(&self, genome: &Genome) -> Genome;
}

/// Strip every trait that is intrinsically harmful, keeping the rest.
/// The lineage gets a [`Operator::StripHarmful`] marker.
pub struct StripHarmful;

impl Repair for StripHarmful {
    fn apply(&self, genome: &Genome) -> Genome {
        let mut kept: Vec<Trait> = genome.traits.iter().filter(|t| !t.is_harmful()).cloned().collect();
        // Always keep at least one trait.
        if kept.is_empty() {
            kept.push(Trait::LogAlert { severity: 1, channel: "ops".into() });
        }
        let id = GenomeId::from_seed(genome.id.0, "strip");
        let mut lineage = Lineage::child(vec![genome.id], Operator::StripHarmful);
        if let Some(src) = genome.lineage.repurposed_from {
            lineage = lineage.with_repurposed(src);
        } else {
            lineage = lineage.with_repurposed(genome.id);
        }
        let gen = genome.generation.next();
        Genome::new(id, kept, gen, lineage, genome.label.clone()).unwrap_or_else(|_| genome.clone())
    }
}

/// Replace every harmful trait with the nearest benign
/// alternative. The "nearest" trait is picked by tag Jaccard
/// similarity; when no benign trait shares a tag with the harmful
/// one (the common case — many harmful tags have no benign
/// same-tagged neighbours), a curated
/// [`nearest_benign_by_curated_map`] fallback picks the closest
/// semantic match.
///
/// Lineage gets an [`Operator::Replace`] marker (the existing
/// "replacement with benign alternative" variant). A "sub"
/// prefix is appended to the genome label so downstream
/// inspection can distinguish substituted genomes from stripped
/// ones.
pub struct SubstituteHarmful;

impl Repair for SubstituteHarmful {
    fn apply(&self, genome: &Genome) -> Genome {
        let repaired: Vec<Trait> = genome
            .traits
            .iter()
            .map(|t| {
                if t.is_harmful() {
                    nearest_benign(t)
                } else {
                    t.clone()
                }
            })
            .collect();
        let id = GenomeId::from_seed(genome.id.0, "substitute");
        let mut lineage = Lineage::child(vec![genome.id], Operator::Replace);
        if let Some(src) = genome.lineage.repurposed_from {
            lineage = lineage.with_repurposed(src);
        } else {
            lineage = lineage.with_repurposed(genome.id);
        }
        let gen = genome.generation.next();
        Genome::new(
            id,
            repaired,
            gen,
            lineage,
            format!("{}.sub", genome.label),
        )
        .unwrap_or_else(|_| genome.clone())
    }
}

/// Pick the nearest benign trait to `harmful`.
///
/// The pure Jaccard step: for each benign candidate, compute
/// `Jaccard({harmful.tag}, {candidate.tag})` — since each trait
/// has exactly one tag, this is `1.0` when the tags match and
/// `0.0` otherwise. The candidate with the highest Jaccard is
/// preferred. If no benign candidate shares a tag (every Jaccard
/// is 0.0, the typical case), fall back to the curated map.
fn nearest_benign(harmful: &Trait) -> Trait {
    // Enumerate every Trait variant (in the same order as
    // `trait_to_action` in `bicera-rl`) as a *candidate pool*
    // of benign traits. We can't construct every variant without
    // knowing the data-carrying fields, so we use a small set of
    // canonical benign representatives and let the curated map
    // fill the gaps.
    let benign_pool: Vec<Trait> = vec![
        Trait::ScanFile { path_pattern: "*".into(), recursive: true },
        Trait::HashArtifact { algo: HashAlgo::Blake3, salt: None },
        Trait::InspectCfg { depth: 4 },
        Trait::QuarantineCandidate { strategy: QuarantineStrategy::HashLogMove },
        Trait::FilePack { algo: bicera_core::ir::PackAlgo::Deflate },
        Trait::LogAlert { severity: 1, channel: "ops".into() },
        Trait::Noop,
    ];
    let target = harmful.tag();
    let mut best: Option<(Trait, f64)> = None;
    for cand in &benign_pool {
        let j = jaccard_single(target, cand.tag());
        let dominated = match &best {
            Some((_, bj)) => j > *bj,
            None => true,
        };
        if dominated {
            best = Some((cand.clone(), j));
        }
    }
    match best {
        Some((cand, j)) if j > 0.0 => cand,
        // No exact same-tag benign match — use the curated map.
        _ => nearest_benign_by_curated_map(harmful),
    }
}

/// Jaccard similarity between two single-tag sets. With one tag
/// each, this is `1.0` for identical tags and `0.0` otherwise.
/// Exposed as a free function so a future multi-tag trait
/// representation can be slotted in without changing the call
/// site.
fn jaccard_single(a: BehaviourTag, b: BehaviourTag) -> f64 {
    if a == b { 1.0 } else { 0.0 }
}

/// Curated "nearest benign" map for harmful tags that have no
/// benign same-tagged neighbour. Each entry is the closest
/// semantic match a defender would want to substitute in.
///
/// The mappings are deliberately hand-picked rather than derived
/// from a generic similarity matrix: a research project's
/// "nearest benign trait" is a *policy* choice (what kind of
/// defensive tool do we want to materialise in response to a
/// given offensive one?), not a purely geometric one.
fn nearest_benign_by_curated_map(harmful: &Trait) -> Trait {
    use Trait::*;
    match harmful {
        // Persistence ≈ "leaving a foothold". Inverse: quarantine
        // (remove something from the system).
        Persist { .. } => QuarantineCandidate { strategy: QuarantineStrategy::Move },
        // Exfiltration ≈ "moving data off-host". Closest
        // benign: hash the data in place (visibility without
        // exfiltration).
        Exfiltrate { .. } => HashArtifact { algo: HashAlgo::Blake3, salt: None },
        // PrivilegeEscalation ≈ "trying to gain access".
        // Closest benign: inspect the access config.
        PrivilegeEscalate { .. } => InspectCfg { depth: 2 },
        // LateralMovement ≈ "moving to peer hosts". Closest
        // benign: enumerate peer hosts.
        LateralMove { .. } => ScanFile { path_pattern: "*".into(), recursive: true },
        // Impact (Encrypt) ≈ "damaging data". Closest benign:
        // alert the operator.
        Encrypt { .. } => LogAlert { severity: 4, channel: "ops".into() },
        // Fallback for any other harmful trait (e.g. a new
        // `BehaviourTag::Harmful` variant added later without a
        // curated entry): a low-severity alert.
        _ => LogAlert { severity: 2, channel: "ops".into() },
    }
}

/// No-op repair.
pub struct NoRepair;

impl Repair for NoRepair {
    fn apply(&self, genome: &Genome) -> Genome {
        genome.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::genome::Lineage;
    use bicera_core::id::{Generation, GenomeId};

    fn g(ts: Vec<Trait>) -> Genome {
        Genome::new(GenomeId(1), ts, Generation(0), Lineage::seed(), "t").unwrap()
    }

    #[test]
    fn strips_harmful_traits() {
        let parent = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::Persist { location: "x".into() },
            Trait::LogAlert { severity: 1, channel: "ops".into() },
        ]);
        let child = StripHarmful.apply(&parent);
        assert_eq!(child.traits.len(), 2);
        assert!(!child.has_harmful_trait());
        assert_eq!(child.lineage.repurposed_from, Some(parent.id));
    }

    #[test]
    fn substitute_replaces_harmful_with_benign() {
        // Build a parent that is entirely harmful — after
        // substitution it should be entirely benign and the
        // same length.
        let parent = g(vec![
            Trait::Encrypt { key_deriv: "k".into() },
            Trait::Persist { location: "x".into() },
            Trait::LateralMove { target: "peer".into() },
        ]);
        let child = SubstituteHarmful.apply(&parent);
        // Length preserved.
        assert_eq!(child.traits.len(), parent.traits.len());
        // No harmful traits remain.
        assert!(!child.has_harmful_trait());
        // Lineage marker is Replace (the existing "replaced with
        // benign alternative" operator).
        assert!(child.lineage.operators.iter().any(|op| matches!(op, Operator::Replace)));
    }

    #[test]
    fn substitute_preserves_benign_traits() {
        // A genome that's already clean should pass through
        // SubstituteHarmful unchanged (modulo the lineage
        // marker).
        let parent = g(vec![
            Trait::ScanFile { path_pattern: "*".into(), recursive: true },
            Trait::LogAlert { severity: 1, channel: "ops".into() },
        ]);
        let child = SubstituteHarmful.apply(&parent);
        assert_eq!(child.traits.len(), 2);
        assert!(!child.has_harmful_trait());
    }

    #[test]
    fn substitute_picks_curated_fallback() {
        // `Encrypt` has tag Impact; no benign trait in the
        // candidate pool shares the Impact tag, so the curated
        // map kicks in and returns a `LogAlert`.
        let sub = nearest_benign(&Trait::Encrypt { key_deriv: "k".into() });
        assert!(matches!(sub, Trait::LogAlert { .. }));
        // `LateralMove` -> ScanFile.
        let sub = nearest_benign(&Trait::LateralMove { target: "p".into() });
        assert!(matches!(sub, Trait::ScanFile { .. }));
        // `Persist` -> QuarantineCandidate.
        let sub = nearest_benign(&Trait::Persist { location: "r".into() });
        assert!(matches!(sub, Trait::QuarantineCandidate { .. }));
    }

    #[test]
    fn substitute_uses_jaccard_when_same_tag_exists() {
        // Construct a hypothetical harmful trait whose tag also
        // appears on a benign candidate in the pool. (No current
        // harmful tag matches, so we test the Jaccard helper
        // directly.)
        assert!((jaccard_single(BehaviourTag::Discovery, BehaviourTag::Discovery) - 1.0).abs() < 1e-9);
        assert!(jaccard_single(BehaviourTag::Discovery, BehaviourTag::Utility).abs() < 1e-9);
    }
}
