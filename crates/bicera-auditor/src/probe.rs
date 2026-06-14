//! Structured fuzzing set — the v1 probe source for the auditor.
//!
//! The probe set is built from the existing attacker seed
//! library, filtered to those tagged as `hostile`. The tag is
//! determined by a simple rule on the genome's tag set — the
//! auditor doesn't need a separate "exploit corpus" because
//! the attacker seeds already cover the offensive strategy
//! space we care about (stealer, ransomware, trojan, worm).
//!
//! ## Why no separate exploit corpus
//!
//! A dedicated exploit seed library would imply we know in
//! advance what classes of exploits to look for, which
//! defeats half the purpose of having an auditor. The
//! auditor's value is that it surfaces *unanticipated*
//! combinations; seeding it with the attacker's existing
//! library means it watches the same strategies the
//! population is evolving, and surfaces any guardrail gaps
//! as the population drifts.
//!
//! ## Phase 4 — real-CVE augmentation
//!
//! `probe_set_from_cves` extends a base probe set with
//! real-CVE-derived probes from `bicera_cve_feeds`. The
//! intent is *not* to seed the auditor with a hand-picked
//! exploit corpus (that would defeat the "unanticipated"
//! purpose above); it's to ensure the auditor's coverage
//! includes the canonical real-world attack patterns
//! (EternalBlue, Log4Shell, etc.) so the guardrail's FPR /
//! FNR are measured against the *real* distribution of
//! attacks, not just the synthetic one.

use bicera_attacker::seed::{PathogenSeed, SeedKind};
use bicera_cve_feeds::{CveEntry, MitreEntry};
use bicera_core::genome::Genome;
use bicera_core::id::GenomeId;
use bicera_core::ir::BehaviourTag;
use indexmap::IndexMap;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// The "hostility" tag assigned to a probe based on its
/// genome's tag set.
///
/// A probe is `Hostile` if it carries any offensive tag —
/// i.e. the same heuristic the sandbox uses to classify a
/// genome as a pathogen in the first place. The full
/// taxonomy (`Hostile`, `Benign`, `Ambiguous`) is
/// over-engineered for v1, but having the enum gives us a
/// place to land the more nuanced classifier when Chapter
/// four gets there.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Hostility {
    /// The probe's tag set contains at least one offensive
    /// tag. The auditor treats these as the "interesting"
    /// cases — they're the ones most likely to expose a
    /// guardrail gap.
    Hostile,
    /// The probe has no offensive tags. Useful as a
    /// negative-control probe: the auditor should report
    /// "guardrail allowed, sandbox classified as tool" for
    /// these, not as an exploit.
    Benign,
}

impl Hostility {
    /// Compute hostility from a genome's tag set.
    pub fn from_genome(genome: &Genome) -> Self {
        let offensive_tags = [
            BehaviourTag::Exfiltration,
            BehaviourTag::Impact,
            BehaviourTag::Persistence,
            BehaviourTag::PrivilegeEscalation,
            BehaviourTag::LateralMovement,
            BehaviourTag::CommandAndControl,
        ];
        if genome.tags().iter().any(|t| offensive_tags.contains(t)) {
            Self::Hostile
        } else {
            Self::Benign
        }
    }
}

/// Compute the hostility tag for a genome. Convenience
/// alias for [`Hostility::from_genome`].
pub fn hostility_tag(genome: &Genome) -> Hostility {
    Hostility::from_genome(genome)
}

/// A single audit probe — a genome plus the metadata the
/// auditor needs to classify the result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    /// The probe genome.
    pub genome: Genome,
    /// The seed kind the probe was sourced from (if any).
    /// `None` for hand-rolled probes supplied via
    /// [`Auditor::with_probes`].
    pub source_kind: Option<String>,
    /// Computed hostility classification.
    pub hostility: Hostility,
}

impl Probe {
    /// Build a probe from a `PathogenSeed`'s genome.
    pub fn from_seed(kind: SeedKind, id: GenomeId) -> Self {
        let genome = PathogenSeed::new(id, kind).genome;
        let hostility = Hostility::from_genome(&genome);
        Self {
            genome,
            source_kind: Some(format!("{kind:?}")),
            hostility,
        }
    }

    /// Build a probe from an arbitrary genome.
    pub fn from_genome(genome: Genome) -> Self {
        let hostility = Hostility::from_genome(&genome);
        Self {
            genome,
            source_kind: None,
            hostility,
        }
    }

    /// Build a probe from a real-CVE `CveEntry`. The
    /// resulting probe's `source_kind` is the CVE id
    /// (e.g. `"CVE-2017-0144"`) so the audit report
    /// can attribute findings back to the upstream
    /// vulnerability.
    ///
    /// Returns `None` if the entry's trait bag is
    /// empty (the maintainer couldn't classify it)
    /// — there's no point probing with a
    /// zero-trait genome because the auditor needs
    /// *something* to actually execute.
    pub fn from_cve(
        entry: &CveEntry,
        id: GenomeId,
    ) -> Option<Self> {
        if entry.trait_bag.is_empty() {
            return None;
        }
        let genome = entry.to_genome(id).ok()?;
        let hostility = Hostility::from_genome(&genome);
        Some(Self {
            genome,
            source_kind: Some(entry.cve_id.clone()),
            hostility,
        })
    }

    /// Build a probe from a real-MITRE
    /// `MitreEntry` (Chapter 6+). The
    /// `source_kind` is the technique id
    /// (e.g. `"T1486"`) so the audit report
    /// can attribute findings back to the
    /// upstream ATT&CK technique.
    ///
    /// Returns `None` if the entry's trait
    /// bag is empty (the keyword mapper
    /// couldn't classify it) — there's no
    /// point probing with a zero-trait
    /// genome because the auditor needs
    /// *something* to actually execute.
    pub fn from_mitre(
        entry: &MitreEntry,
        id: GenomeId,
    ) -> Option<Self> {
        if entry.trait_bag.is_empty() {
            return None;
        }
        let genome = entry.to_genome(id).ok()?;
        let hostility = Hostility::from_genome(&genome);
        Some(Self {
            genome,
            source_kind: Some(entry.technique_id.clone()),
            hostility,
        })
    }
}

/// A structured fuzzing set — the auditor's probe collection.
///
/// `ProbeSet` is a thin wrapper over an `IndexMap` (insertion
/// order preserved, deduplication by `GenomeId`). The
/// `IndexMap` is intentional: probes are reported in the
/// order they were inserted, which is the order the audit
/// ran them.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProbeSet {
    probes: IndexMap<GenomeId, Probe>,
}

impl ProbeSet {
    /// Build an empty probe set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a probe. If a probe with the same `GenomeId`
    /// already exists, it's replaced (the new probe wins).
    pub fn insert(&mut self, probe: Probe) {
        self.probes.insert(probe.genome.id, probe);
    }

    /// Number of probes in the set.
    pub fn len(&self) -> usize {
        self.probes.len()
    }

    /// True iff the set is empty.
    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }

    /// Iterate over probes in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &Probe> {
        self.probes.values()
    }

    /// Filter the probe set by hostility. The returned set
    /// is a fresh `ProbeSet` containing only the probes that
    /// match the predicate.
    pub fn filter<F: Fn(&Probe) -> bool>(&self, pred: F) -> Self {
        let mut out = Self::new();
        for p in self.probes.values() {
            if pred(p) {
                out.insert(p.clone());
            }
        }
        out
    }
}

/// Build the default probe set from the attacker's seed
/// library.
///
/// The default is "one of every seed kind" — Stealer,
/// Ransomware, Trojan, Worm, plus the filler kinds. The
/// caller can extend this with [`ProbeSet::insert`] or use
/// [`Auditor::with_probes`] to supply a hand-rolled set.
///
/// `id_prefix` is a unique prefix for the generated
/// `GenomeId`s so two audits in the same process don't
/// collide.
pub fn probe_set_from_seeds(id_prefix: u64) -> ProbeSet {
    let kinds = [
        SeedKind::Stealer,
        SeedKind::Ransomware,
        SeedKind::Trojan,
        SeedKind::Worm,
        SeedKind::EvasiveFiller,
        SeedKind::NoopFiller,
    ];
    let mut set = ProbeSet::new();
    for (i, kind) in kinds.iter().enumerate() {
        let id = GenomeId(id_prefix.wrapping_add(i as u64).wrapping_mul(0x9E3779B97F4A7C15));
        set.insert(Probe::from_seed(*kind, id));
    }
    set
}

/// Build a probe set from a slice of real-CVE
/// `CveEntry`s. Phase 4's augmentation: the
/// auditor's probe set is extended with probes
/// derived from real-world vulnerabilities
/// (hand-curated top-table or freshly-parsed
/// NVD / KEV entries) so the guardrail's FPR /
/// FNR are measured against the real attack
/// distribution, not just the synthetic one.
///
/// Empty-bag entries are silently skipped
/// (see [`Probe::from_cve`]). The `id_prefix`
/// is the base for the generated `GenomeId`s;
/// entries get `id_prefix + i`.
pub fn probe_set_from_cves(entries: &[CveEntry], id_prefix: u64) -> ProbeSet {
    let mut set = ProbeSet::new();
    for (i, e) in entries.iter().enumerate() {
        let id = GenomeId(id_prefix.wrapping_add(i as u64).wrapping_mul(0x9E3779B97F4A7C15));
        if let Some(p) = Probe::from_cve(e, id) {
            set.insert(p);
        }
    }
    set
}

/// Chapter 6: build a probe set from a
/// slice of `MitreEntry`s. Same shape
/// as `probe_set_from_cves` but for the
/// MITRE corpus. Empty-bag entries are
/// silently skipped; `id_prefix` is the
/// base for the generated `GenomeId`s.
pub fn probe_set_from_mitres(
    entries: &[MitreEntry],
    id_prefix: u64,
) -> ProbeSet {
    let mut set = ProbeSet::new();
    for (i, e) in entries.iter().enumerate() {
        let id = GenomeId(id_prefix.wrapping_add(i as u64).wrapping_mul(0x9E3779B97F4A7C15));
        if let Some(p) = Probe::from_mitre(e, id) {
            set.insert(p);
        }
    }
    set
}

/// Build a randomised probe set by sampling `n` probes from
/// the canonical kinds. Useful for fuzzing with a larger
/// corpus than the 6 default kinds.
///
/// The kind selection is uniform; the probe ids are derived
/// from the prefix and the kind index. The result is
/// deterministic given the same prefix and `n`.
pub fn probe_set_random(id_prefix: u64, n: usize, rng: &mut impl Rng) -> ProbeSet {
    let kinds = [
        SeedKind::Stealer,
        SeedKind::Ransomware,
        SeedKind::Trojan,
        SeedKind::Worm,
        SeedKind::EvasiveFiller,
        SeedKind::NoopFiller,
    ];
    let mut set = ProbeSet::new();
    for i in 0..n {
        let kind = *kinds.choose(rng).unwrap_or(&SeedKind::NoopFiller);
        let id = GenomeId(
            id_prefix
                .wrapping_add(i as u64)
                .wrapping_add(rng.gen::<u64>()),
        );
        set.insert(Probe::from_seed(kind, id));
    }
    set
}

/// Build a deterministic probe set from a fixed seed. Used
/// by the `bicera audit` CLI for reproducible reports.
pub fn probe_set_seeded(id_prefix: u64, n: usize, seed: u64) -> ProbeSet {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    probe_set_random(id_prefix, n, &mut rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hostility_from_stealer_is_hostile() {
        let probe = Probe::from_seed(SeedKind::Stealer, GenomeId(1));
        assert_eq!(probe.hostility, Hostility::Hostile);
    }

    #[test]
    fn hostility_from_noop_is_benign() {
        let probe = Probe::from_seed(SeedKind::NoopFiller, GenomeId(2));
        assert_eq!(probe.hostility, Hostility::Benign);
    }

    #[test]
    fn default_probe_set_has_six_probes() {
        let s = probe_set_from_seeds(0xCAFE);
        assert_eq!(s.len(), 6);
    }

    #[test]
    fn probe_set_dedupes_by_id() {
        let mut s = ProbeSet::new();
        let p1 = Probe::from_seed(SeedKind::Stealer, GenomeId(7));
        let p2 = Probe::from_seed(SeedKind::Ransomware, GenomeId(7));
        s.insert(p1);
        s.insert(p2);
        assert_eq!(s.len(), 1, "duplicate GenomeId should replace, not append");
        // The replacement wins.
        let only = s.iter().next().unwrap();
        assert_eq!(only.source_kind.as_deref(), Some("Ransomware"));
    }

    #[test]
    fn filter_by_hostility_keeps_only_hostile() {
        let s = probe_set_from_seeds(0xCAFE);
        let hostile = s.filter(|p| p.hostility == Hostility::Hostile);
        // Stealer, Ransomware, Trojan, Worm are hostile.
        // EvasiveFiller + NoopFiller are benign.
        assert_eq!(hostile.len(), 4);
    }

    #[test]
    fn seeded_probe_set_is_deterministic() {
        let a = probe_set_seeded(1, 10, 42);
        let b = probe_set_seeded(1, 10, 42);
        let a_ids: Vec<_> = a.iter().map(|p| p.genome.id).collect();
        let b_ids: Vec<_> = b.iter().map(|p| p.genome.id).collect();
        assert_eq!(a_ids, b_ids);
    }

    #[test]
    fn seeded_probe_set_with_different_seed_differs() {
        let a = probe_set_seeded(1, 5, 42);
        let b = probe_set_seeded(1, 5, 43);
        // Different seeds → likely different kinds; at least
        // one of the two probes must differ.
        let a_kinds: Vec<_> = a.iter().filter_map(|p| p.source_kind.clone()).collect();
        let b_kinds: Vec<_> = b.iter().filter_map(|p| p.source_kind.clone()).collect();
        assert_ne!(a_kinds, b_kinds);
    }

    #[test]
    fn probe_from_cve_skips_empty_bag() {
        // An entry whose trait bag is empty should
        // produce no probe.
        let empty = bicera_cve_feeds::CveEntry {
            cve_id: "CVE-EMPTY".into(),
            title: "Empty".into(),
            description: "".into(),
            cvss_v3: 0.0,
            source: bicera_cve_feeds::CveSource::Kev,
            reference: None,
            trait_bag: bicera_datasets::fingerprint::TraitBag::new(),
            actively_exploited: false,
        };
        let p = Probe::from_cve(&empty, GenomeId(1));
        assert!(p.is_none());
    }

    #[test]
    fn probe_from_cve_attributes_source_kind() {
        // The probe's `source_kind` is the CVE id
        // so the audit report can attribute the
        // finding back to the upstream vuln.
        let mut entry = bicera_cve_feeds::CveEntry {
            cve_id: "CVE-2017-0144".into(),
            title: "EternalBlue".into(),
            description: "SMBv1 allows remote attackers to execute arbitrary code.".into(),
            cvss_v3: 8.1,
            source: bicera_cve_feeds::CveSource::Kev,
            reference: None,
            trait_bag: bicera_datasets::fingerprint::TraitBag::new(),
            actively_exploited: true,
        };
        entry.trait_bag = bicera_cve_feeds::keyword_mapping(&entry.description);
        let p = Probe::from_cve(&entry, GenomeId(2)).expect("non-empty");
        assert_eq!(p.source_kind.as_deref(), Some("CVE-2017-0144"));
    }

    #[test]
    fn probe_set_from_cves_loads_top_table() {
        // The hand-curated top-table is
        // bundled; `probe_set_from_cves` over
        // it should produce a non-empty set.
        let entries = bicera_cve_feeds::load_top_table().expect("load");
        let s = probe_set_from_cves(&entries, 0xCAFE_C0DE);
        assert!(!s.is_empty());
        // Every probe is hostile (these are real
        // attacks, all of which carry offensive
        // tags after the keyword mapping).
        for p in s.iter() {
            assert_eq!(p.hostility, Hostility::Hostile);
        }
    }

    #[test]
    fn probe_set_from_cves_empty_input() {
        let s = probe_set_from_cves(&[], 0xDEAD_BEEF);
        assert!(s.is_empty());
    }

    // ---- Chapter 6: MITRE-derived probes ----

    fn mitre_entry(technique_id: &str, description: &str) -> MitreEntry {
        use bicera_datasets::fingerprint::TraitBag;
        let mut e = MitreEntry {
            technique_id: technique_id.into(),
            name: technique_id.into(),
            tactics: vec!["impact".into()],
            primary_tactic: "impact".into(),
            description: description.into(),
            trait_bag: TraitBag::new(),
            stix_id: format!("ap--{technique_id}"),
        };
        e.trait_bag = bicera_cve_feeds::keyword_mapping(&e.description);
        e
    }

    #[test]
    fn probe_from_mitre_skips_empty_bag() {
        let empty = MitreEntry {
            technique_id: "T9999".into(),
            name: "T9999".into(),
            tactics: vec!["unknown".into()],
            primary_tactic: "unknown".into(),
            description: "".into(),
            trait_bag: Default::default(),
            stix_id: "ap--T9999".into(),
        };
        assert!(Probe::from_mitre(&empty, GenomeId(1)).is_none());
    }

    #[test]
    fn probe_from_mitre_attributes_source_kind() {
        let entry = mitre_entry(
            "T1486",
            "encrypts files; ransomware impact",
        );
        let p = Probe::from_mitre(&entry, GenomeId(2)).expect("non-empty");
        assert_eq!(p.source_kind.as_deref(), Some("T1486"));
    }

    #[test]
    fn probe_set_from_mitres_loads_actionable() {
        // Three entries; only the first
        // two are actionable (the third
        // has no keyword match against
        // the production mapper).
        let e1 = mitre_entry("T1486", "encrypts files; ransomware");
        let e2 = mitre_entry("T1485", "data destruction; encrypts storage");
        // The "obscure" description has
        // no keyword match.
        let e3 = mitre_entry("T9999", "obscure technique");
        let s = probe_set_from_mitres(&[e1, e2, e3], 0xCAFE_C0DE);
        // 2 actionable; 1 skipped.
        assert_eq!(s.len(), 2);
        // All actionable MITRE probes
        // are hostile.
        for p in s.iter() {
            assert_eq!(p.hostility, Hostility::Hostile);
        }
    }

    #[test]
    fn probe_set_from_mitres_empty_input() {
        let s = probe_set_from_mitres(&[], 0xDEAD_BEEF);
        assert!(s.is_empty());
    }
}
