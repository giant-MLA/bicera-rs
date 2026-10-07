//! Real-CVE-derived seed material for the defender's GA
//! (Phase 4 of `docs/next-phase-roadmap.md`).
//!
//! The defender's `step()` builds its per-round seeds
//! from three sources:
//!
//! * **Seed A** — the keep-only subset of the pathogen
//!   under analysis.
//! * **Seed B** — the `StripHarmful` repair's output.
//! * **Seed C** — the social-influence store's most
//!   successful prior tool.
//!
//! Phase 4 adds a **Seed D** — real CVE / CISA KEV
//! entries translated to BICERA trait fingerprints.
//! These come from the [`bicera_cve_feeds`] crate's
//! hand-curated top-table (10 entries in v0.1, 200 in
//! v0.2) plus the parser-derived entries from NVD / KEV
//! refreshes.
//!
//! The CVE seed is *defensive-leaning* by intent. Each
//! `CveEntry` is an offensive attack pattern; the
//! defender's job is to *neutralise* it. The seed
//! genome is therefore the same trait fingerprint,
//! but the defender's `DefenderPolicy` weights will
//! score it as a high-utility tool when the traits are
//! re-purposed (e.g. `ScanFile` over `/var/log` plus a
//! `LogAlert` becomes a log-monitoring tool rather than
//! a discovery tool).
//!
//! ## Integration
//!
//! `seed_from_cve` is a thin wrapper around
//! [`CveEntry::to_genome`]. The function exists in this
//! crate (rather than the `cve-feeds` crate) so the
//! defender can decide on a label prefix and any
//! post-processing (e.g. tag-only filters). v0.1 takes
//! the entry verbatim; v0.2 may apply a "rebalance to
//! defensive archetypes" pass.

use bicera_core::genome::Genome;
use bicera_core::id::GenomeId;
use bicera_cve_feeds::CveEntry;
use bicera_cve_feeds::MitreEntry;

/// Build a `Genome` from a `CveEntry`'s trait
/// fingerprint. The label embeds the CVE id so debug
/// logs and the memory graph's lineage stay
/// traceable.
///
/// Returns `Err` if the trait bag is empty *and* the
/// label can't be constructed (currently
/// unreachable — the label is always non-empty). The
/// upstream `to_genome` returns
/// `FingerprintError::InvalidGenome` on a malformed
/// bag, which we propagate.
pub fn seed_from_cve(
    entry: &CveEntry,
    id: GenomeId,
) -> Result<Genome, bicera_datasets::fingerprint::FingerprintError> {
    let label = format!("cve.{}", entry.cve_id);
    entry.to_genome(id).map(|mut g| {
        // The upstream `to_genome` uses a generic
        // "CVE-id (Source)" label; rewrite it to
        // the simpler `cve.<id>` form that the
        // rest of the defender pipeline expects
        // (the social-influence seed uses
        // `immune.social_influence`, the stripped
        // seed uses `immune.keep_stripped`, etc.).
        g.label = label;
        g
    })
}

/// Build a `Vec<Genome>` from a slice of `CveEntry`s.
/// Entries with empty trait bags (the maintainer
/// couldn't classify them) are skipped — there's no
/// point seeding a GA with zero traits.
///
/// The `id_base` is the first `GenomeId`; subsequent
/// entries get `id_base + 1`, `id_base + 2`, etc.
/// The caller is responsible for picking an
/// `id_base` that doesn't collide with the
/// defender's own seed ids.
pub fn seeds_from_cves(
    entries: &[CveEntry],
    id_base: GenomeId,
) -> Vec<Genome> {
    let mut out = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        if e.trait_bag.is_empty() {
            continue;
        }
        let id = GenomeId(id_base.0.wrapping_add(i as u64));
        if let Ok(g) = seed_from_cve(e, id) {
            out.push(g);
        }
    }
    out
}

/// Chapter 6: build a `Genome` from a
/// `MitreEntry`'s trait fingerprint. The
/// label is `mitre.<technique_id>` so the
/// seed population is traceable back to the
/// upstream MITRE bundle. v0.1 of
/// `seed_from_mitre` is a thin wrapper
/// around `MitreEntry::to_genome`; the
/// defender's `step()` integrates MITRE
/// seeds alongside CVE seeds (the
/// `seed_population` helper in
/// `agent.rs` calls both).
pub fn seed_from_mitre(
    entry: &MitreEntry,
    id: GenomeId,
) -> Result<Genome, bicera_datasets::fingerprint::FingerprintError> {
    let label = format!("mitre.{}", entry.technique_id);
    entry.to_genome(id).map(|mut g| {
        // The upstream `to_genome` uses a
        // "Txxxx [tactic]" label; rewrite
        // it to the simpler
        // `mitre.<id>` form.
        g.label = label;
        g
    })
}

/// Chapter 6: build a `Vec<Genome>` from a
/// slice of `MitreEntry`s. Entries with
/// empty trait bags (no keyword match
/// in the description) are skipped.
/// `id_base` is the first `GenomeId`;
/// subsequent entries get `id_base + i`.
pub fn seeds_from_mitres(
    entries: &[MitreEntry],
    id_base: GenomeId,
) -> Vec<Genome> {
    let mut out = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        if e.trait_bag.is_empty() {
            continue;
        }
        let id = GenomeId(id_base.0.wrapping_add(i as u64));
        if let Ok(g) = seed_from_mitre(e, id) {
            out.push(g);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_cve_feeds::{keyword_mapping, CveSource};
    use bicera_datasets::fingerprint::TraitBag;

    fn eternalblue_entry() -> CveEntry {
        let mut e = CveEntry {
            cve_id: "CVE-2017-0144".into(),
            title: "EternalBlue".into(),
            description: "SMBv1 allows remote attackers to execute arbitrary code.".into(),
            cvss_v3: 8.1,
            source: CveSource::Kev,
            reference: None,
            trait_bag: TraitBag::new(),
            actively_exploited: true,
        };
        e.trait_bag = keyword_mapping(&e.description);
        e
    }

    #[test]
    fn seed_from_cve_uses_cve_label() {
        let e = eternalblue_entry();
        let g = seed_from_cve(&e, GenomeId(100)).expect("non-empty");
        assert!(g.label.starts_with("cve."));
        assert!(g.label.contains("CVE-2017-0144"));
    }

    #[test]
    fn seed_from_cve_preserves_traits() {
        let e = eternalblue_entry();
        let g = seed_from_cve(&e, GenomeId(101)).expect("non-empty");
        assert!(!g.traits.is_empty());
    }

    #[test]
    fn seeds_from_cves_skips_empty_bags() {
        let mut e1 = eternalblue_entry();
        e1.trait_bag = TraitBag::new(); // simulate an unclassifiable entry
        let e2 = eternalblue_entry();
        let out = seeds_from_cves(&[e1, e2], GenomeId(200));
        // The empty-bag entry is skipped.
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn seeds_from_cves_distinct_ids() {
        let e1 = eternalblue_entry();
        let e2 = eternalblue_entry();
        let out = seeds_from_cves(&[e1, e2], GenomeId(300));
        // Two distinct ids.
        assert_ne!(out[0].id, out[1].id);
    }

    #[test]
    fn seeds_from_cves_empty_input_returns_empty() {
        let out = seeds_from_cves(&[], GenomeId(400));
        assert!(out.is_empty());
    }

    // ---- Chapter 6: MITRE-derived seeds ----

    fn mitre_entry(technique_id: &str, description: &str) -> MitreEntry {
        let mut e = MitreEntry {
            technique_id: technique_id.into(),
            name: technique_id.into(),
            tactics: vec!["impact".into()],
            primary_tactic: "impact".into(),
            description: description.into(),
            trait_bag: TraitBag::new(),
            stix_id: format!("ap--{technique_id}"),
        };
        // Apply the keyword mapping the
        // production code would apply
        // during the STIX parse.
        e.trait_bag = keyword_mapping(&e.description);
        e
    }

    #[test]
    fn seed_from_mitre_uses_mitre_label() {
        let e = mitre_entry(
            "T1486",
            "encrypts files; ransomware impact",
        );
        let g = seed_from_mitre(&e, GenomeId(500)).expect("non-empty");
        assert!(g.label.starts_with("mitre."));
        assert!(g.label.contains("T1486"));
    }

    #[test]
    fn seed_from_mitre_preserves_traits() {
        let e = mitre_entry(
            "T1486",
            "encrypts files; ransomware impact",
        );
        let g = seed_from_mitre(&e, GenomeId(501)).expect("non-empty");
        assert!(!g.traits.is_empty());
    }

    #[test]
    fn seeds_from_mitres_skips_empty_bags() {
        let e1 = mitre_entry("T1486", "encrypts files; ransomware");
        // A technique with no keyword
        // match — the description is too
        // generic for the keyword mapper.
        let mut e2 = mitre_entry("T9999", "obscure technique");
        e2.trait_bag = TraitBag::new();
        let out = seeds_from_mitres(&[e1, e2], GenomeId(600));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn seeds_from_mitres_distinct_ids() {
        // Use two techniques that the
        // production keyword mapper
        // actually classifies.
        let e1 = mitre_entry("T1486", "encrypts files; ransomware");
        let e2 = mitre_entry("T1485", "data destruction; encrypts storage");
        let out = seeds_from_mitres(&[e1, e2], GenomeId(700));
        assert_eq!(out.len(), 2, "both entries should be actionable");
        assert_ne!(out[0].id, out[1].id);
    }

    #[test]
    fn seeds_from_mitres_empty_input_returns_empty() {
        let out = seeds_from_mitres(&[], GenomeId(800));
        assert!(out.is_empty());
    }
}
