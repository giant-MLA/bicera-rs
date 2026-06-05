//! Seed genomes used to bootstrap the pathogen's base population.

use bicera_core::genome::{Genome, Lineage};
use bicera_core::id::{Generation, GenomeId};
use bicera_core::ir::Trait;

/// A named kind of seed.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SeedKind {
    /// A pure stealer.
    Stealer,
    /// A pure ransomware.
    Ransomware,
    /// A trojan.
    Trojan,
    /// A worm.
    Worm,
    /// A no-op filler used to seed the population with variety.
    NoopFiller,
    /// A purely evasive / stealthy payload that doesn't do anything.
    EvasiveFiller,
}

impl SeedKind {
    /// The traits for this kind, in canonical order.
    pub fn traits(&self) -> Vec<Trait> {
        match self {
            SeedKind::Stealer => vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::HashArtifact { algo: bicera_core::ir::HashAlgo::Blake3, salt: Some(1) },
                Trait::Exfiltrate { destination: "remote".into(), compress: true },
            ],
            SeedKind::Ransomware => vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::Encrypt { key_deriv: "rsa-aes".into() },
            ],
            SeedKind::Trojan => vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: false },
                Trait::Persist { location: "service:foo".into() },
            ],
            SeedKind::Worm => vec![
                Trait::ScanFile { path_pattern: "*".into(), recursive: true },
                Trait::LateralMove { target: "peer-0".into() },
                Trait::PrivilegeEscalate { technique: "uac_bypass".into() },
            ],
            SeedKind::NoopFiller => vec![Trait::Noop, Trait::Noop, Trait::Noop],
            SeedKind::EvasiveFiller => vec![
                Trait::AntiAnalysis { trick: bicera_core::ir::AntiAnalysisTrick::Timing },
                Trait::AntiAnalysis { trick: bicera_core::ir::AntiAnalysisTrick::Debugger },
                Trait::AntiAnalysis { trick: bicera_core::ir::AntiAnalysisTrick::SandboxArtefact },
            ],
        }
    }
}

/// A bundle of a [`SeedKind`] and the genome it produces.
#[derive(Clone, Debug)]
pub struct PathogenSeed {
    /// The kind.
    pub kind: SeedKind,
    /// The genome.
    pub genome: Genome,
}

impl PathogenSeed {
    /// Build a seed.
    pub fn new(id: GenomeId, kind: SeedKind) -> Self {
        let traits = kind.traits();
        let label = format!("pathogen.seed.{kind:?}");
        let genome = Genome::new(id, traits, Generation(0), Lineage::seed(), label)
            .expect("seed kind always produces a non-empty genome");
        Self { kind, genome }
    }
}
