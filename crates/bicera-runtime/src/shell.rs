//! Trait → shell-command registry.
//!
//! Each [`Trait`] variant in `bicera-core` is mapped to a
//! [`Command`] — a small typed struct with `program`, `args`,
//! `env`, `safety_note`, and the originating `trait_index`.
//! The mapping is **defensive-only**: the registry refuses to
//! emit commands for any trait whose [`BehaviourTag`] is in
//! [`FORBIDDEN_FOR_RUN`].
//!
//! This is the v0 translation layer the runtime uses. The
//! semantic reference is
//! [`bicera_toolgen::templates::bash`](../../bicera-toolgen/src/templates/bash.rs)
//! — toolgen renders the *detection* side, this module renders
//! the *execution* side. The two are complementary: toolgen
//! emits a YARA rule that fires on a `NetworkBeacon`; the
//! runtime refuses to actually dial out.
//!
//! Phase 3.2+ will replace this hand-rolled registry with a
//! small Rust binary bundled into an OCI image, so the trait
//! list is mapped to shell commands *inside* the sandbox. The
//! public shape of this module is what that binary will
//! implement.

use bicera_core::ir::{BehaviourTag, HashAlgo, PackAlgo, Trait};
use indexmap::IndexSet;
use serde::{Deserialize, Serialize};

/// The list of behavioural tags the runtime **refuses to
/// execute**. Any [`Trait`] whose tag is in this list causes
/// the whole genome to be rejected by [`is_safe_to_run`].
///
/// This is a superset of the `toolgen` "forbidden for render"
/// list (`bicera-toolgen/src/classify.rs:35-46`). Toolgen
/// refuses only the seven "offensive" tags it doesn't render
/// as defensive artifacts; the runtime additionally refuses
/// `CommandAndControl` and `DefensiveEvasion` because the
/// runtime would *execute* them, not render them, and the
/// `SAFETY.md` floor forbids network egress and log
/// tampering.
pub const FORBIDDEN_FOR_RUN: &[BehaviourTag] = &[
    BehaviourTag::Exfiltration,
    BehaviourTag::Impact,
    BehaviourTag::Persistence,
    BehaviourTag::PrivilegeEscalation,
    BehaviourTag::LateralMovement,
    BehaviourTag::CommandAndControl,
    BehaviourTag::DefensiveEvasion,
];

/// A single shell command emitted by the registry.
///
/// The struct is intentionally minimal: `program` and `args`
/// describe what would be execve'd in the sandbox. `env` is
/// reserved for the v0.1+ OCI image path (the current backends
/// don't honour it). `safety_note` is a one-line human-readable
/// description that goes into the runtime manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Command {
    /// Executable to invoke, e.g. `"find"`, `"ss"`, `"logger"`.
    pub program: String,
    /// Arguments. All values are pre-quoted by the registry
    /// using [`shell_quote`], so the operator can pipe the
    /// manifest to `bash` and have it work.
    pub args: Vec<String>,
    /// Environment variables to set (reserved for v0.1+).
    pub env: Vec<(String, String)>,
    /// One-line human-readable safety description.
    pub safety_note: String,
    /// Position of the originating trait in the genome.
    pub trait_index: usize,
}

impl Command {
    /// Render to a single shell line. The line uses
    /// `program arg1 arg2 …` with each arg already
    /// single-quoted (see [`shell_quote`]). The result is
    /// suitable for writing to a `*.sh` script under a
    /// `#!/bin/sh` shebang.
    pub fn to_shell_line(&self) -> String {
        let mut out = shell_quote(&self.program);
        for a in &self.args {
            out.push(' ');
            out.push_str(&shell_quote(a));
        }
        out
    }
}

/// True iff no trait in `genome` carries a tag in
/// [`FORBIDDEN_FOR_RUN`]. The runtime refuses to emit a
/// [`crate::RuntimePlan`] for any genome that returns false.
pub fn is_safe_to_run(genome: &bicera_core::Genome) -> bool {
    !genome_has_refused_tag(genome)
}

/// Compute the set of refused tags present in `genome`. The
/// returned set may be empty. The set is deduplicated.
pub fn refused_tags(genome: &bicera_core::Genome) -> IndexSet<BehaviourTag> {
    let mut out: IndexSet<BehaviourTag> = IndexSet::new();
    for t in &genome.traits {
        let tag = t.tag();
        if FORBIDDEN_FOR_RUN.contains(&tag) {
            out.insert(tag);
        }
    }
    out
}

fn genome_has_refused_tag(genome: &bicera_core::Genome) -> bool {
    genome
        .traits
        .iter()
        .any(|t| FORBIDDEN_FOR_RUN.contains(&t.tag()))
}

/// Map a single [`Trait`] to a [`Command`]. Returns `None`
/// for any trait whose tag is in [`FORBIDDEN_FOR_RUN`]; this
/// is the per-trait gate. The genome-level
/// [`is_safe_to_run`] should be checked *before* calling
/// this function so a refused genome never yields a partial
/// plan.
pub fn shell_for_trait(t: &Trait, index: usize) -> Option<Command> {
    let tag = t.tag();
    if FORBIDDEN_FOR_RUN.contains(&tag) {
        return None;
    }
    Some(match t {
        Trait::ScanFile { path_pattern, recursive } => Command {
            program: "find".to_string(),
            args: if *recursive {
                vec![path_pattern.clone(), "-type".into(), "f".into(), "-print".into()]
            } else {
                vec!["-maxdepth".into(), "1".into(), path_pattern.clone(), "-type".into(), "f".into(), "-print".into()]
            },
            env: vec![],
            safety_note: "Read-only directory walk (ScanFile)".into(),
            trait_index: index,
        },
        Trait::HashArtifact { algo, .. } => {
            let program = match algo {
                HashAlgo::Sha256 => "sha256sum",
                HashAlgo::Blake3 => "b3sum",
                HashAlgo::Xx => "xxhsum",
            };
            Command {
                program: program.to_string(),
                // No file target in the trait — the operator
                // supplies it at runtime via env or by
                // editing the script. We emit a no-arg call so
                // the manifest remains self-describing.
                args: vec![],
                env: vec![("BICERA_HASH_TARGET".to_string(), "<set-by-operator>".to_string())],
                safety_note: format!("Read-only file hash ({:?})", algo),
                trait_index: index,
            }
        }
        Trait::InspectCfg { depth } => Command {
            program: "find".to_string(),
            args: vec!["/etc".into(), "-maxdepth".into(), depth.to_string()],
            env: vec![],
            safety_note: "Read-only /etc inspection (InspectCfg)".into(),
            trait_index: index,
        },
        Trait::QuarantineCandidate { strategy } => Command {
            // Quarantine is `High` severity in the threat model
            // (`SAFETY.md`); the runtime requires
            // `StoragePolicy::BindMount` to honour it. The
            // command below is guarded with a `BICERA_CONFIRM`
            // check; if the env var is unset, it logs a notice
            // and exits zero.
            program: "sh".to_string(),
            args: vec![
                "-c".to_string(),
                format!(
                    "[ \"$BICERA_CONFIRM\" = yes ] && mv --target-directory=/var/quarantine \"$BICERA_QUARANTINE_TARGET\" || echo 'quarantine skipped (set BICERA_CONFIRM=yes)'"
                ),
            ],
            env: vec![("BICERA_QUARANTINE_TARGET".to_string(), "<set-by-operator>".to_string())],
            safety_note: format!(
                "Quarantine ({:?}); requires StoragePolicy::BindMount and BICERA_CONFIRM=yes",
                strategy
            ),
            trait_index: index,
        },
        Trait::FilePack { algo } => {
            // The runtime only ever *decompresses* — the trait
            // is "pack" but the defensive use is to inspect
            // packed artefacts.
            let (program, flag) = match algo {
                PackAlgo::Deflate => ("gzip", "-d"),
                PackAlgo::Lz4 => ("lz4", "-d"),
                PackAlgo::Zstd => ("zstd", "-d"),
            };
            Command {
                program: program.to_string(),
                args: vec![flag.to_string()],
                env: vec![("BICERA_PACK_INPUT".to_string(), "<set-by-operator>".to_string())],
                safety_note: format!("Decompression ({:?})", algo),
                trait_index: index,
            }
        }
        Trait::LogAlert { severity, channel } => Command {
            program: "logger".to_string(),
            args: vec![
                "-p".to_string(),
                format!("alert.{channel}"),
                "-t".to_string(),
                "bicera".to_string(),
                "--".to_string(),
                format!("severity={severity}"),
            ],
            env: vec![],
            safety_note: format!("Structured alert (severity={severity}, channel={channel})"),
            trait_index: index,
        },
        Trait::Noop => Command {
            program: "true".to_string(),
            args: vec![],
            env: vec![],
            safety_note: "No-op".into(),
            trait_index: index,
        },
        // All remaining variants are refused at the gate
        // above. The exhaustive `match` here is for the
        // compiler; the `None` arm at the top filters them
        // out.
        Trait::NetworkBeacon { .. }
        | Trait::AntiAnalysis { .. }
        | Trait::Persist { .. }
        | Trait::Exfiltrate { .. }
        | Trait::PrivilegeEscalate { .. }
        | Trait::LateralMove { .. }
        | Trait::Encrypt { .. }
        | Trait::LogClear { .. } => unreachable!("refused at gate"),
    })
}

/// Single-quote a string for safe inclusion in a shell
/// command line. Single-quoted strings in POSIX shell cannot
/// contain a single quote; we use the standard
/// `'…'\''…'` escape. The output is itself single-quoted
/// *only* if it contains whitespace, glob metacharacters, or
/// shell metacharacters — bare alphanumeric strings are
/// emitted unquoted for readability.
pub fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/' | '=' | ':'))
    {
        s.to_string()
    } else {
        // POSIX single-quote escape: end the single-quoted
        // string, emit a literal single quote via
        // close-and-reopen, then resume.
        let escaped = s.replace('\'', "'\\''");
        format!("'{}'", escaped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bicera_core::ir::{AntiAnalysisTrick, QuarantineStrategy};
    use bicera_core::{Generation, Genome, GenomeId, Lineage};

    // --- helpers ----------------------------------------------------

    fn genome_with(traits: Vec<Trait>) -> Genome {
        Genome::new(
            GenomeId(1),
            traits,
            Generation(0),
            Lineage::seed(),
            "test.genome",
        )
        .expect("non-empty")
    }

    fn assert_program(cmd: &Option<Command>, expected: &str) {
        let c = cmd.as_ref().expect("expected Some(Command)");
        assert_eq!(c.program, expected, "wrong program: {:?}", c);
    }

    // --- gate tests -------------------------------------------------

    #[test]
    fn is_safe_to_run_accepts_clean_genome() {
        let g = genome_with(vec![
            Trait::ScanFile {
                path_pattern: "/var/log".into(),
                recursive: true,
            },
            Trait::LogAlert {
                severity: 5,
                channel: "ops".into(),
            },
        ]);
        assert!(is_safe_to_run(&g));
        assert!(refused_tags(&g).is_empty());
    }

    #[test]
    fn is_safe_to_run_rejects_persistence() {
        let g = genome_with(vec![Trait::Persist {
            location: "registry".into(),
        }]);
        assert!(!is_safe_to_run(&g));
        assert!(refused_tags(&g).contains(&BehaviourTag::Persistence));
    }

    #[test]
    fn is_safe_to_run_rejects_exfiltration() {
        let g = genome_with(vec![Trait::Exfiltrate {
            destination: "attacker.example".into(),
            compress: true,
        }]);
        assert!(!is_safe_to_run(&g));
        assert!(refused_tags(&g).contains(&BehaviourTag::Exfiltration));
    }

    #[test]
    fn is_safe_to_run_rejects_log_clear() {
        // LogClear is DefensiveEvasion — refused at runtime
        // (we wouldn't want the runtime clearing the audit
        // trail).
        let g = genome_with(vec![Trait::LogClear {
            target: "/var/log/auth.log".into(),
        }]);
        assert!(!is_safe_to_run(&g));
        assert!(refused_tags(&g).contains(&BehaviourTag::DefensiveEvasion));
    }

    #[test]
    fn is_safe_to_run_rejects_network_beacon() {
        let g = genome_with(vec![Trait::NetworkBeacon {
            freq: 5,
            target: "c2.example".into(),
        }]);
        assert!(!is_safe_to_run(&g));
        assert!(refused_tags(&g).contains(&BehaviourTag::CommandAndControl));
    }

    #[test]
    fn refused_tags_dedupes_repeated_tag() {
        // Two refused traits with the same tag → one entry in
        // the set.
        let g = genome_with(vec![
            Trait::Exfiltrate {
                destination: "a".into(),
                compress: false,
            },
            Trait::Exfiltrate {
                destination: "b".into(),
                compress: false,
            },
        ]);
        let tags = refused_tags(&g);
        assert_eq!(tags.len(), 1);
    }

    // --- per-trait mappings ----------------------------------------

    #[test]
    fn scan_file_non_recursive_uses_maxdepth_1() {
        let cmd = shell_for_trait(
            &Trait::ScanFile {
                path_pattern: "/var/log".into(),
                recursive: false,
            },
            0,
        );
        assert_program(&cmd, "find");
        let c = cmd.unwrap();
        assert!(c.args.iter().any(|a| a == "-maxdepth"));
        assert!(c.args.iter().any(|a| a == "1"));
        assert!(c.args.iter().any(|a| a == "-print"));
    }

    #[test]
    fn scan_file_recursive_omits_maxdepth() {
        let cmd = shell_for_trait(
            &Trait::ScanFile {
                path_pattern: "/var/log".into(),
                recursive: true,
            },
            0,
        )
        .unwrap();
        assert!(!cmd.args.iter().any(|a| a == "-maxdepth"));
        assert!(cmd.args.iter().any(|a| a == "-print"));
    }

    #[test]
    fn hash_artifact_picks_correct_program_per_algo() {
        for (algo, expected) in [
            (HashAlgo::Sha256, "sha256sum"),
            (HashAlgo::Blake3, "b3sum"),
            (HashAlgo::Xx, "xxhsum"),
        ] {
            let cmd = shell_for_trait(&Trait::HashArtifact { algo, salt: None }, 0);
            assert_program(&cmd, expected);
        }
    }

    #[test]
    fn inspect_cfg_uses_maxdepth() {
        let cmd = shell_for_trait(&Trait::InspectCfg { depth: 3 }, 0).unwrap();
        assert_eq!(cmd.program, "find");
        assert!(cmd.args.contains(&"/etc".to_string()));
        assert!(cmd.args.contains(&"-maxdepth".to_string()));
        assert!(cmd.args.contains(&"3".to_string()));
    }

    #[test]
    fn quarantine_candidate_guards_with_env_var() {
        let cmd = shell_for_trait(
            &Trait::QuarantineCandidate {
                strategy: QuarantineStrategy::Move,
            },
            0,
        )
        .unwrap();
        assert_eq!(cmd.program, "sh");
        assert!(cmd.args[0] == "-c");
        // The composed script must reference BICERA_CONFIRM.
        assert!(cmd.args[1].contains("BICERA_CONFIRM"));
    }

    #[test]
    fn file_pack_emits_decompression_per_algo() {
        for (algo, expected_program, expected_flag) in [
            (PackAlgo::Deflate, "gzip", "-d"),
            (PackAlgo::Lz4, "lz4", "-d"),
            (PackAlgo::Zstd, "zstd", "-d"),
        ] {
            let cmd = shell_for_trait(&Trait::FilePack { algo }, 0).unwrap();
            assert_eq!(cmd.program, expected_program);
            assert!(cmd.args.contains(&expected_flag.to_string()));
        }
    }

    #[test]
    fn log_alert_includes_channel_and_severity() {
        let cmd = shell_for_trait(
            &Trait::LogAlert {
                severity: 7,
                channel: "ops".into(),
            },
            0,
        )
        .unwrap();
        assert_eq!(cmd.program, "logger");
        assert!(cmd.args.iter().any(|a| a == "alert.ops"));
        assert!(cmd.args.iter().any(|a| a.contains("severity=7")));
    }

    #[test]
    fn noop_emits_true() {
        let cmd = shell_for_trait(&Trait::Noop, 0).unwrap();
        assert_eq!(cmd.program, "true");
        assert!(cmd.args.is_empty());
        assert_eq!(cmd.trait_index, 0);
    }

    #[test]
    fn refused_traits_return_none() {
        // Every trait in the "refused" set must return None so
        // a partial emit is impossible.
        assert!(shell_for_trait(
            &Trait::NetworkBeacon {
                freq: 1,
                target: "x".into()
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(
            &Trait::AntiAnalysis {
                trick: AntiAnalysisTrick::Timing
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(
            &Trait::Persist {
                location: "x".into()
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(
            &Trait::Exfiltrate {
                destination: "x".into(),
                compress: false
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(
            &Trait::PrivilegeEscalate {
                technique: "x".into()
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(&Trait::LateralMove { target: "x".into() }, 0).is_none());
        assert!(shell_for_trait(
            &Trait::Encrypt {
                key_deriv: "x".into()
            },
            0
        )
        .is_none());
        assert!(shell_for_trait(&Trait::LogClear { target: "x".into() }, 0).is_none());
    }

    #[test]
    fn trait_index_propagates() {
        let cmd = shell_for_trait(&Trait::Noop, 7).unwrap();
        assert_eq!(cmd.trait_index, 7);
    }

    #[test]
    fn to_shell_line_round_trips_for_bare_args() {
        let c = Command {
            program: "find".into(),
            args: vec!["/var/log".into(), "-type".into(), "f".into()],
            env: vec![],
            safety_note: "x".into(),
            trait_index: 0,
        };
        assert_eq!(c.to_shell_line(), "find /var/log -type f");
    }

    // --- shell_quote -----------------------------------------------

    #[test]
    fn shell_quote_passes_through_safe_strings() {
        assert_eq!(shell_quote("find"), "find");
        assert_eq!(shell_quote("/var/log"), "/var/log");
        assert_eq!(shell_quote("a-b_c.d"), "a-b_c.d");
    }

    #[test]
    fn shell_quote_handles_paths_with_spaces() {
        assert_eq!(shell_quote("/var/log/my app"), "'/var/log/my app'");
    }

    #[test]
    fn shell_quote_escapes_single_quotes() {
        // The classic: `don't` → `'don'\''t'`
        assert_eq!(shell_quote("don't"), "'don'\\''t'");
    }

    #[test]
    fn shell_quote_handles_empty_string() {
        // An empty string is never "safe" (it'd tokenise to
        // nothing), so it gets quoted.
        assert_eq!(shell_quote(""), "''");
    }
}
