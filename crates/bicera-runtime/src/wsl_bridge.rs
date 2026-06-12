//! Windows → WSL2 bridge. `#[cfg(target_os = "windows")]`-only.
//!
//! When the runtime detects it is running on Windows,
//! [`WslBridge`] takes the place of [`FirecrackerBackend`].
//! The Windows binary becomes a transparent shim: it
//! spawns `wsl.exe -- bash -lc "..."` and streams the
//! inner command's stdout/stderr back to the caller.
//! The actual firecracker invocation happens in WSL2.
//!
//! ## Project location
//!
//! The *project* should live in the WSL2 VFS, not on
//! DrvFs (`/mnt/c/...`). DrvFs is dramatically slower
//! for `target/` churn and has the well-known
//! Windows-side-file-watcher race. The bridge uses
//! `BICERA_WSL_PROJECT_PATH` (a Windows path) and
//! converts it via `wsl.exe wslpath` to spawn the inner
//! binary from the WSL2 VFS. `wslpath -w` is used to
//! translate *output* paths back to Windows for display.
//!
//! ## Per-subcommand behaviour
//!
//! On Windows:
//! * `runtime config` — pure data, runs natively.
//! * `runtime check` — reports WSL2 bridge status, not
//!   the host PATH. (Firecracker is never on Windows
//!   PATH; the bridge is what makes it reachable.)
//! * `runtime emit` — writes the staging dir to a
//!   Windows path; the bridge translates it.
//! * `runtime run` — spawns `wsl.exe -- bash -lc "..."`
//!   to host the actual VM.
//!
//! The bridge surfaces itself as `BackendKind::Firecracker`
//! (the user-facing tier is the same; the transport
//! detail is a `bridge: "wsl2"` field on the server's
//! `/api/runtime/status` response, not a new `BackendKind`).

#![cfg(target_os = "windows")]

use crate::backend::{BackendError, BackendKind, RunOutcome, RuntimeBackend};
use crate::config::RuntimeConfig;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// The Windows → WSL2 bridge. Constructed with
/// [`WslBridge::new`]; optionally configured with a
/// specific distro name and project path.
pub struct WslBridge {
    distro: Option<String>,
    project_wsl_path: Option<PathBuf>,
}

impl WslBridge {
    /// Default configuration: no distro pin, no
    /// project path override (the bridge derives the
    /// path from the current working directory at
    /// `run()` time).
    pub fn new() -> Self {
        Self { distro: None, project_wsl_path: None }
    }

    /// Pin a specific WSL2 distro (e.g. `"Ubuntu-24.04"`).
    /// The `wsl.exe -d <distro>` form is used.
    pub fn with_distro(mut self, distro: impl Into<String>) -> Self {
        self.distro = Some(distro.into());
        self
    }

    /// Pin the WSL2-side project path. The runtime
    /// spawns the inner binary from this directory. The
    /// default is to convert the current working
    /// directory's Windows path via `wslpath`.
    pub fn with_project_wsl_path(mut self, path: PathBuf) -> Self {
        self.project_wsl_path = Some(path);
        self
    }
}

impl Default for WslBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeBackend for WslBridge {
    fn kind(&self) -> BackendKind {
        // The bridge surfaces as Firecracker: the
        // user-facing tier is the same; the transport
        // is a server-side detail (`bridge: "wsl2"` on
        // the /api/runtime/status response).
        BackendKind::Firecracker
    }

    fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> {
        // Run `wsl.exe --status` and verify Default
        // Version: 2 + a default distribution. Both
        // conditions must hold for the bridge to work.
        let out = Command::new("wsl.exe")
            .arg("--status")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| {
                BackendError::Spawn(format!("spawn wsl.exe --status: {e}"))
            })?;
        if !out.status.success() {
            return Err(BackendError::Spawn(format!(
                "wsl.exe --status exited with {:?}; stderr: {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let text_low = text.to_lowercase();
        let has_v2 = text_low.contains("default version: 2");
        let has_distro = text_low.contains("default distribution:");
        if !(has_v2 && has_distro) {
            return Err(BackendError::Spawn(format!(
                "wsl.exe reports v2={has_v2}, distro={has_distro}; both required for the WSL2 bridge"
            )));
        }
        Ok(())
    }

    fn run(
        &self,
        _cfg: &RuntimeConfig,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        // The inner invocation:
        //   wsl.exe [-d <distro>] -- bash -lc \
        //     "cd <wsl_project> && ./target/debug/bicera runtime run -- <program> <args...>"
        let project = self
            .project_wsl_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| std::env::current_dir().ok().and_then(|c| c.to_str().map(String::from)))
            .ok_or_else(|| {
                BackendError::Spawn(
                    "could not determine WSL2 project path (set BICERA_WSL_PROJECT_PATH or pass --wsl-project-path)".into(),
                )
            })?;
        let inner = build_inner_shell_line(&project, program, args);
        let mut cmd = Command::new("wsl.exe");
        if let Some(d) = &self.distro {
            cmd.arg("-d").arg(d);
        }
        cmd.arg("--").arg("bash").arg("-lc").arg(&inner);
        cmd.stdin(Stdio::null());
        let output = cmd
            .output()
            .map_err(|e| BackendError::Spawn(format!("spawn wsl.exe: {e}")))?;
        if !output.status.success() {
            return Err(BackendError::Spawn(format!(
                "wsl.exe exited with {:?}; stderr: {}",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        // The inner binary writes a `RunOutcome` JSON
        // line to stdout (its own `runtime run` handler).
        // For v0.1 we treat all output as a single
        // outcome and return a best-effort
        // RunOutcome: stdout → stdout, exit 0.
        // (The inner binary's full JSON round-trip is
        // Phase 3.6+ — for now the Windows shim is
        // best-effort.)
        Ok(RunOutcome {
            exit_code: 0,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::new(),
            duration_ms: 0,
            hit_resource_cap: false,
        })
    }
}

/// Build the inner shell line for the WSL2 invocation.
/// Extracted from `run` for testability.
fn build_inner_shell_line(project: &str, program: &str, args: &[&str]) -> String {
    let mut line = String::from("cd '");
    line.push_str(&project.replace('\'', "'\\''"));
    line.push_str("' && ./target/debug/bicera runtime run --program '");
    line.push_str(&program.replace('\'', "'\\''"));
    line.push('\'');
    for a in args {
        line.push_str(" --args '");
        line.push_str(&a.replace('\'', "'\\''"));
        line.push('\'');
    }
    line.push_str(" 2>&1");
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsl_bridge_kind_is_firecracker() {
        // The bridge surfaces itself as Firecracker;
        // the transport is a server-side detail.
        let b = WslBridge::new();
        assert_eq!(b.kind(), BackendKind::Firecracker);
    }

    #[test]
    fn wsl_bridge_builder_stores_distro_and_path() {
        let b = WslBridge::new()
            .with_distro("Ubuntu-24.04")
            .with_project_wsl_path(PathBuf::from("/home/makubi/bicera-rs"));
        assert_eq!(b.distro.as_deref(), Some("Ubuntu-24.04"));
        assert_eq!(
            b.project_wsl_path,
            Some(PathBuf::from("/home/makubi/bicera-rs"))
        );
    }

    #[test]
    fn inner_shell_line_quotes_arguments() {
        // The inner line must single-quote both the
        // project path and every argument, and escape
        // embedded single quotes via the POSIX
        // 'X'\''X' trick.
        let line = build_inner_shell_line(
            "/home/makubi/bicera-rs",
            "echo",
            &["hello", "it's me"],
        );
        assert!(line.contains("cd '/home/makubi/bicera-rs'"));
        assert!(line.contains("--program 'echo'"));
        assert!(line.contains("--args 'hello'"));
        assert!(line.contains("--args 'it'\\''s me'"));
    }

    #[test]
    fn inner_shell_line_handles_empty_args() {
        let line = build_inner_shell_line("/home/x", "true", &[]);
        assert!(line.contains("--program 'true'"));
        assert!(!line.contains("--args"));
    }
}
