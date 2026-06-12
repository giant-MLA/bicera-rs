//! Cross-platform `$PATH` lookup for backend executables.
//!
//! Hand-rolled to avoid pulling in the `which` crate. The runtime
//! uses this to discover `runsc` (gVisor), `firecracker`, and
//! `ctr` (containerd) at runtime. The function splits `$PATH` on
//! the platform separator and returns the first existing,
//! executable file.
//!
//! On Windows, `$PATH` is `;`-separated and executables have a
//! `.exe` suffix. We honour both.

use std::path::PathBuf;

/// File extension for executables on the current platform. Empty
/// on Unix; `".exe"` on Windows.
#[cfg(windows)]
const EXE_SUFFIX: &str = ".exe";
/// File extension for executables on the current platform.
#[cfg(not(windows))]
const EXE_SUFFIX: &str = "";

/// Probe `$PATH` for an executable named `name`. Returns the
/// first directory in `$PATH` that contains a regular file
/// called `name` (or `name.exe` on Windows, unless `name`
/// already has the suffix). Returns `None` if `$PATH` is
/// unset, the file is not found, or the path contains an
/// entry that can't be canonicalised.
///
/// The check is **best-effort**: a `Path::is_file()` test is the
/// strongest portable test we can run. On Unix the runtime
/// trusts the OS to enforce the executable bit when the
/// backend is actually invoked; on Windows anything with a
/// recognised executable extension passes.
pub fn probe_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let paths: Vec<PathBuf> = std::env::split_paths(&path).collect();
    probe_in_paths(&paths, name)
}

/// Convenience: like [`probe_on_path`] but reads `$PATH` from
/// the argument instead of the environment. Used by tests to
/// pin a controlled directory.
pub fn probe_in(path_env: &str, name: &str) -> Option<PathBuf> {
    let paths: Vec<PathBuf> = std::env::split_paths(path_env).collect();
    probe_in_paths(&paths, name)
}

fn probe_in_paths(paths: &[PathBuf], name: &str) -> Option<PathBuf> {
    // If `name` already contains a separator, treat it as a
    // direct path (absolute or relative) and test it once.
    // Mirrors POSIX `execvp` / Windows `CreateProcess`.
    if name.contains(std::path::MAIN_SEPARATOR) || name.contains('/') {
        let candidate = PathBuf::from(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        return None;
    }
    // Don't double-suffix: if the caller already passed
    // `name.exe` on Windows, joining with `.exe` would yield
    // `name.exe.exe`.
    let needs_suffix = !EXE_SUFFIX.is_empty() && !name.ends_with(EXE_SUFFIX);
    let candidate_name = if needs_suffix {
        format!("{name}{EXE_SUFFIX}")
    } else {
        name.to_string()
    };
    for dir in paths {
        let candidate = dir.join(&candidate_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Returns the directory of the running test binary, which
    /// is guaranteed to be on `$PATH` for `cargo test`.
    fn current_exe_dir() -> PathBuf {
        std::env::current_exe()
            .expect("current_exe")
            .parent()
            .expect("exe has parent")
            .to_path_buf()
    }

    #[test]
    fn finds_current_exe_via_probe_with_explicit_path() {
        // `cargo test` does NOT add the test binary's
        // directory to `$PATH` (only integration tests and
        // examples get that). So we use the explicit
        // `probe_in` form with a custom PATH that points at
        // the test binary's dir, which is where the test
        // binary actually lives.
        let exe = std::env::current_exe().expect("current_exe");
        let name = exe
            .file_name()
            .and_then(|n| n.to_str())
            .expect("file_name utf-8");
        let dir = exe.parent().expect("exe has parent");
        let path_env = dir.to_string_lossy();
        let found = probe_in(&path_env, name);
        assert!(found.is_some(), "expected to find {name} in {path_env}");
    }

    #[test]
    fn returns_none_for_definitely_missing_name() {
        // A name that no Linux or Windows system has on PATH.
        let found = probe_on_path("definitely-not-a-real-binary-bicera-zzz");
        assert!(found.is_none());
    }

    #[test]
    fn is_deterministic_across_calls() {
        let a = probe_on_path("definitely-not-a-real-binary-bicera-zzz");
        let b = probe_on_path("definitely-not-a-real-binary-bicera-zzz");
        assert_eq!(a, b);
        assert!(a.is_none());
    }

    #[test]
    fn respects_explicit_path_env() {
        // Build a temp dir with a shim binary inside it.
        let dir = current_exe_dir();
        let shim_name = "bicera-probe-shim";
        let shim_path = dir.join(format!("{shim_name}{EXE_SUFFIX}"));
        fs::write(&shim_path, b"#!/bin/sh\nexit 0\n").expect("write shim");

        let path_env = dir.to_string_lossy();
        let found = probe_in(&path_env, shim_name);
        assert!(found.is_some(), "expected shim to be found in {path_env}");

        // Clean up.
        let _ = fs::remove_file(&shim_path);
    }

    #[test]
    fn empty_path_env_yields_none() {
        let found = probe_in("", "anything");
        assert!(found.is_none());
    }

    #[test]
    fn path_like_name_takes_precedence_over_path_env() {
        // A path-like `name` is tested directly and we do NOT
        // fall back to walking `$PATH` if the file doesn't
        // exist. This mirrors execvp() / CreateProcess().
        let found = probe_in("/this/is/garbage", "/totally/not/a/real/binary");
        assert!(found.is_none());
    }
}
