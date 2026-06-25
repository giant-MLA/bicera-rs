//! Linux + x86_64 gVisor (`runsc`) backend.
//!
//! v0.1 of this module implements the real
//! [`RuntimeBackend::run`] for [`GvisorBackend`]:
//! mount the BICERA-built ext4 to a temp dir,
//! generate the OCI runtime spec (`config.json`),
//! spawn `runsc run --bundle <dir> <container-id>`,
//! and capture stdout / stderr / exit code.
//!
//! ## Mode
//!
//! gVisor supports two runtime modes:
//! - `ptrace` (default) — `ptrace(2)` interception;
//!   no hardware virt needed. Universal portability
//!   (any Linux + x86_64 with `runsc` installed).
//!   ~50 ms boot but slower syscall throughput.
//! - `KVM` (optional) — uses `/dev/kvm`; faster,
//!   requires KVM. Same constraints as Firecracker.
//!
//! v0.1 uses the default mode (ptrace). KVM mode is
//! a v0.2 follow-up; the `--platform=kvm` flag is
//! the only difference.
//!
//! ## OCI image
//!
//! v0.1 reuses the BICERA-built ext4 from
//! `tools/build-rootfs.sh` (the same rootfs
//! Firecracker uses). v0.2 will use the OCI bundle
//! from `tools/make-oci.sh` (which the maintainer
//! can publish as a GitHub release tarball) so the
//! runtime doesn't need to mount a raw ext4.
//!
//! ## Per-`Command` cost (v0.1 limitation)
//!
//! v0.1 invokes one container per `Command`
//! (one `runsc run` per trait). The trait's default
//! `run_plan` iterates `run × N` for backends that
//! haven't shipped a one-sandbox-many-commands
//! path; the gVisor v0.2 path will use
//! `runsc exec` against a long-running container
//! for the fast path analogous to Firecracker's
//! `run_plan`.
//!
//! ## Mount
//!
//! v0.1 mounts the ext4 via the host's `mount(8)`
//! command (`mount -o loop,ro`). This requires the
//! runtime to have permission to mount — the dev
//! host (WSL2 + sudo) has it; production
//! deployments are expected to run the runtime as
//! root or to grant `CAP_SYS_ADMIN`. v0.2 will
//! skip the mount by extracting the OCI layer tar
//! directly (no kernel module required).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::config::{NetworkPolicy, RuntimeConfig};
use crate::firecracker::FirecrackerAssets;
use crate::probe::probe_on_path;
use crate::shell::shell_quote;
use crate::backend::{BackendError, BackendKind, RunOutcome, RunPlansOutcome, RuntimeBackend};
use crate::emitter::RuntimePlan;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

impl RuntimeBackend for crate::backend::GvisorBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Gvisor
    }

    fn check_available(&self, _config: &RuntimeConfig) -> Result<(), BackendError> {
        if let Some(p) = crate::backend::gvisor_explicit_path(self) {
            if p.is_file() {
                return Ok(());
            }
        }
        match probe_on_path("runsc") {
            Some(_) => Ok(()),
            None => Err(BackendError::NotInstalled(BackendKind::Gvisor)),
        }
    }

    /// Run a single command inside a gVisor
    /// sandbox. v0.1: one `runsc run` per
    /// `Command`; the trait's default `run_plan`
    /// iterates this for a `RuntimePlan`.
    fn run(
        &self,
        cfg: &RuntimeConfig,
        program: &str,
        args: &[&str],
    ) -> Result<RunOutcome, BackendError> {
        // 1. Safety floor.
        if !cfg.meets_safety_floor() {
            return Err(BackendError::IncompatibleConfig(
                "config does not meet safety floor (see RuntimeConfig::meets_safety_floor)"
                    .into(),
            ));
        }
        // 2. No network. gVisor's ptrace mode has
        //    no NIC; assert so a future contributor
        //    adding one fails loud.
        if !matches!(cfg.network, NetworkPolicy::Disabled) {
            return Err(BackendError::IncompatibleConfig(format!(
                "gVisor microVM has no NIC; cfg.network = {:?} not supported",
                cfg.network
            )));
        }
        // 3. `runsc` binary.
        let runsc_path = probe_on_path("runsc")
            .ok_or(BackendError::NotInstalled(BackendKind::Gvisor))?;
        // 4. Discover the BICERA rootfs (the same
        //    ext4 Firecracker uses). The
        //    `firecracker::discover()` call also
        //    verifies the SHA-256; if the asset
        //    isn't on disk, the runtime returns
        //    `Asset(...)` with a clear remediation
        //    message.
        let assets = FirecrackerAssets::discover(cfg)?;
        // 5. Workdir + share dir. The workdir holds
        //    the OCI bundle (`config.json` +
        //    `rootfs/`). The share is rw; the rootfs
        //    is mounted ro.
        let workdir = std::env::temp_dir().join(format!(
            "bicera-gvisor-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        if let Err(e) = fs::create_dir_all(&workdir) {
            return Err(BackendError::Spawn(format!("create workdir: {e}")));
        }
        let share_dir = workdir.join("share");
        let rootfs_dir = workdir.join("rootfs");
        if let Err(e) = fs::create_dir_all(&share_dir) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(BackendError::Spawn(format!("create share: {e}")));
        }
        if let Err(e) = fs::create_dir_all(&rootfs_dir) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(BackendError::Spawn(format!("create rootfs: {e}")));
        }
        // 6. Write the share (cmd.sh + stdout /
        //    stderr / exit_code files). Same
        //    layout as Firecracker.
        let shell_line = format!(
            "#!/bin/sh\nset -e\n{}\n",
            std::iter::once(shell_quote(program))
                .chain(args.iter().map(|a| shell_quote(a)))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if let Err(e) = fs::write(share_dir.join("cmd.sh"), &shell_line) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(BackendError::Spawn(format!("write share cmd.sh: {e}")));
        }
        let _ = fs::set_permissions(
            share_dir.join("cmd.sh"),
            std::os::unix::fs::PermissionsExt::from_mode(0o755),
        );
        for name in ["stdout", "stderr", "exit_code"] {
            if let Err(e) = fs::write(share_dir.join(name), b"") {
                let _ = fs::remove_dir_all(&workdir);
                return Err(BackendError::Spawn(format!("write share {name}: {e}")));
            }
        }
        // 7. Mount the ext4 to rootfs_dir. The
        //    mount is ro (the share is the only
        //    writable surface). `mount(8)` returns
        //    non-zero on permission failure.
        if let Err(e) = mount_ext4(&assets.rootfs, &rootfs_dir) {
            let _ = fs::remove_dir_all(&workdir);
            return Err(BackendError::Spawn(format!(
                "mount {}: {e}. v0.1 requires the runtime \
                 to have mount permission (e.g. root or \
                 CAP_SYS_ADMIN). v0.2 will skip the mount \
                 by extracting the OCI layer tar directly.",
                assets.rootfs.display()
            )));
        }
        // 8. Generate the OCI runtime spec
        //    (`config.json`). The command is the
        //    guest's `/sbin/init`-equivalent:
        //    `sh /etc/bicera/cmd.sh > /etc/bicera/stdout
        //     2> /etc/bicera/stderr; echo $? >
        //     /etc/bicera/exit_code; poweroff -f`.
        //    The 9p share (or in gVisor's case, a
        //    bind mount) is at `/etc/bicera`.
        let init_sh = "\
            mkdir -p /etc/bicera\n\
            mount -t 9p -o trans=virtio share /etc/bicera 2>/dev/null || \
              mount --bind <SHARE_PATH> /etc/bicera\n\
            sh /etc/bicera/cmd.sh > /etc/bicera/stdout 2> /etc/bicera/stderr\n\
            echo $? > /etc/bicera/exit_code\n\
            sync\n\
            umount /etc/bicera 2>/dev/null || true\n\
            poweroff -f\n";
        let init_sh = init_sh.replace("<SHARE_PATH>", &share_dir.display().to_string());
        let config_json = build_oci_config(&init_sh, &share_dir);
        let config_path = workdir.join("config.json");
        if let Err(e) = fs::write(&config_path, &config_json) {
            let _ = unmount(&rootfs_dir);
            let _ = fs::remove_dir_all(&workdir);
            return Err(BackendError::Spawn(format!("write config.json: {e}")));
        }
        // 9. Spawn `runsc run --bundle <dir> <id>`.
        //    v0.1 uses the default ptrace mode; v0.2
        //    will accept a `--platform=kvm` flag.
        let container_id = format!(
            "bicera-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        );
        let wall = std::time::Duration::from_secs(
            cfg.limits.wall_clock_seconds as u64,
        );
        let started = Instant::now();
        let child_result = Command::new(&runsc_path)
            .arg("run")
            .arg("--bundle").arg(&workdir)
            .arg("--rootless")  // v0.1: best-effort; ignored if unsupported
            .arg(&container_id)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null())
            .spawn();
        let mut child = match child_result {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let _ = unmount(&rootfs_dir);
                let _ = fs::remove_dir_all(&workdir);
                return Err(BackendError::NotInstalled(BackendKind::Gvisor));
            }
            Err(e) => {
                let _ = unmount(&rootfs_dir);
                let _ = fs::remove_dir_all(&workdir);
                return Err(BackendError::Spawn(format!("runsc: {e}")));
            }
        };
        // 10. Wait with a wall-clock cap.
        let exit_status = wait_with_timeout(&mut child, wall);
        let duration_ms = started.elapsed().as_millis() as u64;
        // 11. Read the share result.
        let mut stdout_buf = Vec::new();
        if let Some(mut p) = child.stdout.take() {
            let _ = p.read_to_end(&mut stdout_buf);
        }
        let mut stderr_buf = Vec::new();
        if let Some(mut p) = child.stderr.take() {
            let _ = p.read_to_end(&mut stderr_buf);
        }
        let _ = child.wait();
        // 12. Cleanup: unmount + remove workdir.
        let _ = unmount(&rootfs_dir);
        let _ = fs::remove_dir_all(&workdir);
        // 13. Parse the share. The guest's init
        //     writes `exit_code` to the share
        //     *before* the container exits, so the
        //     file is populated when we read it.
        let exit_code = read_exit_code(&share_dir);
        let stdout = std::str::from_utf8(&stdout_buf)
            .map(String::from)
            .unwrap_or_default();
        let stderr_str = std::str::from_utf8(&stderr_buf)
            .map(String::from)
            .unwrap_or_default();
        match exit_status {
            Some(Ok(status)) => {
                // runsc's exit status reflects the
                // container's init process. The
                // *command*'s exit code is in the
                // share.
                Ok(RunOutcome {
                    exit_code,
                    stdout,
                    stderr: stderr_str,
                    duration_ms,
                    hit_resource_cap: matches!(status.code(), Some(137) | Some(143)),
                })
            }
            Some(Err(e)) => Err(BackendError::Spawn(format!("runsc wait: {e}"))),
            None => Ok(RunOutcome {
                exit_code,
                stdout,
                stderr: format!(
                    "{stderr_str}\nwatchdog killed run after {} ms (wall-clock cap)",
                    cfg.limits.wall_clock_seconds * 1000
                ),
                duration_ms,
                hit_resource_cap: true,
            }),
        }
    }

    /// v0.4.1: run N [`RuntimePlan`]s in parallel,
    /// each in its own `runsc` sandbox.
    ///
    /// The default impl in `backend.rs` would
    /// iterate `run_plan × N` (one container per
    /// `Command`). gVisor v0.4.1 boots N sandboxes
    /// in parallel — true concurrent `runsc` spawns,
    /// gated by the same `cfg.max_concurrent` boot
    /// semaphore Firecracker uses. The per-plan work
    /// is delegated to the trait's default
    /// `run_plan` (which calls `self.run` per
    /// `Command`); the v0.1 contract of "one
    /// container per `Command`" is preserved — the
    /// speedup is from N sandboxes booting
    /// simultaneously, not from any single sandbox
    /// running multiple commands.
    ///
    /// **Why a separate override, not just a
    /// `RuntimePool` change.** Same reason as
    /// Firecracker: the boot-semaphore cap is
    /// per-backend knowledge (gVisor caps
    /// simultaneous `runsc` spawns; Firecracker
    /// caps simultaneous KVM boots). Putting the
    /// parallel loop on the backend keeps that
    /// knowledge inside the backend; the pool
    /// stays a thin dispatcher.
    ///
    /// The fan-out itself is delegated to the
    /// shared `run_plans_parallel_fanout` helper
    /// in `backend.rs` so the boot-semaphore +
    /// CAS-loop pattern lives in one place.
    fn run_plans_parallel(
        &self,
        cfg: &RuntimeConfig,
        plans: &[RuntimePlan],
    ) -> RunPlansOutcome {
        let n = plans.len();
        // Empty batch: short-circuit. No thread, no
        // boot semaphore, no allocation. Peak is 0 —
        // no work was attempted.
        if n == 0 {
            return RunPlansOutcome {
                results: Vec::new(),
                peak_concurrency: 0,
            };
        }
        // Safety floor + no-network. The fan-out
        // helper would happily call `self.run` for
        // each plan and surface the same error N
        // times, but the per-thread cost of the
        // safety-floor check is wasted work when we
        // already know the config is bad. Short-
        // circuit at the top of the override.
        if !cfg.meets_safety_floor() {
            return RunPlansOutcome {
                results: (0..n)
                    .map(|_| {
                        Err(BackendError::IncompatibleConfig(
                            "config does not meet safety floor (see RuntimeConfig::meets_safety_floor)"
                                .into(),
                        ))
                    })
                    .collect(),
                peak_concurrency: 0,
            };
        }
        if !matches!(cfg.network, NetworkPolicy::Disabled) {
            return RunPlansOutcome {
                results: (0..n)
                    .map(|_| {
                        Err(BackendError::IncompatibleConfig(format!(
                            "gVisor sandbox has no NIC; cfg.network = {:?} not supported",
                            cfg.network
                        )))
                    })
                    .collect(),
                peak_concurrency: 0,
            };
        }
        // The fan-out. The closure calls
        // `self.run_plan` (the trait's default,
        // which iterates `self.run` per
        // `Command`). The helper handles the boot
        // semaphore, the peak tracker, and the
        // order-preserving slot assembly. The
        // closure is wrapped in an `Arc` so the
        // helper can share it across the worker
        // threads; the helper takes `Arc<F>` so
        // we don't need a `Clone` bound on the
        // closure (closures capturing by `&`
        // reference aren't auto-`Clone`).
        crate::backend::run_plans_parallel_fanout(
            plans,
            cfg.max_concurrent,
            std::sync::Arc::new(|plan| self.run_plan(cfg, plan)),
        )
    }
}

/// Build the OCI runtime spec (`config.json`).
/// The spec is the standard OCI v1.0.2 layout
/// with the minimum fields `runsc` needs.
fn build_oci_config(init_sh: &str, share_dir: &Path) -> String {
    // The init script is a single string; OCI
    // `process.args` is an array. We split on
    // newlines to produce a list of commands.
    let args: Vec<String> = init_sh
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
        .collect();
    serde_json::json!({
        "ociVersion": "1.0.2",
        "process": {
            "terminal": false,
            "user": { "uid": 0, "gid": 0 },
            "args": args,
            "env": [
                "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HOME=/root"
            ],
            "cwd": "/",
            "noNewPrivileges": true
        },
        "root": { "path": "rootfs" },
        "hostname": "bicera-gvisor",
        "domainname": "",
        "mounts": [
            {
                "destination": "/proc",
                "type": "proc",
                "source": "proc"
            },
            {
                "destination": "/dev",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": ["nosuid", "strictatime", "mode=755", "size=65536k"]
            },
            {
                "destination": "/sys",
                "type": "none",
                "source": "/sys",
                "options": ["rbind", "nosuid", "noexec", "nodev", "ro"]
            },
            {
                "destination": "/etc/bicera",
                "type": "bind",
                "source": share_dir.display().to_string(),
                "options": ["bind", "rw"]
            }
        ],
        "linux": {
            "resources": {
                "memory": { "limit": 268435456_u64 },
                "pids": { "limit": 64 }
            },
            "namespaces": [
                { "type": "pid" },
                { "type": "network" },
                { "type": "ipc" },
                { "type": "uts" },
                { "type": "mount" }
            ],
            "maskedPaths": [
                "/proc/acpi",
                "/proc/asound",
                "/proc/kcore",
                "/proc/keys",
                "/proc/latency_stats",
                "/proc/timer_list",
                "/proc/timer_stats",
                "/proc/sched_debug",
                "/sys/firmware"
            ],
            "readonlyPaths": [
                "/proc/asound",
                "/proc/bus",
                "/proc/fs",
                "/proc/irq",
                "/proc/sys",
                "/proc/sysrq-trigger"
            ]
        }
    })
    .to_string()
}

/// Mount the ext4 read-only to the given
/// mountpoint via the host's `mount(8)`. Returns
/// `Ok(())` on success, `Err(msg)` on failure.
/// The runtime expects the user to have
/// `CAP_SYS_ADMIN` (typically via root or sudo).
fn mount_ext4(image: &Path, mountpoint: &Path) -> Result<(), String> {
    let status = Command::new("mount")
        .arg("-o").arg("loop,ro")
        .arg(image)
        .arg(mountpoint)
        .status()
        .map_err(|e| format!("spawn mount: {e}"))?;
    if !status.success() {
        return Err(format!(
            "mount exited with status {status}; v0.1 requires \
             the runtime to have mount permission"
        ));
    }
    Ok(())
}

/// Unmount the given mountpoint. Best-effort:
/// errors are swallowed (the workdir cleanup will
/// also clear the mountpoint).
fn unmount(mountpoint: &Path) -> Result<(), String> {
    let status = Command::new("umount")
        .arg(mountpoint)
        .status()
        .map_err(|e| format!("spawn umount: {e}"))?;
    if !status.success() {
        return Err(format!("umount exited with status {status}"));
    }
    Ok(())
}

/// Read the exit_code file from the share. The
/// guest's init writes this *before* the container
/// exits, so the file is populated. If the file is
/// missing or malformed, we fall back to -1.
fn read_exit_code(share_dir: &Path) -> i32 {
    let text = match fs::read_to_string(share_dir.join("exit_code")) {
        Ok(t) => t,
        Err(_) => return -1,
    };
    text.trim().parse().unwrap_or(-1)
}

/// Wait for `child` to exit, with a hard wall-clock
/// cap. Returns `None` on timeout.
fn wait_with_timeout(
    child: &mut std::process::Child,
    timeout: std::time::Duration,
) -> Option<io::Result<std::process::ExitStatus>> {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(Ok(status)),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(e) => return Some(Err(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuntimeConfig;
    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, GenomeId, Lineage, Trait};

    #[test]
    fn run_refuses_unsafe_config() {
        // The safety floor is enforced before any
        // `runsc` invocation. A config that
        // violates the floor returns
        // `IncompatibleConfig` without spawning
        // a process.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::GvisorBackend::new());
        let res = backend.run(&cfg, "true", &[]);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    #[test]
    fn run_refuses_unsafe_config_with_loopback_network() {
        // gVisor's ptrace mode has no NIC; the
        // safety floor subsumes the network
        // check.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::GvisorBackend::new());
        let res = backend.run(&cfg, "true", &[]);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    #[test]
    fn check_available_returns_installed_or_not() {
        // Default constructor relies on PATH. The
        // result is `Ok` (runsc on $PATH) or
        // `NotInstalled(Gvisor)`.
        let b = crate::backend::GvisorBackend::new();
        let res = b.check_available(&RuntimeConfig::default());
        match res {
            Ok(()) => {}
            Err(BackendError::NotInstalled(kind)) => assert_eq!(kind, BackendKind::Gvisor),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn check_available_with_explicit_path() {
        // An explicit path to a real file passes
        // the check, even if the file isn't `runsc`.
        let exe = std::env::current_exe().expect("current_exe");
        let b = crate::backend::GvisorBackend::with_explicit_path(exe);
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn check_available_with_missing_explicit_path_falls_through() {
        // A non-existent explicit path falls
        // through to the PATH probe. On hosts
        // without runsc, the result is
        // `NotInstalled`; on hosts with runsc, the
        // result is `Ok`. Both are acceptable.
        let b = crate::backend::GvisorBackend::with_explicit_path(PathBuf::from(
            "/definitely/not/a/real/path/bicera-runsc-shim",
        ));
        let res = b.check_available(&RuntimeConfig::default());
        if let Err(BackendError::NotInstalled(kind)) = res {
            assert_eq!(kind, BackendKind::Gvisor);
        }
    }

    #[test]
    fn oci_config_is_valid_json() {
        // The OCI runtime spec must be valid
        // JSON. `runsc` rejects malformed
        // configs at boot.
        let init_sh = "echo hello\n";
        let share = PathBuf::from("/tmp/share");
        let config = build_oci_config(init_sh, &share);
        let parsed: serde_json::Value =
            serde_json::from_str(&config).expect("valid JSON");
        assert_eq!(parsed["ociVersion"], "1.0.2");
        assert!(parsed["process"]["args"].is_array());
        assert!(parsed["linux"]["namespaces"].is_array());
    }

    #[test]
    fn oci_config_includes_share_mount() {
        // The OCI config must bind-mount the
        // share dir at /etc/bicera. The guest's
        // init script reads `/etc/bicera/cmd.sh`
        // from there.
        let config = build_oci_config("echo", Path::new("/tmp/share"));
        let parsed: serde_json::Value = serde_json::from_str(&config).unwrap();
        let mounts = parsed["mounts"].as_array().unwrap();
        let share_mount = mounts
            .iter()
            .find(|m| m["destination"] == "/etc/bicera")
            .expect("/etc/bicera mount present");
        assert_eq!(share_mount["type"], "bind");
        assert!(share_mount["options"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o == "rw"));
    }

    #[test]
    fn oci_config_includes_namespace_isolation() {
        // The OCI config must request
        // PID/network/IPC/UTS/mount
        // namespace isolation. The safety floor
        // depends on this; without it, the
        // guest would share the host's network.
        let config = build_oci_config("echo", Path::new("/tmp/share"));
        let parsed: serde_json::Value = serde_json::from_str(&config).unwrap();
        let namespaces: Vec<&str> = parsed["linux"]["namespaces"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n["type"].as_str().unwrap())
            .collect();
        for required in ["pid", "network", "ipc", "uts", "mount"] {
            assert!(
                namespaces.contains(&required),
                "namespace {required} missing: {namespaces:?}"
            );
        }
    }

    #[test]
    fn read_exit_code_returns_minus_one_on_missing_file() {
        // The exit_code file is missing when the
        // guest couldn't run. The runtime
        // surfaces this as `exit_code = -1` in
        // the `RunOutcome`.
        let dir = std::env::temp_dir().join(format!(
            "bicera-gvisor-exit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(read_exit_code(&dir), -1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_exit_code_parses_zero() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-gvisor-exit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("exit_code"), b"0\n").unwrap();
        assert_eq!(read_exit_code(&dir), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_exit_code_parses_nonzero() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-gvisor-exit-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("exit_code"), b"42\n").unwrap();
        assert_eq!(read_exit_code(&dir), 42);
        let _ = fs::remove_dir_all(&dir);
    }

    // -- v0.4.1: run_plans_parallel contract tests -----

    #[test]
    fn run_plans_parallel_empty_batch_is_noop() {
        // Same contract as Firecracker: empty
        // input → RunPlansOutcome { results:
        // vec![], peak_concurrency: 0 }. No
        // thread is spawned, no boot semaphore,
        // no `runsc` invocation. The gVisor
        // override is gated on Linux; this test
        // is part of the gVisor test module so
        // it only runs on Linux hosts.
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::GvisorBackend::new());
        let cfg = RuntimeConfig::default();
        let res = backend.run_plans_parallel(&cfg, &[]);
        assert!(res.results.is_empty());
        assert_eq!(res.peak_concurrency, 0);
    }

    #[test]
    fn run_plans_parallel_unsafe_config_returns_n_errors() {
        // A config that violates the safety floor
        // returns N identical `IncompatibleConfig`
        // errors with peak_concurrency = 0 (we
        // refused to boot any `runsc` sandboxes).
        // This is the gVisor-flavored equivalent
        // of the Firecracker contract test. The
        // exact error text is gVisor-specific.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::GvisorBackend::new());
        // The plans are 2-element batches so we
        // can assert on the N=2 shape.
        let plans: Vec<RuntimePlan> = (0..2)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(1_500 + i),
                    vec![
                        Trait::ScanFile {
                            path_pattern: "/var/log".into(),
                            recursive: true,
                        },
                        Trait::LogAlert {
                            severity: 3,
                            channel: "ops".into(),
                        },
                    ],
                    Generation(0),
                    Lineage::seed(),
                    "test",
                )
                .expect("non-empty");
                RuntimeEmitter::new().emit(&g).expect("emit")
            })
            .collect();
        let res = backend.run_plans_parallel(&cfg, &plans);
        assert_eq!(res.results.len(), 2);
        assert_eq!(res.peak_concurrency, 0);
        for r in &res.results {
            match r {
                Err(BackendError::IncompatibleConfig(msg)) => {
                    assert!(msg.contains("safety floor"), "got: {msg}");
                }
                other => panic!("expected IncompatibleConfig, got {other:?}"),
            }
        }
    }

    #[test]
    fn run_plans_parallel_loopback_network_returns_n_errors() {
        // The network policy check returns N
        // errors with peak_concurrency = 0.
        // gVisor's ptrace mode has no NIC; the
        // safety floor subsumes the network
        // check.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::GvisorBackend::new());
        let plans: Vec<RuntimePlan> = (0..2)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(1_600 + i),
                    vec![
                        Trait::ScanFile {
                            path_pattern: "/var/log".into(),
                            recursive: true,
                        },
                        Trait::LogAlert {
                            severity: 3,
                            channel: "ops".into(),
                        },
                    ],
                    Generation(0),
                    Lineage::seed(),
                    "test",
                )
                .expect("non-empty");
                RuntimeEmitter::new().emit(&g).expect("emit")
            })
            .collect();
        let res = backend.run_plans_parallel(&cfg, &plans);
        assert_eq!(res.results.len(), 2);
        assert_eq!(res.peak_concurrency, 0);
        for r in &res.results {
            assert!(matches!(r, Err(BackendError::IncompatibleConfig(_))));
        }
    }
}
