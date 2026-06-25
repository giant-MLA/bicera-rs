//! Linux-only containerd (`ctr`) backend.
//!
//! v0.1 of this module implements the real
//! [`RuntimeBackend::run`] for [`ContainerdBackend`]:
//! spawn a `ctr run --rm` subprocess that runs a
//! single shell command inside an Alpine-based
//! container, capture stdout / stderr / exit code,
//! and return a [`RunOutcome`].
//!
//! ## Per-`Command` cost (v0.1 limitation)
//!
//! v0.1 invokes one container per `Command`
//! (`ctr run --rm`). The trait's default `run_plan`
//! iterates `run × N` for backends that haven't
//! shipped a one-sandbox-many-commands path; the
//! containerd v0.2 path will use the CRI gRPC API
//! (`RunPodSandbox` + `CreateContainer` + `StartContainer`
//! + `ExecSync`) for a one-sandbox-many-commands
//! fast path analogous to Firecracker's `run_plan`.
//!
//! ## Image
//!
//! v0.1 pulls `docker.io/library/alpine:3.19` from
//! Docker Hub at run time. The maintainer-side
//! `tools/make-oci.sh` packs the BICERA-built ext4
//! into an OCI bundle for air-gapped dev hosts; the
//! runtime's `cfg.containerd_image` config (v0.2)
//! will let operators pin the image.
//!
//! ## Asset-free design
//!
//! The containerd backend has no kernel / rootfs
//! to verify (containerd's snapshotter manages the
//! rootfs). The safety floor is enforced on the
//! host side (network + storage policy).
//!
//! ## Trait-cost honesty (v0.1 limitation)
//!
//! v0.1 invokes one container per `Command`. Boot
//! is ~50 ms; per-`RuntimePlan` execution is v0.2
//! work (the CRI gRPC fast path is shared with
//! gVisor / Phase 3.7).

#![cfg(target_os = "linux")]

use crate::config::{NetworkPolicy, RuntimeConfig};
use crate::probe::probe_on_path;
use crate::shell::shell_quote;
use crate::backend::{BackendError, BackendKind, RunOutcome, RunPlansOutcome, RuntimeBackend};
use crate::emitter::RuntimePlan;
use std::io::{self, Read};
use std::process::{Command, Stdio};
use std::time::Instant;

/// The default OCI image the runtime pulls at
/// run time. v0.1: a vanilla Alpine 3.19 from
/// Docker Hub. v0.2 will let operators override
/// via `RuntimeConfig::containerd_image`.
pub const DEFAULT_IMAGE: &str = "docker.io/library/alpine:3.19";

/// The containerd namespace the runtime uses.
/// Isolates BICERA's containers from anything
/// else on the host (the user might be running
/// other workloads via `ctr`).
pub const DEFAULT_NAMESPACE: &str = "bicera";

/// Default timeout for the `ctr` subprocess
/// (matches the Firecracker wall-clock cap).
pub const DEFAULT_CTR_TIMEOUT: u32 = 30;

impl RuntimeBackend for crate::backend::ContainerdBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Containerd
    }

    fn check_available(&self, _config: &RuntimeConfig) -> Result<(), BackendError> {
        // The struct's `explicit_path` is private
        // (it's a probe-only knob for tests); we
        // access it via the crate-internal helper
        // in `backend.rs`. On Linux, the `ctr`
        // binary is on `$PATH` for the active dev
        // host (the WSL2 dev host has it via the
        // standard `containerd` install). On hosts
        // without `ctr`, the probe returns `None`
        // and we surface `NotInstalled`.
        if let Some(p) = crate::backend::containerd_explicit_path(self) {
            if p.is_file() {
                return Ok(());
            }
        }
        match probe_on_path("ctr") {
            Some(_) => Ok(()),
            None => Err(BackendError::NotInstalled(BackendKind::Containerd)),
        }
    }

    /// `run` is Linux-gated (containerd is a Linux
    /// userspace tool). On Windows, the active
    /// backend is `WslBridge`; the `ContainerdBackend`
    /// `run` impl only fires on Linux.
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
        // 2. No network. containerd + seccomp + AppArmor
        //    enforce the network policy; the runtime
        //    asserts so a future contributor adding a
        //    NIC-backed containerd plugin fails loud.
        if !matches!(cfg.network, NetworkPolicy::Disabled) {
            return Err(BackendError::IncompatibleConfig(format!(
                "containerd backend has no NIC; cfg.network = {:?} not supported",
                cfg.network
            )));
        }
        // 3. `ctr` binary.
        let ctr_path = probe_on_path("ctr")
            .ok_or(BackendError::NotInstalled(BackendKind::Containerd))?;
        // 4. Build the shell command. The container's
        //    default `Cmd` is `["/bin/sh"]`, so `ctr run
        //    --rm <image> <id> sh -c '<cmd>'` works for
        //    any program the trait registry emits.
        let mut shell_line = shell_quote(program);
        for a in args {
            shell_line.push(' ');
            shell_line.push_str(&shell_quote(a));
        }
        // 5. Container id (unique per call). The
        //    `--rm` flag tells ctr to remove the
        //    container when the command exits.
        let container_id = format!(
            "bicera-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        );
        // 6. Wall-clock cap.
        let wall = std::time::Duration::from_secs(
            cfg.limits.wall_clock_seconds as u64,
        );
        // 7. Spawn `ctr run --rm`. We pass the
        //    namespace + snapshotter explicitly so
        //    concurrent invocations don't collide.
        let started = Instant::now();
        let child_result = Command::new(&ctr_path)
            .arg("-n").arg(DEFAULT_NAMESPACE)
            .arg("run")
            .arg("--rm")
            .arg("--snapshotter").arg("overlayfs")
            .arg(DEFAULT_IMAGE)
            .arg(&container_id)
            .arg("sh").arg("-c").arg(&shell_line)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .stdin(Stdio::null())
            .spawn();
        let mut child = match child_result {
            Ok(c) => c,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(BackendError::NotInstalled(BackendKind::Containerd));
            }
            Err(e) => {
                return Err(BackendError::Spawn(format!("ctr: {e}")));
            }
        };
        // 8. Wait with a wall-clock cap. ctr doesn't
        //    expose a `--timeout` flag in v0.1, so we
        //    poll `try_wait` from the host.
        let exit_status = wait_with_timeout(&mut child, wall);
        let duration_ms = started.elapsed().as_millis() as u64;
        // 9. Capture stdout / stderr. The Command's
        //    `wait` consumes the child; `output` would
        //    do the same but we used `spawn` so we
        //    could enforce the timeout. Reading from
        //    the pipe after the child has exited is
        //    a no-op (the OS has closed the pipe);
        //    we read any buffered bytes.
        let mut stdout_buf = Vec::new();
        if let Some(mut p) = child.stdout.take() {
            let _ = p.read_to_end(&mut stdout_buf);
        }
        let mut stderr_buf = Vec::new();
        if let Some(mut p) = child.stderr.take() {
            let _ = p.read_to_end(&mut stderr_buf);
        }
        let stdout = String::from_utf8_lossy(&stdout_buf).into_owned();
        let stderr = String::from_utf8_lossy(&mut stderr_buf).into_owned();
        let _ = child.wait();
        // 10. Classify the result.
        match exit_status {
            Some(Ok(status)) => Ok(RunOutcome {
                exit_code: status.code().unwrap_or(-1),
                stdout,
                stderr,
                duration_ms,
                hit_resource_cap: false,
            }),
            Some(Err(e)) => Err(BackendError::Spawn(format!("ctr wait: {e}"))),
            None => {
                // Wall-clock cap hit. The container is
                // orphaned (we used `--rm`, but the
                // process is still alive inside ctr).
                // Best-effort: kill ctr (which kills
                // the container task). The next
                // invocation will see a stale container
                // and `ctr` will error — the operator
                // can `ctr -n bicera containers rm`
                // manually.
                let stderr = format!(
                    "{stderr}\nwatchdog killed run after {} ms (wall-clock cap)",
                    cfg.limits.wall_clock_seconds * 1000
                );
                Ok(RunOutcome {
                    exit_code: -1,
                    stdout,
                    stderr,
                    duration_ms,
                    hit_resource_cap: true,
                })
            }
        }
    }

    /// v0.4.1: run N [`RuntimePlan`]s in parallel,
    /// each in its own `ctr run --rm` container.
    ///
    /// The default impl in `backend.rs` would
    /// iterate `run_plan × N` (one container per
    /// `Command`). containerd v0.4.1 boots N
    /// containers in parallel — true concurrent
    /// `ctr` spawns, gated by the same
    /// `cfg.max_concurrent` boot semaphore
    /// Firecracker uses. The per-plan work is
    /// delegated to the trait's default `run_plan`
    /// (which calls `self.run` per `Command`); the
    /// v0.1 contract of "one container per
    /// `Command`" is preserved — the speedup is
    /// from N containers booting simultaneously,
    /// not from any single container running
    /// multiple commands.
    ///
    /// **Why a separate override, not just a
    /// `RuntimePool` change.** Same reason as
    /// Firecracker / gVisor: the boot-semaphore
    /// cap is per-backend knowledge (containerd
    /// caps simultaneous `ctr run --rm` spawns).
    /// Putting the parallel loop on the backend
    /// keeps that knowledge inside the backend;
    /// the pool stays a thin dispatcher.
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
        // Empty batch: short-circuit. No thread,
        // no boot semaphore, no allocation. Peak
        // is 0 — no work was attempted.
        if n == 0 {
            return RunPlansOutcome {
                results: Vec::new(),
                peak_concurrency: 0,
            };
        }
        // Safety floor + no-network. The fan-out
        // helper would happily call `self.run`
        // for each plan and surface the same
        // error N times, but the per-thread cost
        // of the safety-floor check is wasted
        // work when we already know the config
        // is bad. Short-circuit at the top of
        // the override.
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
                            "containerd backend has no NIC; cfg.network = {:?} not supported",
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

/// Wait for `child` to exit, with a hard wall-clock
/// cap. Returns `None` on timeout. Polls every 50 ms.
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
    use crate::config::{NetworkPolicy, RuntimeConfig};
    use crate::backend::ContainerdBackend;
    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, GenomeId, Lineage, Trait};
    use std::path::PathBuf;

    #[test]
    fn default_image_is_alpine() {
        // The v0.1 default is a public Alpine image.
        // v0.2 will let operators override via
        // `RuntimeConfig::containerd_image`.
        assert!(DEFAULT_IMAGE.starts_with("docker.io/"));
        assert!(DEFAULT_IMAGE.contains("alpine"));
    }

    #[test]
    fn default_namespace_is_bicera() {
        // The runtime uses a dedicated namespace to
        // avoid colliding with other workloads on
        // the host. `bicera` is the canonical name.
        assert_eq!(DEFAULT_NAMESPACE, "bicera");
    }

    #[test]
    fn run_refuses_unsafe_config() {
        // The safety floor is enforced before any
        // `ctr` invocation. A config that violates
        // the floor returns `IncompatibleConfig`
        // without spawning a process.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(ContainerdBackend::new());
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
        // The containerd backend has no NIC; the
        // safety floor subsumes the network check.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(ContainerdBackend::new());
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
        // Same shape as the v0.1 backend tests in
        // `backend.rs`. The default constructor
        // relies on PATH; we don't know whether the
        // host has `ctr`, so the result is either
        // `Ok` or `NotInstalled(Containerd)`.
        let b = ContainerdBackend::new();
        let res = b.check_available(&RuntimeConfig::default());
        match res {
            Ok(()) => {}
            Err(BackendError::NotInstalled(kind)) => assert_eq!(kind, BackendKind::Containerd),
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn check_available_with_explicit_path() {
        // An explicit path to a real file passes
        // the check, even if the file isn't `ctr`.
        let exe = std::env::current_exe().expect("current_exe");
        let b = ContainerdBackend::with_explicit_path(exe);
        assert!(b.check_available(&RuntimeConfig::default()).is_ok());
    }

    #[test]
    fn check_available_with_missing_explicit_path_falls_through() {
        // A non-existent explicit path falls through
        // to the PATH probe. On hosts without ctr,
        // the result is `NotInstalled`; on hosts
        // with ctr, the result is `Ok`. Both are
        // acceptable.
        let b = ContainerdBackend::with_explicit_path(PathBuf::from(
            "/definitely/not/a/real/path/bicera-ctr-shim",
        ));
        let res = b.check_available(&RuntimeConfig::default());
        if let Err(BackendError::NotInstalled(kind)) = res {
            assert_eq!(kind, BackendKind::Containerd);
        }
    }

    // -- v0.4.1: run_plans_parallel contract tests -----

    #[test]
    fn run_plans_parallel_empty_batch_is_noop() {
        // Same contract as Firecracker / gVisor:
        // empty input → RunPlansOutcome {
        // results: vec![], peak_concurrency: 0 }.
        // No thread is spawned, no boot
        // semaphore, no `ctr` invocation. The
        // containerd override is gated on Linux;
        // this test is part of the containerd
        // test module so it only runs on Linux
        // hosts.
        let backend: Box<dyn RuntimeBackend> =
            Box::new(ContainerdBackend::new());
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
        // refused to spawn any `ctr` containers).
        // The exact error text is
        // containerd-specific.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(ContainerdBackend::new());
        let plans: Vec<RuntimePlan> = (0..2)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(1_700 + i),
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
        // errors with peak_concurrency = 0. The
        // containerd backend has no NIC; the
        // safety floor subsumes the network
        // check.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(ContainerdBackend::new());
        let plans: Vec<RuntimePlan> = (0..2)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(1_800 + i),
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
