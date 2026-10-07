//! Linux-only Firecracker (`runsc`) backend.
//!
//! v0.1 of this module implements the real
//! [`RuntimeBackend::run`] for [`FirecrackerBackend`]:
//! boot a microVM, run a single `Command` inside it, capture
//! stdout/stderr/exit_code, and append a JSON audit log
//! line. The trait signature is unchanged
//! (`run(&self, &RuntimeConfig, &str, &[&str])`).
//!
//! ## Asset packaging
//!
//! The kernel + rootfs are *not* downloaded by this crate.
//! The runtime expects them at a path that
//! [`FirecrackerAssets::discover`] resolves (env var
//! `BICERA_FIRECRACKER_ASSETS` first, then the user cache
//! dir `$XDG_CACHE_HOME/bicera/firecracker-assets/`, then
//! `./firecracker-assets/` relative to the binary). Use
//! `tools/fetch-assets.sh` to populate the cache dir. This
//! mirrors how `rustup` and `uv` handle their toolchain /
//! wheel assets: an out-of-band fetcher, a content-
//! addressed cache, no in-runtime `curl`.
//!
//! ## Per-`RuntimePlan` execution (Phase 3.6)
//!
//! [`RuntimeBackend::run_plan`] is implemented in this
//! module: one microVM boot, N commands, N per-Command
//! `RunAuditEntry` writes (with `genome_id` populated
//! from the plan). The guest's `/sbin/init` (built by
//! `tools/build-rootfs.sh`) loops on a `next` sentinel
//! file: the host writes the next `cmd.sh` and re-touches
//! `next` between commands; the guest runs `cmd.sh`,
//! writes `done`, and loops until the host stops setting
//! `next`. The wall-clock cap from `cfg.limits` applies
//! to each command. The per-`Command` `run` path is
//! preserved for callers that only have a single
//! (program, args) and don't want to build a
//! `RuntimePlan` first.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::config::{NetworkPolicy, RuntimeConfig};
use crate::emitter::RuntimePlan;
use crate::probe::probe_on_path;
use crate::shell::shell_quote;
use crate::backend::{
    BackendError, BackendKind, ReusableBackend, RunOutcome, RunPlansOutcome, RuntimeBackend,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// -- Constants ----------------------------------------------------------

/// 9p share tag. Must match the kernel cmdline + the
/// guest's `mount -t 9p <tag> /etc/bicera`. Hard-coded so
/// the wire framing is testable without booting a VM.
pub const SHARE_TAG: &str = "share";

/// Default kernel cmdline. Includes the 9p virtio
/// transport (so the guest can `mount -t 9p`), a serial
/// console on ttyS0 (the Firecracker default), and a
/// soft-reboot mode (so `poweroff -f` actually powers
/// off rather than hanging at "reboot: System halted").
pub const DEFAULT_KERNEL_CMDLINE: &str =
    "console=ttyS0 reboot=t panic=-1 9pnet.virtio=1 BICERA_GUEST=1";

/// Filename of the kernel image inside the assets dir.
pub const KERNEL_FILENAME: &str = "vmlinux-5.10.220";
/// Filename of the rootfs image inside the assets dir.
pub const ROOTFS_FILENAME: &str = "bicera-rootfs-3.19-x86_64.ext4";
/// Filename of the SHA-256 manifest inside the assets
/// dir. The manifest is a JSON document mapping
/// filename → hex SHA-256.
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Filename of the share script the guest executes.
pub const CMD_SCRIPT_NAME: &str = "cmd.sh";
/// Filename of the captured stdout.
pub const STDOUT_FILE_NAME: &str = "stdout";
/// Filename of the captured stderr.
pub const STDERR_FILE_NAME: &str = "stderr";
/// Filename of the captured exit code (one byte: ASCII
/// digit + newline).
pub const EXIT_CODE_FILE_NAME: &str = "exit_code";
/// Filename of the host→guest "next command" sentinel
/// (Phase 3.6+). The guest's init loops while this file
/// exists; the host creates it for each command in the
/// plan and removes it after the last command.
pub const NEXT_FILE_NAME: &str = "next";
/// Filename of the guest→host "command done" sentinel.
/// The guest touches this file after each command's
/// `sync`; the host polls for it.
pub const DONE_FILE_NAME: &str = "done";

/// Default poll interval when waiting for the guest to
/// signal `done`. 20 ms matches the v0.1 wall-clock poll.
pub const DONE_POLL: Duration = Duration::from_millis(20);

/// Default timeout for waiting on the API socket to
/// appear after `firecracker` is spawned.
pub const API_SOCKET_WAIT: Duration = Duration::from_secs(5);
/// Poll interval for `wait_for_socket`.
pub const API_SOCKET_POLL: Duration = Duration::from_millis(10);

// -- Asset discovery ---------------------------------------------------

/// Paths to the downloaded kernel + rootfs and their
/// SHA-256 pins.
#[derive(Clone, Debug)]
pub struct FirecrackerAssets {
    /// Resolved path to the kernel image.
    pub kernel: PathBuf,
    /// Resolved path to the rootfs image.
    pub rootfs: PathBuf,
    /// SHA-256 of the kernel image, hex-encoded.
    pub kernel_sha256: String,
    /// SHA-256 of the rootfs image, hex-encoded.
    pub rootfs_sha256: String,
}

impl FirecrackerAssets {
    /// The default assets dir is
    /// `$XDG_CACHE_HOME/bicera/firecracker-assets/` (with
    /// `~/.cache/bicera/firecracker-assets/` as the
    /// fallback). Honors `cfg.assets_dir` if set.
    pub fn default_dir() -> PathBuf {
        let base = dirs::cache_dir().unwrap_or_else(|| PathBuf::from("."));
        base.join("bicera").join("firecracker-assets")
    }

    /// Search for assets in: `cfg.assets_dir`, the
    /// `BICERA_FIRECRACKER_ASSETS` env var, the default
    /// cache dir, and `./firecracker-assets/` relative
    /// to the current executable. Returns `None` with
    /// a human-readable hint on miss.
    pub fn discover(cfg: &RuntimeConfig) -> Result<Self, BackendError> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(d) = &cfg.assets_dir {
            candidates.push(d.clone());
        }
        if let Ok(d) = std::env::var("BICERA_FIRECRACKER_ASSETS") {
            candidates.push(PathBuf::from(d));
        }
        candidates.push(Self::default_dir());
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                candidates.push(parent.join("firecracker-assets"));
            }
        }

        for dir in &candidates {
            if let Some(assets) = Self::try_dir(dir) {
                return Ok(assets);
            }
        }

        // Miss. Surface every path the user could populate.
        let tried = candidates
            .iter()
            .map(|p| format!("  - {}", p.display()))
            .collect::<Vec<_>>()
            .join("\n");
        Err(BackendError::Asset(format!(
            "firecracker assets not found. Populate one of:\n{}\n\
             Then write a manifest.json with the kernel/rootfs SHA-256s, e.g.:\n  \
             {{\"vmlinux-5.10.220\": \"<sha256>\", \"bicera-rootfs-3.19-x86_64.ext4\": \"<sha256>\"}}\n\
             (See crates/bicera-runtime/tools/build-rootfs.sh for the canonical maintainer-side rootfs prep.)",
            tried
        )))
    }

    fn try_dir(dir: &Path) -> Option<Self> {
        let kernel = dir.join(KERNEL_FILENAME);
        let rootfs = dir.join(ROOTFS_FILENAME);
        let manifest_path = dir.join(MANIFEST_FILENAME);
        if !kernel.is_file() || !rootfs.is_file() || !manifest_path.is_file() {
            return None;
        }
        let manifest_text = fs::read_to_string(&manifest_path).ok()?;
        let manifest: Manifest = serde_json::from_str(&manifest_text).ok()?;
        let kernel_sha256 = manifest
            .0
            .get(KERNEL_FILENAME)?
            .clone();
        let rootfs_sha256 = manifest
            .0
            .get(ROOTFS_FILENAME)?
            .clone();
        // Verify hashes.
        if let Err(e) = verify_sha256(&kernel, &kernel_sha256) {
            tracing::warn!(file = %kernel.display(), error = %e, "kernel hash mismatch");
            return None;
        }
        if let Err(e) = verify_sha256(&rootfs, &rootfs_sha256) {
            tracing::warn!(file = %rootfs.display(), error = %e, "rootfs hash mismatch");
            return None;
        }
        Some(Self { kernel, rootfs, kernel_sha256, rootfs_sha256 })
    }
}

/// `manifest.json` shape: `{ "filename": "sha256-hex" }`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Manifest(std::collections::BTreeMap<String, String>);

fn verify_sha256(path: &Path, expected_hex: &str) -> std::io::Result<()> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex_lower(&hasher.finalize());
    if actual != expected_hex.to_lowercase() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "sha256 mismatch: expected {}, got {}",
                expected_hex, actual
            ),
        ));
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

// -- VM spec -----------------------------------------------------------

/// The Firecracker API config we PUT to the API socket.
/// Fields are an explicit subset of the Firecracker
/// schema — we only set what we need.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VmSpec {
    /// vCPU count for the microVM.
    pub vcpu_count: u8,
    /// Guest RAM in MiB.
    pub mem_size_mib: u32,
    /// Ask the kernel to track dirty pages so the guest's
    /// writes stay observable.
    pub track_dirty_pages: bool,
    /// Kernel image + boot args.
    pub kernel: BootSource,
    /// Root block device.
    pub rootfs: Drive,
    /// The 9p share used for host↔guest IPC.
    pub share: Fs,
}

/// Firecracker `boot-source`: the kernel image and its
/// command line.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BootSource {
    /// Host path to the kernel image (e.g. `vmlinux`).
    pub kernel_image_path: PathBuf,
    /// Kernel command line.
    pub boot_args: String,
    /// Optional initrd image.
    pub initrd_path: Option<PathBuf>,
}

/// Firecracker `drive`: a block device backed by a host file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Drive {
    /// Device id reported to the guest.
    pub drive_id: String,
    /// Host path backing the device.
    pub path_on_host: PathBuf,
    /// Whether the guest boots from this device.
    pub is_root_device: bool,
    /// Mount the device read-only.
    pub is_read_only: bool,
}

/// Firecracker `fs`: a virtio-9p share of a host directory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fs {
    /// Share id (the guest mounts by this tag).
    pub fs_id: String,
    /// Host directory to share.
    pub path: PathBuf,
    /// Export the share read-only.
    pub readonly: bool,
}

impl VmSpec {
    /// Construct a spec from the assets + a share dir.
    pub fn from_assets(
        assets: &FirecrackerAssets,
        share_dir: &Path,
        mem_size_mib: u32,
    ) -> Self {
        Self {
            vcpu_count: 1,
            mem_size_mib,
            track_dirty_pages: false,
            kernel: BootSource {
                kernel_image_path: assets.kernel.clone(),
                boot_args: DEFAULT_KERNEL_CMDLINE.to_string(),
                initrd_path: None,
            },
            rootfs: Drive {
                drive_id: "rootfs".to_string(),
                path_on_host: assets.rootfs.clone(),
                is_root_device: true,
                is_read_only: true,
            },
            share: Fs {
                fs_id: SHARE_TAG.to_string(),
                path: share_dir.to_path_buf(),
                readonly: false,
            },
        }
    }
}

// -- Wire protocol ----------------------------------------------------

/// Errors raised by the HTTP/1.1 PUT helper.
#[derive(Debug, thiserror::Error)]
pub enum WireError {
    /// I/O error talking to the API socket.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// The server answered with a non-2xx status.
    #[error("server returned {0}: {1}")]
    Status(u16, String),
    /// The HTTP response could not be framed.
    #[error("framing: {0}")]
    Framing(String),
}

impl From<WireError> for BackendError {
    fn from(e: WireError) -> Self {
        BackendError::ApiSocket(e.to_string())
    }
}

/// Connect to the API socket with a 5s timeout.
fn connect_api(sock: &Path) -> Result<UnixStream, WireError> {
    let deadline = Instant::now() + API_SOCKET_WAIT;
    loop {
        match UnixStream::connect(sock) {
            Ok(s) => return Ok(s),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if Instant::now() >= deadline {
                    return Err(WireError::Io(e));
                }
                std::thread::sleep(API_SOCKET_POLL);
            }
            Err(e) => return Err(WireError::Io(e)),
        }
    }
}

/// Write `PUT <path> HTTP/1.1` + headers + body to the
/// socket, then read the response status line and
/// headers. The body is empty (Firecracker returns
/// `204 No Content` on success). The caller decides
/// whether the status code is acceptable.
pub fn put_json<T: Serialize>(sock: &Path, path: &str, body: &T) -> Result<(), WireError> {
    let body_bytes = serde_json::to_vec(body)
        .map_err(|e| WireError::Framing(format!("serialise body: {e}")))?;
    let mut stream = connect_api(sock)?;
    write_put(&mut stream, path, &body_bytes)?;
    let status = read_status(&mut stream)?;
    if !(200..300).contains(&status) {
        return Err(WireError::Status(status, format!("PUT {path}")));
    }
    Ok(())
}

fn write_put(stream: &mut UnixStream, path: &str, body: &[u8]) -> std::io::Result<()> {
    write!(
        stream,
        "PUT {path} HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    )?;
    stream.write_all(body)
}

fn read_status(stream: &mut UnixStream) -> Result<u16, WireError> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 256];
    // Read until we see "\r\n\r\n" (end of headers).
    // Tolerate a `BrokenPipe` on a subsequent read: by
    // the time we get here, the server has either
    // already sent the full response (in which case
    // the body is in `buf` and we can parse it) or
    // closed the stream before the kernel could flush
    // (in which case we report a framing error).
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => {
                if let Some(idx) = find_double_crlf(&buf) {
                    return parse_status(&buf[..idx]);
                }
                return Err(WireError::Framing("server closed before headers".into()));
            }
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::BrokenPipe
                    || e.kind() == std::io::ErrorKind::ConnectionAborted =>
            {
                // The server closed mid-write. We may
                // have everything we need; otherwise
                // surface a framing error.
                if let Some(idx) = find_double_crlf(&buf) {
                    return parse_status(&buf[..idx]);
                }
                return Err(WireError::Framing(format!(
                    "server closed mid-response (got {} bytes, no CRLF CRLF)",
                    buf.len()
                )));
            }
            Err(e) => return Err(WireError::Io(e)),
        }
        if let Some(idx) = find_double_crlf(&buf) {
            return parse_status(&buf[..idx]);
        }
        if buf.len() > 16 * 1024 {
            return Err(WireError::Framing(
                "headers exceeded 16 KiB without CRLF CRLF".into(),
            ));
        }
    }
}

fn parse_status(headers: &[u8]) -> Result<u16, WireError> {
    let headers = std::str::from_utf8(headers)
        .map_err(|e| WireError::Framing(format!("non-utf8 headers: {e}")))?;
    let status_line = headers.lines().next().ok_or_else(|| {
        WireError::Framing("empty response".into())
    })?;
    let mut parts = status_line.split_whitespace();
    let _http = parts.next();
    let code = parts
        .next()
        .ok_or_else(|| WireError::Framing("missing status code".into()))?
        .parse::<u16>()
        .map_err(|e| WireError::Framing(format!("bad status code: {e}")))?;
    Ok(code)
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

// -- Process / VM lifecycle -------------------------------------------

/// RAII guard. `Drop` kills the child + removes the
/// share dir so failed runs don't leak kernel fds or
/// temp files.
pub struct RunGuard {
    child: Option<Child>,
    share_dir: PathBuf,
}

impl RunGuard {
    fn new(child: Child, share_dir: PathBuf) -> Self {
        Self { child: Some(child), share_dir }
    }
    /// Disarm the guard: take ownership of the child
    /// and the share dir so the caller can manage them.
    /// After `disarm`, `Drop` is a no-op.
    fn disarm(mut self) -> (Child, PathBuf) {
        let child = self.child.take().expect("child present");
        let dir = self.share_dir.clone();
        // Prevent Drop from running by forgetting self.
        std::mem::forget(self);
        (child, dir)
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(&self.share_dir);
    }
}

/// Spawn the firecracker process. `api_sock` is the
/// Unix socket the API will listen on; `log_path` is
/// where firecracker writes its structured log. The
/// process's stdout/stderr are inherited (so the host
/// sees them in the console).
pub fn spawn_firecracker(
    firecracker_path: &Path,
    api_sock: &Path,
    log_path: &Path,
) -> Result<Child, BackendError> {
    if api_sock.exists() {
        let _ = fs::remove_file(api_sock);
    }
    Command::new(firecracker_path)
        .arg("--api-sock")
        .arg(api_sock)
        .arg("--log-path")
        .arg(log_path)
        .arg("--level")
        .arg("Info")
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| BackendError::Spawn(format!("{}: {e}", firecracker_path.display())))
}

/// Write `cmd.sh`, `stdout`, `stderr`, `exit_code` to
/// the share dir. `cmd.sh` has the shebang + `set -e`
/// + the shell-quoted program+args line.
pub fn write_cmd_share(share_dir: &Path, program: &str, args: &[&str]) -> std::io::Result<()> {
    fs::create_dir_all(share_dir)?;
    let mut line = String::from("#!/bin/sh\nset -e\n");
    line.push_str(&shell_quote(program));
    for a in args {
        line.push(' ');
        line.push_str(&shell_quote(a));
    }
    line.push('\n');
    fs::write(share_dir.join(CMD_SCRIPT_NAME), line)?;
    fs::set_permissions(
        share_dir.join(CMD_SCRIPT_NAME),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )?;
    // Pre-create the output files so the guest's
    // `> stdout 2> stderr` opens them rather than
    // creating files in the 9p share.
    fs::write(share_dir.join(STDOUT_FILE_NAME), b"")?;
    fs::write(share_dir.join(STDERR_FILE_NAME), b"")?;
    fs::write(share_dir.join(EXIT_CODE_FILE_NAME), b"")?;
    Ok(())
}

/// The guest's result for one command, read back from the
/// share directory.
#[derive(Clone, Debug, Default)]
pub struct ShareResult {
    /// Captured stdout.
    pub stdout: String,
    /// Captured stderr.
    pub stderr: String,
    /// Guest exit code (`-1` if the share was unreadable).
    pub exit_code: i32,
}

/// Read the `stdout` / `stderr` / `exit_code` files the
/// guest's init loop wrote into `share_dir`.
pub fn read_share_result(share_dir: &Path) -> std::io::Result<ShareResult> {
    let stdout = fs::read_to_string(share_dir.join(STDOUT_FILE_NAME))?;
    let stderr = fs::read_to_string(share_dir.join(STDERR_FILE_NAME))?;
    let exit_text = fs::read_to_string(share_dir.join(EXIT_CODE_FILE_NAME))?;
    let exit_code: i32 = exit_text
        .trim()
        .parse()
        .unwrap_or(-1);
    Ok(ShareResult { stdout, stderr, exit_code })
}

// -- Audit log ---------------------------------------------------------

/// A single audit-log entry, written to
/// `cfg.audit_log_dir/<timestamp>-<id>.json` after every
/// successful (and unsuccessful) `run()`. This is the
/// `SAFETY.md:82` "Mandatory audit log" property.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunAuditEntry {
    /// RFC-3339 timestamp of the run.
    pub ts: String,
    /// The genome the plan came from, if known.
    pub genome_id: Option<String>,
    /// The command's program.
    pub program: String,
    /// The command's arguments.
    pub args: Vec<String>,
    /// SHA-256 of the kernel image.
    pub kernel_sha256: String,
    /// SHA-256 of the rootfs image.
    pub rootfs_sha256: String,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Guest exit code.
    pub exit_code: i32,
    /// Whether the run hit a resource cap (memory,
    /// wall-clock, pids, fds).
    pub hit_resource_cap: bool,
    /// Captured stdout.
    pub stdout: String,
    /// Captured stderr (includes watchdog / panic notes).
    pub stderr: String,
    /// The `firecracker` child pid, when it was spawned.
    pub firecracker_pid: Option<u32>,
    /// Directory the kernel + rootfs were loaded from.
    pub assets_dir: PathBuf,
    /// Directory this entry was written to.
    pub audit_log_dir: PathBuf,
}

/// Append `entry` as a JSON file under `cfg.audit_log_dir`.
/// No-op when `cfg.audit_log` is false (the safety floor
/// requires it on by default). Best-effort: callers log a
/// warning on `Err`.
pub fn write_audit_entry(
    cfg: &RuntimeConfig,
    entry: &RunAuditEntry,
) -> Result<(), BackendError> {
    if !cfg.audit_log {
        return Ok(());
    }
    let dir = &cfg.audit_log_dir;
    fs::create_dir_all(dir)
        .map_err(|e| BackendError::AuditLog(format!("create {}: {e}", dir.display())))?;
    let safe_ts = entry
        .ts
        .replace(':', "-")
        .replace('.', "-");
    let id = entry
        .genome_id
        .clone()
        .unwrap_or_else(|| "no-id".to_string());
    let path = dir.join(format!("{safe_ts}-{id}.json"));
    let text = serde_json::to_string_pretty(entry)
        .map_err(|e| BackendError::AuditLog(format!("serialise: {e}")))?;
    fs::write(&path, text)
        .map_err(|e| BackendError::AuditLog(format!("write {}: {e}", path.display())))?;
    Ok(())
}

// -- VmSession (v0.5) ---------------------------------------------------

/// A long-lived Firecracker microVM. Created by
/// [`VmSession::prepare`] (called from
/// [`ReusableBackend::prepare`] on
/// `FirecrackerBackend`), consumed by
/// [`VmSession::shutdown`]. While alive, the VM runs
/// N commands across M `run_plan` calls without
/// rebooting — the v0.5 "amortised boot" path.
///
/// **Why a new type.** v0.4 / v0.4.1 boot a fresh
/// microVM per `run_plan` (concurrent boots). v0.5
/// reuses one VM across many `run_plan` calls
/// (amortised boots). The two are orthogonal: v0.4
/// gives concurrent boots of fresh microVMs, v0.5
/// gives amortised boots of a long-lived VM,
/// v0.4+v0.5 is the production deployment.
///
/// **Drop semantics.** `VmSession` has a `Drop` impl
/// that best-effort kills the child and removes the
/// workdir if `shutdown` was not called explicitly.
/// The explicit `shutdown` is the primary cleanup
/// path; the `Drop` is a safety net for panics and
/// early returns.
pub struct VmSession {
    /// The firecracker child process. Held alive
    /// across `run_command` calls; killed in
    /// `shutdown` or on per-command watchdog.
    child: Child,
    /// The workdir. Contains the share files (`next`,
    /// `done`, `cmd.sh`, `stdout`, `stderr`,
    /// `exit_code`) and the API socket. Removed in
    /// `shutdown`.
    workdir: PathBuf,
    /// The `done` sentinel path. Created by the
    /// guest's init loop after each command;
    /// polled by the host.
    done_path: PathBuf,
    /// The `next` sentinel path. The host touches
    /// this between commands to signal the guest.
    next_path: PathBuf,
    /// The firecracker pid. The audit log captures
    /// this; reused across plans (the same VM
    /// serves them all).
    pid: u32,
    /// The asset SHA-256s (for audit log entries).
    /// Reused across plans.
    kernel_sha256: String,
    rootfs_sha256: String,
    /// The assets_dir (for audit log entries).
    assets_dir: PathBuf,
}

impl VmSession {
    /// Boot a new VM. Called by `ReusableBackend::prepare`.
    /// The returned session is ready to accept
    /// `run_command` calls.
    ///
    /// The boot writes the firecracker config (machine
    /// + boot-source + rootfs drive + 9p share) to the
    /// API socket, then issues `InstanceStart`. The
    /// guest's init loop polls `/etc/bicera/next`; the
    /// first `run_command` is the "prime" that touches
    /// `next` and writes the first `cmd.sh`. The boot
    /// itself doesn't touch `next` (or `cmd.sh`) —
    /// the loop stays idle until the first
    /// `run_command`.
    pub fn prepare(
        cfg: &RuntimeConfig,
        fc_path: &Path,
        assets: &FirecrackerAssets,
    ) -> Result<Self, BackendError> {
        // 1. Workdir + paths.
        let workdir = std::env::temp_dir().join(format!(
            "bicera-fc-session-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        if let Err(e) = fs::create_dir_all(&workdir) {
            return Err(BackendError::Spawn(format!("create workdir: {e}")));
        }
        let api_sock = workdir.join("api.sock");
        let log_path = workdir.join("fc.log");
        let share_dir = workdir.clone();
        let done_path = share_dir.join(DONE_FILE_NAME);
        let next_path = share_dir.join(NEXT_FILE_NAME);
        let assets_dir = assets
            .kernel
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        // 2. Spawn firecracker. On any failure from
        //    here on, the workdir + child need to be
        //    cleaned up. Each `?` does it manually to
        //    match the existing per-Plan `run_plan`
        //    style.
        let mut child = match spawn_firecracker(fc_path, &api_sock, &log_path) {
            Ok(c) => c,
            Err(e) => {
                let _ = fs::remove_dir_all(&workdir);
                return Err(e);
            }
        };
        let pid = child.id();
        // 3. PUT configs. The wire helper returns
        //    `WireError`; `?` converts via `From`. On
        //    failure, kill the child + remove the
        //    workdir before propagating.
        let mem_size_mib = cfg.limits.memory_mb.max(256);
        let spec = VmSpec::from_assets(assets, &share_dir, mem_size_mib);
        if let Err(e) = put_json(&api_sock, "/machine-config", &spec) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_dir_all(&workdir);
            return Err(e.into());
        }
        let boot = serde_json::json!({
            "kernel_image_path": spec.kernel.kernel_image_path,
            "boot_args": spec.kernel.boot_args,
        });
        if let Err(e) = put_json(&api_sock, "/boot-source", &boot) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_dir_all(&workdir);
            return Err(e.into());
        }
        let rootfs = serde_json::json!({
            "drive_id": spec.rootfs.drive_id,
            "path_on_host": spec.rootfs.path_on_host,
            "is_root_device": spec.rootfs.is_root_device,
            "is_read_only": spec.rootfs.is_read_only,
        });
        if let Err(e) = put_json(&api_sock, "/drives/rootfs", &rootfs) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_dir_all(&workdir);
            return Err(e.into());
        }
        let share = serde_json::json!({
            "fs_id": spec.share.fs_id,
            "path": spec.share.path,
            "readonly": spec.share.readonly,
        });
        if let Err(e) = put_json(&api_sock, &format!("/fs/{}", spec.share.fs_id), &share) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_dir_all(&workdir);
            return Err(e.into());
        }
        // 4. InstanceStart. After this returns, the
        //    guest is booting. The guest's init loop
        //    will poll `next` (which we don't touch in
        //    `prepare`); the first `run_command` is
        //    the prime.
        let start = serde_json::json!({ "action_type": "InstanceStart" });
        if let Err(e) = put_json(&api_sock, "/actions", &start) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_dir_all(&workdir);
            return Err(e.into());
        }
        Ok(VmSession {
            child,
            workdir,
            done_path,
            next_path,
            pid,
            kernel_sha256: assets.kernel_sha256.clone(),
            rootfs_sha256: assets.rootfs_sha256.clone(),
            assets_dir,
        })
    }

    /// Run a single command on the live VM. The
    /// command's program + args are written to
    /// `cmd.sh`; the `next` sentinel is re-touched
    /// (or touched, on the first call after
    /// `prepare`); the guest's `done` is awaited;
    /// the result is read.
    ///
    /// The function is `&mut self` because the
    /// child is borrowed for `try_wait` and the
    /// audit entry needs a fresh timestamp. The
    /// caller (the `run_plan` override on
    /// `FirecrackerBackend`) writes the audit
    /// entry.
    pub fn run_command(
        &mut self,
        cfg: &RuntimeConfig,
        genome_id: Option<&str>,
        program: &str,
        args: &[&str],
    ) -> Result<RunCommandResult, BackendError> {
        // 1. Write `cmd.sh` + pre-create output files
        //    + touch `next`. The host writes
        //    `cmd.sh` first, then `next`; the guest
        //    only sees `next` after `cmd.sh` is on
        //    disk, so it can't run a stale script.
        if let Err(e) = write_cmd_share(&self.workdir, program, args) {
            return Err(BackendError::Spawn(format!("write share: {e}")));
        }
        // Remove any stale `done` from a prior
        // command. The host reads the result and
        // removes `done` so the next command starts
        // clean.
        let _ = fs::remove_file(&self.done_path);
        if let Err(e) = fs::write(&self.next_path, b"") {
            return Err(BackendError::Spawn(format!("write next: {e}")));
        }
        // 2. Wait for the guest to write `done` (or
        //    fail). The per-command wall-clock cap
        //    comes from `cfg.limits`.
        let wall = Duration::from_secs(cfg.limits.wall_clock_seconds as u64);
        let cmd_started = Instant::now();
        let wait_started = Instant::now();
        let mut killed = false;
        let mut vm_died = false;
        loop {
            if self.done_path.exists() {
                break;
            }
            if let Ok(Some(_status)) = self.child.try_wait() {
                // VM died unexpectedly (kernel panic,
                // guest poweroff without a `done`).
                // The session is dead. The caller
                // should call `shutdown`.
                vm_died = true;
                break;
            }
            if wait_started.elapsed() >= wall {
                // Watchdog — kill the VM. The
                // session is dead.
                let _ = self.child.kill();
                let _ = self.child.wait();
                killed = true;
                break;
            }
            std::thread::sleep(DONE_POLL);
        }
        let cmd_wall_ms = cmd_started.elapsed().as_millis() as u64;
        // 3. Read the result. On read error, the
        //    session is in an indeterminate state —
        //    surface the error and let the caller
        //    decide to shutdown.
        let result = match read_share_result(&self.workdir) {
            Ok(r) => r,
            Err(e) => {
                return Err(BackendError::ApiSocket(format!(
                    "read share result: {e}"
                )));
            }
        };
        // 4. Build the RunOutcome.
        let hit_resource_cap = killed || vm_died;
        let outcome = RunOutcome {
            exit_code: if killed { -1 } else { result.exit_code },
            stdout: result.stdout.clone(),
            stderr: if vm_died {
                format!("{}\n[vm died: kernel panic or unexpected poweroff]", result.stderr)
            } else if killed {
                format!(
                    "{}\nwatchdog killed run after {} ms (wall-clock cap)",
                    result.stderr, cfg.limits.wall_clock_seconds * 1000
                )
            } else {
                result.stderr.clone()
            },
            duration_ms: cmd_wall_ms,
            hit_resource_cap,
        };
        // 5. Build the audit entry. The caller writes
        //    it; we just construct it.
        let entry = RunAuditEntry {
            ts: chrono::Utc::now().to_rfc3339(),
            genome_id: genome_id.map(|s| s.to_string()),
            program: program.to_string(),
            args: args.iter().map(|s| s.to_string()).collect(),
            kernel_sha256: self.kernel_sha256.clone(),
            rootfs_sha256: self.rootfs_sha256.clone(),
            duration_ms: cmd_wall_ms,
            exit_code: outcome.exit_code,
            hit_resource_cap,
            stdout: outcome.stdout.clone(),
            stderr: outcome.stderr.clone(),
            firecracker_pid: Some(self.pid),
            assets_dir: self.assets_dir.clone(),
            audit_log_dir: cfg.audit_log_dir.clone(),
        };
        // 6. Mark the session as dead if the VM is
        //    gone. The next `run_command` will see
        //    `is_alive() == false` and return early.
        // We don't return the dead-state from this
        // call because the caller still wants the
        // outcome + audit entry. The dead-state is
        // surfaced via `is_alive`.
        if vm_died || killed {
            // Drain the child to avoid a zombie.
            let _ = self.child.wait();
        }
        Ok(RunCommandResult {
            outcome,
            audit_entry: entry,
            session_dead: vm_died || killed,
        })
    }

    /// Lightweight liveness check. `true` if the
    /// guest is still running. `false` if the
    /// child has exited (kernel panic, `poweroff`,
    /// or `kill`). The `WorkerPool` calls this
    /// between `run_plan` calls to detect a dead
    /// worker; a dead worker should be replaced via
    /// `replace_dead_workers`.
    pub fn is_alive(&mut self) -> bool {
        match self.child.try_wait() {
            Ok(Some(_)) => false,
            Ok(None) => true,
            Err(_) => false,
        }
    }

    /// Best-effort: kill the child + remove the
    /// workdir. Idempotent (the second call is a
    /// no-op). Returns `Ok(())` even if the kill
    /// or remove fails — the caller is going to
    /// drop the session anyway.
    pub fn shutdown(mut self) -> Result<(), BackendError> {
        // Drain the child first (kill + wait).
        let _ = self.child.kill();
        let _ = self.child.wait();
        // Then remove the workdir. We do this even
        // if the kill failed — the workdir contains
        // the share files + the API socket, all of
        // which are best-effort cleanup targets.
        let _ = fs::remove_dir_all(&self.workdir);
        Ok(())
    }

    /// The firecracker pid. Used by the audit log.
    /// Stable across `run_command` calls (the same
    /// VM serves them all).
    pub fn pid(&self) -> u32 {
        self.pid
    }
}

impl Drop for VmSession {
    fn drop(&mut self) {
        // Safety net: kill the child + remove the
        // workdir if `shutdown` wasn't called. Best-
        // effort; we ignore errors. This is the
        // v0.4 `RunGuard` pattern extended to
        // long-lived VMs.
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.workdir);
    }
}

/// The result of a `VmSession::run_command` call.
/// The caller writes `audit_entry` to the audit
/// log and pushes `outcome` into the per-plan
/// `Vec<RunOutcome>`. `session_dead` is `true` if
/// the VM exited (kernel panic, watchdog kill);
/// the caller should call `session.shutdown()`
/// after the current `run_plan` finishes.
pub struct RunCommandResult {
    /// The `RunOutcome` to push into the plan's result vec.
    pub outcome: RunOutcome,
    /// The audit entry to write for the command.
    pub audit_entry: RunAuditEntry,
    /// Whether the VM died; the caller must shut the
    /// session down after the current `run_plan` finishes.
    pub session_dead: bool,
}

// -- RuntimeBackend impl -----------------------------------------------

impl RuntimeBackend for crate::backend::FirecrackerBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Firecracker
    }

    fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> {
        match probe_on_path("firecracker") {
            Some(_) => Ok(()),
            None => Err(BackendError::NotInstalled(BackendKind::Firecracker)),
        }
    }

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
        // 2. No network. The microVM has no NIC, but assert
        //    so a future contributor adding one fails loud.
        if !matches!(cfg.network, NetworkPolicy::Disabled) {
            return Err(BackendError::IncompatibleConfig(format!(
                "firecracker microVM has no NIC; cfg.network = {:?} not supported",
                cfg.network
            )));
        }
        // 3. Firecracker binary.
        let fc_path = probe_on_path("firecracker")
            .ok_or(BackendError::NotInstalled(BackendKind::Firecracker))?;
        // 4. Assets.
        let assets = FirecrackerAssets::discover(cfg)?;
        // 5. Share dir (temp).
        let workdir = std::env::temp_dir().join(format!(
            "bicera-fc-{}-{}",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0)
        ));
        fs::create_dir_all(&workdir)
            .map_err(|e| BackendError::Spawn(format!("create workdir: {e}")))?;
        let api_sock = workdir.join("api.sock");
        let log_path = workdir.join("fc.log");
        // 6. Cmd script + pre-created output files.
        write_cmd_share(&workdir, program, args)
            .map_err(|e| BackendError::Spawn(format!("write share: {e}")))?;
        // 7. Build spec + spawn firecracker.
        let mem_size_mib = cfg.limits.memory_mb.max(256);
        let spec = VmSpec::from_assets(&assets, &workdir, mem_size_mib);
        let child = spawn_firecracker(&fc_path, &api_sock, &log_path)?;
        let pid = child.id();
        let guard = RunGuard::new(child, workdir.clone());
        // 8. PUT configs. Each `?` return fires the
        //    guard's Drop, which kills the child and
        //    cleans up the share dir. The `with_guard`
        //    helper from earlier iterations was
        //    unnecessary — Drop runs on scope exit,
        //    including the `?` propagation path.
        put_json(&api_sock, "/machine-config", &spec)?;
        let boot = serde_json::json!({
            "kernel_image_path": spec.kernel.kernel_image_path,
            "boot_args": spec.kernel.boot_args,
        });
        put_json(&api_sock, "/boot-source", &boot)?;
        let rootfs = serde_json::json!({
            "drive_id": spec.rootfs.drive_id,
            "path_on_host": spec.rootfs.path_on_host,
            "is_root_device": spec.rootfs.is_root_device,
            "is_read_only": spec.rootfs.is_read_only,
        });
        put_json(&api_sock, "/drives/rootfs", &rootfs)?;
        let share = serde_json::json!({
            "fs_id": spec.share.fs_id,
            "path": spec.share.path,
            "readonly": spec.share.readonly,
        });
        put_json(&api_sock, &format!("/fs/{}", spec.share.fs_id), &share)?;
        let start = serde_json::json!({ "action_type": "InstanceStart" });
        put_json(&api_sock, "/actions", &start)?;
        // 9. Wait for exit, with a wall-clock cap from cfg.
        let wall = Duration::from_secs(cfg.limits.wall_clock_seconds as u64);
        let (mut child, share_dir) = guard.disarm();
        let started = Instant::now();
        let result = wait_with_timeout(&mut child, wall);
        let duration_ms = started.elapsed().as_millis() as u64;
        // 10. Read share result. Note: by now the guest's
        //     /init has `sync; umount`ed the share (per
        //     build-rootfs.sh) — the host can read safely.
        let share_res = read_share_result(&share_dir).map_err(|e| {
            BackendError::ApiSocket(format!("read share result: {e}"))
        })?;
        // 11. Audit log entry. We do this even on
        //     WatchdogTimeout / Spawn errors so the trail
        //     is reconstructable.
        let entry = RunAuditEntry {
            ts: chrono::Utc::now().to_rfc3339(),
            genome_id: None,
            program: program.to_string(),
            args: args.iter().map(|s| s.to_string()).collect(),
            kernel_sha256: assets.kernel_sha256.clone(),
            rootfs_sha256: assets.rootfs_sha256.clone(),
            duration_ms,
            exit_code: share_res.exit_code,
            hit_resource_cap: matches!(result, WaitResult::Timeout),
            stdout: share_res.stdout.clone(),
            stderr: share_res.stderr.clone(),
            firecracker_pid: Some(pid),
            assets_dir: assets.kernel.parent()
                .map(|p| p.to_path_buf())
                .unwrap_or_default(),
            audit_log_dir: cfg.audit_log_dir.clone(),
        };
        // Best-effort audit; surface the error if it fails
        // but only after we've classified the run.
        let run_outcome = match result {
            WaitResult::Exit => Ok(RunOutcome {
                exit_code: share_res.exit_code,
                stdout: share_res.stdout,
                stderr: share_res.stderr,
                duration_ms,
                hit_resource_cap: false,
            }),
            WaitResult::Timeout => Err(BackendError::WatchdogTimeout(
                cfg.limits.wall_clock_seconds,
            )),
        };
        if let Err(e) = write_audit_entry(cfg, &entry) {
            tracing::warn!(error = %e, "audit log write failed");
            if run_outcome.is_ok() {
                return Err(e);
            }
        }
        run_outcome
    }

    /// Phase 3.6+: per-`RuntimePlan` execution. One VM
    /// boot, N commands, N per-`Command` `RunAuditEntry`
    /// writes (with `genome_id` populated from the plan).
    ///
    /// The guest's init (built by `tools/build-rootfs.sh`)
    /// loops on a `next` sentinel: the host writes the next
    /// `cmd.sh` and re-touches `next` between commands; the
    /// guest runs `cmd.sh`, writes `done`, and loops until
    /// the host stops setting `next`. The wall-clock cap
    /// from `cfg.limits` applies to each command.
    ///
    /// v0.5: this is the **one-shot** path. The runtime
    /// prepares a fresh [`VmSession`] (one microVM boot),
    /// runs N commands on it, then shuts it down. The
    /// **reuse** path lives in the `ReusableBackend` impl
    /// and is reached via [`Self::run_plan`] when a
    /// session has been pre-prepared. Both paths share
    /// the same per-command work via
    /// [`VmSession::run_command`].
    fn run_plan(
        &self,
        cfg: &RuntimeConfig,
        plan: &RuntimePlan,
    ) -> Result<Vec<RunOutcome>, BackendError> {
        // 1. Safety floor + no-network (same contract as `run`).
        if !cfg.meets_safety_floor() {
            return Err(BackendError::IncompatibleConfig(
                "config does not meet safety floor (see RuntimeConfig::meets_safety_floor)"
                    .into(),
            ));
        }
        if !matches!(cfg.network, NetworkPolicy::Disabled) {
            return Err(BackendError::IncompatibleConfig(format!(
                "firecracker microVM has no NIC; cfg.network = {:?} not supported",
                cfg.network
            )));
        }
        // 2. Empty plan: error (the v0.1 contract).
        if plan.commands.is_empty() {
            return Err(BackendError::Spawn("empty plan".into()));
        }
        // 3. Reuse path: a `WorkerPool` (or
        //    operator-driven `prepare`) has
        //    pre-prepared a session. Run N
        //    commands on the live VM and return;
        //    don't shutdown. The next `run_plan`
        //    call reuses the same VM.
        if let Ok(mut session_slot) = self.session.lock() {
            if let Some(session) = session_slot.as_mut() {
                let mut outcomes = Vec::with_capacity(plan.commands.len());
                for cmd in &plan.commands {
                    let args: Vec<&str> = cmd.args.iter().map(String::as_str).collect();
                    let result = session.run_command(
                        cfg,
                        Some(&plan.genome_id.0.to_string()),
                        &cmd.program,
                        &args,
                    )?;
                    if let Err(e) = write_audit_entry(cfg, &result.audit_entry) {
                        tracing::warn!(error = %e, "audit log write failed");
                    }
                    outcomes.push(result.outcome);
                    if result.session_dead {
                        // The session is dead.
                        // Take it out of the
                        // slot, shut it down,
                        // mark the remaining
                        // commands as skipped,
                        // return. The next
                        // `run_plan` call will
                        // see `None` and take
                        // the one-shot path
                        // (or trigger a
                        // `WorkerPool::replace_dead_workers`
                        // → `prepare`).
                        let dead = session_slot.take().unwrap();
                        for _ in outcomes.len()..plan.commands.len() {
                            outcomes.push(skipped_outcome("skipped: VM died"));
                        }
                        let _ = dead.shutdown();
                        return Ok(outcomes);
                    }
                }
                // VM stays alive for the next
                // `run_plan` call. The
                // `WorkerPool` (or the operator)
                // calls `shutdown` between
                // batches / when the worker is
                // replaced.
                return Ok(outcomes);
            }
        }
        // 4. One-shot path: prepare a fresh
        //    session, run N commands, shutdown.
        //    Matches the v0.1 / v0.4 / v0.4.1
        //    contract. Used when the operator
        //    hasn't called `prepare` (the
        //    default for backends that don't
        //    use the WorkerPool).
        let fc_path = probe_on_path("firecracker")
            .ok_or(BackendError::NotInstalled(BackendKind::Firecracker))?;
        let assets = FirecrackerAssets::discover(cfg)?;
        let mut session = VmSession::prepare(cfg, &fc_path, &assets)?;
        let mut outcomes = Vec::with_capacity(plan.commands.len());
        for cmd in &plan.commands {
            let args: Vec<&str> = cmd.args.iter().map(String::as_str).collect();
            let result = session.run_command(
                cfg,
                Some(&plan.genome_id.0.to_string()),
                &cmd.program,
                &args,
            )?;
            if let Err(e) = write_audit_entry(cfg, &result.audit_entry) {
                tracing::warn!(error = %e, "audit log write failed");
            }
            outcomes.push(result.outcome);
            if result.session_dead {
                for _ in outcomes.len()..plan.commands.len() {
                    outcomes.push(skipped_outcome("skipped: VM died"));
                }
                let _ = session.shutdown();
                return Ok(outcomes);
            }
        }
        let _ = session.shutdown();
        Ok(outcomes)
    }

    /// v0.4: run N [`RuntimePlan`]s in parallel, each
    /// in its own microVM.
    ///
    /// The default impl (in `backend.rs`) just calls
    /// `run_plan` sequentially. We override it here so
    /// that a round of N plans boots N microVMs
    /// concurrently — true parallel VM launches, gated
    /// only by a semaphore that bounds the number of
    /// **simultaneous** boot attempts to `cfg.max_concurrent`.
    /// The contract:
    ///
    /// * **Order preservation.** The returned `Vec` is
    ///   the same length as `plans` and indexed
    ///   position-for-position. `results[i]` is the
    ///   outcome for `plans[i]`, regardless of which
    ///   VM finished first.
    /// * **Partial-failure tolerance.** One plan
    ///   returning `Err` does not abort the batch.
    ///   The other VMs continue to their own outcomes
    ///   (or their own errors).
    /// * **Bounded resource use.** At any moment, at
    ///   most `cfg.max_concurrent` VMs are *booting*
    ///   (i.e. between the start of `run_plan` and the
    ///   boot of the first guest command). A 1000-plan
    ///   round with `max_concurrent = 8` will hold a
    ///   working set of ~8 KVM slots + ~8 ×
    ///   `cfg.limits.memory_mb` MB of RAM, not 1000.
    ///   This is what makes the runtime safe to feed
    ///   "100s of microVMs" at a host that doesn't
    ///   have 100s of GB to spare.
    /// * **Same per-VM contract.** Each plan still
    ///   gets its own workdir, API socket, audit-log
    ///   entry, and shutdown. The existing `run_plan`
    ///   logic is reused unchanged — the parallel path
    ///   is *only* a fan-out wrapper around it.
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
        // Safety floor + no-network. We delegate to
        // `run_plan` per thread so each thread repeats
        // the check; this means a single failing check
        // returns N errors of the same shape, but the
        // cost is negligible (two `match`es per plan)
        // and avoids a duplicate-copy of the floor
        // logic. Peak is 0 in both cases — we refused
        // to boot any VMs.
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
                            "firecracker microVM has no NIC; cfg.network = {:?} not supported",
                            cfg.network
                        )))
                    })
                    .collect(),
                peak_concurrency: 0,
            };
        }
        // Boot semaphore + peak tracker. `cfg.max_concurrent`
        // is the floor-1 cap on simultaneous boots.
        // The `in_flight` AtomicUsize is the count of
        // *currently booting* VMs; each thread
        // `fetch_add`s to claim a slot, `fetch_sub`s
        // when the slot is released. A thread that
        // finds `>= cap` busy-waits with a short sleep
        // until a slot frees up. The cap is also
        // capped at `n` (no point having a semaphore
        // of 100 when the batch is 3).
        //
        // The `peak` AtomicUsize is the high-water
        // mark of `in_flight` over the lifetime of
        // this batch. Each worker that claims a slot
        // does a CAS loop to bump it if the new
        // `in_flight` value is greater than the
        // current observed peak. The v0.2 pool used
        // the same pattern; v0.4 lifts it from the
        // pool to the backend because the pool no
        // longer owns the dispatch.
        let cap = cfg.max_concurrent.max(1).min(n);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        // Pre-allocate the result vec with one
        // `None` slot per plan. Each worker fills
        // exactly one slot. The final pass unwraps
        // the `Option`s in input order, surfacing
        // `Err` for any `None` left behind (the only
        // way to land here is a worker panic
        // mid-run). We hold the vec behind an `Arc`
        // so each worker thread can take its own
        // cheap reference — `Mutex<T>` isn't `Clone`
        // by default, and wrapping each slot in its
        // own `Arc` would force the same pattern at a
        // finer grain. The `Arc<Vec<Mutex<_>>>` keeps
        // the index → slot mapping intact (every
        // worker that touches `slots[next_idx]` is
        // touching the same mutex).
        let slots: Arc<Vec<std::sync::Mutex<Option<Result<Vec<RunOutcome>, BackendError>>>>> =
            Arc::new((0..n).map(|_| std::sync::Mutex::new(None)).collect());
        // Parallel fan-out. `std::thread::scope` is
        // the v0.2 pool's primitive too (see
        // `pool.rs`); we reuse it here so a worker
        // panic still tears down cleanly and we get
        // the `Send + 'static`-without-borrow
        // ergonomics. The thread count is
        // `min(cap, n)`: more threads than boots in
        // flight would just sleep on the semaphore.
        let n_workers = cap;
        std::thread::scope(|s| {
            for worker_id in 0..n_workers {
                // Each worker gets its own clone of the
                // shared boot semaphore + the peak
                // tracker + the slots arc.
                let in_flight = Arc::clone(&in_flight);
                let peak = Arc::clone(&peak);
                let slots = Arc::clone(&slots);
                s.spawn(move || {
                    let mut next_idx = worker_id;
                    while next_idx < n {
                        // Claim a boot slot. The loop
                        // back-offs on contention so we
                        // don't burn a CPU on a 1000-plan
                        // / cap=8 batch.
                        let cur;
                        loop {
                            let observed = in_flight.load(Ordering::Acquire);
                            if observed < cap {
                                if in_flight
                                    .compare_exchange(
                                        observed,
                                        observed + 1,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    )
                                    .is_ok()
                                {
                                    cur = observed + 1;
                                    break;
                                }
                                // Lost the race; retry.
                                continue;
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        // Bump peak with a CAS loop so
                        // two workers don't both write a
                        // stale lower value. The new
                        // peak candidate is `cur` (the
                        // post-increment value of
                        // `in_flight`); the observed
                        // peak is the current value of
                        // `peak`. If `cur > observed`,
                        // try to install it. Retry on
                        // a CAS miss (a peer installed
                        // a higher value in the
                        // meantime).
                        let mut observed = peak.load(Ordering::Acquire);
                        while cur > observed {
                            match peak.compare_exchange(
                                observed,
                                cur,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            ) {
                                Ok(_) => break,
                                Err(actual) => observed = actual,
                            }
                        }
                        // Run the plan. Each worker
                        // thread sees its own `next_idx`
                        // and increments by `n_workers`,
                        // so the boot slots fill in
                        // round-robin order: 0..cap get
                        // the first wave, then 0..cap get
                        // the second, etc. The order is
                        // deterministic and the index →
                        // slot mapping is preserved
                        // because `slots[next_idx]` is
                        // the worker's target.
                        let res = self.run_plan(cfg, &plans[next_idx]);
                        if let Ok(mut slot) = slots[next_idx].lock() {
                            *slot = Some(res);
                        }
                        in_flight.fetch_sub(1, Ordering::Release);
                        next_idx += n_workers;
                    }
                });
            }
        });
        // Assemble. Walking `slots` in input order
        // preserves the input → output index mapping.
        // `Arc::as_ref` gives us a `&Vec<...>` so we
        // can iterate without consuming the Arc
        // (consuming would mean only the last worker
        // could release the handle, and would also
        // conflict with the worker's `Arc::clone`
        // above if any worker outlived the assemble
        // step — which `std::thread::scope` prevents,
        // but the borrow checker doesn't know that).
        let results: Vec<Result<Vec<RunOutcome>, BackendError>> = slots
            .as_ref()
            .iter()
            .map(|s| {
                s.lock().ok().and_then(|mut g| g.take()).unwrap_or_else(|| {
                    Err(BackendError::Spawn(
                        "run_plans_parallel: worker panic (no outcome)".into(),
                    ))
                })
            })
            .collect();
        // The observed peak is the high-water mark of
        // simultaneous boot attempts. The `max(1)`
        // floor is defensive: every worker that ran a
        // plan went through `in_flight.fetch_add(1)`,
        // so `peak >= 1` whenever `n > 0`. The floor
        // makes the contract explicit if a future
        // refactor breaks the invariant.
        let peak_concurrency = peak.load(Ordering::Acquire).max(1);
        RunPlansOutcome {
            results,
            peak_concurrency,
        }
    }
}

/// v0.5: per-VM reuse. `ReusableBackend` is the
/// v0.3 subtrait that gives long-lived VMs a
/// `prepare` / `shutdown` / `is_alive` lifecycle
/// on top of `RuntimeBackend`. The trait's
/// default impls are no-op + `true`; Firecracker's
/// v0.5 override actually boots a microVM and
/// keeps it alive across many `run_plan` calls.
///
/// **Linux-only.** Firecracker is the only backend.
impl ReusableBackend for crate::backend::FirecrackerBackend {
    /// Boot a microVM and store the session in
    /// the backend. Subsequent `run_plan` calls
    /// use the prepared session (no reboot per
    /// call) until `shutdown` is called. Uses
    /// the backend's `boot_config` for the
    /// `assets_dir` / `memory_mb` /
    /// `wall_clock_seconds` settings.
    ///
    /// **Idempotency.** A second `prepare` call
    /// without a `shutdown` in between: the
    /// existing session is shut down (best-
    /// effort) and replaced. The operator
    /// shouldn't call `prepare` twice; the
    /// idempotency is for safety (a buggy
    /// `WorkerPool::replace_dead_workers` could
    /// double-prepare).
    fn prepare(&mut self) -> Result<(), BackendError> {
        // Lock the session slot. If a session
        // already exists, shut it down (best-
        // effort) and replace. The lock is held
        // across the shutdown to prevent
        // concurrent `run_plan` calls from
        // racing the replacement.
        let mut session_slot = self.session.lock().unwrap();
        if let Some(old) = session_slot.take() {
            let _ = old.shutdown();
        }
        // Boot config. `boot_config` is always
        // set (default in `new()`, or via
        // `with_config` / `set_boot_config`).
        let cfg = self.boot_config.lock().unwrap().clone();
        // Discover firecracker + assets.
        let fc_path = probe_on_path("firecracker")
            .ok_or(BackendError::NotInstalled(BackendKind::Firecracker))?;
        let assets = FirecrackerAssets::discover(&cfg)?;
        // Boot. VmSession::prepare handles its
        // own cleanup on failure (kill child +
        // remove workdir) and returns the
        // session on success.
        let session = VmSession::prepare(&cfg, &fc_path, &assets)?;
        *session_slot = Some(session);
        Ok(())
    }

    /// Best-effort: kill the child + remove
    /// the workdir. Idempotent. The session is
    /// taken out of the slot before shutdown so
    /// a follow-up `prepare` is a clean
    /// operation.
    fn shutdown(&mut self) -> Result<(), BackendError> {
        let mut session_slot = self.session.lock().unwrap();
        if let Some(session) = session_slot.take() {
            let _ = session.shutdown();
        }
        Ok(())
    }

    /// `true` iff the prepared microVM is still
    /// running. `true` is also returned when
    /// no session is prepared (the backend is
    /// "oneshot mode"; every `run_plan` boots
    /// a fresh VM, which is the v0.4 / v0.4.1
    /// contract). The WorkerPool uses this to
    /// detect a dead worker and call
    /// `replace_dead_workers`.
    fn is_alive(&self) -> bool {
        match self.session.lock() {
            Ok(mut g) => match g.as_mut() {
                Some(s) => s.is_alive(),
                None => true,
            },
            Err(_) => false,
        }
    }
}

/// Build a `RunOutcome` for a command the host never even
/// tried to run (because an earlier command in the plan
/// errored or timed out).
fn skipped_outcome(reason: &str) -> RunOutcome {
    RunOutcome {
        exit_code: -1,
        stdout: String::new(),
        stderr: reason.into(),
        duration_ms: 0,
        hit_resource_cap: true,
    }
}

enum WaitResult {
    Exit,
    Timeout,
}

fn wait_with_timeout(child: &mut Child, timeout: Duration) -> WaitResult {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return WaitResult::Exit,
            Ok(None) => {
                if started.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return WaitResult::Timeout;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return WaitResult::Timeout;
            }
        }
    }
}

// -- Tests -------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::os::unix::net::UnixListener;
    use std::thread;

    fn serve_one_put(listener: UnixListener, reply_status: u16) -> (String, Vec<u8>) {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            let n = stream.read(&mut tmp).expect("read");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if find_double_crlf(&buf).is_some() {
                // For our tests the body is empty /
                // immediate; break on the header end.
                break;
            }
        }
        // Split headers and body.
        let split_at = find_double_crlf(&buf).unwrap();
        let raw_headers = String::from_utf8(buf[..split_at].to_vec()).unwrap();
        let body = buf[split_at + 4..].to_vec();
        // Send the canned response.
        let reply = format!(
            "HTTP/1.1 {reply_status} OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        stream.write_all(reply.as_bytes()).expect("write reply");
        stream.flush().ok();
        drop(stream);
        (raw_headers, body)
    }

    #[test]
    fn put_json_framing_sends_correct_request() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-fc-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("api.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        // Spawn the server thread.
        let sock_for_thread = sock.clone();
        let server = thread::spawn(move || {
            serve_one_put(listener, 204)
        });
        // Connect by writing to the socket ourselves.
        // We don't actually need to wait for the server
        // thread to start accepting — `connect` will
        // block until the listener accepts.
        let body = serde_json::json!({ "vcpu_count": 1 });
        put_json(&sock_for_thread, "/machine-config", &body).expect("put_json");
        let (headers, _) = server.join().expect("server thread");
        // First line: "PUT /machine-config HTTP/1.1".
        let first = headers.lines().next().unwrap();
        assert_eq!(first, "PUT /machine-config HTTP/1.1");
        // Content-Length matches the body length.
        let body_bytes = serde_json::to_vec(&body).unwrap();
        let expected = format!("Content-Length: {}\r\n", body_bytes.len());
        assert!(
            headers.contains(&expected),
            "expected {expected:?} in headers:\n{headers}"
        );
        // Content-Type: application/json
        assert!(headers.contains("Content-Type: application/json"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn put_json_propagates_non_2xx_status() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-fc-test2-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("api.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let server = thread::spawn(move || serve_one_put(listener, 500));
        let body = serde_json::json!({ "vcpu_count": 1 });
        let res = put_json(&sock, "/machine-config", &body);
        // `put_json` returns `WireError`; the test
        // asserts the status is 500. We pattern-match
        // on `WireError::Status(500, _)` rather than
        // going through the `BackendError` conversion
        // (the trait layer's `?` does that conversion
        // for free; here we test the wire layer
        // directly).
        match res {
            Err(WireError::Status(500, _)) => {}
            Err(other) => panic!("expected WireError::Status(500, _), got {other:?}"),
            Ok(()) => panic!("expected error, got Ok"),
        }
        let _ = server.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spec_serialises_with_correct_share_tag() {
        // Build a minimal VmSpec and round-trip it
        // through serde_json; the `fs_id` (share tag)
        // must be the literal "share".
        let spec = VmSpec {
            vcpu_count: 1,
            mem_size_mib: 256,
            track_dirty_pages: false,
            kernel: BootSource {
                kernel_image_path: PathBuf::from("/tmp/vmlinux"),
                boot_args: DEFAULT_KERNEL_CMDLINE.to_string(),
                initrd_path: None,
            },
            rootfs: Drive {
                drive_id: "rootfs".into(),
                path_on_host: PathBuf::from("/tmp/rootfs.ext4"),
                is_root_device: true,
                is_read_only: true,
            },
            share: Fs {
                fs_id: SHARE_TAG.to_string(),
                path: PathBuf::from("/tmp/share"),
                readonly: false,
            },
        };
        let text = serde_json::to_string(&spec).unwrap();
        assert!(text.contains("\"share\""), "spec JSON: {text}");
        // Round-trip.
        let back: VmSpec = serde_json::from_str(&text).unwrap();
        assert_eq!(back.share.fs_id, "share");
    }

    #[test]
    fn default_kernel_cmdline_contains_9p_virtio() {
        // The guest's `mount -t 9p share /etc/bicera` only
        // works when the kernel module is loaded. The
        // cmdline must enable the virtio transport.
        assert!(DEFAULT_KERNEL_CMDLINE.contains("9pnet.virtio=1"));
        assert!(DEFAULT_KERNEL_CMDLINE.contains("console=ttyS0"));
        assert!(DEFAULT_KERNEL_CMDLINE.contains("reboot=t"));
    }

    #[test]
    fn shell_quote_passthrough_safe_strings() {
        // Sanity: the runtime's quoting is the same as
        // shell::shell_quote (re-exported).
        assert_eq!(shell_quote("find"), "find");
        assert_eq!(shell_quote("/var/log"), "/var/log");
    }

    #[test]
    fn firecracker_run_refuses_unsafe_config() {
        // Construct a config that violates the safety
        // floor and assert run() returns
        // IncompatibleConfig without spawning anything.
        // The "no NIC" assertion (cfg.network != Disabled)
        // is subsumed by the safety floor: a non-Disabled
        // network also fails the floor, so a separate
        // test would be redundant. The floor + this
        // test are the safety contract.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let res = backend.run(&cfg, "true", &[]);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    #[test]
    fn firecracker_run_refuses_unsafe_config_with_loopback_network() {
        // Same as above but with network = Loopback. The
        // safety floor covers this case (since
        // `meets_safety_floor` requires `network ==
        // Disabled`), but the test documents that a
        // config violating the floor is rejected
        // regardless of *which* property is the
        // violation.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let res = backend.run(&cfg, "true", &[]);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    #[test]
    fn write_cmd_share_writes_heredoc_with_shebang() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-share-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        write_cmd_share(&dir, "echo", &["hello", "world"]).unwrap();
        let body = std::fs::read_to_string(dir.join(CMD_SCRIPT_NAME)).unwrap();
        assert!(body.starts_with("#!/bin/sh\n"));
        assert!(body.contains("set -e"));
        assert!(body.contains("echo hello world"));
        // Output files exist + are writable.
        for n in [STDOUT_FILE_NAME, STDERR_FILE_NAME, EXIT_CODE_FILE_NAME] {
            assert!(dir.join(n).is_file(), "{n} missing");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_share_result_parses_exit_code() {
        let dir = std::env::temp_dir().join(format!(
            "bicera-read-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(STDOUT_FILE_NAME), b"hi\n").unwrap();
        std::fs::write(dir.join(STDERR_FILE_NAME), b"oops\n").unwrap();
        std::fs::write(dir.join(EXIT_CODE_FILE_NAME), b"42\n").unwrap();
        let res = read_share_result(&dir).unwrap();
        assert_eq!(res.stdout, "hi\n");
        assert_eq!(res.stderr, "oops\n");
        assert_eq!(res.exit_code, 42);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_guard_kills_child_and_removes_share_on_drop() {
        // Start a long-running sleep, wrap it in a
        // RunGuard, drop the guard, assert the child is
        // dead and the share dir is gone.
        let dir = std::env::temp_dir().join(format!(
            "bicera-guard-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let child = Command::new("sleep")
            .arg("60")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sleep");
        let pid = child.id();
        {
            let _guard = RunGuard::new(child, dir.clone());
            // Guard drops at end of scope.
        }
        // After drop, the share dir is gone.
        assert!(!dir.exists(), "share dir {dir:?} still exists after Drop");
        // The child is dead. `kill(pid, 0)` returns
        // ESRCH if no such process. We use `ps` for
        // portability across macOS / Linux dev hosts.
        let still_alive = std::process::Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        assert!(!still_alive, "sleep child still alive after Drop");
    }

    // -- Real integration test, gated. Boot a real
    //    microVM via firecracker and run `true`. v0.1
    //    requires the assets to be in the cache dir; run
    //    tools/fetch-assets.sh first.
    #[test]
    #[ignore = "requires firecracker + KVM + cached assets; run with `cargo test -p bicera-runtime -- --ignored`"]
    fn firecracker_runs_true_inside_microvm() {
        // This test is intentionally light. We don't
        // assert on the kernel/rootfs SHA in CI (those
        // are pinned in firecracker.rs's consts once
        // the maintainer-side assets are published);
        // we just assert that a VM booted, ran a
        // command, and produced a RunOutcome.
        let cfg = RuntimeConfig::default();
        let backend = crate::backend::FirecrackerBackend::new();
        let outcome = backend.run(&cfg, "true", &[]).expect("run");
        assert_eq!(outcome.exit_code, 0);
        // `true` produces no stdout.
        assert!(outcome.stdout.is_empty());
        // The run should be fast (well under 30s).
        assert!(outcome.duration_ms < 30_000);
    }

    // -- run_plan tests (Phase 3.6) ----------------------------------------

    use crate::emitter::RuntimeEmitter;
    use bicera_core::{Generation, Genome, GenomeId, Lineage, Trait};

    /// A two-trait clean genome for run_plan tests.
    fn two_trait_genome() -> Genome {
        Genome::new(
            GenomeId(101),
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
        .expect("non-empty")
    }

    #[test]
    fn next_and_done_file_names_match_guest_init() {
        // The guest's init (build-rootfs.sh) reads/writes
        // /etc/bicera/next and /etc/bicera/done. The host's
        // run_plan uses the constants below. If the guest
        // and host drift, the loop deadlocks. This test is
        // a string-level guard against that drift.
        assert_eq!(NEXT_FILE_NAME, "next");
        assert_eq!(DONE_FILE_NAME, "done");
        // The constants are also referenced by the share
        // layout — the existing per-Command `run` path
        // doesn't touch them, but the per-Plan path uses
        // them on every iteration.
        assert_ne!(NEXT_FILE_NAME, CMD_SCRIPT_NAME);
        assert_ne!(DONE_FILE_NAME, CMD_SCRIPT_NAME);
    }

    #[test]
    fn run_plan_refuses_empty_plan() {
        // An empty plan is rejected before any asset
        // discovery, so this test does not require
        // firecracker or cached assets.
        let cfg = RuntimeConfig::default();
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let empty_plan = RuntimePlan {
            genome_id: GenomeId(0),
            commands: vec![],
            manifest: crate::emitter::RuntimeManifest {
                n_commands: 0,
                n_refused: 0,
                refused_tags: vec![],
                timestamp: String::new(),
                config: cfg.clone(),
                fingerprint: 0,
            },
        };
        let res = backend.run_plan(&cfg, &empty_plan);
        match res {
            Err(BackendError::Spawn(msg)) => assert!(msg.contains("empty plan")),
            other => panic!("expected Spawn(\"empty plan\"), got {other:?}"),
        }
    }

    #[test]
    fn run_plan_refuses_unsafe_config() {
        // A config that violates the safety floor is
        // rejected before any asset discovery. Mirrors
        // the v0.1 `run` contract.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let plan = RuntimeEmitter::new()
            .emit(&two_trait_genome())
            .expect("emit");
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let res = backend.run_plan(&cfg, &plan);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    #[test]
    fn run_plan_refuses_unsafe_config_with_loopback_network() {
        // Same shape as the v0.1 `run` test: a
        // non-Disabled network also fails the safety
        // floor.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let plan = RuntimeEmitter::new()
            .emit(&two_trait_genome())
            .expect("emit");
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let res = backend.run_plan(&cfg, &plan);
        match res {
            Err(BackendError::IncompatibleConfig(msg)) => {
                assert!(msg.contains("safety floor"), "got: {msg}");
            }
            other => panic!("expected IncompatibleConfig, got {other:?}"),
        }
    }

    // -- v0.4: run_plans_parallel contract tests --------

    fn two_plan_batch() -> Vec<RuntimePlan> {
        // Two distinct plans so the parallel path
        // has actual work to fan out. Each plan has
        // 2 commands (the two traits).
        (0..2)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(200 + i),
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
            .collect()
    }

    #[test]
    fn run_plans_parallel_empty_batch_is_noop() {
        // The contract: `plans.is_empty() →
        // RunPlansOutcome { results: vec![],
        // peak_concurrency: 0 }`. No thread is
        // spawned, no boot semaphore, no asset
        // discovery. This test runs on any host (no
        // firecracker binary needed).
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let cfg = RuntimeConfig::default();
        let res = backend.run_plans_parallel(&cfg, &[]);
        assert!(res.results.is_empty());
        assert_eq!(res.peak_concurrency, 0);
    }

    #[test]
    fn run_plans_parallel_unsafe_config_returns_n_errors() {
        // A config that violates the safety floor
        // returns N identical `IncompatibleConfig`
        // errors, one per plan, with no VM boots
        // attempted. The batch shape is preserved.
        // `peak_concurrency` is 0 — we refused to
        // boot any VMs, so no peak was observed.
        let mut cfg = RuntimeConfig::default();
        cfg.audit_log = false; // violates the floor
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let plans = two_plan_batch();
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
        // Same shape as the safety-floor case but
        // the violation is `network = Loopback`.
        // The Firecracker backend rejects both
        // (the safety floor covers the network
        // check too). `peak_concurrency` is 0 —
        // we refused to boot any VMs.
        let mut cfg = RuntimeConfig::default();
        cfg.network = NetworkPolicy::Loopback;
        let backend: Box<dyn RuntimeBackend> =
            Box::new(crate::backend::FirecrackerBackend::new());
        let plans = two_plan_batch();
        let res = backend.run_plans_parallel(&cfg, &plans);
        assert_eq!(res.results.len(), 2);
        assert_eq!(res.peak_concurrency, 0);
        for r in &res.results {
            assert!(matches!(r, Err(BackendError::IncompatibleConfig(_))));
        }
    }

    #[test]
    fn run_plans_parallel_default_trait_impl_falls_back_sequentially() {
        // Sanity check on the trait design: a
        // backend that does *not* override
        // `run_plans_parallel` gets the sequential
        // default. We use `NotImplementedBackend` here (it
        // doesn't override) and verify it iterates
        // the input plans in order — i.e. the
        // default is a `for` over `run_plan`, not
        // a parallel fan-out. The default reports
        // `peak_concurrency = 1` because each plan
        // runs sequentially in the calling thread.
        //
        // Test that the default impl is sequential.
        // Use a simple backend whose `run` returns `NotImplemented`.
        struct NotImplementedBackend;
        impl RuntimeBackend for NotImplementedBackend {
            fn kind(&self) -> BackendKind { BackendKind::Firecracker }
            fn check_available(&self, _cfg: &RuntimeConfig) -> Result<(), BackendError> { Ok(()) }
            fn run(&self, _cfg: &RuntimeConfig, _cmd: &str, _args: &[&str]) -> Result<RunOutcome, BackendError> {
                Err(BackendError::NotImplemented)
            }
        }
        let backend: Box<dyn RuntimeBackend> = Box::new(NotImplementedBackend);
        let plans = two_plan_batch();
        let res = backend.run_plans_parallel(&RuntimeConfig::default(), &plans);
        assert_eq!(res.results.len(), 2);
        assert_eq!(res.peak_concurrency, 1);
        for r in &res.results {
            assert!(matches!(r, Err(BackendError::NotImplemented)));
        }
    }

    // -- Real KVM integration test, gated. -----------------
    //
    // Boots 16 microVMs in one `run_plans_parallel` call
    // and asserts that the wall-clock is closer to
    // `ceil(16 / cap) × single_boot_ms` than to
    // `16 × single_boot_ms`. The unit tests prove the
    // contract; this proves the contract actually
    // delivers the speedup on real KVM.
    //
    // Gated the same way as
    // `firecracker_runs_true_inside_microvm`:
    // requires `firecracker` on `$PATH`, `/dev/kvm`
    // accessible, and `BICERA_FIRECRACKER_ASSETS` set
    // to a directory with the kernel + rootfs +
    // `manifest.json`. Run with:
    //   cargo test -p bicera-runtime -- --ignored
    #[test]
    #[ignore = "requires firecracker + KVM + cached assets; run with `cargo test -p bicera-runtime -- --ignored`"]
    fn run_plans_parallel_concurrent_microvm_boots_are_faster_than_serial() {
        // The test is structured to be robust to
        // host-load jitter: we measure a *single*
        // `run_plan` boot as a baseline, then
        // assert the parallel wall-clock is
        // closer to `ceil(N / cap) × baseline`
        // than to `N × baseline`. The `.min(1)`
        // is defensive — a future refactor that
        // changes the boot-shape (e.g. amortised
        // boots via v0.3 reuse) shouldn't make
        // this test falsely report "faster than
        // serial" because the baseline was
        // measured on a slower path.
        const N: usize = 16;
        const CAP: usize = 4; // 4 simultaneous KVM boots
        // The margin is generous: 2× the
        // predicted parallel time. A real KVM
        // host should hit `4 × single_boot_ms`
        // wall-clock; 2× allows for boot-spawn
        // overhead, the share-write overhead,
        // and host-load jitter.
        const MARGIN: f64 = 2.0;

        let mut cfg = RuntimeConfig::default();
        cfg.max_concurrent = CAP;
        let backend = crate::backend::FirecrackerBackend::new();

        // Baseline: one `run_plan` boot. This
        // measures a single microVM's wall-clock
        // including the firecracker child spawn,
        // the 9p share write, the API-socket
        // PUTs, and the InstanceStart wait.
        let baseline_start = Instant::now();
        let baseline = backend
            .run(&cfg, "true", &[])
            .expect("baseline run ok");
        let baseline_ms = baseline_start.elapsed().as_millis() as u64;
        assert_eq!(baseline.exit_code, 0, "baseline `true` should exit 0");

        // The 16-plan batch. Each plan is the
        // same two-trait clean genome the
        // run_plan tests use (one command, the
        // other, etc.). 16 distinct genome ids
        // so the manifest fingerprints are
        // unique.
        let plans: Vec<RuntimePlan> = (0..N)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(2_000 + i as u64),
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

        // Parallel batch.
        let parallel_start = Instant::now();
        let outcome = backend.run_plans_parallel(&cfg, &plans);
        let parallel_ms = parallel_start.elapsed().as_millis() as u64;

        // All 16 should succeed (each is a
        // two-trait clean genome → two
        // commands → the v0.3 run_plan path
        // produces 2 outcomes per plan).
        assert_eq!(outcome.results.len(), N);
        assert_eq!(outcome.peak_concurrency, CAP,
            "peak should equal cap when N >= cap (16 ≥ 4)");
        for r in &outcome.results {
            let outcomes = r.as_ref().expect("ok");
            assert_eq!(outcomes.len(), 2, "expected 2 outcomes per plan");
            for o in outcomes {
                assert_eq!(o.exit_code, 0, "all commands should exit 0");
            }
        }

        // The speedup assertion. Predicted
        // parallel time is
        // `ceil(N / CAP) × baseline_ms` —
        // 16/4 = 4 waves of 4 simultaneous
        // boots. We allow up to `MARGIN ×
        // predicted` to account for host-load
        // jitter. The serial cost (`N ×
        // baseline_ms`) is far outside this
        // bound.
        let waves = (N + CAP - 1) / CAP; // ceil(N / CAP)
        let predicted_ms = waves as u64 * baseline_ms;
        let bound_ms = (MARGIN * predicted_ms as f64) as u64;
        assert!(
            parallel_ms <= bound_ms,
            "parallel wall-clock {parallel_ms}ms exceeds predicted {predicted_ms}ms (waves={waves}, baseline={baseline_ms}ms, margin={MARGIN}x bound={bound_ms}ms) — concurrent boots regressed to serial"
        );
    }

    // -- v0.5: ReusableBackend lifecycle tests ---------

    /// `ReusableBackend::prepare` on a host
    /// without `firecracker` on `$PATH` returns
    /// `BackendError::NotInstalled(Firecracker)`.
    /// This test runs on any Linux + x86_64 host
    /// (no KVM or cached assets needed) — the
    /// PATH probe fails before the asset
    /// discovery.
    #[test]
    fn reusable_backend_prepare_returns_not_installed_when_firecracker_missing() {
        // Build a backend with a `with_explicit_path`
        // that points at a file that doesn't exist.
        // The PATH probe would also fail (assuming
        // the test host doesn't have firecracker
        // — common in CI); the explicit path is
        // a stronger guarantee.
        let mut backend = crate::backend::FirecrackerBackend::with_explicit_path(
            std::path::PathBuf::from("/definitely/not/a/real/path/bicera-fc-shim"),
        );
        let res = backend.prepare();
        match res {
            Err(BackendError::NotInstalled(kind)) => {
                assert_eq!(kind, BackendKind::Firecracker);
            }
            Err(BackendError::Asset(msg)) => {
                // The PATH probe found firecracker
                // (the test host has it) but the
                // asset discovery failed. Acceptable
                // on hosts with firecracker but no
                // cached assets.
                assert!(
                    msg.contains("asset") || msg.contains("manifest"),
                    "got: {msg}"
                );
            }
            Err(other) => panic!("expected NotInstalled or Asset, got {other:?}"),
            Ok(()) => panic!("prepare should not succeed on a host without firecracker + assets"),
        }
    }

    /// `ReusableBackend::shutdown` is idempotent.
    /// Calling it on a fresh backend (no session)
    /// returns `Ok(())`. The session slot is
    /// `None`; the `take()` returns `None`; the
    /// `if let Some(...)` branch is skipped; the
    /// function returns `Ok(())`. The default
    /// trait impls also do nothing, but the
    /// Firecracker override needs to handle the
    /// `None` case explicitly (the default is
    /// used by other backends).
    #[test]
    fn reusable_backend_shutdown_is_idempotent_on_fresh_backend() {
        let mut backend = crate::backend::FirecrackerBackend::new();
        // First shutdown: no session, no-op.
        assert!(backend.shutdown().is_ok());
        // Second shutdown: still no session, no-op.
        assert!(backend.shutdown().is_ok());
    }

    /// `ReusableBackend::is_alive` returns `true`
    /// for a backend with no prepared session
    /// (oneshot mode — every `run_plan` boots a
    /// fresh VM, which is the v0.4 / v0.4.1
    /// contract).
    #[test]
    fn reusable_backend_is_alive_is_true_for_oneshot_mode() {
        let backend = crate::backend::FirecrackerBackend::new();
        assert!(backend.is_alive());
    }

    /// `ReusableBackend::is_alive` returns `true`
    /// after a successful `prepare`. We can't
    /// actually prepare a real microVM in a unit
    /// test (no KVM), so we exercise the
    /// `set_boot_config` + `is_alive` path
    /// without a session: `is_alive` should
    /// return `true` regardless of the boot
    /// config.
    #[test]
    fn reusable_backend_is_alive_is_true_after_set_boot_config() {
        let backend = crate::backend::FirecrackerBackend::new();
        backend.set_boot_config(RuntimeConfig::default());
        // Still no session; is_alive returns true.
        assert!(backend.is_alive());
    }

    /// v0.5: the actual speedup. Gated
    /// `#[ignore]` because it requires
    /// firecracker + KVM + cached assets. The
    /// test:
    /// 1. Measures 5 fresh `run_plan` calls via
    ///    the oneshot path (each call boots a
    ///    fresh VM).
    /// 2. Prepares one VM via
    ///    `ReusableBackend::prepare`, then
    ///    measures 5 `run_plan` calls on the
    ///    prepared session.
    /// 3. Asserts the reuse wall-clock is
    ///    significantly less than the oneshot
    ///    wall-clock. The expected speedup is
    ///    roughly 5x (5 plans on 1 VM = 1 boot;
    ///    5 plans on 5 fresh VMs = 5 boots).
    ///    Real KVM hosts should see ~4-5x; the
    ///    test allows 1.5x as a conservative
    ///    bound (the per-plan overhead is shared
    ///    between the two paths, so the
    ///    speedup comes from the boot cost
    ///    alone).
    #[test]
    #[ignore = "requires firecracker + KVM + cached assets; run with `cargo test -p bicera-runtime -- --ignored`"]
    fn reuse_amortises_boot_cost_across_plans() {
        const N: usize = 5;
        const MIN_SPEEDUP: f64 = 1.5;

        let cfg = RuntimeConfig::default();
        let mut backend = crate::backend::FirecrackerBackend::new();
        let plans: Vec<RuntimePlan> = (0..N)
            .map(|i| {
                let g = Genome::new(
                    GenomeId(3_000 + i as u64),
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

        // 1. Oneshot baseline. 5 `run_plan` calls,
        //    each boots a fresh VM.
        let oneshot_start = Instant::now();
        for plan in &plans {
            backend.run_plan(&cfg, plan).expect("oneshot run_plan");
        }
        let oneshot_ms = oneshot_start.elapsed().as_millis() as u64;
        // 2. Prepare one VM.
        backend.prepare().expect("prepare");
        // 3. Reuse path. 5 `run_plan` calls on
        //    the prepared VM. No reboots.
        let reuse_start = Instant::now();
        for plan in &plans {
            backend.run_plan(&cfg, plan).expect("reuse run_plan");
        }
        let reuse_ms = reuse_start.elapsed().as_millis() as u64;
        // 4. Shutdown the prepared VM.
        backend.shutdown().expect("shutdown");

        // 5. Assert the speedup. The reuse
        //    wall-clock should be at least
        //    `MIN_SPEEDUP`x faster than the
        //    oneshot wall-clock.
        let speedup = oneshot_ms as f64 / reuse_ms.max(1) as f64;
        assert!(
            speedup >= MIN_SPEEDUP,
            "reuse wall-clock {reuse_ms}ms is not significantly faster than oneshot {oneshot_ms}ms (speedup={speedup:.2}x, min={MIN_SPEEDUP}x) — reuse path didn't amortise the boot cost"
        );
    }
}
