// /crates/linux-hardware-guard/src/os_affinity.rs
// Isolates the minimal Linux/POSIX libc FFI syscalls (`sched_setaffinity`, worker-thread `nice`,
// `SIGINT`/`SIGTERM` signal handlers, advisory `flock` daemon locking) and zero-TOCTOU `0600`/`0700`
// permission enforcement. Every higher-level crate in the workspace enforces `#![forbid(unsafe_code)]`.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static SIGNAL_STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

#[cfg(unix)]
extern "C" fn posix_termination_signal_handler(_sig: i32) {
    // 100% async-signal-safe: single lock-free atomic store, zero heap/stdio calls.
    SIGNAL_STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// Installs async-signal-safe `SIGINT` (`Ctrl+C`) and `SIGTERM` (`systemctl --user stop`) handlers
/// so the Linux daemon flushes `status.json` (`running: false`), releases its PID `flock`, and exits cleanly.
pub fn install_posix_signal_handlers() {
    SIGNAL_STOP_REQUESTED.store(false, Ordering::SeqCst);
    #[cfg(unix)]
    {
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
            fn siginterrupt(sig: i32, flag: i32) -> i32;
        }
        // SAFETY: `posix_termination_signal_handler` performs only an `AtomicBool::store`, and
        // `siginterrupt(..., 1)` clears `SA_RESTART` portably across `musl` and `glibc` so blocking
        // socket `read()` syscalls abort immediately with `EINTR` upon `Ctrl+C` / `SIGTERM`.
        unsafe {
            let _ = signal(SIGINT, posix_termination_signal_handler);
            let _ = siginterrupt(SIGINT, 1);
            let _ = signal(SIGTERM, posix_termination_signal_handler);
            let _ = siginterrupt(SIGTERM, 1);
        }
    }
}

pub fn signal_stop_requested() -> bool {
    SIGNAL_STOP_REQUESTED.load(Ordering::SeqCst)
}

pub fn trigger_signal_stop() {
    SIGNAL_STOP_REQUESTED.store(true, Ordering::SeqCst);
}

pub fn clear_signal_stop_flag() {
    SIGNAL_STOP_REQUESTED.store(false, Ordering::SeqCst);
}

/// Exclusive single-instance daemon lockfile preventing concurrent `systemd --user` + manual SSH
/// `cocursive start` instances from racing on the same `worker_token` and triggering HTTP 429s.
pub struct DaemonFileLock {
    _file: File,
    path: PathBuf,
}

impl DaemonFileLock {
    pub fn try_acquire(lock_path: &Path) -> Result<Self, String> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating lock directory {}: {e}", parent.display()))?;
            let _ = enforce_dir_mode_0700(parent);
        }

        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            use std::os::unix::io::AsRawFd;

            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .open(lock_path)
                .map_err(|e| format!("failed opening daemon lock {}: {e}", lock_path.display()))?;

            const LOCK_EX: i32 = 2;
            const LOCK_NB: i32 = 4;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            // SAFETY: `f.as_raw_fd()` is a valid open file descriptor owned by `f`.
            let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX | LOCK_NB) };
            if rc != 0 {
                let holder = fs::read_to_string(lock_path)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "unknown PID".to_string());
                return Err(format!(
                    "another cocursive daemon is already running (lock {} held by PID {holder}); stop it first with `cocursive stop` or `systemctl --user stop cocursive`",
                    lock_path.display()
                ));
            }
            let _ = f.set_len(0);
            f
        };

        #[cfg(windows)]
        let mut file = {
            use std::os::windows::fs::OpenOptionsExt;
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .share_mode(0) // Exclusive OS lock on Windows test/dev hosts
                .open(lock_path)
                .map_err(|_| {
                    format!(
                        "another cocursive daemon is already running (lock {} is exclusively held); stop it first with `cocursive stop`",
                        lock_path.display()
                    )
                })?
        };

        #[cfg(not(any(unix, windows)))]
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(lock_path)
            .map_err(|e| format!("failed opening daemon lock {}: {e}", lock_path.display()))?;

        let _ = writeln!(file, "{}", std::process::id());
        let _ = file.flush();
        Ok(Self {
            _file: file,
            path: lock_path.to_path_buf(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Pins the calling worker thread to `core_ids` via Linux `sched_setaffinity`.
/// Returns `Ok(true)` when kernel affinity was applied, or `Ok(false)` on non-Linux dev hosts.
pub fn pin_current_thread_to_cores(core_ids: &[usize]) -> Result<bool, String> {
    if core_ids.is_empty() {
        return Err("cannot pin worker thread to an empty core list".to_string());
    }

    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct RawCpuSet {
            bits: [usize; 128 / core::mem::size_of::<usize>()],
        }

        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const RawCpuSet) -> i32;
        }

        let mut mask = RawCpuSet {
            bits: [0usize; 128 / core::mem::size_of::<usize>()],
        };
        let bits_per_word = core::mem::size_of::<usize>() * 8;
        let mut any_set = false;
        for &cpu in core_ids {
            if cpu < 1024 {
                let word = cpu / bits_per_word;
                let bit = cpu % bits_per_word;
                mask.bits[word] |= 1usize << bit;
                any_set = true;
            }
        }
        if !any_set {
            return Err("requested core IDs exceed Linux cpu_set_t capacity (1024)".to_string());
        }

        // SAFETY: `mask` is stack-allocated with exact 128-byte `cpu_set_t` layout and `pid = 0`
        // applies exclusively to the calling OS worker thread.
        let rc = unsafe { sched_setaffinity(0, core::mem::size_of::<RawCpuSet>(), &mask) };
        if rc == 0 {
            Ok(true)
        } else {
            Err(format!(
                "sched_setaffinity returned {rc} for cores {core_ids:?}"
            ))
        }
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = core_ids;
        Ok(false)
    }
}

/// Lowers scheduling priority of the **calling worker thread** (`nice_delta > 0`, unprivileged).
/// Call this ONLY inside spawned worker threads (leaving the coordinator thread at `nice 0`),
/// so `cocursive tune --profile performance` can spawn fresh `nice 0` workers anytime without `CAP_SYS_NICE`!
pub fn apply_unprivileged_nice_hint(nice_delta: i32) -> bool {
    let clamped = nice_delta.clamp(0, 19);
    if clamped == 0 {
        return false;
    }

    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn nice(inc: i32) -> i32;
        }
        // SAFETY: On Linux NPTL, `nice()` adjusts the calling thread's scheduling nice value (`1..=19`),
        // safe for any unprivileged user thread.
        let _ = unsafe { nice(clamped) };
        true
    }

    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Enforces strict owner-only directory permissions (`0700` / `drwx------`) on Unix hosts.
#[forbid(unsafe_code)]
pub fn enforce_dir_mode_0700(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o700);
        std::fs::set_permissions(path, perms)
            .map_err(|e| format!("chmod 0700 failed on {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Enforces strict owner-only secret file permissions (`0600` / `-rw-------`) on Unix hosts.
#[forbid(unsafe_code)]
pub fn enforce_file_mode_0600(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = std::fs::Permissions::from_mode(0o600);
        std::fs::set_permissions(path, perms)
            .map_err(|e| format!("chmod 0600 failed on {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

/// Writes `data` atomically with zero TOCTOU permission window:
/// - Creates `<filename>.tmp.<pid>.<seq>` directly with `mode(0o600)` (when `secret_0600 == true`) at `O_CREAT | O_EXCL` time on Unix;
/// - Flushes and calls `File::sync_all()` (`fsync`) before closing;
/// - Atomically renames onto `path`.
#[forbid(unsafe_code)]
pub fn atomic_write_file_secure(path: &Path, data: &[u8], secret_0600: bool) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed creating directory {}: {e}", parent.display()))?;
        if secret_0600 {
            let _ = enforce_dir_mode_0700(parent);
        }
    }

    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cocursive_state");
    let tmp_path = path.with_file_name(format!(".{base_name}.tmp.{pid}.{seq}"));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(if secret_0600 { 0o600 } else { 0o644 });
    }

    let write_res = (|| -> Result<(), String> {
        let mut f = opts
            .open(&tmp_path)
            .map_err(|e| format!("failed creating temp file {}: {e}", tmp_path.display()))?;
        f.write_all(data)
            .map_err(|e| format!("write failed on {}: {e}", tmp_path.display()))?;
        f.sync_all()
            .map_err(|e| format!("fsync failed on {}: {e}", tmp_path.display()))?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }

    if secret_0600 {
        if let Err(e) = enforce_file_mode_0600(&tmp_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    }

    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "atomic rename {} -> {} failed: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

/// Verifies that a sensitive file has zero group/world permission bits (`mode & 0o077 == 0`) on Unix.
/// Returns `Ok(true)` on non-Unix platforms when the file exists.
#[forbid(unsafe_code)]
pub fn verify_file_mode_0600(path: &Path) -> Result<bool, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        Ok((mode & 0o077) == 0)
    }
    #[cfg(not(unix))]
    {
        Ok(true)
    }
}
