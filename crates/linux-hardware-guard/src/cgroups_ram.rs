// /crates/linux-hardware-guard/src/cgroups_ram.rs
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Safe fraction of host `MemTotal` usable by an unattended compute worker.
pub const HOST_MEM_TOTAL_SAFE_RATIO: f64 = 0.55;
/// Safe fraction of live `MemAvailable` (or container cgroup headroom) usable without OOM pressure.
pub const LIVE_MEM_AVAILABLE_SAFE_RATIO: f64 = 0.72;
/// Minimum operating budget (`48 MB`) required for TLS buffers + Policy VM + FWHT arenas.
pub const MIN_WORKER_RAM_BUDGET_MB: f64 = 48.0;

/// Parsed `/proc/meminfo` snapshot in KiB (`1024`-byte units).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcMemInfo {
    pub mem_total_kib: u64,
    pub mem_available_kib: u64,
}

/// Container / systemd cgroup v2 (or v1) resource limits detected in `/sys/fs/cgroup`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CgroupLimits {
    /// Effective CPU core ceiling derived from `cpu.max` (`quota_us / period_us`), `None` if `"max"`.
    pub cpu_quota_cores: Option<f64>,
    /// Hard container memory limit in bytes from `memory.max`, `None` if `"max"` / unlimited.
    pub memory_max_bytes: Option<u64>,
    /// Current container memory usage in bytes from `memory.current`, if readable.
    pub memory_current_bytes: Option<u64>,
}

/// Effective memory budget governing shard caching and parallel thread scratch buffers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinuxRamBudget {
    pub host_total_mb: f64,
    pub host_available_mb: f64,
    pub cgroup_limit_mb: Option<f64>,
    pub user_override_mb: Option<f64>,
    pub effective_cap_mb: f64,
    pub can_preload_full_qwen_05b: bool,
}

/// Parses `MemTotal` and `MemAvailable` (with `MemFree + Buffers + Cached` fallback) from `/proc/meminfo`.
pub fn parse_proc_meminfo(text: &str) -> Result<ProcMemInfo, String> {
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    let mut free_kib = 0u64;
    let mut buffers_kib = 0u64;
    let mut cached_kib = 0u64;

    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else { continue };
        let Some(v_raw) = parts.next() else { continue };
        let Ok(v) = v_raw.parse::<u64>() else { continue };
        match k {
            "MemTotal:" => total_kib = Some(v),
            "MemAvailable:" => avail_kib = Some(v),
            "MemFree:" => free_kib = v,
            "Buffers:" => buffers_kib = v,
            "Cached:" => cached_kib = v,
            _ => {}
        }
    }

    let total = total_kib.ok_or_else(|| "MemTotal missing from /proc/meminfo".to_string())?;
    if total == 0 {
        return Err("MemTotal cannot be zero".to_string());
    }
    let avail = avail_kib
        .unwrap_or_else(|| free_kib.saturating_add(buffers_kib).saturating_add(cached_kib))
        .min(total);
    Ok(ProcMemInfo {
        mem_total_kib: total,
        mem_available_kib: avail,
    })
}

/// Parses cgroup v2 `cpu.max` content (`"200000 100000"` -> `Some(2.0)`, `"max 100000"` -> `None`).
pub fn parse_cgroup_v2_cpu_max(raw: &str) -> Option<f64> {
    let mut parts = raw.split_whitespace();
    let quota_tok = parts.next()?.trim();
    if quota_tok.eq_ignore_ascii_case("max") {
        return None;
    }
    let quota_us: f64 = quota_tok.parse().ok()?;
    let period_us: f64 = parts
        .next()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(100_000.0);
    if quota_us > 0.0 && period_us > 0.0 {
        Some((quota_us / period_us).clamp(0.1, 1024.0))
    } else {
        None
    }
}

/// Parses cgroup v2 `memory.max` (or cgroup v1 `memory.limit_in_bytes`), ignoring `"max"` and
/// kernel-unlimited page-aligned sentinels (`>= 1 << 60`).
pub fn parse_cgroup_memory_max(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    let bytes: u64 = trimmed.parse().ok()?;
    if bytes == 0 || bytes >= (1u64 << 60) {
        None
    } else {
        Some(bytes)
    }
}

/// Reads current process Resident Set Size (`VmRSS`) in MB from `/proc/self/status` text.
pub fn parse_proc_status_vm_rss_mb(proc_status_text: &str) -> Option<f64> {
    for line in proc_status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kib as f64) / 1024.0);
        }
    }
    None
}

/// Probes live `/proc/self/status` `VmRSS` on Linux, returning `None` on non-Linux hosts.
pub fn probe_current_process_rss_mb() -> Option<f64> {
    let txt = fs::read_to_string("/proc/self/status").ok()?;
    parse_proc_status_vm_rss_mb(&txt)
}

/// Extracts the relative cgroup v2 unified hierarchy path from `/proc/self/cgroup`
/// (e.g. `"0::/user.slice/user-1000.slice/user@1000.service/app.slice/cocursive.service"` ->
/// `Some("user.slice/user-1000.slice/user@1000.service/app.slice/cocursive.service")`).
pub fn parse_proc_self_cgroup_v2_subpath(proc_self_cgroup: &str) -> Option<String> {
    for line in proc_self_cgroup.lines() {
        if let Some(raw_path) = line.trim().strip_prefix("0::") {
            let clean = raw_path.trim().trim_matches('/');
            if !clean.split('/').any(|seg| seg == "..") {
                return Some(clean.to_string());
            }
        }
    }
    None
}

/// Extracts a cgroup v1 controller subpath (e.g. `"cpu"` or `"memory"`) from `/proc/self/cgroup`.
pub fn parse_proc_self_cgroup_v1_subpath(proc_self_cgroup: &str, controller: &str) -> Option<String> {
    for line in proc_self_cgroup.lines() {
        let mut parts = line.trim().splitn(3, ':');
        let _id = parts.next()?;
        let ctrls = parts.next()?;
        let raw_path = parts.next()?;
        if ctrls.split(',').any(|c| c == controller) {
            let clean = raw_path.trim().trim_matches('/');
            if !clean.split('/').any(|seg| seg == "..") {
                return Some(clean.to_string());
            }
        }
    }
    None
}

/// Walks the process's actual cgroup v2 slice AND all ancestor slices up to `cgroup_mount`
/// (plus cgroup v1 fallbacks), taking the tightest effective CPU quota and memory ceiling.
/// This works across `systemd --user` units, bare-metal slices, `--cgroupns=host`, and `--cgroupns=private` containers.
pub fn probe_cgroup_hierarchy_at(cgroup_mount: &Path, proc_self_cgroup_text: &str) -> CgroupLimits {
    let mut candidate_dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(rel) = parse_proc_self_cgroup_v2_subpath(proc_self_cgroup_text) {
        if !rel.is_empty() {
            let mut cur = cgroup_mount.to_path_buf();
            candidate_dirs.push(cur.clone());
            for seg in rel.split('/').filter(|s| !s.is_empty()) {
                cur.push(seg);
                candidate_dirs.push(cur.clone());
            }
            // Walk leaf-to-root so `memory.current` reflects the leaf unit first while limits take the minimum across all ancestors.
            candidate_dirs.reverse();
        }
    }
    if candidate_dirs.is_empty() {
        candidate_dirs.push(cgroup_mount.to_path_buf());
    }

    let mut min_cpu_quota: Option<f64> = None;
    let mut min_mem_max: Option<u64> = None;
    let mut leaf_mem_current: Option<u64> = None;

    for dir in &candidate_dirs {
        if let Some(q) = fs::read_to_string(dir.join("cpu.max"))
            .ok()
            .and_then(|s| parse_cgroup_v2_cpu_max(&s))
        {
            min_cpu_quota = Some(min_cpu_quota.map_or(q, |prev| prev.min(q)));
        }
        if let Some(m) = fs::read_to_string(dir.join("memory.max"))
            .ok()
            .and_then(|s| parse_cgroup_memory_max(&s))
        {
            min_mem_max = Some(min_mem_max.map_or(m, |prev| prev.min(m)));
        }
        if leaf_mem_current.is_none() {
            leaf_mem_current = fs::read_to_string(dir.join("memory.current"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
        }
    }

    // Legacy cgroup v1 fallback (`/sys/fs/cgroup/cpu/...` and `/sys/fs/cgroup/memory/...`)
    if min_cpu_quota.is_none() {
        let mut cpu_v1_dir = cgroup_mount.join("cpu");
        if let Some(sub) = parse_proc_self_cgroup_v1_subpath(proc_self_cgroup_text, "cpu") {
            if !sub.is_empty() && cpu_v1_dir.join(&sub).exists() {
                cpu_v1_dir = cpu_v1_dir.join(sub);
            }
        }
        let q_opt = fs::read_to_string(cpu_v1_dir.join("cpu.cfs_quota_us"))
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok());
        let p_opt = fs::read_to_string(cpu_v1_dir.join("cpu.cfs_period_us"))
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok());
        if let (Some(q), Some(p)) = (q_opt, p_opt) {
            if q > 0.0 && p > 0.0 {
                min_cpu_quota = Some((q / p).clamp(0.1, 1024.0));
            }
        }
    }

    if min_mem_max.is_none() {
        let mut mem_v1_dir = cgroup_mount.join("memory");
        if let Some(sub) = parse_proc_self_cgroup_v1_subpath(proc_self_cgroup_text, "memory") {
            if !sub.is_empty() && mem_v1_dir.join(&sub).exists() {
                mem_v1_dir = mem_v1_dir.join(sub);
            }
        }
        min_mem_max = fs::read_to_string(mem_v1_dir.join("memory.limit_in_bytes"))
            .ok()
            .and_then(|s| parse_cgroup_memory_max(&s));
        if leaf_mem_current.is_none() {
            leaf_mem_current = fs::read_to_string(mem_v1_dir.join("memory.usage_in_bytes"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
        }
    }

    CgroupLimits {
        cpu_quota_cores: min_cpu_quota,
        memory_max_bytes: min_mem_max,
        memory_current_bytes: leaf_mem_current,
    }
}

/// Probes live cgroup v2 / v1 CPU and RAM limits on Linux containers, VPS slices, or `systemd --user` units.
pub fn probe_host_cgroup_limits() -> CgroupLimits {
    let proc_cg = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    probe_cgroup_hierarchy_at(Path::new("/sys/fs/cgroup"), &proc_cg)
}

/// Computes the container- and host-safe RAM ceiling in MB.
pub fn compute_linux_ram_budget(
    mem: ProcMemInfo,
    cgroup: CgroupLimits,
    user_max_ram_mb: Option<u64>,
) -> LinuxRamBudget {
    let host_total_mb = (mem.mem_total_kib as f64) / 1024.0;
    let host_available_mb = (mem.mem_available_kib as f64) / 1024.0;

    let mut ceiling_mb =
        (host_total_mb * HOST_MEM_TOTAL_SAFE_RATIO).min(host_available_mb * LIVE_MEM_AVAILABLE_SAFE_RATIO);

    let cgroup_limit_mb = cgroup.memory_max_bytes.map(|b| (b as f64) / (1024.0 * 1024.0));
    if let Some(cg_max_bytes) = cgroup.memory_max_bytes {
        let used = cgroup.memory_current_bytes.unwrap_or(0).min(cg_max_bytes);
        let cg_avail_mb = ((cg_max_bytes - used) as f64) / (1024.0 * 1024.0);
        let cg_total_mb = (cg_max_bytes as f64) / (1024.0 * 1024.0);
        let cg_safe = (cg_total_mb * 0.70).min(cg_avail_mb * LIVE_MEM_AVAILABLE_SAFE_RATIO);
        ceiling_mb = ceiling_mb.min(cg_safe);
    }

    let user_override_mb = user_max_ram_mb.filter(|&v| v > 0).map(|v| v as f64);
    if let Some(u_mb) = user_override_mb {
        // User override is bounded by actual physical/container memory so typos cannot trigger OOM.
        let hard_physical = cgroup_limit_mb.unwrap_or(host_total_mb) * 0.90;
        ceiling_mb = u_mb.min(hard_physical);
    }

    let effective_cap_mb = ceiling_mb.max(MIN_WORKER_RAM_BUDGET_MB);
    // Full Qwen2.5-Coder-0.5B shard bundle is ~491 MB on disk / ~560 MB with runtime KV & scratch.
    let can_preload_full_qwen_05b = effective_cap_mb >= 640.0;

    LinuxRamBudget {
        host_total_mb,
        host_available_mb,
        cgroup_limit_mb,
        user_override_mb,
        effective_cap_mb,
        can_preload_full_qwen_05b,
    }
}

/// Probes live `/proc/meminfo` + cgroups on Linux, returning a conservative 8 GB fallback on non-Linux dev hosts.
pub fn probe_host_ram_budget(user_max_ram_mb: Option<u64>) -> LinuxRamBudget {
    let mem_path = Path::new("/proc/meminfo");
    let mem = if mem_path.exists() {
        fs::read_to_string(mem_path)
            .ok()
            .and_then(|s| parse_proc_meminfo(&s).ok())
    } else {
        None
    }
    .unwrap_or(ProcMemInfo {
        mem_total_kib: 8 * 1024 * 1024,
        mem_available_kib: 5 * 1024 * 1024,
    });
    let cg = probe_host_cgroup_limits();
    compute_linux_ram_budget(mem, cg, user_max_ram_mb)
}

/// Thread-safe RAII memory lease meter enforcing `effective_cap_mb`.
#[derive(Debug)]
pub struct ResidentMemoryMeter {
    base_bytes: u64,
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    cap_bytes: u64,
}

pub struct ResidentLease {
    meter: Arc<ResidentMemoryMeter>,
    bytes: u64,
}

impl Drop for ResidentLease {
    fn drop(&mut self) {
        self.meter.live_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl ResidentMemoryMeter {
    pub fn new(budget: &LinuxRamBudget) -> Arc<Self> {
        let base_bytes = 24 * 1024 * 1024u64;
        let cap_bytes = ((budget.effective_cap_mb * 1024.0 * 1024.0) as u64).max(base_bytes + 1024 * 1024);
        Arc::new(Self {
            base_bytes,
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(base_bytes),
            cap_bytes,
        })
    }

    pub fn try_acquire(self: &Arc<Self>, bytes: usize) -> Result<ResidentLease, String> {
        let add = bytes as u64;
        let prev = self.live_bytes.fetch_add(add, Ordering::AcqRel);
        let total = self.base_bytes.saturating_add(prev).saturating_add(add);
        if total > self.cap_bytes {
            self.live_bytes.fetch_sub(add, Ordering::AcqRel);
            return Err(format!(
                "RAM guard rejected {:.2} MB allocation (total {:.2} MB > cap {:.2} MB)",
                (add as f64) / (1024.0 * 1024.0),
                (total as f64) / (1024.0 * 1024.0),
                (self.cap_bytes as f64) / (1024.0 * 1024.0)
            ));
        }
        let mut peak = self.peak_bytes.load(Ordering::Acquire);
        while total > peak {
            match self.peak_bytes.compare_exchange_weak(
                peak,
                total,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
        Ok(ResidentLease {
            meter: Arc::clone(self),
            bytes: add,
        })
    }

    pub fn current_mb(&self) -> f64 {
        let rss = probe_current_process_rss_mb();
        let tracked =
            (self.base_bytes.saturating_add(self.live_bytes.load(Ordering::Acquire)) as f64)
                / (1024.0 * 1024.0);
        rss.map(|r| r.max(tracked)).unwrap_or(tracked)
    }

    pub fn peak_mb(&self) -> f64 {
        (self.peak_bytes.load(Ordering::Acquire) as f64) / (1024.0 * 1024.0)
    }
}
