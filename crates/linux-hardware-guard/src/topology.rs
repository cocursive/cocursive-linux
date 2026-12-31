// /crates/linux-hardware-guard/src/topology.rs
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// User-facing multi-threading & power preset profiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeProfile {
    /// Quiet laptop/desktop background mode: 1-2 threads, nice 19, 35% duty cycle, 75°C cap.
    Eco,
    /// Default server/workstation balance: ~50% physical perf cores, nice 10, 80% duty cycle, 85°C cap.
    #[default]
    Balanced,
    /// Dedicated compute server: 100% physical perf cores (avoids SMT thrashing), 100% duty cycle + core pinning.
    Performance,
    /// Maximum logical saturation: all allowed logical threads (including SMT), 100% duty cycle.
    Max,
}

impl ComputeProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            ComputeProfile::Eco => "eco",
            ComputeProfile::Balanced => "balanced",
            ComputeProfile::Performance => "performance",
            ComputeProfile::Max => "max",
        }
    }

    pub fn from_str_loose(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "eco" | "quiet" | "low" => Ok(ComputeProfile::Eco),
            "balanced" | "auto" | "default" => Ok(ComputeProfile::Balanced),
            "performance" | "perf" | "server" => Ok(ComputeProfile::Performance),
            "max" | "server-max" | "full" => Ok(ComputeProfile::Max),
            other => Err(format!(
                "unknown profile '{other}' (expected eco, balanced, performance, or max)"
            )),
        }
    }

    pub fn default_cpu_limit_pct(self) -> u8 {
        match self {
            ComputeProfile::Eco => 35,
            ComputeProfile::Balanced => 80,
            ComputeProfile::Performance | ComputeProfile::Max => 100,
        }
    }

    pub fn default_nice_increment(self) -> i32 {
        match self {
            ComputeProfile::Eco => 19,
            ComputeProfile::Balanced => 10,
            ComputeProfile::Performance | ComputeProfile::Max => 0,
        }
    }

    pub fn default_max_temp_c(self) -> f32 {
        match self {
            ComputeProfile::Eco => 75.0,
            ComputeProfile::Balanced | ComputeProfile::Performance | ComputeProfile::Max => 85.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoreTier {
    Performance,
    Efficiency,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalCpuDescriptor {
    pub cpu_id: usize,
    pub physical_group_leader: usize,
    pub is_primary_physical_thread: bool,
    pub max_freq_khz: u64,
    pub tier: CoreTier,
    pub allowed: bool,
}

/// User-configurable thread and CPU control overrides.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadControlConfig {
    pub profile: ComputeProfile,
    /// `None` = automatic sizing according to `profile`, physical topology, and cgroup quota.
    pub explicit_threads: Option<usize>,
    /// Optional cpuset list such as `"0-3,8-11"` restricting worker affinity.
    pub explicit_cpuset: Option<String>,
    /// Optional duty-cycle CPU throttle in `10..=100` (%).
    pub explicit_cpu_limit_pct: Option<u8>,
}

/// Resolved execution plan for the Linux multi-threaded compute engine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinuxThreadPlan {
    pub arch: String,
    pub platform_tag: String,
    pub cpu_model: String,
    pub simd_features: Vec<String>,
    pub profile: ComputeProfile,
    pub logical_cpus_total: usize,
    pub allowed_logical_cpus: Vec<usize>,
    pub physical_cores_allowed: usize,
    pub perf_physical_cores_allowed: usize,
    pub cgroup_cpu_quota_cores: Option<f64>,
    pub active_threads: usize,
    pub target_pin_cpus: Vec<usize>,
    pub cpu_limit_pct: u8,
    pub nice_increment: i32,
}

/// Parses a Linux cpuset range list such as `"0-3,8-11"` or `"0,2,4"` into sorted unique CPU IDs.
pub fn parse_cpuset_list(raw: &str) -> Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("cpuset range list cannot be empty".to_string());
    }
    let mut out = BTreeSet::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("malformed empty token in cpuset '{raw}'"));
        }
        if let Some((a, b)) = tok.split_once('-') {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid cpuset start '{a}'"))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid cpuset end '{b}'"))?;
            if lo > hi || hi >= 1024 {
                return Err(format!("invalid cpuset bounds '{tok}' (must be 0..1024, lo <= hi)"));
            }
            for c in lo..=hi {
                out.insert(c);
            }
        } else {
            let c: usize = tok
                .parse()
                .map_err(|_| format!("invalid CPU index '{tok}'"))?;
            if c >= 1024 {
                return Err(format!("CPU index {c} exceeds 1023"));
            }
            out.insert(c);
        }
    }
    Ok(out.into_iter().collect())
}

/// Extracts `Cpus_allowed_list:` from `/proc/self/status`.
pub fn parse_proc_status_cpus_allowed(text: &str) -> Option<Vec<usize>> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return parse_cpuset_list(rest).ok();
        }
    }
    None
}

/// Extracts CPU model name and SIMD feature flags (`AVX-512`, `AVX2`, `FMA`, `NEON`, `DOTPROD`)
/// from Linux `/proc/cpuinfo` text across `x86_64` and `aarch64`.
pub fn parse_proc_cpuinfo_summary(cpuinfo_text: &str) -> (Option<String>, Vec<String>) {
    let mut model: Option<String> = None;
    let mut flags_union = BTreeSet::new();

    for line in cpuinfo_text.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        if model.is_none()
            && matches!(
                key.as_str(),
                "model name" | "hardware" | "processor" | "cpu model"
            )
            && !val.is_empty()
            && val.chars().any(|c| c.is_ascii_alphabetic())
        {
            model = Some(val.chars().take(72).collect());
        }
        if matches!(key.as_str(), "flags" | "features") {
            for tok in val.split_whitespace() {
                flags_union.insert(tok.to_ascii_lowercase());
            }
        }
    }

    let mut badges = Vec::new();
    for (needle, badge) in [
        ("avx512f", "AVX-512"),
        ("avx2", "AVX2"),
        ("fma", "FMA"),
        ("sse4_2", "SSE4.2"),
        ("asimddp", "ARM-DOTPROD"),
        ("dotprod", "ARM-DOTPROD"),
        ("asimd", "NEON"),
        ("neon", "NEON"),
        ("sve", "SVE"),
    ] {
        if flags_union.contains(needle) && !badges.iter().any(|b| b == badge) {
            badges.push(badge.to_string());
        }
    }

    if badges.is_empty() {
        if cfg!(target_arch = "x86_64") {
            badges.push("SSE2".to_string());
        } else if cfg!(target_arch = "aarch64") {
            badges.push("NEON".to_string());
        }
    }

    (model, badges)
}

pub fn canonical_platform_tag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "LINUX-ARM64"
    } else if cfg!(target_arch = "x86_64") {
        "LINUX-X64"
    } else {
        "LINUX-NATIVE"
    }
}

/// Computes deterministic topology-aware thread sizing and core pinning from explicit descriptors.
#[allow(clippy::too_many_arguments)]
pub fn build_linux_thread_plan(
    cpu_freqs_khz: &[(usize, u64)],
    smt_siblings: &BTreeMap<usize, Vec<usize>>,
    os_allowed_cpus: &[usize],
    cgroup_cpu_quota_cores: Option<f64>,
    available_ram_mb: f64,
    cpu_model: String,
    simd_features: Vec<String>,
    control: &ThreadControlConfig,
) -> Result<LinuxThreadPlan, String> {
    if os_allowed_cpus.is_empty() {
        return Err("OS allowed CPU set cannot be empty".to_string());
    }
    let os_allowed_set: BTreeSet<usize> = os_allowed_cpus.iter().copied().collect();

    let effective_allowed_set: BTreeSet<usize> =
        if let Some(ref raw_user_cpuset) = control.explicit_cpuset {
            let requested = parse_cpuset_list(raw_user_cpuset)?;
            let inter: BTreeSet<usize> = requested
                .into_iter()
                .filter(|c| os_allowed_set.contains(c))
                .collect();
            if inter.is_empty() {
                return Err(format!(
                    "requested --cpuset '{raw_user_cpuset}' has zero overlap with OS allowed CPUs {os_allowed_cpus:?}"
                ));
            }
            inter
        } else {
            os_allowed_set.clone()
        };

    let all_known_ids: BTreeSet<usize> = cpu_freqs_khz
        .iter()
        .map(|&(id, _)| id)
        .chain(os_allowed_set.iter().copied())
        .collect();

    let freq_map: BTreeMap<usize, u64> = cpu_freqs_khz.iter().copied().collect();
    let min_freq = all_known_ids
        .iter()
        .map(|id| freq_map.get(id).copied().unwrap_or(2_400_000))
        .min()
        .unwrap_or(2_400_000)
        .max(1);
    let max_freq = all_known_ids
        .iter()
        .map(|id| freq_map.get(id).copied().unwrap_or(2_400_000))
        .max()
        .unwrap_or(min_freq)
        .max(min_freq);
    let is_hybrid = max_freq.saturating_sub(min_freq) * 100 >= min_freq * 18;
    let perf_cutoff = min_freq + (max_freq.saturating_sub(min_freq) * 35) / 100;

    let mut descriptors = Vec::with_capacity(all_known_ids.len());
    let mut seen_allowed_leader = BTreeSet::new();

    for &cpu_id in &all_known_ids {
        let freq = freq_map.get(&cpu_id).copied().unwrap_or(2_400_000);
        let tier = if !is_hybrid || freq >= perf_cutoff {
            CoreTier::Performance
        } else {
            CoreTier::Efficiency
        };
        let leader = smt_siblings
            .get(&cpu_id)
            .and_then(|sibs| {
                sibs.iter()
                    .copied()
                    .filter(|s| effective_allowed_set.contains(s))
                    .min()
                    .or_else(|| sibs.iter().copied().min())
            })
            .unwrap_or(cpu_id);
        let allowed = effective_allowed_set.contains(&cpu_id);
        let is_primary_physical_thread = if allowed {
            seen_allowed_leader.insert(leader)
        } else {
            cpu_id == leader
        };

        descriptors.push(LogicalCpuDescriptor {
            cpu_id,
            physical_group_leader: leader,
            is_primary_physical_thread,
            max_freq_khz: freq,
            tier,
            allowed,
        });
    }

    let mut primary_perf: Vec<&LogicalCpuDescriptor> = descriptors
        .iter()
        .filter(|d| d.allowed && d.is_primary_physical_thread && d.tier == CoreTier::Performance)
        .collect();
    primary_perf.sort_by(|a, b| {
        b.max_freq_khz
            .cmp(&a.max_freq_khz)
            .then_with(|| a.cpu_id.cmp(&b.cpu_id))
    });

    let mut primary_eff: Vec<&LogicalCpuDescriptor> = descriptors
        .iter()
        .filter(|d| d.allowed && d.is_primary_physical_thread && d.tier == CoreTier::Efficiency)
        .collect();
    primary_eff.sort_by(|a, b| {
        b.max_freq_khz
            .cmp(&a.max_freq_khz)
            .then_with(|| a.cpu_id.cmp(&b.cpu_id))
    });

    let mut smt_secondary: Vec<&LogicalCpuDescriptor> = descriptors
        .iter()
        .filter(|d| d.allowed && !d.is_primary_physical_thread)
        .collect();
    smt_secondary.sort_by(|a, b| {
        b.max_freq_khz
            .cmp(&a.max_freq_khz)
            .then_with(|| a.cpu_id.cmp(&b.cpu_id))
    });

    let physical_cores_allowed = (primary_perf.len() + primary_eff.len()).max(1);
    let perf_physical_cores_allowed = primary_perf.len().max(1);
    let allowed_logical_count = effective_allowed_set.len().max(1);

    // Priority-ordered CPU pinning candidates:
    // 1. Primary physical Performance cores -> 2. Primary physical Efficiency cores -> 3. SMT secondary threads.
    let ordered_candidates: Vec<usize> = primary_perf
        .iter()
        .chain(primary_eff.iter())
        .chain(smt_secondary.iter())
        .map(|d| d.cpu_id)
        .collect();

    let cgroup_auto_cap = cgroup_cpu_quota_cores
        .map(|q| q.floor().max(1.0) as usize)
        .unwrap_or(256);
    let cgroup_explicit_cap = cgroup_cpu_quota_cores
        .map(|q| q.ceil().max(1.0) as usize)
        .unwrap_or(256);
    // Reserve at least ~36 MB per worker thread so ultra-tiny 128 MB containers never thrash or OOM.
    let ram_thread_cap = ((available_ram_mb / 36.0).floor() as usize).clamp(1, 256);

    let active_threads = if let Some(explicit_n) = control.explicit_threads.filter(|&n| n > 0) {
        explicit_n
            .clamp(1, 256)
            .min(cgroup_explicit_cap)
            .min(ram_thread_cap)
            .min(allowed_logical_count)
            .max(1)
    } else {
        let base_auto = match control.profile {
            ComputeProfile::Eco => {
                if physical_cores_allowed >= 6 {
                    2
                } else {
                    1
                }
            }
            ComputeProfile::Balanced => perf_physical_cores_allowed.div_ceil(2).clamp(1, 16),
            ComputeProfile::Performance => perf_physical_cores_allowed.clamp(1, 64),
            ComputeProfile::Max => allowed_logical_count.clamp(1, 128),
        };
        base_auto
            .min(cgroup_auto_cap)
            .min(ram_thread_cap)
            .min(allowed_logical_count)
            .max(1)
    };

    let target_pin_cpus: Vec<usize> = ordered_candidates
        .into_iter()
        .take(active_threads)
        .collect();

    let cpu_limit_pct = control
        .explicit_cpu_limit_pct
        .unwrap_or_else(|| control.profile.default_cpu_limit_pct())
        .clamp(10, 100);

    Ok(LinuxThreadPlan {
        arch: std::env::consts::ARCH.to_string(),
        platform_tag: canonical_platform_tag().to_string(),
        cpu_model,
        simd_features,
        profile: control.profile,
        logical_cpus_total: all_known_ids.len().max(1),
        allowed_logical_cpus: effective_allowed_set.into_iter().collect(),
        physical_cores_allowed,
        perf_physical_cores_allowed,
        cgroup_cpu_quota_cores,
        active_threads,
        target_pin_cpus,
        cpu_limit_pct,
        nice_increment: control.profile.default_nice_increment(),
    })
}

/// Probes the live Linux `/proc` & `/sys/devices/system/cpu` topology, falling back cleanly on non-Linux dev hosts.
pub fn probe_host_thread_plan(
    cgroup_cpu_quota_cores: Option<f64>,
    available_ram_mb: f64,
    control: &ThreadControlConfig,
) -> Result<LinuxThreadPlan, String> {
    let fallback_nproc = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 256);

    let os_allowed = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| parse_proc_status_cpus_allowed(&s))
        .unwrap_or_else(|| (0..fallback_nproc).collect());

    let (parsed_model, simd_features) = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .map(|s| parse_proc_cpuinfo_summary(&s))
        .unwrap_or_else(|| (None, vec!["NATIVE-SIMD".to_string()]));
    let cpu_model = parsed_model.unwrap_or_else(|| {
        format!("Generic {} ({fallback_nproc} logical CPUs)", std::env::consts::ARCH)
    });

    let mut freqs = Vec::new();
    let mut smt_siblings = BTreeMap::new();
    let sys_cpu = Path::new("/sys/devices/system/cpu");
    if sys_cpu.exists() {
        for &id in &os_allowed {
            let f_path = sys_cpu.join(format!("cpu{id}/cpufreq/cpuinfo_max_freq"));
            if let Ok(raw) = fs::read_to_string(&f_path) {
                if let Ok(khz) = raw.trim().parse::<u64>() {
                    freqs.push((id, khz));
                }
            }
            let sib_path = sys_cpu.join(format!("cpu{id}/topology/thread_siblings_list"));
            if let Ok(raw_sib) = fs::read_to_string(&sib_path) {
                if let Ok(list) = parse_cpuset_list(&raw_sib) {
                    smt_siblings.insert(id, list);
                }
            }
        }
    }
    if freqs.is_empty() {
        for &id in &os_allowed {
            freqs.push((id, 3_000_000));
        }
    }

    build_linux_thread_plan(
        &freqs,
        &smt_siblings,
        &os_allowed,
        cgroup_cpu_quota_cores,
        available_ram_mb,
        cpu_model,
        simd_features,
        control,
    )
}

/// Computes micro-batch duty-cycle sleep duration in milliseconds to hold average worker CPU usage
/// near `cpu_limit_pct` (`10..=100%`). Returns `0` when `cpu_limit_pct >= 100`.
pub fn compute_duty_cycle_sleep_ms(work_elapsed_ms: u64, cpu_limit_pct: u8) -> u64 {
    let limit = cpu_limit_pct.clamp(10, 100);
    if limit >= 100 || work_elapsed_ms == 0 {
        return 0;
    }
    let idle_share = (100 - limit) as u64;
    ((work_elapsed_ms.saturating_mul(idle_share)) / (limit as u64)).min(2_500)
}
