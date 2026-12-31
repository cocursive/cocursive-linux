// /crates/linux-hardware-guard/src/lib.rs
pub mod cgroups_ram;
pub mod os_affinity;
pub mod simd_kernels;
pub mod thermal;
pub mod topology;

use cgroups_ram::{
    probe_host_cgroup_limits, probe_host_ram_budget, CgroupLimits, LinuxRamBudget,
    ResidentMemoryMeter,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thermal::{probe_linux_cpu_temperature, LinuxThermalController, ThermalGuardState, ThermalReading};
use topology::{probe_host_thread_plan, ComputeProfile, LinuxThreadPlan, ThreadControlConfig};

/// Unified runtime OS & hardware supervisor for a Linux CoCursive compute node.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinuxHardwareSupervisor {
    pub cgroups: CgroupLimits,
    pub ram_budget: LinuxRamBudget,
    pub thread_plan: LinuxThreadPlan,
    pub thermal: LinuxThermalController,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SupervisorTickVerdict {
    pub allow_compute: bool,
    pub thermal_state: ThermalGuardState,
    pub thermal_reading: Option<ThermalReading>,
    pub active_threads: usize,
    pub cpu_limit_pct: u8,
}

impl LinuxHardwareSupervisor {
    /// Probes the live Linux host (cgroups v2, `/proc/meminfo`, SMT/P-core topology, thermal sensors).
    pub fn probe(
        control: &ThreadControlConfig,
        user_max_ram_mb: Option<u64>,
        user_max_temp_c: Option<f32>,
    ) -> Result<Self, String> {
        let cgroups = probe_host_cgroup_limits();
        let ram_budget = probe_host_ram_budget(user_max_ram_mb);
        let thread_plan = probe_host_thread_plan(
            cgroups.cpu_quota_cores,
            ram_budget.effective_cap_mb,
            control,
        )?;
        let pause_temp = user_max_temp_c.unwrap_or_else(|| control.profile.default_max_temp_c());
        let mut thermal = LinuxThermalController::new(pause_temp);
        let _ = thermal.observe(probe_linux_cpu_temperature());

        Ok(Self {
            cgroups,
            ram_budget,
            thread_plan,
            thermal,
        })
    }

    pub fn memory_meter(&self) -> Arc<ResidentMemoryMeter> {
        ResidentMemoryMeter::new(&self.ram_budget)
    }

    /// Re-evaluates thermal headroom and returns the live thread/throttle allowance for the next cycle.
    pub fn evaluate_cycle(&mut self, paused_by_user: bool) -> SupervisorTickVerdict {
        let reading = probe_linux_cpu_temperature();
        let thermal_state = self.thermal.observe(reading);
        let allow_compute = !paused_by_user && thermal_state == ThermalGuardState::ActiveCompute;

        SupervisorTickVerdict {
            allow_compute,
            thermal_state,
            thermal_reading: self.thermal.last_reading().cloned(),
            active_threads: if allow_compute {
                self.thread_plan.active_threads
            } else {
                0
            },
            cpu_limit_pct: self.thread_plan.cpu_limit_pct,
        }
    }

    /// Hot-reloads user thread/profile/throttle overrides without restarting the daemon.
    pub fn reconfigure_live(
        &mut self,
        control: &ThreadControlConfig,
        user_max_temp_c: Option<f32>,
    ) -> Result<(), String> {
        self.thread_plan = probe_host_thread_plan(
            self.cgroups.cpu_quota_cores,
            self.ram_budget.effective_cap_mb,
            control,
        )?;
        let pause_temp = user_max_temp_c.unwrap_or_else(|| control.profile.default_max_temp_c());
        self.thermal.set_pause_temp_c(pause_temp);
        Ok(())
    }

    pub fn summary_profile(&self) -> ComputeProfile {
        self.thread_plan.profile
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cgroups_ram::{
        compute_linux_ram_budget, parse_cgroup_memory_max, parse_cgroup_v2_cpu_max,
        parse_proc_meminfo,
    };
    use crate::thermal::{parse_sysfs_millidegree_temp, LinuxThermalController};
    use crate::topology::{
        build_linux_thread_plan, compute_duty_cycle_sleep_ms, parse_cpuset_list,
        parse_proc_cpuinfo_summary,
    };
    use std::collections::BTreeMap;

    #[test]
    fn smt_and_hybrid_p_e_core_topology_respects_profiles_and_cgroups() {
        // Simulate a 12-thread hybrid Intel/AMD workstation:
        // 4 P-cores with SMT (0/1, 2/3, 4/5, 6/7 @ 5.1 GHz) + 4 E-cores without SMT (8,9,10,11 @ 3.6 GHz)
        let freqs = vec![
            (0, 5_100_000),
            (1, 5_100_000),
            (2, 5_100_000),
            (3, 5_100_000),
            (4, 5_100_000),
            (5, 5_100_000),
            (6, 5_100_000),
            (7, 5_100_000),
            (8, 3_600_000),
            (9, 3_600_000),
            (10, 3_600_000),
            (11, 3_600_000),
        ];
        let mut smt = BTreeMap::new();
        for &(a, b) in &[(0usize, 1usize), (2, 3), (4, 5), (6, 7)] {
            smt.insert(a, vec![a, b]);
            smt.insert(b, vec![a, b]);
        }
        for e in 8..=11usize {
            smt.insert(e, vec![e]);
        }
        let allowed: Vec<usize> = (0..12).collect();

        // 1. Balanced profile: 50% of 4 physical P-cores = 2 threads pinned to distinct P-cores [0, 2]!
        let bal = build_linux_thread_plan(
            &freqs,
            &smt,
            &allowed,
            None,
            16_384.0,
            "Test Hybrid CPU".into(),
            vec!["AVX2".into()],
            &ThreadControlConfig {
                profile: ComputeProfile::Balanced,
                ..Default::default()
            },
        )
        .expect("balanced plan");
        assert_eq!(bal.physical_cores_allowed, 8);
        assert_eq!(bal.perf_physical_cores_allowed, 4);
        assert_eq!(bal.active_threads, 2);
        assert_eq!(bal.target_pin_cpus, vec![0, 2]);
        assert_eq!(bal.cpu_limit_pct, 80);

        // 2. Performance profile: 100% of physical P-cores = 4 threads [0, 2, 4, 6] (skips SMT siblings 1,3,5,7!)
        let perf = build_linux_thread_plan(
            &freqs,
            &smt,
            &allowed,
            None,
            16_384.0,
            "Test Hybrid CPU".into(),
            vec!["AVX2".into()],
            &ThreadControlConfig {
                profile: ComputeProfile::Performance,
                ..Default::default()
            },
        )
        .expect("performance plan");
        assert_eq!(perf.active_threads, 4);
        assert_eq!(perf.target_pin_cpus, vec![0, 2, 4, 6]);
        assert_eq!(perf.cpu_limit_pct, 100);

        // 3. Max profile inside a 3-core Docker cgroup v2 container: clamped cleanly to 3 threads!
        let max_cg = build_linux_thread_plan(
            &freqs,
            &smt,
            &allowed,
            Some(3.0),
            16_384.0,
            "Test Hybrid CPU".into(),
            vec!["AVX2".into()],
            &ThreadControlConfig {
                profile: ComputeProfile::Max,
                ..Default::default()
            },
        )
        .expect("cgroup clamped max plan");
        assert_eq!(max_cg.active_threads, 3);

        // 4. Explicit user override: `--threads 6 --cpuset 0-5 --cpu-limit 50`
        let custom = build_linux_thread_plan(
            &freqs,
            &smt,
            &allowed,
            None,
            16_384.0,
            "Test Hybrid CPU".into(),
            vec!["AVX2".into()],
            &ThreadControlConfig {
                profile: ComputeProfile::Balanced,
                explicit_threads: Some(6),
                explicit_cpuset: Some("0-5".into()),
                explicit_cpu_limit_pct: Some(50),
            },
        )
        .expect("custom plan");
        assert_eq!(custom.active_threads, 6);
        assert_eq!(custom.cpu_limit_pct, 50);
        assert_eq!(compute_duty_cycle_sleep_ms(100, 50), 100);
        assert_eq!(compute_duty_cycle_sleep_ms(100, 100), 0);
    }

    #[test]
    fn cgroups_v2_ram_and_thermal_hysteresis_guards() {
        assert_eq!(parse_cgroup_v2_cpu_max("250000 100000"), Some(2.5));
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000"), None);
        assert_eq!(
            parse_cgroup_memory_max("2147483648\n"),
            Some(2 * 1024 * 1024 * 1024)
        );
        assert_eq!(parse_cgroup_memory_max("max"), None);

        let mem = parse_proc_meminfo("MemTotal: 32768000 kB\nMemAvailable: 24576000 kB\n")
            .expect("parse meminfo");
        let budget = compute_linux_ram_budget(
            mem,
            CgroupLimits {
                cpu_quota_cores: Some(2.0),
                memory_max_bytes: Some(1024 * 1024 * 1024), // 1 GB container inside 32 GB host
                memory_current_bytes: Some(256 * 1024 * 1024),
            },
            None,
        );
        // Must respect 1 GB container ceiling rather than 32 GB host RAM!
        assert!(budget.effective_cap_mb <= 720.0);

        // Thermal hysteresis: pause at 85°C, remain paused at 79°C, resume at <= 75°C.
        let mut therm = LinuxThermalController::new(85.0);
        assert_eq!(parse_sysfs_millidegree_temp("62500\n"), Some(62.5));
        assert_eq!(
            therm.observe(Some(ThermalReading {
                sensor_label: "k10temp:Tctl".into(),
                temp_celsius: 85.2
            })),
            ThermalGuardState::PausedCooldown
        );
        assert_eq!(
            therm.observe(Some(ThermalReading {
                sensor_label: "k10temp:Tctl".into(),
                temp_celsius: 79.0
            })),
            ThermalGuardState::PausedCooldown
        );
        assert_eq!(
            therm.observe(Some(ThermalReading {
                sensor_label: "k10temp:Tctl".into(),
                temp_celsius: 74.8
            })),
            ThermalGuardState::ActiveCompute
        );
    }

    #[test]
    fn cpuinfo_simd_and_cpuset_parsers() {
        assert_eq!(
            parse_cpuset_list("0-2, 6, 8-9").expect("cpuset"),
            vec![0, 1, 2, 6, 8, 9]
        );
        let sample_x86 = "model name\t: AMD EPYC 9654 96-Core Processor\nflags\t\t: fpu sse4_2 avx avx2 fma avx512f\n";
        let (model, simd) = parse_proc_cpuinfo_summary(sample_x86);
        assert_eq!(model.as_deref(), Some("AMD EPYC 9654 96-Core Processor"));
        assert!(simd.contains(&"AVX-512".to_string()));
        assert!(simd.contains(&"AVX2".to_string()));
    }

    #[test]
    fn hierarchical_systemd_user_cgroups_explicit_thread_clamp_flock_and_simd_parity() {
        use crate::cgroups_ram::probe_cgroup_hierarchy_at;
        use crate::os_affinity::{atomic_write_file_secure, verify_file_mode_0600, DaemonFileLock};
        use crate::simd_kernels::{
            active_simd_backend_name, dot_f32_scalar, dot_i8_32_scalar,
            fwht_block32_normalized_scalar, simd_dot_f32, simd_dot_i8_32,
            simd_fwht_block32_normalized,
        };

        // 1. Hierarchical `/proc/self/cgroup` v2 resolution under `systemd --user`
        let tmp = std::env::temp_dir().join(format!("cocursive_hw_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let parent_slice = tmp.join("user.slice").join("user-1000.slice");
        let unit_leaf = parent_slice
            .join("user@1000.service")
            .join("app.slice")
            .join("cocursive.service");
        std::fs::create_dir_all(&unit_leaf).expect("create fake cgroup v2 hierarchy");
        // Parent slice restricts CPU to 3.0 cores; leaf unit restricts MemoryMax to 512 MiB!
        std::fs::write(parent_slice.join("cpu.max"), "300000 100000\n").unwrap();
        std::fs::write(unit_leaf.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(unit_leaf.join("memory.max"), "536870912\n").unwrap();
        std::fs::write(unit_leaf.join("memory.current"), "67108864\n").unwrap();

        let proc_cg = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/cocursive.service\n";
        let cg = probe_cgroup_hierarchy_at(&tmp, proc_cg);
        assert_eq!(cg.cpu_quota_cores, Some(3.0));
        assert_eq!(cg.memory_max_bytes, Some(536_870_912));
        assert_eq!(cg.memory_current_bytes, Some(67_108_864));

        // 2. Explicit `--threads 16` inside a 2-core cgroup & 108 MB RAM cap is safely clamped!
        let freqs: Vec<(usize, u64)> = (0..16).map(|i| (i, 4_000_000)).collect();
        let smt = BTreeMap::new();
        let allowed: Vec<usize> = (0..16).collect();
        let clamped_plan = build_linux_thread_plan(
            &freqs,
            &smt,
            &allowed,
            Some(2.0),
            108.0,
            "Container CPU".into(),
            vec!["AVX2".into()],
            &ThreadControlConfig {
                profile: ComputeProfile::Performance,
                explicit_threads: Some(16),
                ..Default::default()
            },
        )
        .expect("clamped explicit plan");
        assert_eq!(clamped_plan.active_threads, 2);

        // 3. Exclusive `DaemonFileLock` blocks second concurrent instance + zero-TOCTOU `0600` writer
        let lock_file = tmp.join("daemon.lock");
        let guard1 = DaemonFileLock::try_acquire(&lock_file).expect("first daemon lock");
        assert!(
            DaemonFileLock::try_acquire(&lock_file).is_err(),
            "second concurrent daemon lock must be rejected"
        );
        drop(guard1);
        let _guard2 = DaemonFileLock::try_acquire(&lock_file).expect("reacquire after drop");

        let sec_path = tmp.join("secret.key");
        atomic_write_file_secure(&sec_path, b"top-secret-key", true).expect("atomic 0600 write");
        assert!(verify_file_mode_0600(&sec_path).expect("verify 0600"));
        assert_eq!(std::fs::read(&sec_path).unwrap(), b"top-secret-key");
        let _ = std::fs::remove_dir_all(&tmp);

        // 4. SIMD (`AVX2+FMA` / `ARM-NEON`) vs Scalar parity across i8_32, f32, and 32-lane FWHT
        assert!(!active_simd_backend_name().is_empty());
        let mut seed = 0xAE74_2026_1234_5678u64;
        for _ in 0..64 {
            let mut a_i8 = [0i8; 32];
            let mut b_i8 = [0i8; 32];
            for k in 0..32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                a_i8[k] = ((seed >> 32) & 0xFF) as i8;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                b_i8[k] = ((seed >> 32) & 0xFF) as i8;
            }
            assert_eq!(
                simd_dot_i8_32(&a_i8, &b_i8),
                dot_i8_32_scalar(&a_i8, &b_i8),
                "i8x32 SIMD dot must be bit-identical to scalar"
            );

            let mut vf_a = Vec::with_capacity(99);
            let mut vf_b = Vec::with_capacity(99);
            for _ in 0..99 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                vf_a.push((((seed >> 40) as i32) - 8_388_608) as f32 / 8_388_608.0);
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                vf_b.push((((seed >> 40) as i32) - 8_388_608) as f32 / 8_388_608.0);
            }
            let d_simd = simd_dot_f32(&vf_a, &vf_b);
            let d_scal = dot_f32_scalar(&vf_a, &vf_b);
            assert!((d_simd - d_scal).abs() < 1e-4, "f32 SIMD dot mismatch: {d_simd} vs {d_scal}");

            let mut fw_simd = [0.0f32; 32];
            for slot in &mut fw_simd {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *slot = (((seed >> 40) as i32) - 8_388_608) as f32 / 2_097_152.0;
            }
            let mut fw_scal = fw_simd;
            simd_fwht_block32_normalized(&mut fw_simd);
            fwht_block32_normalized_scalar(&mut fw_scal);
            for k in 0..32 {
                assert_eq!(
                    fw_simd[k].to_bits(),
                    fw_scal[k].to_bits(),
                    "FWHT32 SIMD must be 0-ULP bit-identical to scalar Radix-4 at lane {k}: {} vs {}",
                    fw_simd[k],
                    fw_scal[k]
                );
            }
        }
    }
}
