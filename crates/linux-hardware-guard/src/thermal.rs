// /crates/linux-hardware-guard/src/thermal.rs
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

pub const DEFAULT_PAUSE_TEMP_C: f32 = 85.0;
pub const ECO_PAUSE_TEMP_C: f32 = 75.0;
pub const HYSTERESIS_BAND_C: f32 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThermalGuardState {
    ActiveCompute,
    PausedCooldown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThermalReading {
    pub sensor_label: String,
    pub temp_celsius: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinuxThermalController {
    pause_temp_c: f32,
    resume_temp_c: f32,
    state: ThermalGuardState,
    last_reading: Option<ThermalReading>,
}

impl LinuxThermalController {
    pub fn new(pause_temp_c: f32) -> Self {
        let clamped_pause = pause_temp_c.clamp(45.0, 105.0);
        let resume = (clamped_pause - HYSTERESIS_BAND_C).max(38.0);
        Self {
            pause_temp_c: clamped_pause,
            resume_temp_c: resume,
            state: ThermalGuardState::ActiveCompute,
            last_reading: None,
        }
    }

    pub fn pause_temp_c(&self) -> f32 {
        self.pause_temp_c
    }

    pub fn resume_temp_c(&self) -> f32 {
        self.resume_temp_c
    }

    pub fn set_pause_temp_c(&mut self, pause_temp_c: f32) {
        let clamped_pause = pause_temp_c.clamp(45.0, 105.0);
        self.pause_temp_c = clamped_pause;
        self.resume_temp_c = (clamped_pause - HYSTERESIS_BAND_C).max(38.0);
    }

    pub fn state(&self) -> ThermalGuardState {
        self.state
    }

    pub fn last_reading(&self) -> Option<&ThermalReading> {
        self.last_reading.as_ref()
    }

    /// Updates thermal hysteresis state (`pause >= pause_temp_c`, `resume <= resume_temp_c`).
    /// On cloud VMs/VPS instances without exposed hardware sensors (`reading == None`), keeps
    /// `ActiveCompute` so virtualized Linux nodes never false-lock.
    pub fn observe(&mut self, reading: Option<ThermalReading>) -> ThermalGuardState {
        if let Some(r) = reading {
            if r.temp_celsius.is_finite() && r.temp_celsius > -20.0 && r.temp_celsius < 150.0 {
                match self.state {
                    ThermalGuardState::ActiveCompute => {
                        if r.temp_celsius >= self.pause_temp_c {
                            self.state = ThermalGuardState::PausedCooldown;
                        }
                    }
                    ThermalGuardState::PausedCooldown => {
                        if r.temp_celsius <= self.resume_temp_c {
                            self.state = ThermalGuardState::ActiveCompute;
                        }
                    }
                }
                self.last_reading = Some(r);
            }
        }
        self.state
    }
}

/// Parses a sysfs millidegree integer (e.g. `"54200\n"` -> `54.2°C`), filtering bogus sensor values.
pub fn parse_sysfs_millidegree_temp(raw: &str) -> Option<f32> {
    let val: i64 = raw.trim().parse().ok()?;
    let celsius = if val.abs() >= 1000 {
        (val as f32) / 1000.0
    } else {
        val as f32
    };
    if (5.0..=135.0).contains(&celsius) {
        Some(celsius)
    } else {
        None
    }
}

fn is_preferred_cpu_sensor(label: &str) -> bool {
    let low = label.to_ascii_lowercase();
    low.contains("pkg")
        || low.contains("package")
        || low.contains("k10temp")
        || low.contains("coretemp")
        || low.contains("zenpower")
        || low.contains("cpu")
        || low.contains("soc")
        || low.contains("tctl")
        || low.contains("tdie")
}

/// Scans `/sys/class/hwmon` and `/sys/class/thermal` on Linux hosts and returns the hottest valid
/// CPU/SoC sensor reading (falling back to the warmest valid system thermal zone).
pub fn probe_linux_cpu_temperature() -> Option<ThermalReading> {
    let mut best_preferred: Option<ThermalReading> = None;
    let mut best_any: Option<ThermalReading> = None;

    let mut consider = |label: String, temp: f32| {
        if is_preferred_cpu_sensor(&label)
            && best_preferred
                .as_ref()
                .map(|b| temp > b.temp_celsius)
                .unwrap_or(true)
            {
                best_preferred = Some(ThermalReading {
                    sensor_label: label.clone(),
                    temp_celsius: temp,
                });
            }
        if best_any
            .as_ref()
            .map(|b| temp > b.temp_celsius)
            .unwrap_or(true)
        {
            best_any = Some(ThermalReading {
                sensor_label: label,
                temp_celsius: temp,
            });
        }
    };

    let hwmon_root = Path::new("/sys/class/hwmon");
    if let Ok(entries) = fs::read_dir(hwmon_root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let chip_name = fs::read_to_string(dir.join("name"))
                .unwrap_or_else(|_| "hwmon".to_string())
                .trim()
                .to_string();
            for idx in 1..=16usize {
                let temp_file = dir.join(format!("temp{idx}_input"));
                let Ok(raw_temp) = fs::read_to_string(&temp_file) else {
                    continue;
                };
                let Some(temp_c) = parse_sysfs_millidegree_temp(&raw_temp) else {
                    continue;
                };
                let sub_label = fs::read_to_string(dir.join(format!("temp{idx}_label")))
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let full_label = match sub_label {
                    Some(sl) => format!("{chip_name}:{sl}"),
                    None => chip_name.clone(),
                };
                consider(full_label, temp_c);
            }
        }
    }

    let thermal_root = Path::new("/sys/class/thermal");
    if let Ok(entries) = fs::read_dir(thermal_root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let fname = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if !fname.starts_with("thermal_zone") {
                continue;
            }
            let Ok(raw_temp) = fs::read_to_string(dir.join("temp")) else {
                continue;
            };
            let Some(temp_c) = parse_sysfs_millidegree_temp(&raw_temp) else {
                continue;
            };
            let zone_type = fs::read_to_string(dir.join("type"))
                .unwrap_or_else(|_| fname.to_string())
                .trim()
                .to_string();
            consider(zone_type, temp_c);
        }
    }

    best_preferred.or(best_any)
}
