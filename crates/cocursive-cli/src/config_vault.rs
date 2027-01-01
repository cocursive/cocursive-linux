// /crates/cocursive-cli/src/config_vault.rs
#![forbid(unsafe_code)]

use linux_crypto_trust::secret_scrubber::mask_bearer_token;
use linux_hardware_guard::os_affinity::{
    atomic_write_file_secure, enforce_dir_mode_0700, enforce_file_mode_0600,
};
use linux_hardware_guard::topology::{canonical_platform_tag, ComputeProfile, ThreadControlConfig};
use linux_mesh_client::protocol::normalize_allowlisted_model_id;
use serde::{Deserialize, Serialize};
use std::env;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const CURRENT_LINUX_VERSION_CODE: u32 = 13;
pub const CURRENT_LINUX_VERSION_NAME: &str = env!("CARGO_PKG_VERSION");
pub const DEFAULT_SERVER_URL: &str = "https://cocursive.com";
pub const DEFAULT_MODEL_ID: &str = "qwen2.5-coder-0.5b";

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone, Debug)]
pub struct NodePaths {
    pub config_dir: PathBuf,
    pub data_dir: PathBuf,
    pub config_file: PathBuf,
    pub credentials_file: PathBuf,
    pub identity_key_file: PathBuf,
    pub status_file: PathBuf,
    pub control_file: PathBuf,
    pub lock_file: PathBuf,
    pub shards_dir: PathBuf,
    pub systemd_user_unit: PathBuf,
}

impl NodePaths {
    /// Resolves XDG-compliant rootless directories, honoring `COCURSIVE_HOME` when set (for tests,
    /// containers, or isolated multi-instance deployments).
    pub fn resolve(custom_home: Option<&Path>) -> Self {
        if let Some(root) = custom_home {
            return Self::from_base(root.join("config"), root.join("data"), root.join("systemd"));
        }
        if let Ok(env_home) = env::var("COCURSIVE_HOME") {
            let trimmed = env_home.trim();
            if !trimmed.is_empty() {
                let root = PathBuf::from(trimmed);
                return Self::from_base(root.join("config"), root.join("data"), root.join("systemd"));
            }
        }

        let home = env::var("HOME")
            .or_else(|_| env::var("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| env::temp_dir().join("cocursive_fallback_home"));

        let config_base = env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".config"));

        let data_base = env::var("XDG_DATA_HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".local").join("share"));

        let systemd_dir = config_base.join("systemd").join("user");
        Self::from_base(
            config_base.join("cocursive"),
            data_base.join("cocursive"),
            systemd_dir,
        )
    }

    fn from_base(config_dir: PathBuf, data_dir: PathBuf, systemd_dir: PathBuf) -> Self {
        Self {
            config_file: config_dir.join("config.toml"),
            credentials_file: config_dir.join("credentials.json"),
            identity_key_file: config_dir.join("node_identity.key"),
            status_file: data_dir.join("status.json"),
            control_file: data_dir.join("runtime_control.json"),
            lock_file: data_dir.join("daemon.lock"),
            shards_dir: data_dir.join("models").join("shards"),
            systemd_user_unit: systemd_dir.join("cocursive.service"),
            config_dir,
            data_dir,
        }
    }

    pub fn ensure_dirs(&self) -> Result<(), String> {
        for d in [&self.config_dir, &self.data_dir, &self.shards_dir] {
            fs::create_dir_all(d)
                .map_err(|e| format!("failed creating directory {}: {e}", d.display()))?;
        }
        let _ = enforce_dir_mode_0700(&self.config_dir);
        let _ = enforce_dir_mode_0700(&self.data_dir);
        Ok(())
    }

    /// Resolves the active verified shards directory, checking `<data_dir>/models/shards` first
    /// and `<data_dir>/shards` as a fallback so both layouts auto-discover seamlessly.
    pub fn effective_shards_dir(&self) -> PathBuf {
        if self.shards_dir.join("manifest.json").exists() {
            return self.shards_dir.clone();
        }
        let alt = self.data_dir.join("shards");
        if alt.join("manifest.json").exists() {
            return alt;
        }
        self.shards_dir.clone()
    }

    /// Resolves the canonical on-disk shards directory for an allowlisted `model_id`:
    /// - `"qwen2.5-coder-0.5b"` -> `<data_dir>/models/shards` (zero re-download for upgraded v0.6.0 nodes!)
    /// - `"qwen2.5-coder-1.5b"` / `"qwen2.5-coder-3b"` -> `<data_dir>/models/shards/<model_id>`
    pub fn shards_dir_for_model(&self, model_id: &str) -> PathBuf {
        let canon = normalize_allowlisted_model_id(model_id).unwrap_or(DEFAULT_MODEL_ID);
        if canon == DEFAULT_MODEL_ID {
            self.shards_dir.clone()
        } else {
            self.shards_dir.join(canon)
        }
    }

    pub fn effective_shards_dir_for_model(&self, model_id: &str) -> PathBuf {
        let canon = normalize_allowlisted_model_id(model_id).unwrap_or(DEFAULT_MODEL_ID);
        if canon == DEFAULT_MODEL_ID {
            self.effective_shards_dir()
        } else {
            self.shards_dir.join(canon)
        }
    }
}

pub fn detect_default_node_name() -> String {
    let raw = env::var("HOSTNAME")
        .or_else(|_| env::var("COMPUTERNAME"))
        .or_else(|_| fs::read_to_string("/etc/hostname"))
        .unwrap_or_else(|_| "linux-node".to_string());
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(36)
        .collect();
    if clean.is_empty() {
        format!("lnx-{}", std::env::consts::ARCH)
    } else {
        clean
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeConfig {
    pub server_url: String,
    pub node_name: String,
    pub region: String,
    pub mode: String,
    pub profile: String,
    /// `0` means `"auto"` (sized dynamically by `ComputeProfile` + physical cores + cgroups v2).
    pub threads: usize,
    pub cpuset: String,
    /// `0` means profile default (`35` eco, `80` balanced, `100` performance/max).
    pub cpu_limit_pct: u8,
    /// `0` means auto RAM budget respecting `/proc/meminfo` and cgroup `memory.max`.
    pub max_ram_mb: u64,
    /// `0.0` means profile default (`75°C` eco, `85°C` balanced/performance/max).
    pub max_temp_c: f32,
    pub proposals_per_thread: usize,
    pub trusted_manifest_pubkey_hex: String,
    /// Allowlisted model ID (`"qwen2.5-coder-0.5b"` | `"qwen2.5-coder-1.5b"` | `"qwen2.5-coder-3b"`).
    #[serde(default = "default_model_id")]
    pub model_id: String,
    /// Layer-range slice policy (`"auto"` or `"START..END"`, e.g. `"0..24"` or `"0..12"`).
    #[serde(default = "default_layers_spec")]
    pub layers: String,
    /// Platform power tier (`"backbone_24x7"` | `"docked_wifi_ac"` | `"battery_mobile"`).
    #[serde(default = "default_power_tier")]
    pub power_tier: String,
}

fn default_model_id() -> String {
    DEFAULT_MODEL_ID.to_string()
}

fn default_layers_spec() -> String {
    "auto".to_string()
}

fn default_power_tier() -> String {
    "backbone_24x7".to_string()
}

impl Default for NodeConfig {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_SERVER_URL.to_string(),
            node_name: detect_default_node_name(),
            region: "EuEast".to_string(),
            mode: "hybrid".to_string(),
            profile: "balanced".to_string(),
            threads: 0,
            cpuset: String::new(),
            cpu_limit_pct: 0,
            max_ram_mb: 0,
            max_temp_c: 0.0,
            proposals_per_thread: 16,
            trusted_manifest_pubkey_hex: String::new(),
            model_id: default_model_id(),
            layers: default_layers_spec(),
            power_tier: default_power_tier(),
        }
    }
}

fn escape_toml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if !c.is_control() => out.push(c),
            _ => {}
        }
    }
    out
}

fn parse_toml_rhs_value(v_raw: &str) -> String {
    let trimmed = v_raw.trim();
    if let Some(after_q) = trimmed.strip_prefix('"') {
        let mut out = String::with_capacity(after_q.len());
        let mut chars = after_q.chars();
        while let Some(c) = chars.next() {
            if c == '"' {
                break;
            }
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some(other) => out.push(other),
                    None => break,
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    if let Some(after_sq) = trimmed.strip_prefix('\'') {
        return after_sq.split('\'').next().unwrap_or("").to_string();
    }
    trimmed.split('#').next().unwrap_or("").trim().to_string()
}

impl NodeConfig {
    pub fn to_toml_string(&self) -> String {
        format!(
            "# CoCursive Linux Zero-Trust Node Configuration (v{CURRENT_LINUX_VERSION_NAME})\n\
             server_url = \"{}\"\n\
             node_name = \"{}\"\n\
             region = \"{}\"\n\
             mode = \"{}\"\n\
             profile = \"{}\"\n\
             threads = {}\n\
             cpuset = \"{}\"\n\
             cpu_limit_pct = {}\n\
             max_ram_mb = {}\n\
             max_temp_c = {:.1}\n\
             proposals_per_thread = {}\n\
             trusted_manifest_pubkey_hex = \"{}\"\n\
             model_id = \"{}\"\n\
             layers = \"{}\"\n\
             power_tier = \"{}\"\n",
            escape_toml_str(&self.server_url),
            escape_toml_str(&self.node_name),
            escape_toml_str(&self.region),
            escape_toml_str(&self.mode),
            escape_toml_str(&self.profile),
            self.threads,
            escape_toml_str(&self.cpuset),
            self.cpu_limit_pct,
            self.max_ram_mb,
            self.max_temp_c,
            self.proposals_per_thread,
            escape_toml_str(&self.trusted_manifest_pubkey_hex),
            escape_toml_str(&self.model_id),
            escape_toml_str(&self.layers),
            escape_toml_str(&self.power_tier)
        )
    }

    pub fn from_toml_str(raw: &str) -> Self {
        let mut cfg = Self::default();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('[') {
                continue;
            }
            let Some((k, v_raw)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val_owned = parse_toml_rhs_value(v_raw);
            let val = val_owned.as_str();
            match key {
                "server_url" if !val.is_empty() => cfg.server_url = val.to_string(),
                "node_name" if !val.is_empty() => cfg.node_name = val.to_string(),
                "region" if !val.is_empty() => cfg.region = val.to_string(),
                "mode" if !val.is_empty() => cfg.mode = val.to_string(),
                "profile" if !val.is_empty() => cfg.profile = val.to_string(),
                "threads" => {
                    cfg.threads = if val.eq_ignore_ascii_case("auto") {
                        0
                    } else {
                        val.parse().unwrap_or(0)
                    };
                }
                "cpuset" => cfg.cpuset = val.to_string(),
                "cpu_limit_pct" => cfg.cpu_limit_pct = val.parse().unwrap_or(0),
                "max_ram_mb" => cfg.max_ram_mb = val.parse().unwrap_or(0),
                "max_temp_c" => cfg.max_temp_c = val.parse().unwrap_or(0.0),
                "proposals_per_thread" => {
                    cfg.proposals_per_thread = val.parse::<usize>().unwrap_or(16).clamp(4, 256);
                }
                "trusted_manifest_pubkey_hex" => {
                    cfg.trusted_manifest_pubkey_hex = val.to_string();
                }
                "model_id" if !val.is_empty() => {
                    if let Ok(canon) = normalize_allowlisted_model_id(val) {
                        cfg.model_id = canon.to_string();
                    }
                }
                "layers" if !val.is_empty() => {
                    cfg.layers = val.to_string();
                }
                "power_tier" if !val.is_empty() => {
                    cfg.power_tier = val.to_string();
                }
                _ => {}
            }
        }
        cfg
    }

    pub fn load_or_default(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .map(|s| Self::from_toml_str(&s))
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
            let _ = enforce_dir_mode_0700(p);
        }
        atomic_write_bytes(path, self.to_toml_string().as_bytes(), true)
    }

    pub fn to_thread_control(&self) -> Result<ThreadControlConfig, String> {
        let profile = ComputeProfile::from_str_loose(&self.profile)?;
        Ok(ThreadControlConfig {
            profile,
            explicit_threads: (self.threads > 0).then_some(self.threads),
            explicit_cpuset: (!self.cpuset.trim().is_empty()).then(|| self.cpuset.trim().to_string()),
            explicit_cpu_limit_pct: (self.cpu_limit_pct > 0).then_some(self.cpu_limit_pct.clamp(10, 100)),
        })
    }
}

/// Scoped `MINE_ONLY` worker credentials stored with `chmod 0600`.
#[derive(Clone, Serialize, Deserialize)]
pub struct StoredCredentials {
    pub worker_token: String,
    pub account_handle: String,
    pub device_id: String,
    pub device_label: String,
    pub platform: String,
    pub paired_at_unix_ms: u64,
}

impl fmt::Debug for StoredCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredCredentials")
            .field("worker_token", &mask_bearer_token(&self.worker_token))
            .field("account_handle", &self.account_handle)
            .field("device_id", &self.device_id)
            .field("device_label", &self.device_label)
            .field("platform", &self.platform)
            .finish()
    }
}

impl StoredCredentials {
    pub fn load_optional(path: &Path) -> Option<Self> {
        let txt = fs::read_to_string(path).ok()?;
        let parsed: Self = serde_json::from_str(&txt).ok()?;
        if parsed.worker_token.trim().is_empty() {
            None
        } else {
            let _ = enforce_file_mode_0600(path);
            Some(parsed)
        }
    }

    pub fn save_secure(&self, path: &Path) -> Result<(), String> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).map_err(|e| e.to_string())?;
            let _ = enforce_dir_mode_0700(p);
        }
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        atomic_write_bytes(path, json.as_bytes(), true)
    }

    /// Overwrites credential bytes with zeros before deleting the file on disk.
    pub fn shred_and_remove(path: &Path) -> Result<bool, String> {
        if !path.exists() {
            return Ok(false);
        }
        if let Ok(meta) = fs::metadata(path) {
            let zeros = vec![0u8; (meta.len() as usize).clamp(64, 16_384)];
            if let Ok(mut f) = fs::OpenOptions::new().write(true).open(path) {
                let _ = f.write_all(&zeros);
                let _ = f.flush();
            }
        }
        fs::remove_file(path)
            .map_err(|e| format!("failed removing {}: {e}", path.display()))?;
        Ok(true)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RuntimeControlCommand {
    pub issued_unix_ms: u64,
    #[serde(default)]
    pub stop_requested: bool,
    #[serde(default)]
    pub paused: Option<bool>,
    #[serde(default)]
    pub threads: Option<usize>,
    #[serde(default)]
    pub cpu_limit_pct: Option<u8>,
    #[serde(default)]
    pub profile: Option<String>,
}

impl RuntimeControlCommand {
    /// Atomically persists a runtime control command, merging any unconsumed pending fields so
    /// back-to-back CLI commands issued `< 250 ms` apart never overwrite each other.
    pub fn write_atomic(&self, path: &Path) -> Result<(), String> {
        let mut merged = fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .unwrap_or_default();
        merged.issued_unix_ms = self.issued_unix_ms;
        if self.stop_requested {
            merged.stop_requested = true;
        }
        if self.paused.is_some() {
            merged.paused = self.paused;
        }
        if self.threads.is_some() {
            merged.threads = self.threads;
        }
        if self.cpu_limit_pct.is_some() {
            merged.cpu_limit_pct = self.cpu_limit_pct;
        }
        if self.profile.is_some() {
            merged.profile = self.profile.clone();
        }
        let json = serde_json::to_string_pretty(&merged).map_err(|e| e.to_string())?;
        atomic_write_bytes(path, json.as_bytes(), true)
    }

    pub fn take_if_present(path: &Path) -> Option<Self> {
        if !path.exists() {
            return None;
        }
        // Atomically rename before reading so a concurrent writer cannot lose updates between read and remove.
        let claim_path = path.with_file_name(format!(".runtime_control.claim.{}", std::process::id()));
        if fs::rename(path, &claim_path).is_ok() {
            let txt = fs::read_to_string(&claim_path).ok();
            let _ = fs::remove_file(&claim_path);
            return txt.and_then(|s| serde_json::from_str(&s).ok());
        }
        let txt = fs::read_to_string(path).ok()?;
        let _ = fs::remove_file(path);
        serde_json::from_str(&txt).ok()
    }

    /// Non-destructively peeks any pending runtime control command (`cocursive pause/resume/stop`)
    /// so the `< 25 ms` WS inference dispatcher thread reacts immediately even while a Policy VM
    /// tournament is still executing on the main PoUC loop thread.
    pub fn peek_if_present(path: &Path) -> Option<Self> {
        if !path.exists() {
            return None;
        }
        let txt = fs::read_to_string(path).ok()?;
        serde_json::from_str(&txt).ok()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DaemonStatusSnapshot {
    pub pid: u32,
    pub version: String,
    pub running: bool,
    pub paused: bool,
    pub started_unix_ms: u64,
    pub updated_unix_ms: u64,
    pub uptime_secs: u64,
    pub server_url: String,
    pub node_id: String,
    pub node_pubkey_fingerprint: String,
    pub platform: String,
    pub cpu_model: String,
    pub simd_features: Vec<String>,
    pub region: String,
    pub mode: String,
    pub profile: String,
    pub active_threads: usize,
    pub cpu_limit_pct: u8,
    pub rss_mb: f64,
    pub ram_cap_mb: f64,
    pub cpu_temp_c: Option<f32>,
    pub thermal_state: String,
    pub rtt_ms: f32,
    pub jitter_ms: f32,
    pub ws_quorum_connected: bool,
    pub active_regime: String,
    pub cycles_completed: u64,
    pub candidates_evaluated_total: u64,
    pub latest_evals_per_sec: f64,
    pub latest_effective_tps: f32,
    pub latest_cosine: f32,
    pub promotions_won_session: u64,
    pub verified_batches_session: u64,
    pub session_minted_micro: i64,
    pub paired: bool,
    pub account_handle: Option<String>,
    pub device_id: Option<String>,
    pub worker_token_masked: Option<String>,
    pub account_balance_micro: Option<i64>,
    pub last_event: String,
    pub tps_history: Vec<f32>,
    pub evals_sec_history: Vec<f32>,
    #[serde(default)]
    pub native_split_infer_ready: bool,
    #[serde(default)]
    pub hosted_model: Option<String>,
    #[serde(default)]
    pub hosted_layers: Option<String>,
    #[serde(default)]
    pub infer_requests_served: u64,
    #[serde(default)]
    pub infer_tokens_generated: u64,
}

impl DaemonStatusSnapshot {
    pub fn empty_stopped(cfg: &NodeConfig) -> Self {
        Self {
            pid: 0,
            version: CURRENT_LINUX_VERSION_NAME.to_string(),
            running: false,
            paused: false,
            started_unix_ms: 0,
            updated_unix_ms: now_unix_ms(),
            uptime_secs: 0,
            server_url: cfg.server_url.clone(),
            node_id: cfg.node_name.clone(),
            node_pubkey_fingerprint: String::new(),
            platform: canonical_platform_tag().to_string(),
            cpu_model: String::new(),
            simd_features: Vec::new(),
            region: cfg.region.clone(),
            mode: cfg.mode.clone(),
            profile: cfg.profile.clone(),
            active_threads: cfg.threads,
            cpu_limit_pct: cfg.cpu_limit_pct,
            rss_mb: 0.0,
            ram_cap_mb: 0.0,
            cpu_temp_c: None,
            thermal_state: "Idle".to_string(),
            rtt_ms: 0.0,
            jitter_ms: 0.0,
            ws_quorum_connected: false,
            active_regime: "TranscontinentalMobile".to_string(),
            cycles_completed: 0,
            candidates_evaluated_total: 0,
            latest_evals_per_sec: 0.0,
            latest_effective_tps: 0.0,
            latest_cosine: 0.0,
            promotions_won_session: 0,
            verified_batches_session: 0,
            session_minted_micro: 0,
            paired: false,
            account_handle: None,
            device_id: None,
            worker_token_masked: None,
            account_balance_micro: None,
            last_event: "Daemon not running".to_string(),
            tps_history: Vec::new(),
            evals_sec_history: Vec::new(),
            native_split_infer_ready: false,
            hosted_model: None,
            hosted_layers: None,
            infer_requests_served: 0,
            infer_tokens_generated: 0,
        }
    }

    pub fn write_atomic(&self, path: &Path) -> Result<(), String> {
        let json = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        atomic_write_bytes(path, json.as_bytes(), true)
    }

    pub fn load_optional(path: &Path) -> Option<Self> {
        let txt = fs::read_to_string(path).ok()?;
        serde_json::from_str(&txt).ok()
    }
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8], mode_0600: bool) -> Result<(), String> {
    atomic_write_file_secure(path, bytes, mode_0600)
}
