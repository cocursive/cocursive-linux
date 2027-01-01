// /crates/linux-mesh-client/src/protocol.rs
#![forbid(unsafe_code)]

use crate::http_tls::{
    decode_chunked_body, execute_json_request_keepalive, format_host_header, open_transport_stream,
    parse_and_enforce_zero_trust_url, read_http_response_head, runtime_linux_user_agent,
    ParsedEndpoint, TransportStream, DEFAULT_HTTP_TIMEOUT_MS,
};
use linux_compute_engine::policy_tournament::{
    AnchorRejectReason, CandidateEvaluation, CellEliteEntry, FailedHypothesis, PolicyInputs,
    PolicyProgram, RegimeCell,
};
use linux_compute_engine::qwen_mt::LayerSliceSpec;
use linux_crypto_trust::blake3_pure::{blake3_hash_reader, constant_time_eq, Blake3Streamer};
use linux_crypto_trust::ed25519_trust::{
    canonical_shard_manifest_message, verify_ed25519_detached_hex,
};
use linux_crypto_trust::secret_scrubber::mask_bearer_token;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

pub const COMPUTE_TOKEN_SYMBOL: &str = "\u{0166}";
pub const MICRO_TOKENS_PER_UNIT: i64 = 1_000_000;
/// Offline-pinned Ed25519 release manifest public key (`ed25519:4e5111ff2985ef56`) enforced automatically
/// on `cocursive.com` shard manifests so even a compromised web frontend cannot push unsigned shards.
pub const OFFICIAL_COCURSIVE_MANIFEST_PUBKEY_HEX: &str =
    "243628b31b94f63edf9b5f00c612acef440c56cee35525cb1615e9be2acc8d75";
pub const MAX_MANIFEST_SHARD_COUNT: usize = 128;
pub const MAX_SINGLE_SHARD_WIRE_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_TOTAL_MANIFEST_WIRE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

pub fn format_micro_tokens(micro: i64) -> String {
    let neg = micro < 0;
    let abs = micro.unsigned_abs();
    let whole = abs / (MICRO_TOKENS_PER_UNIT as u64);
    let frac = abs % (MICRO_TOKENS_PER_UNIT as u64);
    if neg {
        format!("-{COMPUTE_TOKEN_SYMBOL} {whole}.{frac:06}")
    } else {
        format!("{COMPUTE_TOKEN_SYMBOL} {whole}.{frac:06}")
    }
}

pub fn url_encode_query_component(raw: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

#[derive(Clone, Serialize, Deserialize)]
pub struct PairClaimResponse {
    pub worker_token: String,
    pub account_handle: String,
    pub device_id: String,
    #[serde(default, alias = "device_label")]
    pub label: String,
}

impl fmt::Debug for PairClaimResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PairClaimResponse")
            .field("worker_token", &mask_bearer_token(&self.worker_token))
            .field("account_handle", &self.account_handle)
            .field("device_id", &self.device_id)
            .field("label", &self.label)
            .finish()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerStatusResponse {
    pub account_handle: String,
    pub device_id: String,
    #[serde(default, alias = "label")]
    pub device_label: String,
    #[serde(default)]
    pub account_balance_micro: i64,
    #[serde(default)]
    pub device_earned_micro: i64,
    #[serde(default)]
    pub verified_batches: i64,
    #[serde(default)]
    pub promotions_won: i64,
    #[serde(default)]
    pub display_symbol: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForgeJobWire {
    pub weakest_cell: RegimeCell,
    #[serde(default)]
    pub telemetry: PolicyInputs,
    pub current_elite: CellEliteEntry,
    #[serde(default)]
    pub recent_failed_hypotheses: Vec<FailedHypothesis>,
    #[serde(default)]
    pub recent_failed_fingerprints: Vec<String>,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub job_nonce: Option<String>,
}

impl ForgeJobWire {
    pub fn effective_telemetry(&self) -> PolicyInputs {
        if self.telemetry.is_valid_live() {
            self.telemetry
        } else if self.current_elite.telemetry.is_valid_live() {
            self.current_elite.telemetry
        } else {
            self.weakest_cell.canonical_inputs()
        }
    }

    pub fn parsed_tabu_fingerprints(&self) -> Vec<u64> {
        self.recent_failed_fingerprints
            .iter()
            .filter_map(|hex| u64::from_str_radix(hex.trim(), 16).ok())
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForgeSubmitResponseWire {
    pub promoted: bool,
    pub target_cell: RegimeCell,
    #[serde(default)]
    pub evaluation: Option<CandidateEvaluation>,
    #[serde(default)]
    pub reject_reason: Option<AnchorRejectReason>,
    #[serde(default)]
    pub incumbent_tps: f32,
    #[serde(default)]
    pub reward_minted_micro: Option<i64>,
    #[serde(default)]
    pub account_balance_micro: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitChallengeWire {
    pub job_id: String,
    pub job_nonce: String,
    pub challenge_seed: u32,
    pub layer_index: usize,
    pub hidden_dim: usize,
    pub quant_bits: u8,
    pub error_beta: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitVerifyResponseWire {
    pub verified: bool,
    pub measured_cosine: f32,
    pub reward_minted_micro: i64,
    pub account_balance_micro: i64,
    #[serde(default)]
    pub display_symbol: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RgoTelemetryPostWire<'a> {
    pub peer_id: &'a str,
    pub rtt_ms: f32,
    pub jitter_ms: f32,
    pub upload_mbps: f32,
    pub free_ram_mb: f32,
    pub rollback_hit_rate: f32,
    pub observed_tps: f32,
    pub ema_accept_rate: f32,
    pub raw_bytes_delta: u64,
    pub wire_bytes_delta: u64,
    pub frames_delta: u64,
    pub cosine: f32,
    pub activation_steps_per_sec: f32,
    pub region: &'a str,
    pub mode: &'a str,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardEntryWire {
    pub filename: String,
    pub kind: String,
    pub layer_index: Option<usize>,
    pub part_index: Option<usize>,
    pub byte_size: u64,
    pub blake3: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ShardManifestWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub source_gguf: String,
    #[serde(default)]
    pub is_synthetic_fallback: bool,
    pub shards: Vec<ShardEntryWire>,
    #[serde(default)]
    pub ed25519_signature: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

pub const ALLOWLISTED_MODEL_IDS: [&str; 3] = [
    "qwen2.5-coder-0.5b",
    "qwen2.5-coder-1.5b",
    "qwen2.5-coder-3b",
];

/// Validates and normalizes an allowlisted canonical `model_id` (`0.5b` | `1.5b` | `3b`).
pub fn normalize_allowlisted_model_id(raw: &str) -> Result<&'static str, String> {
    let low = raw.trim().to_ascii_lowercase();
    match low.as_str() {
        "" | "0.5b" | "qwen2.5-coder-0.5b" | "qwen2.5-coder-0.5b-instruct" => {
            Ok("qwen2.5-coder-0.5b")
        }
        "1.5b" | "qwen2.5-coder-1.5b" | "qwen2.5-coder-1.5b-instruct" => {
            Ok("qwen2.5-coder-1.5b")
        }
        "3b" | "qwen2.5-coder-3b" | "qwen2.5-coder-3b-instruct" => Ok("qwen2.5-coder-3b"),
        other => Err(format!(
            "unsupported model '{other}' (allowlisted models: qwen2.5-coder-0.5b, qwen2.5-coder-1.5b, qwen2.5-coder-3b)"
        )),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelCatalogEntryWire {
    pub model_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub default_gguf: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub base_cost_micro: i64,
    pub per_token_cost_micro: i64,
    #[serde(default)]
    pub provisioned_on_server: bool,
    #[serde(default)]
    pub online_workers: usize,
    #[serde(default)]
    pub ready_for_inference: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct ModelsCatalogEnvelopeWire {
    #[serde(default)]
    models: Vec<ModelCatalogEntryWire>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedLinuxReleaseUpdate {
    pub version_code: u32,
    pub version_name: String,
    pub download_url_x86_64: String,
    pub sha256_x86_64: String,
    pub download_url_aarch64: Option<String>,
    pub sha256_aarch64: Option<String>,
    pub github_release_url: String,
    pub notes: String,
}

#[derive(Clone, Debug, Deserialize)]
struct RawLinuxVersionManifest {
    version_code: u32,
    version_name: String,
    #[serde(default)]
    release_published: Option<bool>,
    #[serde(default, alias = "download_url")]
    download_url_x86_64: Option<String>,
    #[serde(default, alias = "sha256")]
    sha256_x86_64: Option<String>,
    #[serde(default)]
    download_url_aarch64: Option<String>,
    #[serde(default)]
    sha256_aarch64: Option<String>,
    #[serde(default)]
    github_release_url: Option<String>,
    #[serde(default)]
    notes: Option<String>,
}

/// Strictly validates that an update URL uses `https://`, has zero `@` userinfo or `..` traversal,
/// and points to `cocursive.com` (`*.cocursive.com`) or `https://github.com/cocursive/...`.
pub fn is_trusted_cocursive_https_url(raw_url: &str) -> bool {
    let trimmed = raw_url.trim();
    if trimmed.len() < 12
        || trimmed
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
        || !trimmed[..8].eq_ignore_ascii_case("https://")
    {
        return false;
    }
    let after = &trimmed[8..];
    let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let auth = &after[..auth_end];
    if auth.is_empty() || auth.contains('@') {
        return false;
    }
    let host = auth.split(':').next().unwrap_or("").to_ascii_lowercase();
    let tail = &after[auth_end..];
    let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
    let path = &tail[..path_end];
    let path_low = path.to_ascii_lowercase();
    if path_low.contains("%2e")
        || path_low.contains("%2f")
        || path_low.contains("%5c")
        || path.split('/').any(|seg| seg == "..")
    {
        return false;
    }
    if host == "cocursive.com" || host.ends_with(".cocursive.com") {
        return true;
    }
    if host == "github.com" {
        if let Some(rest) = path_low.strip_prefix("/cocursive/") {
            return !rest.trim_matches('/').is_empty();
        }
    }
    false
}

/// Validates `301`/`302`/`307`/`308` redirect destinations for GGUF shard downloads
/// (`cocursive models sync`), allowing official GitHub Release asset CDNs
/// (`objects.githubusercontent.com`, `release-assets.githubusercontent.com`) in addition to
/// `cocursive.com` / `*.cocursive.com` / `github.com/cocursive/...`. Every downloaded byte is
/// still verified against the manifest's 256-bit `BLAKE3` digest before `.part` promotion.
pub fn is_trusted_shard_redirect_https_url(raw_url: &str) -> bool {
    if is_trusted_cocursive_https_url(raw_url) {
        return true;
    }
    let trimmed = raw_url.trim();
    if trimmed.len() < 16
        || trimmed
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
        || !trimmed[..8].eq_ignore_ascii_case("https://")
    {
        return false;
    }
    let after = &trimmed[8..];
    let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let auth = &after[..auth_end];
    if auth.is_empty() || auth.contains('@') {
        return false;
    }
    let host = auth.split(':').next().unwrap_or("").to_ascii_lowercase();
    let tail = &after[auth_end..];
    let path_end = tail.find(['?', '#']).unwrap_or(tail.len());
    let path = &tail[..path_end];
    let path_low = path.to_ascii_lowercase();
    if path_low.contains("%2e")
        || path_low.contains("%2f")
        || path_low.contains("%5c")
        || path.split('/').any(|seg| seg == "..")
    {
        return false;
    }
    matches!(
        host.as_str(),
        "objects.githubusercontent.com" | "release-assets.githubusercontent.com"
    )
}

/// Validates a 64-character hex digest and strictly rejects all-zero (`0{64}`) or single-character
/// placeholder strings so unpopulated manifests can never pass integrity validation.
pub fn validate_64_hex_digest(raw: &str) -> Option<String> {
    let first = raw
        .trim()
        .strip_prefix("sha256:")
        .unwrap_or(raw.trim())
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if first.len() != 64 || !first.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let first_byte = first.as_bytes()[0];
    if first.bytes().all(|b| b == first_byte) {
        return None;
    }
    Some(first)
}

pub fn parse_linux_update_manifest(
    raw_json: &str,
    current_version_code: u32,
) -> Result<Option<VerifiedLinuxReleaseUpdate>, String> {
    let raw: RawLinuxVersionManifest = serde_json::from_str(raw_json)
        .map_err(|e| format!("invalid linux version manifest JSON: {e}"))?;
    if raw.version_code == 0 {
        return Err("version_code must be > 0".to_string());
    }
    let clean_name: String = raw
        .version_name
        .trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(32)
        .collect();
    if clean_name.is_empty() {
        return Err("version_name cannot be empty".to_string());
    }

    let dl_x64 = raw.download_url_x86_64.unwrap_or_else(|| {
        format!(
            "https://github.com/cocursive/cocursive-linux/releases/download/v{clean_name}/cocursive-linux-x86_64.tar.gz"
        )
    });
    if !is_trusted_cocursive_https_url(&dl_x64) {
        return Err(format!("untrusted update URL '{dl_x64}'"));
    }
    let raw_sha_x64 = raw.sha256_x86_64.as_deref().map(str::trim).unwrap_or("");
    let raw_sha_arm = raw.sha256_aarch64.as_deref().map(str::trim).unwrap_or("");

    // Any non-empty digest MUST be a valid non-trivial 64-hex SHA-256 (rejects `0{64}` everywhere).
    let validated_x64 = if raw_sha_x64.is_empty() {
        None
    } else {
        Some(
            validate_64_hex_digest(raw_sha_x64).ok_or_else(|| {
                "invalid or placeholder 64-hex sha256_x86_64 digest".to_string()
            })?,
        )
    };
    let validated_arm = if raw_sha_arm.is_empty() {
        None
    } else {
        Some(
            validate_64_hex_digest(raw_sha_arm).ok_or_else(|| {
                "invalid or placeholder 64-hex sha256_aarch64 digest".to_string()
            })?,
        )
    };

    let dl_arm = match raw.download_url_aarch64 {
        Some(u) if !u.trim().is_empty() => {
            if !is_trusted_cocursive_https_url(&u) {
                return Err(format!("untrusted aarch64 update URL '{u}'"));
            }
            Some(u)
        }
        _ => None,
    };

    let gh_url = raw.github_release_url.unwrap_or_else(|| {
        format!("https://github.com/cocursive/cocursive-linux/releases/tag/v{clean_name}")
    });
    if !is_trusted_cocursive_https_url(&gh_url) {
        return Err(format!("untrusted github_release_url '{gh_url}'"));
    }

    // If the server is on the same/older version OR explicitly marks the initial release as not yet
    // published (`release_published: false` with empty SHA-256 on matching version), report up-to-date.
    if raw.version_code <= current_version_code {
        return Ok(None);
    }

    // Fail-closed for any newer version (`version_code > current_version_code`): an update can NEVER
    // be surfaced without an authentic 64-hex SHA-256 digest!
    if raw.release_published == Some(false) {
        return Err(
            "manifest advertises newer version_code while release_published is false".to_string(),
        );
    }
    let sha_x64 = validated_x64.ok_or_else(|| {
        "missing, invalid, or placeholder 64-hex sha256_x86_64 digest".to_string()
    })?;
    if dl_arm.is_some() && validated_arm.is_none() {
        return Err("missing 64-hex sha256_aarch64 digest for download_url_aarch64".to_string());
    }
    let sha_arm = validated_arm;

    Ok(Some(VerifiedLinuxReleaseUpdate {
        version_code: raw.version_code,
        version_name: clean_name,
        download_url_x86_64: dl_x64,
        sha256_x86_64: sha_x64,
        download_url_aarch64: dl_arm,
        sha256_aarch64: sha_arm,
        github_release_url: gh_url,
        notes: raw
            .notes
            .unwrap_or_default()
            .chars()
            .filter(|c| !c.is_control() || *c == '\n')
            .take(320)
            .collect(),
    }))
}

fn is_safe_shard_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && (name.ends_with(".bin") || name.ends_with(".json"))
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Determines whether a manifest shard entry is required for a bounded `LayerSliceSpec`.
pub fn is_shard_required_for_slice(
    entry: &ShardEntryWire,
    slice_spec: LayerSliceSpec,
    total_layers: usize,
) -> bool {
    match slice_spec {
        LayerSliceSpec::Auto => true,
        LayerSliceSpec::Range { start, end } => {
            let fname = entry.filename.as_str();
            if fname == "embed_tokens.bin" || entry.kind == "embed_tokens" {
                start == 0
            } else if entry.kind == "transformer_layer" || fname.starts_with("layer_") {
                if let Some(l) = entry.layer_index {
                    l >= start && l < end
                } else {
                    true
                }
            } else if entry.kind == "partitioned_lm_head"
                || entry.kind == "bpe_tokenizer"
                || fname.starts_with("norm_lm_head_part")
                || fname == "tokenizer.json"
            {
                end >= total_layers
            } else {
                true
            }
        }
    }
}

/// Zero-Trust HTTPS & Shard Sync client for Linux CoCursive nodes with persistent `Keep-Alive` pooling.
pub struct LinuxMeshClient {
    endpoint: ParsedEndpoint,
    keepalive_conn: Option<TransportStream>,
    worker_token: Option<String>,
    trusted_manifest_pubkey_hex: Option<String>,
    timeout_ms: u64,
    ewma_rtt_ms: f32,
    ewma_jitter_ms: f32,
}

impl LinuxMeshClient {
    pub fn new(server_url: &str, worker_token: Option<String>) -> Result<Self, String> {
        let endpoint = parse_and_enforce_zero_trust_url(server_url)?;
        let clean_tok = worker_token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        let host_low = endpoint.host.to_ascii_lowercase();
        let default_pinned_key = (host_low == "cocursive.com"
            || host_low.ends_with(".cocursive.com"))
        .then(|| OFFICIAL_COCURSIVE_MANIFEST_PUBKEY_HEX.to_string());
        Ok(Self {
            endpoint,
            keepalive_conn: None,
            worker_token: clean_tok,
            trusted_manifest_pubkey_hex: default_pinned_key,
            timeout_ms: DEFAULT_HTTP_TIMEOUT_MS,
            ewma_rtt_ms: 28.0,
            ewma_jitter_ms: 4.5,
        })
    }

    pub fn endpoint(&self) -> &ParsedEndpoint {
        &self.endpoint
    }

    pub fn set_trusted_manifest_pubkey(&mut self, pubkey_hex: Option<String>) {
        self.trusted_manifest_pubkey_hex = pubkey_hex.filter(|s| !s.trim().is_empty());
    }

    pub fn observed_rtt_and_jitter(&self) -> (f32, f32) {
        (self.ewma_rtt_ms, self.ewma_jitter_ms)
    }

    fn record_rtt(&mut self, sample_ms: f32) {
        if sample_ms.is_finite() && sample_ms > 0.1 {
            let clamped = sample_ms.clamp(0.2, 5_000.0);
            let delta = (clamped - self.ewma_rtt_ms).abs();
            self.ewma_rtt_ms = 0.75 * self.ewma_rtt_ms + 0.25 * clamped;
            self.ewma_jitter_ms = 0.78 * self.ewma_jitter_ms + 0.22 * delta;
        }
    }

    fn json_req(
        &mut self,
        method: &str,
        path_and_query: &str,
        use_auth: bool,
        json_body: Option<&str>,
        timeout_ms: u64,
    ) -> Result<(u16, Vec<u8>), String> {
        let tok = if use_auth {
            self.worker_token.as_deref()
        } else {
            None
        };
        let (status, body, rtt) = execute_json_request_keepalive(
            &self.endpoint,
            &mut self.keepalive_conn,
            method,
            path_and_query,
            tok,
            json_body,
            timeout_ms,
        )?;
        self.record_rtt(rtt);
        Ok((status, body))
    }

    fn parse_api_error(status: u16, body: &[u8]) -> String {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) {
            if let Some(msg) = v.get("error").and_then(|e| e.as_str()) {
                return format!("HTTP {status}: {msg}");
            }
        }
        format!(
            "HTTP {status}: {}",
            String::from_utf8_lossy(&body[..body.len().min(200)])
        )
    }

    pub fn claim_pairing_code(
        &mut self,
        pairing_code: &str,
        device_name: &str,
        platform: &str,
    ) -> Result<PairClaimResponse, String> {
        self.claim_pairing_code_with_identity(pairing_code, device_name, platform, None)
    }

    /// Claims a 6-character pairing code and optionally registers the node's Ed25519 public key
    /// (`public_key_ed25519`) so future signed inference hop commitments map to this `device_id`.
    pub fn claim_pairing_code_with_identity(
        &mut self,
        pairing_code: &str,
        device_name: &str,
        platform: &str,
        public_key_ed25519: Option<&str>,
    ) -> Result<PairClaimResponse, String> {
        let mut obj = serde_json::json!({
            "pairing_code": pairing_code.trim(),
            "device_name": device_name.trim(),
            "platform": platform.trim(),
        });
        if let Some(pk) = public_key_ed25519.map(str::trim).filter(|s| s.len() == 64) {
            obj["public_key_ed25519"] = serde_json::Value::String(pk.to_ascii_lowercase());
        }
        let payload = obj.to_string();
        let (status, body) = self.json_req(
            "POST",
            "/api/miner/pair/claim",
            false,
            Some(&payload),
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        let resp: PairClaimResponse = serde_json::from_slice(&body)
            .map_err(|e| format!("failed parsing pair/claim JSON: {e}"))?;
        self.worker_token = Some(resp.worker_token.clone());
        Ok(resp)
    }

    /// Announces or backfills the worker's 32-byte `Ed25519` public key (`64` lowercase hex chars)
    /// via `POST /api/miner/worker/pubkey` so pre-existing `v0.5.0` paired nodes upgraded to `v0.6.0`
    /// bind their signing key once if `NULL` (server fails closed on mismatch if already bound).
    pub fn announce_worker_pubkey(&mut self, public_key_ed25519: &str) -> Result<(), String> {
        if self.worker_token.is_none() {
            return Err("cannot announce worker pubkey without paired worker_token".to_string());
        }
        let pk = public_key_ed25519.trim().to_ascii_lowercase();
        if pk.len() != 64 || !pk.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid 64-hex Ed25519 public key".to_string());
        }
        let payload = serde_json::json!({
            "public_key_ed25519": pk,
        })
        .to_string();
        let (status, body) = self.json_req(
            "POST",
            "/api/miner/worker/pubkey",
            true,
            Some(&payload),
            self.timeout_ms,
        )?;
        if status == 200 || status == 404 {
            return Ok(());
        }
        Err(Self::parse_api_error(status, &body))
    }

    pub fn fetch_worker_status(&mut self) -> Result<WorkerStatusResponse, String> {
        if self.worker_token.is_none() {
            return Err(
                "node is not paired with an account (run `cocursive pair <CODE>`)".to_string(),
            );
        }
        let (status, body) = self.json_req(
            "GET",
            "/api/miner/worker/status",
            true,
            None,
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| format!("parse worker/status failed: {e}"))
    }

    pub fn fetch_forge_job(
        &mut self,
        node_id: &str,
        platform: &str,
        region: &str,
    ) -> Result<ForgeJobWire, String> {
        let enc_node = url_encode_query_component(node_id);
        let enc_plat = url_encode_query_component(platform);
        let enc_reg = url_encode_query_component(region);
        let path = format!(
            "/api/apk-forge/job?node_id={enc_node}&platform={enc_plat}&region={enc_reg}"
        );
        let (status, body) = self.json_req("GET", &path, true, None, self.timeout_ms)?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| format!("parse apk-forge/job failed: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_forge_candidate(
        &mut self,
        target_cell: RegimeCell,
        candidate: &PolicyProgram,
        node_id: &str,
        platform: &str,
        region: &str,
        rss_mb: f32,
        job_id: Option<&str>,
        job_nonce: Option<&str>,
    ) -> Result<ForgeSubmitResponseWire, String> {
        let mut obj = serde_json::json!({
            "target_cell": target_cell,
            "candidate": candidate,
            "node_id": node_id,
            "platform": platform,
            "region": region,
            "abi": std::env::consts::ARCH,
            "rss_mb": rss_mb,
        });
        if let (Some(jid), Some(jnonce)) = (job_id, job_nonce) {
            obj["job_id"] = serde_json::Value::String(jid.to_string());
            obj["job_nonce"] = serde_json::Value::String(jnonce.to_string());
        }
        let body_str = obj.to_string();
        let (status, body) = self.json_req(
            "POST",
            "/api/apk-forge/submit",
            true,
            Some(&body_str),
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| format!("parse apk-forge/submit failed: {e}"))
    }

    pub fn fetch_split_challenge(&mut self) -> Result<SplitChallengeWire, String> {
        let (status, body) = self.json_req(
            "GET",
            "/api/miner/split-challenge",
            true,
            None,
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| format!("parse split-challenge failed: {e}"))
    }

    pub fn submit_split_verify(
        &mut self,
        chal: &SplitChallengeWire,
        wire_hex: &str,
    ) -> Result<SplitVerifyResponseWire, String> {
        if self.worker_token.is_none() {
            return Err("split-verify requires a paired worker token".to_string());
        }
        let payload = serde_json::json!({
            "job_id": chal.job_id,
            "job_nonce": chal.job_nonce,
            "challenge_seed": chal.challenge_seed,
            "layer_index": chal.layer_index,
            "wire_hex": wire_hex,
        })
        .to_string();
        let (status, body) = self.json_req(
            "POST",
            "/api/miner/split-verify",
            true,
            Some(&payload),
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        serde_json::from_slice(&body).map_err(|e| format!("parse split-verify failed: {e}"))
    }

    pub fn post_rgo_telemetry(&mut self, sample: &RgoTelemetryPostWire<'_>) -> Result<(), String> {
        let payload = serde_json::to_string(sample).map_err(|e| e.to_string())?;
        let (status, body) = self.json_req(
            "POST",
            "/api/rgo-telemetry",
            false,
            Some(&payload),
            self.timeout_ms,
        )?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        Ok(())
    }

    pub fn check_linux_update(
        &mut self,
        current_version_code: u32,
    ) -> Result<Option<VerifiedLinuxReleaseUpdate>, String> {
        let (status, body) =
            self.json_req("GET", "/api/linux/version", false, None, 6_000)?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        let text = String::from_utf8_lossy(&body);
        parse_linux_update_manifest(&text, current_version_code)
    }

    pub fn fetch_models_catalog(&mut self) -> Result<Vec<ModelCatalogEntryWire>, String> {
        let (status, body) =
            self.json_req("GET", "/api/models/catalog", false, None, self.timeout_ms)?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        if let Ok(env) = serde_json::from_slice::<ModelsCatalogEnvelopeWire>(&body) {
            if !env.models.is_empty() {
                return Ok(env.models);
            }
        }
        serde_json::from_slice::<Vec<ModelCatalogEntryWire>>(&body)
            .map_err(|e| format!("failed parsing /api/models/catalog: {e}"))
    }

    pub fn fetch_and_verify_shard_manifest(&mut self) -> Result<ShardManifestWire, String> {
        self.fetch_and_verify_shard_manifest_for_model("qwen2.5-coder-0.5b")
    }

    pub fn fetch_and_verify_shard_manifest_for_model(
        &mut self,
        model_id: &str,
    ) -> Result<ShardManifestWire, String> {
        let canon = normalize_allowlisted_model_id(model_id)?;
        let path = if canon == "qwen2.5-coder-0.5b" {
            "/api/shards/manifest".to_string()
        } else {
            format!(
                "/api/shards/manifest?model={}",
                url_encode_query_component(canon)
            )
        };
        let (status, body) = self.json_req("GET", &path, false, None, self.timeout_ms)?;
        if status != 200 {
            return Err(Self::parse_api_error(status, &body));
        }
        let mut manifest: ShardManifestWire = serde_json::from_slice(&body)
            .map_err(|e| format!("failed parsing {path}: {e}"))?;
        if manifest.model_id.is_none() {
            manifest.model_id = Some(canon.to_string());
        }

        if manifest.shards.is_empty() || manifest.shards.len() > MAX_MANIFEST_SHARD_COUNT {
            return Err(format!(
                "manifest rejected: shard count ({}) outside safety bounds (1..={MAX_MANIFEST_SHARD_COUNT})",
                manifest.shards.len()
            ));
        }

        let mut total_manifest_bytes = 0u64;
        let mut seen_names = std::collections::BTreeSet::new();
        for s in &manifest.shards {
            if !is_safe_shard_filename(&s.filename) {
                return Err(format!(
                    "manifest rejected: invalid shard filename '{}'",
                    s.filename
                ));
            }
            if !seen_names.insert(s.filename.clone()) {
                return Err(format!(
                    "manifest rejected: duplicate shard filename '{}'",
                    s.filename
                ));
            }
            if s.byte_size == 0 || s.byte_size > MAX_SINGLE_SHARD_WIRE_BYTES {
                return Err(format!(
                    "manifest rejected: shard '{}' byte_size ({}) outside safety bounds (1..={MAX_SINGLE_SHARD_WIRE_BYTES})",
                    s.filename, s.byte_size
                ));
            }
            total_manifest_bytes = total_manifest_bytes
                .checked_add(s.byte_size)
                .filter(|&tot| tot <= MAX_TOTAL_MANIFEST_WIRE_BYTES)
                .ok_or_else(|| {
                    format!(
                        "manifest rejected: aggregate shard bytes exceed {MAX_TOTAL_MANIFEST_WIRE_BYTES} B disk safety cap"
                    )
                })?;
            if validate_64_hex_digest(&s.blake3).is_none() {
                return Err(format!(
                    "manifest rejected: invalid 64-hex BLAKE3 digest on '{}'",
                    s.filename
                ));
            }
        }

        if let Some(ref pubkey) = self.trusted_manifest_pubkey_hex {
            let sig = manifest.ed25519_signature.as_deref().ok_or_else(|| {
                "trusted Ed25519 manifest key configured, but server manifest lacks ed25519_signature"
                    .to_string()
            })?;
            let tuples: Vec<(String, u64, String)> = manifest
                .shards
                .iter()
                .map(|s| (s.filename.clone(), s.byte_size, s.blake3.clone()))
                .collect();
            let msg = canonical_shard_manifest_message(&manifest.source_gguf, &tuples);
            verify_ed25519_detached_hex(pubkey, &msg, sig)?;
        }

        Ok(manifest)
    }

    /// Resumable HTTP `206 Range` shard downloader with:
    /// - Automatic preservation & multi-attempt resume of `.part` files across premature network EOFs (`total_bytes < entry.byte_size`);
    /// - Support for domain-allowlisted `301`/`302`/`307`/`308` CDN redirects and `Transfer-Encoding: chunked`;
    /// - Mandatory **pre-commit BLAKE3 verification** + `fsync` before atomic promotion (deleting `.part` ONLY on actual hash mismatch or overflow).
    pub fn download_and_verify_single_shard(
        &self,
        entry: &ShardEntryWire,
        shards_dir: &Path,
    ) -> Result<bool, String> {
        self.download_and_verify_single_shard_for_model("qwen2.5-coder-0.5b", entry, shards_dir)
    }

    pub fn download_and_verify_single_shard_for_model(
        &self,
        model_id: &str,
        entry: &ShardEntryWire,
        shards_dir: &Path,
    ) -> Result<bool, String> {
        let canon = normalize_allowlisted_model_id(model_id)?;
        if !is_safe_shard_filename(&entry.filename) {
            return Err(format!("refusing invalid shard filename '{}'", entry.filename));
        }
        if entry.byte_size == 0 || entry.byte_size > MAX_SINGLE_SHARD_WIRE_BYTES {
            return Err(format!(
                "refusing shard '{}' with byte_size ({}) outside safety cap ({MAX_SINGLE_SHARD_WIRE_BYTES} B)",
                entry.filename, entry.byte_size
            ));
        }
        let expected_hash = entry.blake3.trim().to_ascii_lowercase();
        fs::create_dir_all(shards_dir)
            .map_err(|e| format!("create shards dir failed: {e}"))?;

        let final_path = shards_dir.join(&entry.filename);
        if final_path.exists() {
            let f = File::open(&final_path).map_err(|e| e.to_string())?;
            let (len, hash) = blake3_hash_reader(f)?;
            if len == entry.byte_size
                && constant_time_eq(hash.as_bytes(), expected_hash.as_bytes())
            {
                return Ok(false); // Already cached & cryptographically intact
            }
            let _ = fs::remove_file(&final_path);
        }

        let part_path = shards_dir.join(format!("{}.part", entry.filename));
        let ua = runtime_linux_user_agent();

        for _attempt in 0..3usize {
            let mut resume_offset = if part_path.exists() {
                fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            if resume_offset > entry.byte_size {
                let _ = fs::remove_file(&part_path);
                resume_offset = 0;
            }
            if resume_offset == entry.byte_size && entry.byte_size > 0 {
                break;
            }

            let mut target_ep = self.endpoint.clone();
            let mut target_path = if canon == "qwen2.5-coder-0.5b" {
                format!("{}/api/shards/{}", self.endpoint.base_path, entry.filename)
            } else {
                format!(
                    "{}/api/shards/{canon}/{}",
                    self.endpoint.base_path, entry.filename
                )
            };

            // Follow up to 2 domain-allowlisted HTTPS redirects (e.g. Cloudflare R2 / GitHub Releases)
            let mut redirected_head = None;
            for _redir in 0..=2usize {
                let mut stream = open_transport_stream(&target_ep, 30_000)?;
                let host_hdr = format_host_header(&target_ep);
                let range_hdr = if resume_offset > 0 {
                    format!("Range: bytes={resume_offset}-\r\n")
                } else {
                    String::new()
                };
                let req = format!(
                    "GET {target_path} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: {ua}\r\n{range_hdr}Connection: close\r\n\r\n"
                );
                stream
                    .write_all(req.as_bytes())
                    .and_then(|_| stream.flush())
                    .map_err(|e| format!("shard request write error: {e}"))?;

                let head = read_http_response_head(&mut stream)?;
                if matches!(head.status_code, 301 | 302 | 307 | 308) {
                    let loc = head
                        .header_val("location")
                        .ok_or_else(|| "redirect response missing Location header".to_string())?;
                    if !target_ep.is_loopback && !is_trusted_shard_redirect_https_url(loc) {
                        return Err(format!("refusing untrusted shard redirect URL '{loc}'"));
                    }
                    let next_ep = parse_and_enforce_zero_trust_url(loc)?;
                    let path_start = loc
                        .find("://")
                        .and_then(|i| loc[i + 3..].find('/').map(|j| i + 3 + j));
                    target_path = path_start
                        .map(|idx| loc[idx..].to_string())
                        .unwrap_or_else(|| "/".to_string());
                    target_ep = ParsedEndpoint {
                        base_path: String::new(),
                        ..next_ep
                    };
                    continue;
                }
                redirected_head = Some((head, stream));
                break;
            }

            let (head, mut stream) = redirected_head
                .ok_or_else(|| "too many redirects while downloading shard".to_string())?;

            if head.status_code == 416 {
                let _ = fs::remove_file(&part_path);
                continue;
            }

            let mut part_file = if head.status_code == 206 && resume_offset > 0 {
                OpenOptions::new()
                    .append(true)
                    .open(&part_path)
                    .map_err(|e| format!("reopen .part failed: {e}"))?
            } else if head.status_code == 200 {
                resume_offset = 0;
                File::create(&part_path).map_err(|e| format!("create .part failed: {e}"))?
            } else {
                return Err(format!(
                    "shard '{}' download failed with HTTP {}",
                    entry.filename, head.status_code
                ));
            };

            let max_remaining = entry.byte_size.saturating_sub(resume_offset);
            let is_chunked = head
                .header_val("transfer-encoding")
                .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

            if is_chunked {
                let decoded = decode_chunked_body(
                    &head.leftover_body,
                    &mut stream,
                    (max_remaining as usize).saturating_add(1024),
                )?;
                let take = (decoded.len() as u64).min(max_remaining) as usize;
                part_file
                    .write_all(&decoded[..take])
                    .map_err(|e| e.to_string())?;
            } else {
                let mut written = 0u64;
                if !head.leftover_body.is_empty() {
                    let take = (head.leftover_body.len() as u64).min(max_remaining) as usize;
                    part_file
                        .write_all(&head.leftover_body[..take])
                        .map_err(|e| e.to_string())?;
                    written += take as u64;
                }
                let mut buf = vec![0u8; 64 * 1024];
                while written < max_remaining {
                    let want = ((max_remaining - written) as usize).min(buf.len());
                    match stream.read(&mut buf[..want]) {
                        Ok(0) => break, // Premature EOF: break cleanly and preserve `.part` for next resume iteration!
                        Ok(n) => {
                            part_file
                                .write_all(&buf[..n])
                                .map_err(|e| format!("write .part failed: {e}"))?;
                            written += n as u64;
                        }
                        Err(e) => {
                            let _ = part_file.flush();
                            let _ = part_file.sync_all();
                            return Err(format!(
                                "shard stream interrupted at {} / {} B (.part preserved for HTTP 206 resume): {e}",
                                resume_offset + written,
                                entry.byte_size
                            ));
                        }
                    }
                }
            }
            part_file.flush().map_err(|e| e.to_string())?;
            part_file.sync_all().map_err(|e| e.to_string())?;
            drop(part_file);

            let now_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
            if now_len >= entry.byte_size {
                break;
            }
        }

        let current_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        if current_len < entry.byte_size {
            // Incomplete transfer, NOT cryptographic tampering: preserve `.part` so resume succeeds!
            return Err(format!(
                "incomplete shard transfer on '{}': received {} / {} B (.part preserved on disk for HTTP 206 resume)",
                entry.filename, current_len, entry.byte_size
            ));
        }

        // Full byte count reached -> run mandatory Zero-Trust BLAKE3 verification BEFORE atomic rename!
        let mut v_reader = File::open(&part_path).map_err(|e| e.to_string())?;
        let mut streamer = Blake3Streamer::new();
        let mut total_bytes = 0u64;
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = v_reader.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            streamer.update(&buf[..n]);
            total_bytes += n as u64;
        }
        drop(v_reader);
        let actual_hash = streamer.finalize_hex();

        if total_bytes != entry.byte_size
            || !constant_time_eq(actual_hash.as_bytes(), expected_hash.as_bytes())
        {
            // Full file arrived with wrong BLAKE3 digest -> genuine corruption/tampering, delete `.part` immediately!
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "SECURITY / INTEGRITY VIOLATION on '{}': expected {} B BLAKE3 {}, got {} B BLAKE3 {}",
                entry.filename, entry.byte_size, expected_hash, total_bytes, actual_hash
            ));
        }

        fs::rename(&part_path, &final_path)
            .map_err(|e| format!("atomic rename to {} failed: {e}", final_path.display()))?;
        Ok(true)
    }
}
