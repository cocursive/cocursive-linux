// /crates/linux-crypto-trust/src/ed25519_trust.rs
#![forbid(unsafe_code)]

use crate::blake3_pure::{blake3_hash_hex, bytes_to_hex, hex_to_bytes};
use linux_hardware_guard::os_affinity::{
    atomic_write_file_secure, enforce_dir_mode_0700, enforce_file_mode_0600,
};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Generates a fresh PKCS#8 v2 Ed25519 keypair, returning `(pkcs8_hex, public_key_hex)`.
pub fn generate_ed25519_keypair_hex() -> Result<(String, String), String> {
    let rng = SystemRandom::new();
    let pkcs8_doc = Ed25519KeyPair::generate_pkcs8(&rng)
        .map_err(|_| "CSPRNG failure generating Ed25519 PKCS#8 keypair".to_string())?;
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8_doc.as_ref())
        .map_err(|_| "failed to parse newly generated Ed25519 PKCS#8 document".to_string())?;
    Ok((
        bytes_to_hex(pkcs8_doc.as_ref()),
        bytes_to_hex(kp.public_key().as_ref()),
    ))
}

/// Signs `message` using a hex-encoded PKCS#8 Ed25519 private key, returning a 128-hex-char signature.
pub fn sign_ed25519_detached_hex(pkcs8_hex: &str, message: &[u8]) -> Result<String, String> {
    let pkcs8_bytes = hex_to_bytes(pkcs8_hex)?;
    let kp = Ed25519KeyPair::from_pkcs8(&pkcs8_bytes)
        .map_err(|_| "invalid Ed25519 PKCS#8 private key".to_string())?;
    let sig = kp.sign(message);
    Ok(bytes_to_hex(sig.as_ref()))
}

/// Verifies a 64-byte (`128`-hex-char) Ed25519 detached signature against a 32-byte (`64`-hex-char) public key.
pub fn verify_ed25519_detached_hex(
    public_key_hex: &str,
    message: &[u8],
    signature_hex: &str,
) -> Result<(), String> {
    let pub_bytes = hex_to_bytes(public_key_hex)?;
    if pub_bytes.len() != 32 {
        return Err(format!(
            "Ed25519 public key must be 32 bytes (got {})",
            pub_bytes.len()
        ));
    }
    let sig_bytes = hex_to_bytes(signature_hex)?;
    if sig_bytes.len() != 64 {
        return Err(format!(
            "Ed25519 signature must be 64 bytes (got {})",
            sig_bytes.len()
        ));
    }
    let verifier = UnparsedPublicKey::new(&ED25519, &pub_bytes);
    verifier
        .verify(message, &sig_bytes)
        .map_err(|_| "Ed25519 cryptographic signature verification FAILED".to_string())
}

/// Persistent Zero-Trust Ed25519 cryptographic identity for a Linux compute node.
/// Used to sign inference hop commitments (`SignedHopCommitment`) for Byzantine Canary Auditing.
#[derive(Clone, Serialize, Deserialize)]
pub struct NodeIdentity {
    pkcs8_hex: String,
    pub public_key_hex: String,
    pub fingerprint: String,
}

impl core::fmt::Debug for NodeIdentity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NodeIdentity")
            .field("pkcs8_hex", &"[REDACTED-ED25519-SECRET]")
            .field("public_key_hex", &self.public_key_hex)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}

/// Cryptographically signed hop input/output commitment preventing modified untrusted binaries
/// from repudiating poisoned tensor activations during probabilistic Canary audits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedHopCommitment {
    #[serde(alias = "request_id")]
    pub job_id: String,
    pub model_id: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub input_blake3: String,
    pub output_blake3: String,
    pub timestamp_ms: u64,
    pub signer_pubkey_hex: String,
    pub signature_hex: String,
}

impl SignedHopCommitment {
    pub fn canonical_signing_bytes(
        job_id: &str,
        model_id: &str,
        layer_start: usize,
        layer_end: usize,
        input_blake3: &str,
        output_blake3: &str,
        timestamp_ms: u64,
    ) -> Vec<u8> {
        format!(
            "cocursive-hop-v1|{job_id}|{model_id}|{layer_start}..{layer_end}|{input_blake3}|{output_blake3}|{timestamp_ms}"
        )
        .into_bytes()
    }

    pub fn verify(&self) -> Result<(), String> {
        let msg = Self::canonical_signing_bytes(
            &self.job_id,
            &self.model_id,
            self.layer_start,
            self.layer_end,
            &self.input_blake3,
            &self.output_blake3,
            self.timestamp_ms,
        );
        verify_ed25519_detached_hex(&self.signer_pubkey_hex, &msg, &self.signature_hex)
    }
}

impl NodeIdentity {
    pub fn generate_fresh() -> Result<Self, String> {
        let (pkcs8_hex, public_key_hex) = generate_ed25519_keypair_hex()?;
        let fp_hash = blake3_hash_hex(public_key_hex.as_bytes());
        let fingerprint = format!("ed25519:{}", &fp_hash[..16]);
        Ok(Self {
            pkcs8_hex,
            public_key_hex,
            fingerprint,
        })
    }

    /// Loads `node_identity.key` from disk or atomically creates a new `0600`-protected keypair.
    pub fn load_or_create(key_path: &Path) -> Result<Self, String> {
        if key_path.exists() {
            let raw = fs::read_to_string(key_path)
                .map_err(|e| format!("failed reading {}: {e}", key_path.display()))?;
            let parsed: NodeIdentity = serde_json::from_str(&raw)
                .map_err(|e| format!("corrupt node identity {}: {e}", key_path.display()))?;
            // Self-verify keypair consistency on load so tampered key files fail closed.
            let probe = b"cocursive-identity-selfcheck";
            let sig = sign_ed25519_detached_hex(&parsed.pkcs8_hex, probe)?;
            verify_ed25519_detached_hex(&parsed.public_key_hex, probe, &sig)?;
            let _ = enforce_file_mode_0600(key_path);
            return Ok(parsed);
        }

        if let Some(parent) = key_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating {}: {e}", parent.display()))?;
                let _ = enforce_dir_mode_0700(parent);
            }
        }

        let ident = Self::generate_fresh()?;
        let json = serde_json::to_string_pretty(&ident)
            .map_err(|e| format!("serialize identity failed: {e}"))?;
        atomic_write_file_secure(key_path, json.as_bytes(), true)?;
        Ok(ident)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_hop_digests(
        &self,
        job_id: &str,
        model_id: &str,
        layer_start: usize,
        layer_end: usize,
        input_blake3: &str,
        output_blake3: &str,
        timestamp_ms: u64,
    ) -> Result<SignedHopCommitment, String> {
        let msg = SignedHopCommitment::canonical_signing_bytes(
            job_id,
            model_id,
            layer_start,
            layer_end,
            input_blake3,
            output_blake3,
            timestamp_ms,
        );
        let signature_hex = sign_ed25519_detached_hex(&self.pkcs8_hex, &msg)?;
        Ok(SignedHopCommitment {
            job_id: job_id.to_string(),
            model_id: model_id.to_string(),
            layer_start,
            layer_end,
            input_blake3: input_blake3.to_string(),
            output_blake3: output_blake3.to_string(),
            timestamp_ms,
            signer_pubkey_hex: self.public_key_hex.clone(),
            signature_hex,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sign_hop(
        &self,
        job_id: &str,
        model_id: &str,
        layer_start: usize,
        layer_end: usize,
        input_bytes: &[u8],
        output_bytes: &[u8],
        timestamp_ms: u64,
    ) -> Result<SignedHopCommitment, String> {
        let input_blake3 = blake3_hash_hex(input_bytes);
        let output_blake3 = blake3_hash_hex(output_bytes);
        self.sign_hop_digests(
            job_id,
            model_id,
            layer_start,
            layer_end,
            &input_blake3,
            &output_blake3,
            timestamp_ms,
        )
    }

    /// Signs a canonical shard manifest payload offline using this Ed25519 identity.
    pub fn sign_shard_manifest(
        &self,
        source_gguf: &str,
        shards: &[(String, u64, String)],
    ) -> Result<String, String> {
        let msg = canonical_shard_manifest_message(source_gguf, shards);
        let sig = sign_ed25519_detached_hex(&self.pkcs8_hex, &msg)?;
        verify_ed25519_detached_hex(&self.public_key_hex, &msg, &sig)?;
        Ok(sig)
    }
}

/// Canonical signing payload for a model shard manifest (`source_gguf` + sorted `(filename, byte_size, blake3)`).
pub fn canonical_shard_manifest_message(
    source_gguf: &str,
    shards: &[(String, u64, String)],
) -> Vec<u8> {
    let mut sorted = shards.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out = format!("cocursive-shard-manifest-v1|{source_gguf}|count={}", sorted.len());
    for (name, size, b3) in sorted {
        out.push('|');
        out.push_str(&format!("{name}:{size}:{}", b3.to_ascii_lowercase()));
    }
    out.into_bytes()
}
