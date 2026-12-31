// /crates/linux-crypto-trust/src/lib.rs
#![forbid(unsafe_code)]

pub mod blake3_pure;
pub mod ed25519_trust;
pub mod secret_scrubber;

#[cfg(test)]
mod tests {
    use crate::blake3_pure::{blake3_hash_hex, blake3_hash_reader, constant_time_eq};
    use crate::ed25519_trust::{
        canonical_shard_manifest_message, generate_ed25519_keypair_hex,
        sign_ed25519_detached_hex, verify_ed25519_detached_hex, NodeIdentity,
    };
    use crate::secret_scrubber::{mask_bearer_token, scan_prompt_for_secrets};

    #[test]
    fn blake3_matches_official_spec_vectors_and_streaming_reader() {
        // Official BLAKE3 empty-input test vector:
        assert_eq!(
            blake3_hash_hex(b""),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // Multi-chunk (> 1024 B) streaming parity test:
        let mut big = Vec::with_capacity(95_000);
        for i in 0..95_000u32 {
            big.push((i.wrapping_mul(31) ^ (i >> 5)) as u8);
        }
        let direct = blake3_hash_hex(&big);
        let (len, streamed) = blake3_hash_reader(big.as_slice()).expect("stream reader");
        assert_eq!(len, 95_000);
        assert_eq!(direct, streamed);
        assert!(constant_time_eq(direct.as_bytes(), streamed.as_bytes()));
    }

    #[test]
    fn ed25519_manifest_and_hop_commitment_signatures_reject_tampering() {
        let (priv_hex, pub_hex) = generate_ed25519_keypair_hex().expect("generate ed25519");
        let shards = vec![
            (
                "layer_00.bin".to_string(),
                10884124u64,
                "41320ef26797934931a70e132a992921724e300370a322c5b20e3ec9c529ee67".to_string(),
            ),
            (
                "embed_tokens.bin".to_string(),
                93592600u64,
                "79d3622f1064e18681aff2f6955a3f367de263508317b9ec18b13939fadfaeaa".to_string(),
            ),
        ];
        let msg = canonical_shard_manifest_message("qwen2.5-coder-0.5b.gguf", &shards);
        let sig = sign_ed25519_detached_hex(&priv_hex, &msg).expect("sign manifest");
        verify_ed25519_detached_hex(&pub_hex, &msg, &sig).expect("verify manifest");

        // Tamper 1 byte of shard hash -> signature MUST fail closed!
        let mut tampered = shards.clone();
        tampered[0].2.replace_range(0..1, "f");
        let tampered_msg = canonical_shard_manifest_message("qwen2.5-coder-0.5b.gguf", &tampered);
        assert!(verify_ed25519_detached_hex(&pub_hex, &tampered_msg, &sig).is_err());

        // Verify NodeIdentity hop commitment signing & tamper detection:
        let tmp = std::env::temp_dir()
            .join("cocursive_linux_crypto_test")
            .join("node_identity.key");
        let _ = std::fs::remove_file(&tmp);
        let ident = NodeIdentity::load_or_create(&tmp).expect("create identity");
        let reloaded = NodeIdentity::load_or_create(&tmp).expect("reload identity");
        assert_eq!(ident.public_key_hex, reloaded.public_key_hex);

        let mut hop = ident
            .sign_hop(
                "job_123",
                "qwen2.5-coder-0.5b",
                6,
                14,
                b"input_packet",
                b"output_packet",
                1_700_000_000_000,
            )
            .expect("sign hop");
        hop.verify().expect("valid hop signature");
        hop.output_blake3 = blake3_hash_hex(b"poisoned_output");
        assert!(hop.verify().is_err(), "poisoned hop output must fail Ed25519 verification");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn client_secret_scrubber_blocks_keys_and_allows_normal_code() {
        assert_eq!(
            mask_bearer_token("ccw_0123456789abcdef0123456789abcdef"),
            "ccw_****cdef"
        );
        let safe_code = "fn binary_search(arr: &[i32], target: i32) -> Option<usize> { None }";
        assert!(scan_prompt_for_secrets(safe_code).clean);

        for leaked in [
            "Here is my key: sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345",
            "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmU=\n",
            "WORKER_TOKEN=ccw_0123456789abcdef0123456789abcdef",
            "export OPENAI_API_KEY=\"sk-proj-1234567890abcdefghijklmnop\"",
            "aws_id = AKIAIOSFODNN7EXAMPLE",
        ] {
            let verdict = scan_prompt_for_secrets(leaked);
            assert!(!verdict.clean, "must catch secret in: {leaked}");
        }
    }
}
