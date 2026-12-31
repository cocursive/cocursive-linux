// /crates/linux-mesh-client/src/lib.rs
#![forbid(unsafe_code)]

pub mod http_tls;
pub mod protocol;
pub mod ws_quorum;

#[cfg(test)]
mod tests {
    use crate::http_tls::parse_and_enforce_zero_trust_url;
    use crate::protocol::{
        is_trusted_cocursive_https_url, is_trusted_shard_redirect_https_url,
        parse_linux_update_manifest, LinuxMeshClient, ShardEntryWire,
    };
    use linux_crypto_trust::blake3_pure::blake3_hash_hex;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn zero_trust_url_enforces_https_on_wan_and_allows_loopback_only_http() {
        assert!(parse_and_enforce_zero_trust_url("http://cocursive.com").is_err());
        assert!(parse_and_enforce_zero_trust_url("http://192.168.1.50:8080").is_err());
        assert!(parse_and_enforce_zero_trust_url("https://evil@cocursive.com").is_err());

        let pub_ep = parse_and_enforce_zero_trust_url("https://cocursive.com").expect("https");
        assert!(pub_ep.is_tls);
        assert!(!pub_ep.is_loopback);
        assert_eq!(pub_ep.port, 443);

        let lo_ep = parse_and_enforce_zero_trust_url("http://127.0.0.1:18080").expect("loopback");
        assert!(!lo_ep.is_tls);
        assert!(lo_ep.is_loopback);
        assert_eq!(lo_ep.port, 18080);
    }

    #[test]
    fn update_manifest_blocks_untrusted_domains_traversal_and_bad_sha256() {
        assert!(is_trusted_cocursive_https_url(
            "https://github.com/cocursive/cocursive-linux/releases/download/v0.5.1/cocursive-linux-x86_64.tar.gz"
        ));
        assert!(is_trusted_cocursive_https_url("https://cocursive.com/downloads/cocursive"));
        assert!(!is_trusted_cocursive_https_url("http://cocursive.com/cocursive"));
        assert!(!is_trusted_cocursive_https_url("https://github.com/evil/cocursive-linux/bin"));
        assert!(!is_trusted_cocursive_https_url("https://cocursive.com/../evil"));

        let valid_json = r#"{
            "version_code": 12,
            "version_name": "0.5.1",
            "download_url_x86_64": "https://github.com/cocursive/cocursive-linux/releases/download/v0.5.1/cocursive-x86_64.tar.gz",
            "sha256_x86_64": "436fc67aba75d63ad0118a60925c45e315a1becf7b613b4682a396b1ceb7f334",
            "github_release_url": "https://github.com/cocursive/cocursive-linux/releases/tag/v0.5.1",
            "notes": "SIMD AVX2 speedup"
        }"#;
        let parsed = parse_linux_update_manifest(valid_json, 10)
            .expect("valid manifest")
            .expect("newer version");
        assert_eq!(parsed.version_name, "0.5.1");
        assert!(parse_linux_update_manifest(valid_json, 12).unwrap().is_none());

        // Placeholder all-zero SHA-256 must be strictly rejected
        let zero_sha_json = r#"{
            "version_code": 15,
            "version_name": "0.5.2",
            "download_url_x86_64": "https://github.com/cocursive/cocursive-linux/releases/download/v0.5.2/cocursive-x86_64.tar.gz",
            "sha256_x86_64": "0000000000000000000000000000000000000000000000000000000000000000",
            "github_release_url": "https://github.com/cocursive/cocursive-linux/releases/tag/v0.5.2"
        }"#;
        assert!(
            parse_linux_update_manifest(zero_sha_json, 10).is_err(),
            "all-zero placeholder SHA-256 must be rejected"
        );

        // Pre-release honest manifest (`release_published: false`, empty SHA-256) returns Ok(None) on same version,
        // but strictly rejects if it claims a newer version_code without an authentic 64-hex SHA-256!
        let prerelease_same_ver = r#"{
            "version_code": 10,
            "version_name": "0.5.0",
            "release_published": false,
            "sha256_x86_64": "",
            "github_release_url": "https://github.com/cocursive/cocursive-linux/releases/tag/v0.5.0"
        }"#;
        assert!(parse_linux_update_manifest(prerelease_same_ver, 10)
            .expect("honest pre-release on current version")
            .is_none());
        assert!(
            parse_linux_update_manifest(prerelease_same_ver, 9).is_err(),
            "newer version_code without real SHA-256 must fail closed"
        );

        // GitHub Releases CDN redirect allowlist for BLAKE3-verified GGUF shards
        assert!(is_trusted_shard_redirect_https_url(
            "https://objects.githubusercontent.com/github-production-release-asset-2e65be/12345/layer_00.bin"
        ));
        assert!(is_trusted_shard_redirect_https_url(
            "https://release-assets.githubusercontent.com/github-production-release-asset/layer_00.bin"
        ));
        assert!(!is_trusted_shard_redirect_https_url(
            "https://evil-cdn.example.com/layer_00.bin"
        ));

        // RFC-6455 §4.2.2 canonical Sec-WebSocket-Accept vector
        assert_eq!(
            crate::ws_quorum::compute_ws_accept_header("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn resumable_shard_downloader_preserves_part_on_eof_and_resumes_http_206() {
        let true_payload = b"AMESHLYR_RESUMABLE_206_PARTIAL_CONTENT_PAYLOAD_0123456789ABCDEF";
        let true_hash = blake3_hash_hex(true_payload);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind resume mock");
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            // Connection 1: send 200 header claiming full length, then drop TCP after 24 bytes!
            let (mut s1, _) = listener.accept().unwrap();
            let mut r1 = [0u8; 1024];
            let _ = s1.read(&mut r1);
            let h1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                true_payload.len()
            );
            s1.write_all(h1.as_bytes()).unwrap();
            s1.write_all(&true_payload[..24]).unwrap();
            drop(s1);

            // Connection 2: client must send `Range: bytes=24-`, server replies 206 with tail!
            let (mut s2, _) = listener.accept().unwrap();
            let mut r2 = [0u8; 1024];
            let n2 = s2.read(&mut r2).unwrap();
            let req2 = String::from_utf8_lossy(&r2[..n2]);
            assert!(
                req2.contains("Range: bytes=24-"),
                "expected Range: bytes=24- resume header, got: {req2}"
            );
            let tail = &true_payload[24..];
            let h2 = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 24-{}/{}\r\nContent-Length: {}\r\n\r\n",
                true_payload.len() - 1,
                true_payload.len(),
                tail.len()
            );
            s2.write_all(h2.as_bytes()).unwrap();
            s2.write_all(tail).unwrap();
        });

        let tmp_dir = std::env::temp_dir().join(format!("cocursive_206_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let client = LinuxMeshClient::new(&format!("http://{addr}"), None).unwrap();
        let entry = ShardEntryWire {
            filename: "layer_05.bin".into(),
            kind: "transformer_layer".into(),
            layer_index: Some(5),
            part_index: None,
            byte_size: true_payload.len() as u64,
            blake3: true_hash,
        };
        assert!(client.download_and_verify_single_shard(&entry, &tmp_dir).unwrap());
        assert_eq!(std::fs::read(tmp_dir.join("layer_05.bin")).unwrap(), true_payload);
        let _ = server.join();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn resumable_shard_downloader_rejects_tampered_bytes_via_blake3() {
        let true_payload = b"AMESHLYR_AUTHENTIC_QUANTIZED_WEIGHTS_BLOCK_0123456789";
        let true_hash = blake3_hash_hex(true_payload);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock shard server");
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            // Serve 2 requests: 1st returns authentic bytes, 2nd returns 1-bit tampered bytes!
            for attempt in 0..2 {
                let (mut sock, _) = listener.accept().expect("accept");
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf);
                let mut body = true_payload.to_vec();
                if attempt == 1 {
                    body[10] ^= 0x01; // Flip 1 single bit!
                }
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                sock.write_all(resp.as_bytes()).unwrap();
                sock.write_all(&body).unwrap();
            }
        });

        let tmp_dir = std::env::temp_dir().join("cocursive_linux_shard_verify_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let client = LinuxMeshClient::new(&format!("http://{addr}"), None).unwrap();

        // 1. Authentic shard passes BLAKE3 and commits cleanly:
        let ok_entry = ShardEntryWire {
            filename: "layer_00.bin".into(),
            kind: "transformer_layer".into(),
            layer_index: Some(0),
            part_index: None,
            byte_size: true_payload.len() as u64,
            blake3: true_hash.clone(),
        };
        assert!(client.download_and_verify_single_shard(&ok_entry, &tmp_dir).unwrap());
        assert!(tmp_dir.join("layer_00.bin").exists());

        // 2. Tampered shard (1 bit flipped by untrusted mirror) MUST fail closed & leave zero file!
        let bad_entry = ShardEntryWire {
            filename: "layer_01.bin".into(),
            kind: "transformer_layer".into(),
            layer_index: Some(1),
            part_index: None,
            byte_size: true_payload.len() as u64,
            blake3: true_hash,
        };
        let err = client
            .download_and_verify_single_shard(&bad_entry, &tmp_dir)
            .expect_err("1-bit tampered shard must be rejected");
        assert!(err.contains("SECURITY / INTEGRITY VIOLATION"));
        assert!(!tmp_dir.join("layer_01.bin").exists());
        assert!(!tmp_dir.join("layer_01.bin.part").exists());

        let _ = server.join();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
