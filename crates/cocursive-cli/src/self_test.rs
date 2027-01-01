// /crates/cocursive-cli/src/self_test.rs
#![forbid(unsafe_code)]

use crate::config_vault::{NodeConfig, NodePaths, StoredCredentials};
use crate::daemon_loop::{run_node_daemon, StartOptions};
use linux_compute_engine::policy_tournament::{
    evaluate_full_8trial_suite, CellEliteEntry, PolicyProgram, RegimeCell,
};
use linux_crypto_trust::blake3_pure::blake3_hash_hex;
use linux_crypto_trust::ed25519_trust::NodeIdentity;
use linux_crypto_trust::secret_scrubber::scan_prompt_for_secrets;
use linux_mesh_client::protocol::{LinuxMeshClient, ShardEntryWire};
use linux_mesh_client::ws_quorum::compute_ws_accept_header;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SelfTestReport {
    pub passed: bool,
    pub identity_fingerprint: String,
    pub paired_device_id: String,
    pub ws_quorum_upgraded: bool,
    pub cycles_completed: u64,
    pub candidates_evaluated: u64,
    pub promotions_won: u64,
    pub minted_micro: i64,
    pub blake3_tamper_rejected: bool,
    pub secret_scrubber_blocked: bool,
}

fn read_complete_http_request(stream: &mut std::net::TcpStream) -> Option<Vec<u8>> {
    let mut acc = Vec::with_capacity(4096);
    let mut chunk = [0u8; 8192];
    let mut header_end_opt: Option<usize> = None;
    let mut expected_body_len = 0usize;

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                acc.extend_from_slice(&chunk[..n]);
                if header_end_opt.is_none() {
                    if let Some(pos) = acc.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_end = pos + 4;
                        header_end_opt = Some(hdr_end);
                        let hdr_str = String::from_utf8_lossy(&acc[..pos]);
                        for line in hdr_str.lines() {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    expected_body_len = v.trim().parse::<usize>().unwrap_or(0);
                                }
                            }
                        }
                    }
                }
                if let Some(hdr_end) = header_end_opt {
                    if acc.len() >= hdr_end.saturating_add(expected_body_len) {
                        return Some(acc);
                    }
                }
                if acc.len() > 262_144 {
                    return None;
                }
            }
            Err(_) => break,
        }
    }
    header_end_opt.map(|_| acc)
}
/// 1. Ed25519 node identity + `0600` credential pairing (`POST /api/miner/pair/claim`);
/// 2. WebSocket `/ws/signal` 101 Switching Protocols + FWHT quorum proof;
/// 3. Hybrid daemon cycles: Split-Challenge (`+0.05 Ŧ`) + 4-thread Policy VM Tournament (`+0.30 Ŧ`);
/// 4. Resumable HTTP shard download + BLAKE3 tamper rejection;
/// 5. Client-side secret scrubber verification.
pub fn run_full_zero_trust_self_test() -> Result<SelfTestReport, String> {
    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("self-test bind failed: {e}"))?;
    let _ = listener.set_nonblocking(true);
    let addr = listener.local_addr().map_err(|e| e.to_string())?;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop_flag);
    let ws_upgraded_flag = Arc::new(AtomicBool::new(false));
    let ws_srv = Arc::clone(&ws_upgraded_flag);

    let authentic_shard = b"AMESHLYR_SELF_TEST_SHARD_PAYLOAD_0123456789ABCDEF";
    let authentic_shard_b3 = blake3_hash_hex(authentic_shard);

    let server_thread = std::thread::spawn(move || {
        let cell = RegimeCell::TranscontinentalMobile;
        let telem = cell.canonical_inputs();
        let g0 = PolicyProgram::baseline_g0();
        let g0_ev = evaluate_full_8trial_suite(&g0, cell, &telem, &[]).expect("seed G0");
        let mut incumbent = CellEliteEntry {
            cell,
            telemetry: telem,
            program: g0,
            active_outputs: g0_ev.outputs,
            anchor_cosine: g0_ev.anchor_cosine,
            effective_tokens_per_sec: g0_ev.effective_tokens_per_sec,
            vm_steps: g0_ev.vm_steps,
            promotions_count: 0,
            samples_ingested: 0,
            forge_evaluations: 0,
            telemetry_window: Vec::new(),
        };
        let mut balance_micro = 0i64;
        let mut batches = 0i64;
        let mut promos = 0i64;
        let mut open_ws_sockets: Vec< std::net::TcpStream > = Vec::new();

        while !stop_srv.load(Ordering::Relaxed) {
            let mut stream = match listener.accept() {
                Ok((s, _)) => s,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(_) => break,
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(Duration::from_millis(2_000)));

            let Some(raw_bytes) = read_complete_http_request(&mut stream) else {
                continue;
            };
            let req = String::from_utf8_lossy(&raw_bytes);
            let first = req.lines().next().unwrap_or("");

            if first.starts_with("GET /ws/signal") {
                let ws_key = req
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        if k.trim().eq_ignore_ascii_case("sec-websocket-key") {
                            Some(v.trim())
                        } else {
                            None
                        }
                    })
                    .unwrap_or("");
                let accept_val = compute_ws_accept_header(ws_key);
                let resp_101 = format!(
                    "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept_val}\r\n\r\n"
                );
                let _ = stream.write_all(resp_101.as_bytes());
                let _ = stream.flush();
                // Read the masked Register frame across possible TCP segments
                let mut ws_total = 0usize;
                let mut ws_buf = [0u8; 4096];
                while ws_total <= 64 {
                    match stream.read(&mut ws_buf) {
                        Ok(0) | Err(_) => break,
                        Ok(wn) => ws_total += wn,
                    }
                }
                if ws_total > 64 {
                    ws_srv.store(true, Ordering::SeqCst);
                }
                // Stream several unmasked server MetronomePulse frames + an RFC-6455 Ping("ping-42")
                for ep_num in 1..=6u64 {
                    let pulse = format!(
                        "{{\"type\":\"metronome_pulse\",\"epoch\":{ep_num},\"tick_interval_ms\":80,\"in_flight_superframes\":4}}"
                    );
                    let pb = pulse.as_bytes();
                    let mut frame = Vec::with_capacity(2 + pb.len());
                    frame.push(0x81);
                    frame.push(pb.len() as u8);
                    frame.extend_from_slice(pb);
                    let _ = stream.write_all(&frame);
                }
                let ping_payload = b"ping-42";
                let mut ping_frame = vec![0x89, ping_payload.len() as u8];
                ping_frame.extend_from_slice(ping_payload);
                let _ = stream.write_all(&ping_frame);
                let _ = stream.flush();
                open_ws_sockets.push(stream);
                continue;
            }

            let resp_json = if first.starts_with("POST /api/miner/pair/claim") {
                serde_json::json!({
                    "worker_token": "ccw_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                    "account_handle": "cc1_selftest23456789",
                    "device_id": "dev_lnxselftest1",
                    "label": "linux-selftest-x64"
                })
                .to_string()
            } else if first.starts_with("POST /api/miner/worker/pubkey") {
                serde_json::json!({ "ok": true }).to_string()
            } else if first.starts_with("GET /api/miner/worker/status") {
                serde_json::json!({
                    "account_handle": "cc1_selftest23456789",
                    "device_id": "dev_lnxselftest1",
                    "device_label": "linux-selftest-x64",
                    "account_balance_micro": balance_micro,
                    "device_earned_micro": balance_micro,
                    "verified_batches": batches,
                    "promotions_won": promos,
                    "display_symbol": "\u{0166}"
                })
                .to_string()
            } else if first.starts_with("GET /api/miner/split-challenge") {
                serde_json::json!({
                    "job_id": "job_split_01",
                    "job_nonce": "wasm_split.L3_2926845990.00000000ae742026.9999999999999.sig",
                    "challenge_seed": 0xAE74_2026u32,
                    "layer_index": 3,
                    "hidden_dim": 896,
                    "quant_bits": 4,
                    "error_beta": 0.15
                })
                .to_string()
            } else if first.starts_with("POST /api/miner/split-verify") {
                balance_micro += 50_000;
                batches += 1;
                serde_json::json!({
                    "verified": true,
                    "measured_cosine": 0.9962,
                    "reward_minted_micro": 50_000,
                    "account_balance_micro": balance_micro,
                    "display_symbol": "\u{0166}"
                })
                .to_string()
            } else if first.starts_with("POST /api/rgo-telemetry") {
                serde_json::json!({ "accepted": true }).to_string()
            } else if first.starts_with("GET /api/apk-forge/job") {
                serde_json::json!({
                    "weakest_cell": incumbent.cell,
                    "telemetry": incumbent.telemetry,
                    "current_elite": incumbent,
                    "recent_failed_hypotheses": [],
                    "recent_failed_fingerprints": [],
                    "job_id": "job_forge_01",
                    "job_nonce": "apk_forge.TranscontinentalMobile.00000000ae742026.9999999999999.sig"
                })
                .to_string()
            } else if first.starts_with("POST /api/apk-forge/submit") {
                let (_, body_raw) = req.split_once("\r\n\r\n").unwrap_or(("", "{}"));
                let val: serde_json::Value = serde_json::from_str(body_raw).unwrap_or_default();
                let cand: PolicyProgram =
                    serde_json::from_value(val["candidate"].clone()).expect("parse candidate");
                let ev =
                    evaluate_full_8trial_suite(&cand, incumbent.cell, &incumbent.telemetry, &[])
                        .expect("8-trial server eval");
                let promoted = ev.effective_tokens_per_sec > incumbent.effective_tokens_per_sec;
                let reward = if promoted { 300_000 } else { 50_000 };
                balance_micro += reward;
                batches += 1;
                if promoted {
                    promos += 1;
                    incumbent.program = cand;
                    incumbent.active_outputs = ev.outputs;
                    incumbent.effective_tokens_per_sec = ev.effective_tokens_per_sec;
                    incumbent.anchor_cosine = ev.anchor_cosine;
                }
                serde_json::json!({
                    "promoted": promoted,
                    "target_cell": incumbent.cell,
                    "evaluation": ev,
                    "reject_reason": null,
                    "incumbent_tps": incumbent.effective_tokens_per_sec,
                    "reward_minted_micro": reward,
                    "account_balance_micro": balance_micro
                })
                .to_string()
            } else if first.starts_with("GET /api/shards/tampered.bin") {
                let mut bad = authentic_shard.to_vec();
                bad[4] ^= 0xFF;
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                    bad.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&bad);
                continue;
            } else {
                "{\"error\":\"not_found\"}".to_string()
            };

            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                resp_json.len()
            );
            let _ = stream.write_all(http.as_bytes());
            let _ = stream.flush();
        }
    });

    let test_root = std::env::temp_dir().join(format!("cocursive_linux_selftest_{}", std::process::id()));
    let _ = fs::remove_dir_all(&test_root);
    let paths = NodePaths::resolve(Some(&test_root));
    paths.ensure_dirs()?;

    let srv_url = format!("http://{addr}");
    let cfg = NodeConfig {
        server_url: srv_url.clone(),
        node_name: "selftest-linux-x64".to_string(),
        region: "EuEast".to_string(),
        mode: "hybrid".to_string(),
        profile: "performance".to_string(),
        threads: 4,
        proposals_per_thread: 12,
        ..Default::default()
    };
    cfg.save(&paths.config_file)?;
    let ident = NodeIdentity::load_or_create(&paths.identity_key_file)?;

    // Claim pairing code + register Ed25519 node public key
    let mut client = LinuxMeshClient::new(&srv_url, None)?;
    let claimed = client.claim_pairing_code_with_identity(
        "K9P-4X2",
        &cfg.node_name,
        "LINUX-X64",
        Some(&ident.public_key_hex),
    )?;
    let creds = StoredCredentials {
        worker_token: claimed.worker_token,
        account_handle: claimed.account_handle,
        device_id: claimed.device_id.clone(),
        device_label: claimed.label,
        platform: "LINUX-X64".to_string(),
        paired_at_unix_ms: 1,
    };
    creds.save_secure(&paths.credentials_file)?;

    // Run 2 hybrid cycles (1 Split-Challenge + 1 4-thread Policy VM Tournament)
    let snap = run_node_daemon(
        &paths,
        cfg,
        &StartOptions {
            headless: true,
            json_stream: false,
            quiet: true,
            max_iterations: 2,
            fast_test_pacing_ms: Some(20),
            auto_sync_shards: false,
        },
    )?;

    // Verify BLAKE3 tamper rejection on untrusted shard bytes
    let tampered_rejected = client
        .download_and_verify_single_shard(
            &ShardEntryWire {
                filename: "tampered.bin".into(),
                kind: "transformer_layer".into(),
                layer_index: Some(0),
                part_index: None,
                byte_size: authentic_shard.len() as u64,
                blake3: authentic_shard_b3,
            },
            &paths.shards_dir,
        )
        .is_err();

    // Verify Client-Side Secret Scrubber
    let scrubber_blocked =
        !scan_prompt_for_secrets("API_KEY=sk-ant-api03-1234567890abcdefghijklmnop").clean;

    stop_flag.store(true, Ordering::SeqCst);
    let _ = server_thread.join();
    let _ = fs::remove_dir_all(&test_root);

    let ws_ok = ws_upgraded_flag.load(Ordering::SeqCst);
    if snap.cycles_completed != 2 || snap.promotions_won_session < 1 || snap.session_minted_micro < 350_000 {
        return Err(format!(
            "self-test invariants not met: cycles={}, promos={}, minted={}",
            snap.cycles_completed, snap.promotions_won_session, snap.session_minted_micro
        ));
    }
    if !tampered_rejected || !scrubber_blocked || !ws_ok {
        return Err(format!(
            "security self-test failed: ws_ok={ws_ok}, tampered_rejected={tampered_rejected}, scrubber_blocked={scrubber_blocked}"
        ));
    }

    Ok(SelfTestReport {
        passed: true,
        identity_fingerprint: ident.fingerprint,
        paired_device_id: claimed.device_id,
        ws_quorum_upgraded: ws_ok,
        cycles_completed: snap.cycles_completed,
        candidates_evaluated: snap.candidates_evaluated_total,
        promotions_won: snap.promotions_won_session,
        minted_micro: snap.session_minted_micro,
        blake3_tamper_rejected: tampered_rejected,
        secret_scrubber_blocked: scrubber_blocked,
    })
}
