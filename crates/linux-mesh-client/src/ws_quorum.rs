// /crates/linux-mesh-client/src/ws_quorum.rs
#![forbid(unsafe_code)]

use crate::http_tls::{
    format_host_header, open_transport_stream, read_http_response_head, runtime_linux_user_agent,
    ParsedEndpoint, TransportStream,
};
use linux_compute_engine::fwht_split::build_ws_quorum_compute_proof_hex;
use linux_crypto_trust::blake3_pure::constant_time_eq;
use ring::digest::{digest, SHA1_FOR_LEGACY_USE_ONLY};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use std::io::{ErrorKind, Read, Write};

pub const MAX_WS_FRAME_BYTES: usize = 64 * 1024;
pub const MAX_WS_INBOUND_BUFFER_BYTES: usize = 256 * 1024;
const RFC6455_WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsSignalEnvelope {
    Register {
        peer_id: String,
        region: String,
        intra_rtt_ms: f32,
        safe_worker_ram_mb: u32,
        compute_ms_per_layer: f32,
        upload_mbps: f32,
        compute_active: bool,
        compute_proof: String,
        capabilities: Vec<String>,
    },
    PeerRoster {
        peers: Vec<String>,
    },
    MetronomePulse {
        epoch: u64,
        tick_interval_ms: u64,
        in_flight_superframes: usize,
    },
    Signal {
        from_peer: String,
        #[serde(default)]
        to_peer: Option<String>,
        payload: serde_json::Value,
    },
    Ping {
        peer_id: Option<String>,
        client_ts_ms: Option<u64>,
    },
}

pub fn base64_encode_standard(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

/// Computes the exact RFC-6455 §4.2.2 `Sec-WebSocket-Accept` header value for a given `Sec-WebSocket-Key`.
pub fn compute_ws_accept_header(ws_key: &str) -> String {
    let mut concat = String::with_capacity(ws_key.len() + RFC6455_WS_GUID.len());
    concat.push_str(ws_key.trim());
    concat.push_str(RFC6455_WS_GUID);
    let sha1 = digest(&SHA1_FOR_LEGACY_USE_ONLY, concat.as_bytes());
    base64_encode_standard(sha1.as_ref())
}

/// Active RFC-6455 WebSocket session connected to `/ws/signal` as a verified Linux compute peer.
/// Advertises `capabilities: ["pouc_forge", "linux_native"]` (without `"webrtc_split"`) so browser
/// WebRTC DataChannel peers never blackhole SDP/ICE traffic into a non-WebRTC Linux daemon, while
/// continuously draining `MetronomePulse` frames so `SO_RCVBUF` never fills up.
pub struct LinuxQuorumWsSession {
    stream: TransportStream,
    leftover: Vec<u8>,
    pub peer_id: String,
    pub latest_server_epoch: u64,
    pub latest_tick_ms: u64,
    pub frames_drained: u64,
}

impl LinuxQuorumWsSession {
    pub fn connect_and_register(
        ep: &ParsedEndpoint,
        peer_id: &str,
        region: &str,
        intra_rtt_ms: f32,
        safe_worker_ram_mb: u32,
        compute_ms_per_layer: f32,
        upload_mbps: f32,
    ) -> Result<Self, String> {
        let mut stream = open_transport_stream(ep, 6_000)?;
        let rng = SystemRandom::new();
        let mut key_raw = [0u8; 16];
        rng.fill(&mut key_raw)
            .map_err(|_| "CSPRNG failure generating Sec-WebSocket-Key".to_string())?;
        let ws_key = base64_encode_standard(&key_raw);
        let expected_accept = compute_ws_accept_header(&ws_key);
        let host_hdr = format_host_header(ep);
        let ws_path = format!("{}/ws/signal", ep.base_path);
        let ua = runtime_linux_user_agent();

        let handshake = format!(
            "GET {ws_path} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: {ua}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(handshake.as_bytes())
            .and_then(|_| stream.flush())
            .map_err(|e| format!("WS upgrade write failed: {e}"))?;

        let head = read_http_response_head(&mut stream)?;
        if head.status_code != 101 {
            return Err(format!(
                "WebSocket /ws/signal upgrade rejected with HTTP {}",
                head.status_code
            ));
        }
        let actual_accept = head
            .header_val("sec-websocket-accept")
            .ok_or_else(|| "missing Sec-WebSocket-Accept header in 101 response".to_string())?;
        if !constant_time_eq(actual_accept.trim().as_bytes(), expected_accept.as_bytes()) {
            return Err(format!(
                "RFC-6455 Sec-WebSocket-Accept mismatch (expected {expected_accept}, got {actual_accept})"
            ));
        }

        let mut sess = Self {
            stream,
            leftover: head.leftover_body,
            peer_id: peer_id.to_string(),
            latest_server_epoch: 0,
            latest_tick_ms: 165,
            frames_drained: 0,
        };

        let (proof_hex, _cos) = build_ws_quorum_compute_proof_hex(peer_id);
        let reg = WsSignalEnvelope::Register {
            peer_id: peer_id.to_string(),
            region: region.to_string(),
            intra_rtt_ms: intra_rtt_ms.clamp(1.0, 2500.0),
            safe_worker_ram_mb: safe_worker_ram_mb.clamp(64, 65_535),
            compute_ms_per_layer: compute_ms_per_layer.clamp(0.2, 500.0),
            upload_mbps: upload_mbps.clamp(1.0, 1000.0),
            compute_active: true,
            compute_proof: proof_hex,
            capabilities: vec!["pouc_forge".to_string(), "linux_native".to_string()],
        };
        let json = serde_json::to_string(&reg)
            .map_err(|e| format!("serialize WS register failed: {e}"))?;
        sess.send_masked_frame(0x81, json.as_bytes())?;
        Ok(sess)
    }

    pub fn send_masked_frame(&mut self, fin_and_opcode: u8, payload: &[u8]) -> Result<(), String> {
        if payload.len() > MAX_WS_FRAME_BYTES {
            return Err("outbound WS frame exceeds 64 KiB cap".to_string());
        }
        let rng = SystemRandom::new();
        let mut mask = [0u8; 4];
        rng.fill(&mut mask)
            .map_err(|_| "CSPRNG failure generating WS mask".to_string())?;

        let mut frame = Vec::with_capacity(14 + payload.len());
        frame.push(fin_and_opcode);
        if payload.len() <= 125 {
            frame.push(0x80 | (payload.len() as u8));
        } else {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i % 4]);
        }
        self.stream
            .write_all(&frame)
            .and_then(|_| self.stream.flush())
            .map_err(|e| format!("WS frame write failed: {e}"))
    }

    pub fn send_masked_text(&mut self, text: &str) -> Result<(), String> {
        self.send_masked_frame(0x81, text.as_bytes())
    }

    pub fn send_keepalive_ping(&mut self, ts_ms: u64) -> Result<(), String> {
        self.drain_inbound_frames()?;
        let msg = WsSignalEnvelope::Ping {
            peer_id: Some(self.peer_id.clone()),
            client_ts_ms: Some(ts_ms),
        };
        let json = serde_json::to_string(&msg).map_err(|e| e.to_string())?;
        self.send_masked_text(&json)
    }

    /// Non-blockingly drains all queued inbound frames from the OS TCP/TLS receive buffer (`SO_RCVBUF`),
    /// updating `latest_server_epoch` on `MetronomePulse` and echoing masked RFC-6455 §5.5.3 `Pong`
    /// frames with the exact `Ping` payload. Partial frames remain intact in `self.leftover`.
    pub fn drain_inbound_frames(&mut self) -> Result<usize, String> {
        self.stream
            .set_nonblocking(true)
            .map_err(|e| format!("WS set_nonblocking(true) failed: {e}"))?;
        let mut tmp = [0u8; 4096];
        let read_res = loop {
            match self.stream.read(&mut tmp) {
                Ok(0) => break Err("WS connection closed by remote".to_string()),
                Ok(n) => {
                    if self.leftover.len().saturating_add(n) > MAX_WS_INBOUND_BUFFER_BYTES {
                        break Err("WS inbound buffer exceeded 256 KiB cap".to_string());
                    }
                    self.leftover.extend_from_slice(&tmp[..n]);
                }
                Err(ref e)
                    if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
                {
                    break Ok(());
                }
                Err(ref e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => break Err(format!("WS non-blocking read error: {e}")),
            }
        };
        let _ = self.stream.set_nonblocking(false);
        read_res?;

        let mut processed = 0usize;
        let mut pending_pongs: Vec<Vec<u8>> = Vec::new();
        let mut close_received = false;

        loop {
            if self.leftover.len() < 2 {
                break;
            }
            let b0 = self.leftover[0];
            let b1 = self.leftover[1];
            let opcode = b0 & 0x0F;
            let masked = (b1 & 0x80) != 0;
            let len_code = (b1 & 0x7F) as usize;

            let (hdr_len, payload_len) = if len_code <= 125 {
                (2usize, len_code)
            } else if len_code == 126 {
                if self.leftover.len() < 4 {
                    break;
                }
                let ext = u16::from_be_bytes([self.leftover[2], self.leftover[3]]) as usize;
                (4usize, ext)
            } else {
                return Err("oversized 64-bit WS frame rejected".to_string());
            };

            if payload_len > MAX_WS_FRAME_BYTES {
                return Err("inbound WS frame exceeded 64 KiB cap".to_string());
            }
            // RFC-6455 §5.5: control frames (opcode >= 0x8) MUST NOT exceed 125 bytes
            if opcode >= 0x8 && payload_len > 125 {
                return Err("RFC-6455 violation: control frame > 125 bytes".to_string());
            }

            let mask_len = if masked { 4usize } else { 0usize };
            let total_frame_len = hdr_len + mask_len + payload_len;
            if self.leftover.len() < total_frame_len {
                break; // Wait for remaining frame bytes on next tick without corrupting buffer
            }

            let mask_key = if masked {
                [
                    self.leftover[hdr_len],
                    self.leftover[hdr_len + 1],
                    self.leftover[hdr_len + 2],
                    self.leftover[hdr_len + 3],
                ]
            } else {
                [0u8; 4]
            };
            let payload_start = hdr_len + mask_len;
            let mut payload = self.leftover[payload_start..total_frame_len].to_vec();
            self.leftover.drain(..total_frame_len);

            if masked {
                for (i, b) in payload.iter_mut().enumerate() {
                    *b ^= mask_key[i % 4];
                }
            }

            processed += 1;
            self.frames_drained = self.frames_drained.saturating_add(1);

            match opcode {
                0x1 => {
                    if let Ok(WsSignalEnvelope::MetronomePulse {
                        epoch,
                        tick_interval_ms,
                        ..
                    }) = serde_json::from_slice::<WsSignalEnvelope>(&payload)
                    {
                        self.latest_server_epoch = epoch;
                        self.latest_tick_ms = tick_interval_ms;
                    }
                }
                0x8 => {
                    close_received = true;
                    break;
                }
                0x9 => {
                    // RFC-6455 §5.5.3: Pong MUST echo the exact Application Data from Ping
                    pending_pongs.push(payload);
                }
                _ => {}
            }
        }

        for ping_payload in pending_pongs {
            self.send_masked_frame(0x8A, &ping_payload)?;
        }
        if close_received {
            let _ = self.send_masked_frame(0x88, &[]);
            return Err("WS Close frame received from server".to_string());
        }
        Ok(processed)
    }
}
