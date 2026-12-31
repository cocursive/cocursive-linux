// /crates/linux-mesh-client/src/http_tls.rs
#![forbid(unsafe_code)]

use rustls::pki_types::ServerName;
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const DEFAULT_HTTP_TIMEOUT_MS: u64 = 10_000;
pub const MAX_JSON_RESPONSE_BYTES: usize = 512 * 1024;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const LINUX_USER_AGENT: &str = concat!("cocursive-linux/", env!("CARGO_PKG_VERSION"));

/// Returns the canonical User-Agent including OS and CPU architecture (e.g.
/// `"cocursive-linux/0.5.0 (linux; x86_64)"` or `"cocursive-linux/0.5.0 (linux; aarch64)"`),
/// matching `aethermesh-server`'s `summarize_linux_ua` classifier identically.
pub fn runtime_linux_user_agent() -> &'static str {
    static UA: OnceLock<String> = OnceLock::new();
    UA.get_or_init(|| {
        format!(
            "cocursive-linux/{} ({}; {})",
            env!("CARGO_PKG_VERSION"),
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })
    .as_str()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedEndpoint {
    pub is_tls: bool,
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub is_loopback: bool,
}

fn is_strictly_loopback_host(host: &str) -> bool {
    let clean = host.trim().trim_start_matches('[').trim_end_matches(']');
    if clean.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = clean.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Parses and normalizes a server base URL:
/// - Public hosts automatically enforce `https://` (`is_tls = true`).
/// - Cleartext `http://` is permitted **exclusively** for local loopback (`127.0.0.1`, `::1`, `localhost`).
pub fn parse_and_enforce_zero_trust_url(raw_url: &str) -> Result<ParsedEndpoint, String> {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return Err(
            "server URL is empty or contains illegal control/whitespace characters".to_string(),
        );
    }

    let (requested_scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        ("https", trimmed)
    };

    let (authority, path_part) = match rest.split_once('/') {
        Some((a, p)) => (a, format!("/{}", p.trim_end_matches('/'))),
        None => (rest, String::new()),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err("invalid or userinfo-bearing server authority".to_string());
    }

    let (host, explicit_port) = if let Some(after_b) = authority.strip_prefix('[') {
        let (v6, tail) = after_b
            .split_once(']')
            .ok_or_else(|| "unclosed IPv6 bracket in URL".to_string())?;
        let port = if tail.is_empty() {
            None
        } else if let Some(p_str) = tail.strip_prefix(':') {
            Some(
                p_str
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port '{p_str}'"))?,
            )
        } else {
            return Err("unexpected characters after IPv6 host".to_string());
        };
        (v6.to_string(), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        if !h.is_empty() && !h.contains(':') {
            let p = p_str
                .parse::<u16>()
                .map_err(|_| format!("invalid port '{p_str}'"))?;
            (h.to_string(), Some(p))
        } else {
            (authority.to_string(), None)
        }
    } else {
        (authority.to_string(), None)
    };

    let is_loopback = is_strictly_loopback_host(&host);
    if requested_scheme == "http" && !is_loopback {
        return Err(format!(
            "refusing cleartext http:// for non-loopback host '{host}'; use https://"
        ));
    }
    let is_tls = requested_scheme == "https";
    let port = explicit_port.unwrap_or(if is_tls { 443 } else { 80 });

    Ok(ParsedEndpoint {
        is_tls,
        host,
        port,
        base_path: if path_part == "/" {
            String::new()
        } else {
            path_part
        },
        is_loopback,
    })
}

pub fn shared_tls_config() -> Arc<ClientConfig> {
    static TLS_CFG: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    TLS_CFG
        .get_or_init(|| {
            let mut roots = RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let cfg = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("TLS 1.2/1.3 protocol versions")
                .with_root_certificates(roots)
                .with_no_client_auth();
            Arc::new(cfg)
        })
        .clone()
}

pub enum TransportStream {
    Plain(TcpStream),
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl TransportStream {
    pub fn set_nonblocking(&self, nonblocking: bool) -> std::io::Result<()> {
        match self {
            TransportStream::Plain(s) => s.set_nonblocking(nonblocking),
            TransportStream::Tls(s) => s.get_ref().set_nonblocking(nonblocking),
        }
    }

    pub fn set_timeouts(&self, dur: Duration) {
        match self {
            TransportStream::Plain(s) => {
                let _ = s.set_read_timeout(Some(dur));
                let _ = s.set_write_timeout(Some(dur));
            }
            TransportStream::Tls(s) => {
                let _ = s.get_ref().set_read_timeout(Some(dur));
                let _ = s.get_ref().set_write_timeout(Some(dur));
            }
        }
    }
}

impl Read for TransportStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            TransportStream::Plain(s) => s.read(buf),
            TransportStream::Tls(s) => s.read(buf),
        }
    }
}

impl Write for TransportStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            TransportStream::Plain(s) => s.write(buf),
            TransportStream::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            TransportStream::Plain(s) => s.flush(),
            TransportStream::Tls(s) => s.flush(),
        }
    }
}

/// Opens a TCP or TLS 1.3 stream with **dual-stack IPv6 -> IPv4 fallback**:
/// Iterates through all resolved `SocketAddr` records so IPv4-only Docker containers or VPS hosts
/// seamlessly fall back to `A` records when `AAAA` (`ENETUNREACH`) is returned first by DNS,
/// while enforcing the Zero-Trust DNS-rebinding loopback guard on every resolved IP.
pub fn open_transport_stream(
    ep: &ParsedEndpoint,
    timeout_ms: u64,
) -> Result<TransportStream, String> {
    let total_ms = timeout_ms.max(500);
    let addrs: Vec<SocketAddr> = (ep.host.as_str(), ep.port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS resolution failed for {}:{}: {e}", ep.host, ep.port))?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "no socket address resolved for {}:{}",
            ep.host, ep.port
        ));
    }

    for addr in &addrs {
        if !ep.is_tls && !addr.ip().is_loopback() {
            return Err(format!(
                "DNS rebinding guard blocked cleartext socket to non-loopback IP {}",
                addr.ip()
            ));
        }
    }

    let per_addr_dur = Duration::from_millis((total_ms / (addrs.len().min(3) as u64)).max(500));
    let full_dur = Duration::from_millis(total_ms);
    let mut last_err = String::new();
    let mut connected_tcp: Option<TcpStream> = None;

    for addr in &addrs {
        match TcpStream::connect_timeout(addr, per_addr_dur) {
            Ok(tcp) => {
                let _ = tcp.set_nodelay(true);
                let _ = tcp.set_read_timeout(Some(full_dur));
                let _ = tcp.set_write_timeout(Some(full_dur));
                connected_tcp = Some(tcp);
                break;
            }
            Err(e) => {
                last_err = format!("TCP connect to {addr} failed: {e}");
            }
        }
    }

    let tcp = connected_tcp.ok_or(last_err)?;

    if ep.is_tls {
        let server_name = ServerName::try_from(ep.host.clone())
            .map_err(|_| format!("invalid TLS SNI server name '{}'", ep.host))?;
        let conn = ClientConnection::new(shared_tls_config(), server_name)
            .map_err(|e| format!("TLS connection init error: {e}"))?;
        Ok(TransportStream::Tls(Box::new(StreamOwned::new(conn, tcp))))
    } else {
        Ok(TransportStream::Plain(tcp))
    }
}

pub fn format_host_header(ep: &ParsedEndpoint) -> String {
    let default_port = (ep.is_tls && ep.port == 443) || (!ep.is_tls && ep.port == 80);
    if ep.host.contains(':') {
        if default_port {
            format!("[{}]", ep.host)
        } else {
            format!("[{}]:{}", ep.host, ep.port)
        }
    } else if default_port {
        ep.host.clone()
    } else {
        format!("{}:{}", ep.host, ep.port)
    }
}

pub struct RawHttpHead {
    pub status_code: u16,
    pub headers: Vec<(String, String)>,
    pub leftover_body: Vec<u8>,
}

impl RawHttpHead {
    pub fn header_val(&self, key_lower: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == key_lower)
            .map(|(_, v)| v.as_str())
    }

    pub fn connection_wants_close(&self) -> bool {
        self.header_val("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("close"))
    }
}

pub fn read_http_response_head(stream: &mut TransportStream) -> Result<RawHttpHead, String> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 1024];
    let sep_pos = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err("HTTP response headers exceeded 32 KiB cap".to_string());
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|e| format!("HTTP header read error: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF while reading HTTP response headers".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head_str = String::from_utf8_lossy(&buf[..sep_pos]);
    let mut lines = head_str.lines();
    let status_line = lines
        .next()
        .ok_or_else(|| "empty HTTP status line".to_string())?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("malformed HTTP status line '{status_line}'"))?
        .parse()
        .map_err(|_| format!("non-numeric HTTP status in '{status_line}'"))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let leftover_body = buf[sep_pos + 4..].to_vec();
    Ok(RawHttpHead {
        status_code,
        headers,
        leftover_body,
    })
}

pub fn decode_chunked_body(
    initial: &[u8],
    stream: &mut TransportStream,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let mut raw = initial.to_vec();
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut tmp = [0u8; 4096];

    loop {
        let line_end = loop {
            if let Some(rel) = raw[cursor..].windows(2).position(|w| w == b"\r\n") {
                break cursor + rel;
            }
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("chunked read error: {e}"))?;
            if n == 0 {
                return Err("unexpected EOF inside HTTP chunk header".to_string());
            }
            raw.extend_from_slice(&tmp[..n]);
            if raw.len() > max_bytes + 65_536 {
                return Err("chunked HTTP response exceeded maximum byte cap".to_string());
            }
        };
        let size_line = String::from_utf8_lossy(&raw[cursor..line_end]);
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid chunk size '{hex_part}'"))?;
        cursor = line_end + 2;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(format!("chunked HTTP body exceeded {max_bytes} B cap"));
        }
        while raw.len() < cursor + chunk_len + 2 {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("chunked payload read error: {e}"))?;
            if n == 0 {
                return Err("unexpected EOF inside HTTP chunk body".to_string());
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&raw[cursor..cursor + chunk_len]);
        cursor += chunk_len + 2;
    }
    Ok(out)
}

fn send_and_read_on_stream(
    stream: &mut TransportStream,
    raw_req: &[u8],
    keep_alive_requested: bool,
) -> Result<(u16, Vec<u8>, f32, bool), String> {
    let t0 = Instant::now();
    stream
        .write_all(raw_req)
        .and_then(|_| stream.flush())
        .map_err(|e| format!("HTTP request write error: {e}"))?;

    let head = read_http_response_head(stream)?;
    let rtt_ms = (t0.elapsed().as_secs_f64() * 1000.0) as f32;

    let is_chunked = head
        .header_val("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let has_content_length = head.header_val("content-length").is_some();
    let can_reuse =
        keep_alive_requested && !head.connection_wants_close() && (is_chunked || has_content_length);

    let body = if is_chunked {
        decode_chunked_body(&head.leftover_body, stream, MAX_JSON_RESPONSE_BYTES)?
    } else if let Some(cl_str) = head.header_val("content-length") {
        let cl: usize = cl_str
            .parse()
            .map_err(|_| format!("invalid Content-Length '{cl_str}'"))?;
        if cl > MAX_JSON_RESPONSE_BYTES {
            return Err(format!(
                "response Content-Length {cl} exceeds {} B cap",
                MAX_JSON_RESPONSE_BYTES
            ));
        }
        let mut out = head.leftover_body;
        if out.len() > cl {
            out.truncate(cl);
        } else {
            let mut rem = cl - out.len();
            let mut tmp = [0u8; 8192];
            while rem > 0 {
                let take = rem.min(tmp.len());
                let n = stream
                    .read(&mut tmp[..take])
                    .map_err(|e| format!("HTTP body read error: {e}"))?;
                if n == 0 {
                    return Err("truncated HTTP body before Content-Length".to_string());
                }
                out.extend_from_slice(&tmp[..n]);
                rem -= n;
            }
        }
        out
    } else {
        let mut out = head.leftover_body;
        let mut tmp = [0u8; 8192];
        loop {
            let n = stream
                .read(&mut tmp)
                .map_err(|e| format!("HTTP body EOF read error: {e}"))?;
            if n == 0 {
                break;
            }
            if out.len() + n > MAX_JSON_RESPONSE_BYTES {
                return Err("unbounded HTTP body exceeded 512 KiB cap".to_string());
            }
            out.extend_from_slice(&tmp[..n]);
        }
        out
    };

    Ok((head.status_code, body, rtt_ms, can_reuse))
}

/// Executes a bounded JSON HTTP/1.1 request reusing an optional `Keep-Alive` connection slot
/// (eliminating ~35 redundant TLS handshakes/min during continuous PoUC cycles, with transparent
/// one-shot reconnect if an idle keep-alive socket was closed by the server).
pub fn execute_json_request_keepalive(
    ep: &ParsedEndpoint,
    pooled_slot: &mut Option<TransportStream>,
    method: &str,
    path_and_query: &str,
    bearer_token: Option<&str>,
    json_body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, Vec<u8>, f32), String> {
    if bearer_token.is_some() && !ep.is_tls && !ep.is_loopback {
        return Err(
            "Zero-Trust guard refused to transmit Bearer token over non-TLS socket".to_string(),
        );
    }
    let full_path = format!("{}{}", ep.base_path, path_and_query);
    let host_hdr = format_host_header(ep);
    let ua = runtime_linux_user_agent();

    let mut req = format!(
        "{method} {full_path} HTTP/1.1\r\nHost: {host_hdr}\r\nUser-Agent: {ua}\r\nAccept: application/json\r\nConnection: keep-alive\r\n"
    );
    if let Some(tok) = bearer_token.map(str::trim).filter(|s| !s.is_empty()) {
        if tok.chars().any(|c| c == '\r' || c == '\n' || c == '\0') {
            return Err("malformed control character in worker token".to_string());
        }
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    if let Some(body) = json_body {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ));
    } else {
        req.push_str("\r\n");
    }

    let dur = Duration::from_millis(timeout_ms.max(500));
    if let Some(mut existing) = pooled_slot.take() {
        existing.set_timeouts(dur);
        if let Ok((status, body, rtt, can_reuse)) =
            send_and_read_on_stream(&mut existing, req.as_bytes(), true)
        {
            if can_reuse {
                *pooled_slot = Some(existing);
            }
            return Ok((status, body, rtt));
        }
        // Idle keep-alive socket expired or reset; fall through to open a fresh connection once.
    }

    let mut fresh = open_transport_stream(ep, timeout_ms)?;
    let (status, body, rtt, can_reuse) = send_and_read_on_stream(&mut fresh, req.as_bytes(), true)?;
    if can_reuse {
        *pooled_slot = Some(fresh);
    }
    Ok((status, body, rtt))
}

/// Standalone single-shot bounded JSON request helper.
pub fn execute_bounded_json_request(
    ep: &ParsedEndpoint,
    method: &str,
    path_and_query: &str,
    bearer_token: Option<&str>,
    json_body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, Vec<u8>, f32), String> {
    let mut slot = None;
    execute_json_request_keepalive(
        ep,
        &mut slot,
        method,
        path_and_query,
        bearer_token,
        json_body,
        timeout_ms,
    )
}
