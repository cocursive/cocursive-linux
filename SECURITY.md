# Security Policy & Zero-Trust Audit Guide

This document defines the Zero-Trust threat model, host sandboxing invariants, cryptographic verification rules, and vulnerability disclosure process for **`cocursive`** (`https://github.com/cocursive/cocursive-linux`).

---

## 1. Threat Model: Untrusted Peers & Untrusted Network

A decentralized fair-use AI compute network must simultaneously protect **two parties**:
1. **The Volunteer Host Running `cocursive` on Their Linux Server**: Must be 100% protected against Remote Code Execution (RCE), privilege escalation, filesystem snooping, credential theft, and resource exhaustion (OOM / thermal damage) even if the coordinator or a peer were compromised.
2. **The Network & Token Economy (`Ŧ`)**: Must assume strangers **will** modify the open-source client binary to spoof benchmarks, replay nonces, inject dead-code farms, or poison split-inference tensors.

---

## 2. Host Safety Guarantees (Protecting Your Linux Server)

### A. `#![forbid(unsafe_code)]` & Zero Arbitrary Code Execution
- `linux-crypto-trust`, `linux-compute-engine`, `linux-mesh-client`, and `cocursive-cli` compile under `#![forbid(unsafe_code)]`. Only two small, dedicated modules inside `linux-hardware-guard` use `unsafe`: `os_affinity.rs` (POSIX `sched_setaffinity`, worker-thread `nice`, async-signal-safe `SIGINT`/`SIGTERM`, and `flock` single-instance locking) and `simd_kernels.rs` (runtime-dispatched `AVX2+FMA` / `ARM-NEON` dot-product & Radix-2/4 FWHT kernels).
- **WebSocket Capability Isolation**: On `/ws/signal`, Linux nodes register with `capabilities: ["pouc_forge", "linux_native"]` and drain `MetronomePulse` + RFC-6455 `Ping`/`Pong` frames continuously so browser WebRTC `PeerRoster` and `/api/quorum` slices are never hijacked by non-WebRTC daemon peers.
- **Fixed 13-Opcode Sandboxed Policy VM**: Optimization jobs exchanged over `/api/apk-forge/*` are pure JSON syntax trees evaluated over a stack-allocated `[f32; 16]` register array with a hard `MAX_VM_STEPS = 150` fuel cap (`< 0.1 ms` execution time). No pointers, syscalls, file I/O, or dynamic code loading exist in the VM.

### B. Pre-Commit `BLAKE3` + `Ed25519` Model Shard Integrity
- Model shards (`cocursive models sync`) download into temporary `.part` files in bounded `64 KiB` streaming chunks.
- Before any `.part` file is renamed to `.bin`, `LinuxMeshClient::download_and_verify_single_shard` streams the entire file through an RFC-compliant **256-bit BLAKE3** verifier and checks constant-time equality against the signed manifest. Any 1-bit mismatch immediately deletes the `.part` file and exits with `EXIT_SECURITY (5)`.
- When `trusted_manifest_pubkey_hex` is configured, the shard manifest itself must carry a valid detached **Ed25519** signature (`ring::signature::ED25519`) signed by an offline root key.

### C. TLS-Only Public Transport & Scoped `MINE_ONLY` Credentials
- All public communication uses pure-Rust **`rustls`** (`ring` crypto provider + Mozilla `webpki-roots`). Cleartext `http://` is rejected for all public and RFC1918 LAN IPs and is permitted strictly on local loopback (`127.0.0.1`, `::1`, `localhost`) for unit/self-tests.
- Inbound JSON responses are hard-capped at `512 KiB` (`MAX_JSON_RESPONSE_BYTES`), and WebSocket frames at `64 KiB` (`MAX_WS_FRAME_BYTES`).
- Pairing (`cocursive pair <CODE>`) creates `~/.config/cocursive/credentials.json` atomically at `open(O_CREAT | O_EXCL, 0600)` (zero TOCTOU permission window, directory `0700`, `File::sync_all()` before atomic rename) and registers the node's `Ed25519` public key on `cocursive.com`. The `ccw_...` (`MINE_ONLY`) token is rejected (`403 FORBIDDEN`) on all account, session, device-revocation, and `Ŧ` transfer endpoints.
- `cocursive unlink` overwrites `credentials.json` with zero bytes before unlinking.

### D. Rootless `systemd --user` OS Sandboxing
`cocursive service install --user` never requests `root` or `sudo` and applies kernel sandboxing directives:
- `NoNewPrivileges=yes` & `RestrictSUIDSGID=yes`
- `ProtectSystem=strict` & `PrivateTmp=yes`
- `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `ProtectControlGroups=yes`
- `ReadWritePaths` restricted strictly to `~/.config/cocursive` and `~/.local/share/cocursive`

---

## 3. Client-Side Data Privacy Reality & Secret Scrubber

- **Honest Split-Inference Privacy Boundary**: In a public community split-LLM swarm, intermediate activation tensors (`hidden_states`) traverse community worker nodes. Because activation-inversion attacks are a theoretical risk on open-weight models without FHE/TEEs, **never send confidential secrets, passwords, private keys, or regulated PII into a public community swarm**.
- **Built-in Secret Scrubber**: `crates/linux-crypto-trust/src/secret_scrubber.rs` automatically scans prompts in `cocursive infer` and blocks accidental transmission of PEM private keys (`-----BEGIN * PRIVATE KEY-----`), cloud tokens (`sk-ant-`, `sk-proj-`, `ghp_`, `github_pat_`, `AKIA...`, `xoxb-`, `sk_live_`), CoCursive tokens (`ccw_`, `ccs_`, `ccm_`), and `.env` secret assignments.

---

## 4. Safe Update Verification (`cocursive update --check`)

`cocursive` **never** downloads or executes binary updates in the background. `cocursive update --check` only reads `/api/linux/version`, enforces an HTTPS domain allowlist (`https://cocursive.com/...` or `https://github.com/cocursive/...` with zero `@` userinfo or `..` traversal), requires a 64-character hex `SHA-256` digest, and prints manual `sha256sum` verification instructions.

---

## 5. Reporting a Vulnerability

1. **Do not** publish active exploit payloads or live credentials in public issues.
2. Open a private GitHub Security Advisory under the **Security -> Report a vulnerability** tab on `https://github.com/cocursive/cocursive-linux` (or contact the maintainers via `https://cocursive.com`).
3. Include reproduction steps, affected crate/module, and impact analysis. We aim to acknowledge reports within 48 hours.
