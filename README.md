# CoCursive / AetherMesh Linux Node (`v0.6.2`)

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![Targets](https://img.shields.io/badge/Linux-x86__64%20%7C%20aarch64%20(static%20musl)-FCC624.svg)](.github/workflows/build-and-verify.yml)
[![Zero-Trust](https://img.shields.io/badge/Security-%23!%5Bforbid(unsafe__code)%5D%20%2B%20Rootless-2EA043.svg)](SECURITY.md)

Native, **Zero-Trust**, multi-threaded Rust CLI/TUI/daemon client for distributed **MAP-Elites Policy VM optimization**, **Radix-4 Fast Walsh-Hadamard Transform (FWHT) activation compression**, and **BLAKE3-verified GGUF split-LLM inference** on [`https://cocursive.com`](https://cocursive.com).

Engineered for **24/7 Linux servers, workstations, homelabs, VPS instances, and ARM64 SBCs** — with first-class `--json` automation support for servers managed by **AI agents (such as Claude Code)** as well as an interactive Task-Manager terminal TUI (`cocursive top`).

---

## 1. What This Linux Binary Actually Does

When you start `cocursive start` (interactively or under rootless `systemd --user`), the node runs an adaptive, rate-limit-safe compute loop (`>= 5.4 s` per submission, `< 12 batches/min`):

1. **Multi-Threaded Policy VM & FWHT Tournament (`/api/apk-forge/*`)**:
   - Pulls the active bottleneck network regime (`LocalLanFiber`, `RegionalCellular`, `TranscontinentalMobile`, `ConstrainedUpload`) over TLS (`rustls` 1.3).
   - Spawns **`N` user-controlled worker threads** (`std::thread::scope`) to evaluate an evolutionary tournament of candidate transport policies against the **8-trial, 4-hop Sign-Coherent FWHT Anchor Guard (`cosine >= 0.965`, `<= 150` VM steps)** in parallel.
   - Submits **only the single best tournament winner** per 5.4-second window — zero HTTP spam on the coordinator, while scaling your probability of winning **`+0.250000 Ŧ` Discovery Bonuses** proportionally with your CPU core count!
2. **Cryptographic FWHT Split-Layer Verification (`/api/miner/split-*` & `/ws/signal`)**:
   - Executes real layer residual activation steps + Radix-4 dyadic 4/6/8-bit FWHT compression (`568 B` @ 4-bit: `3.15x` vs `FP16`, `6.31x` vs `FP32`) and registers on `/ws/signal` as an active verified Linux quorum anchor.
3. **Resumable BLAKE3 + Offline-Ed25519-Verified Multi-Model GGUF Shard Sync & Adaptive 4/6/8-Bit Split Inference (`cocursive models` / `infer-local`)**:
   - Downloads allowlisted `Qwen2.5-Coder` (`0.5B` / `1.5B` / `3B`) shards via resumable HTTP `206 Range` streams (`64 KiB` RAM chunks, hard-capped per shard and per manifest) and verifies both the **offline-pinned `Ed25519` manifest signature** (on `cocursive.com`) and every single shard's **256-bit BLAKE3 digest** *before* committing `.part` files to disk.
   - Executes multi-threaded quantized `Q4_K`/`Q6_K`/`Q8_0` matrix-vector projections across your configured CPU threads with live Policy-VM-governed `4/6/8`-bit orthonormal Dyadic FWHT stage compression, protected by checked dimension bounds and a local **Client-Side Secret Scrubber**.
4. **Hardware, Cgroups v2 & Thermal Supervision (`crates/linux-hardware-guard`)**:
   - Automatically detects physical P-cores vs E-cores, avoids unnecessary SMT/HyperThreading contention in `balanced`/`performance` profiles, honors Docker/LXC **cgroup v2** (`cpu.max` & `memory.max`) quotas, enforces `--cpu-limit <10..100>%` duty-cycle caps, and pauses automatically if CPU package temperature reaches `--max-temp-c`.

---

## 2. What This Binary NEVER Does

- **NO Root / `sudo` Required**: Runs 100% unprivileged in user space (`~/.config/cocursive` & `~/.local/share/cocursive`, `systemd --user`).
- **NO Cryptocurrency / PoW Hashing**: Zero SHA-256/RandomX/blockchain hashing. Every CPU cycle performs real activation quantization math, Policy VM synthesis, or quantized transformer linear algebra.
- **NO Arbitrary Code Execution**: `#![forbid(unsafe_code)]` across all network, parser, crypto, VM, and CLI crates. Network jobs are strictly JSON ASTs inside a fixed 13-opcode, 16-register `f32` interpreter capped at 150 steps.
- **NO Silent Auto-Updates**: `cocursive update --check` only verifies a small HTTPS JSON manifest against domain allowlists (`cocursive.com` / `github.com/cocursive/`) and prints the expected 64-hex **SHA-256** digest so you stay in 100% control of binaries on your server.
- **NO Minimal-Trust Credential Exposure**: Pairing (`cocursive pair XXX-XXX`) issues a scoped `ccw_...` (`MINE_ONLY`) token stored `chmod 0600` that **cannot** access account settings, emails, or token transfers (`403 FORBIDDEN` enforced server-side).

---

## 3. 60-Second Quickstart

### A. Interactive SSH / Desktop Terminal
```bash
# 1. Initialize rootless config (0600) & Ed25519 node identity
./cocursive init --profile balanced

# 2. Benchmark multi-thread scaling on your CPU
./cocursive bench

# 3. Link to your cocursive.com account (generate 6-char code under "+ Add Linux Server / PC")
./cocursive pair K9P-4X2 --name "homelab-ryzen"

# 4. Sync BLAKE3-verified Qwen2.5 shards (supports 0.5b default, `--model qwen2.5-coder-1.5b`, `--model qwen2.5-coder-3b`, and `--layers 0..12`)
./cocursive models list
./cocursive models sync

# 5. Run with live Task-Manager terminal TUI (or install as 24/7 rootless systemd service)
./cocursive start
# --- OR for 24/7 unattended server operation: ---
./cocursive service install --user --threads 4 --cpu-limit 80
loginctl enable-linger "$USER"
./cocursive top
```

### B. AI-Agent Managed Servers (Claude Code / Automation)
Every subcommand is non-interactive, idempotent, and supports `--json`:
```bash
./cocursive doctor --json
./cocursive bench --threads 1,2,4,8 --json
./cocursive init --profile performance --threads 4 --cpu-limit 75 --json
./cocursive pair K9P-4X2 --name "claude-managed-x64" --json
./cocursive service install --user --json
./cocursive status --json
./cocursive balance --json
```

---

## 4. Multi-Threading & CPU Control Summary

| Profile / Flag | Behavior | Best For |
| :--- | :--- | :--- |
| `--profile eco` | `1–2` threads, `nice 19`, `35%` CPU duty-cycle, `75°C` thermal ceiling | Laptops & daily workstations (zero UI lag) |
| `--profile balanced` *(default)* | `50%` of physical Performance cores, `nice 10`, `80%` CPU cap, `85°C` ceiling | Shared 24/7 servers, mini-PCs & VPS nodes |
| `--profile performance` | `100%` of physical Performance cores (skips SMT siblings) + `sched_setaffinity` pinning | Dedicated bare-metal Linux compute servers |
| `--profile max` | All allowed logical threads (`100%` duty-cycle, cgroup-aware) | Maximum tournament depth & MatMul throughput |
| `--threads <N\|auto>` | Overrides exact worker thread count (`1..256`), live-tunable via `cocursive tune --threads N` | Custom core allocation |
| `--cpu-limit <10..100>` | Micro-window duty-cycle throttle holding average per-thread CPU near `<PCT>%` | Shared cloud VPS fair-use compliance |
| `--cpuset <0-3,8-11>` | Pins worker threads strictly to specified logical CPUs | NUMA / hybrid P+E core isolation |

See [`docs/SYSTEMD_AND_TUNING.md`](docs/SYSTEMD_AND_TUNING.md) and [`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md) for full details.

---

## 5. Reproducible Build & SHA-256 Audit from Source

This workspace uses **only 5 direct dependencies** (`serde`, `serde_json`, `rustls`, `webpki-roots`, `ring` — zero OpenSSL, zero CMake, zero macro bloat):

```bash
# Run full unit + Zero-Trust loopback integration suite
cargo test --workspace
cargo run --release -p cocursive-cli -- self-test

# Build optimized native release binary
cargo build --release --locked -p cocursive-cli
sha256sum target/release/cocursive
```

For portable pure-`musl` static binaries (`x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` built reproducibly via `cargo-zigbuild` with zero `glibc` symbols) that run on **any** Linux distribution (Ubuntu, Debian, Arch, Fedora, Alpine, NixOS) or inside the minimal rootless [`Dockerfile`](Dockerfile) (`FROM scratch`, UID `65532`), inspect [`.github/workflows/build-and-verify.yml`](.github/workflows/build-and-verify.yml).

---

## Documentation Index

- **[`SECURITY.md`](SECURITY.md)** — Zero-Trust threat model, sandboxing invariants, Ed25519/BLAKE3 verification & vulnerability reporting.
- **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — Swarm-of-Pipelines architecture, FWHT codec, Multi-Thread Policy VM Tournament & Fair-Use `Ŧ` economics.
- **[`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md)** — Complete subcommand, flag, `--json` output, and exit-code reference.
- **[`docs/SYSTEMD_AND_TUNING.md`](docs/SYSTEMD_AND_TUNING.md)** — Rootless `systemd --user`, Docker/cgroups v2, and multi-core tuning guide.

## License

Dual-licensed under **[MIT](LICENSE)** or **[Apache-2.0](LICENSE)** at your option.
