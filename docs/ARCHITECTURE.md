# CoCursive Linux Architecture: Multi-Threaded Compute & Swarm-of-Pipelines

## 1. Role of Linux Nodes in the CoCursive Mesh

The CoCursive / AetherMesh network unites three complementary device tiers into a BitTorrent-like fair-use compute fabric:

- **Web Browser Nodes (`WEB-WASM`)**: Zero-install 1-click onboarding, OPFS shard caching, and burst PoUC / WebRTC edge participation.
- **Android NDK Nodes (`ANDROID-NDK`)**: Ultra-low-power (2–4 W) 24/7 drawer miners (`~33.5 MB` RSS, `37.5°C` battery guard) evolving transport policies.
- **Linux Native Nodes (`LINUX-X64` / `LINUX-ARM64`)**: **24/7 Heavy Compute Backbone** — multi-core servers, workstations, VPS instances, and ARM64 mini-PCs providing sustained multi-threaded optimization tournaments, persistent `/ws/signal` quorum anchors, and high-bandwidth quantized GGUF matrix execution.

Instead of chaining hundreds of devices into a single high-latency sequential line, the network organizes nodes into **parallel regional swarms (3–8 low-latency peers per pipeline)**, maximizing aggregate concurrent user capacity while keeping single-stream token latency fast.

---

## 2. Crate Graph & Responsibilities

```text
cocursive-cli          -> User CLI, `--json` AI-agent interface, TUI dashboard, systemd --user unit manager
 ├── linux-mesh-client     -> Zero-Trust rustls HTTPS, RFC-6455 WSS (/ws/signal), HTTP 206 Range + BLAKE3 sync
 ├── linux-compute-engine  -> Parallel N-thread Policy VM Tournament, Radix-4 FWHT Codec, Multi-Thread Qwen2.5 GGUF
 ├── linux-crypto-trust    -> Pure-Rust streaming BLAKE3, Ed25519 manifest & hop signatures, Secret Scrubber
 └── linux-hardware-guard  -> Linux /proc + /sys topology, SMT & P/E cores, cgroups v2, thermal hysteresis, 0600 perms
```

---

## 3. Why Multi-Threading Uses Local Tournaments (Zero Server Spam)

`aethermesh-server` enforces a strict anti-farming reward cap of **`12` verified PoUC batches per minute per device** (one batch every `>= 5.4` seconds).

If an 8-core or 32-core Linux server simply issued `N` concurrent HTTP requests per second, extra requests would hit rate limits without earning additional `Ŧ`. Instead, `linux-compute-engine` uses **Parallel Intra-Cycle Tournaments**:

1. At the start of each `5.4 s` cycle, the daemon fetches **one** `GET /api/apk-forge/job` challenge.
2. `run_parallel_policy_tournament` spawns `N` scoped worker threads (`std::thread::scope`), optionally pinned via `sched_setaffinity` to distinct physical Performance cores.
3. Each thread explores `proposals_per_thread` evolutionary candidates (AST `SelectGt` multi-regime crossovers, incumbent parameter perturbations, BDP lookahead envelopes, and backward register-liveness dead-code elimination), testing every candidate locally against all **8 paired common-random-number trials** and the **4-hop `25x`-outlier Sign-Coherent FWHT Anchor Guard (`cosine >= 0.965`)**.
4. Only the **single global tournament champion** across all `N` threads is submitted to `POST /api/apk-forge/submit`.

**Result**: Network load on the coordinator remains identical to a 1-core phone (`~11.1 req/min`), while a multi-core Linux server evaluates `8x–32x` deeper policy trees per cycle, dramatically increasing its rate of global MAP-Elites promotions (`+0.250000 Ŧ` Discovery Bonus = `5x` base reward) and directly accelerating the mesh's transport policies!

---

## 4. Multi-Threaded Quantized GGUF Execution (`qwen_mt.rs`)

For real transformer layer shards (`AMESHEMB`, `AMESHLYR`, `AMESHLMH`), `matvec_quantized_parallel` quantizes the input activation vector (`f32 -> BlockQ8_0` or `BlockQ8K`) **once** on stack/scratch buffers, then partitions output matrix rows across `N` scoped threads with zero heap cloning of weight blobs — accelerating `attn_q`, `attn_out`, `ffn_gate`, `ffn_up`, `ffn_down`, and the `151,936`-row partitioned `lm_head`.

---

## 5. Ed25519 Signed Hop Commitments (Byzantine Canary Audit Foundation)

Every initialized Linux node generates a persistent `0600`-protected `Ed25519` keypair (`node_identity.key`). `NodeIdentity::sign_hop` produces non-repudiable `SignedHopCommitment` envelopes binding `(job_id, model_id, layer_start..layer_end, blake3(input), blake3(output), timestamp_ms)` — enabling deterministic probabilistic Canary/Shadow auditing and slashing of modified untrusted binaries in multi-node inference swarms.
