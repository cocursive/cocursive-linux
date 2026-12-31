# `cocursive` CLI & `--json` Automation Reference

Every command supports **`--json`** for deterministic, ANSI-free machine parsing by AI server agents (such as **Claude Code**), monitoring pipelines, and configuration management tools.

---

## 1. Exit Codes

| Exit Code | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `EXIT_OK` | Command succeeded cleanly. |
| `2` | `EXIT_USAGE` | Invalid CLI flag, malformed argument, or missing local shard prerequisite. |
| `3` | `EXIT_AUTH` | Node unlinked, invalid/expired `XXX-XXX` pairing code, or revoked `ccw_...` token. |
| `4` | `EXIT_NETWORK` | DNS, TCP, TLS handshake, or upstream HTTP `5xx`/`429` error. |
| `5` | `EXIT_SECURITY` | Zero-Trust security guard tripped (`BLAKE3` mismatch, `Ed25519` failure, cleartext WAN URL, or leaked secret in prompt). |

---

## 2. Environment Variables

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `COCURSIVE_HOME` | Overrides base directory for isolated multi-node or container setups (`config/`, `data/`, `systemd/`). | Unset (uses XDG paths) |
| `XDG_CONFIG_HOME` | Base directory for `cocursive/config.toml`, `credentials.json`, and `node_identity.key`. | `~/.config` |
| `XDG_DATA_HOME` | Base directory for `cocursive/status.json`, `runtime_control.json`, and `models/shards/`. | `~/.local/share` |
| `NO_COLOR` | Disables all ANSI color codes in TUI and status output when set. | Unset |

---

## 3. Subcommands

### `cocursive init`
Initializes `0700` directories, writes `config.toml` (`0600`), and generates the node's `Ed25519` identity keypair (`node_identity.key`, `0600`).
```bash
cocursive init [--profile eco|balanced|performance|max] [--threads <N|auto>] [--cpu-limit <10..100>] [--cpuset <LIST>] [--region <EuEast|EuWest|UsEast|UsWest|ApSouth|ApEast>] [--json]
```

### `cocursive pair <CODE>`
Claims a 10-minute single-use 6-character pairing code from `https://cocursive.com` (`+ Add Linux Server / PC`) and stores the scoped `ccw_...` (`MINE_ONLY`) bearer token with `chmod 0600`.
```bash
cocursive pair K9P-4X2 [--name "prod-epyc-01"] [--json]
```

### `cocursive balance` / `cocursive whoami`
Queries `GET /api/miner/worker/status` and prints account `cc1_...` receive address, total `Ŧ` balance, node `Ŧ` earnings, verified PoUC batches, and MAP-Elites discoveries won.
```bash
cocursive balance [--json]
```

### `cocursive unlink`
Overwrites `credentials.json` with zero bytes and deletes it from disk.
```bash
cocursive unlink [--json]
```

### `cocursive start`
Runs the multi-threaded PoUC + `/ws/signal` Quorum daemon.
- Without `--headless` or `--json`: renders the live Task-Manager terminal TUI.
- With `--headless`: emits clean single-line cycle logs suitable for `systemd` / `journalctl`.
- With `--json`: emits one newline-delimited `DaemonStatusSnapshot` JSON object per completed cycle.
```bash
cocursive start [--profile balanced] [--threads 4] [--cpu-limit 80] [--cpuset 0-3] [--max-ram-mb 4096] [--max-temp-c 85] [--mode hybrid|forge|split] [--headless] [--iterations N] [--json]
```

### `cocursive status` & `cocursive top`
Reads the atomic `status.json` snapshot updated by a running background daemon.
```bash
cocursive status --json
cocursive top [--frames N]
```

### `cocursive tune`, `pause`, `resume`, `stop`
Hot-reloads thread counts, CPU throttling, or pause/shutdown state on a running daemon **without restarting or dropping state**:
```bash
cocursive tune --threads 8 --cpu-limit 90 --profile performance [--json]
cocursive pause [--json]
cocursive resume [--json]
cocursive stop [--json]
```

### `cocursive service <install|uninstall|status|logs|print-unit>`
Installs or manages the rootless, OS-sandboxed `systemd --user` service (`~/.config/systemd/user/cocursive.service`).
```bash
cocursive service install --user --threads 4 --cpu-limit 75 [--no-start] [--json]
cocursive service status
cocursive service logs
cocursive service uninstall [--json]
```

### `cocursive models <list|sync|verify|clean>`
Manages local GGUF model shards with resumable HTTP `206 Range` transfers and mandatory pre-commit `BLAKE3` verification.
```bash
cocursive models sync [--json]
cocursive models verify [--json]
cocursive models clean [--json]
```

### `cocursive infer "<PROMPT>"`
Runs local multi-threaded `Qwen2.5-Coder` generation over verified local shards (protected by the Client-Side Secret Scrubber).
```bash
cocursive infer "fn binary_search(arr: &[i32], target: i32) -> Option<usize> {" --threads 4 --max-tokens 48 [--json]
```

### `cocursive bench`, `doctor`, `update`, `self-test`
```bash
cocursive bench [--threads 1,2,4,8] [--json]
cocursive doctor [--offline] [--json]
cocursive update --check [--json]
cocursive self-test [--json]
```
