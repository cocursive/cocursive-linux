# 24/7 Rootless `systemd` Deployment & Multi-Core Hardware Tuning Guide

## 1. Running 24/7 on a Headless Linux Server (`systemd --user`)

`cocursive` is designed to run **without `root` privileges**. To keep your node running continuously across reboots and after you close your SSH session:

```bash
# 1. Place the static binary in ~/.local/bin (or /usr/local/bin)
mkdir -p ~/.local/bin
install -m 0755 ./cocursive ~/.local/bin/cocursive

# 2. Initialize & pair with your 6-character code from https://cocursive.com
~/.local/bin/cocursive init --profile balanced
~/.local/bin/cocursive pair K9P-4X2 --name "$(hostname)"

# 3. Install & start the sandboxed user unit
~/.local/bin/cocursive service install --user --threads auto --profile balanced

# 4. Enable systemd user lingering so the service continues running after SSH logout
loginctl enable-linger "$USER"
```

### Inspecting & Live-Tuning Without Restart
```bash
# Check live telemetry in JSON or attach the Task-Manager TUI
~/.local/bin/cocursive status --json
~/.local/bin/cocursive top

# Scale down to 2 threads & 50% CPU during business hours, scale up at night (zero restart!)
~/.local/bin/cocursive tune --threads 2 --cpu-limit 50
~/.local/bin/cocursive tune --profile performance
```

---

## 2. Multi-Threading Tuning by Hardware Architecture

Run `cocursive bench` first on any new machine to measure actual multi-thread scaling across Policy VM tournaments and quantized `Q4_K` matrix-vector kernels.

### A. AMD Ryzen / EPYC & Homogeneous Server CPUs
- **Recommended**: `--profile performance` (dedicated server) or `--profile balanced` (shared host).
- Why: `performance` automatically selects **1 thread per physical core**, skipping secondary SMT/HyperThreading siblings (`thread_siblings_list`) so L1/L2 caches and AVX2/AVX-512 FMA units are not contended by sibling threads.

### B. Intel Hybrid CPUs (12th–15th Gen P-Cores + E-Cores) & ARM big.LITTLE
- `linux-hardware-guard` inspects `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`, classifies higher-frequency **Performance cores** separately from **Efficiency cores**, and pins threads to P-cores first via `sched_setaffinity`.
- If you want `cocursive` to run **exclusively on background E-cores** while leaving all P-cores 100% free for gaming or compilation, pass `--cpuset`:
  ```bash
  cocursive start --cpuset 16-23 --threads 8 --cpu-limit 80
  ```

### C. Shared Cloud VPS Instances (Hetzner, Netcup, DigitalOcean, AWS, Oracle ARM)
- Most shared-vCPU providers require sustained average CPU usage to remain below 70–85%.
- **Recommended**:
  ```bash
  cocursive service install --user --profile balanced --cpu-limit 65
  ```
- In Docker / Kubernetes / LXC containers with **cgroup v2** limits (`/sys/fs/cgroup/cpu.max` and `/sys/fs/cgroup/memory.max`), `cocursive` automatically reads container quotas rather than host `/proc/meminfo` totals so it never triggers container OOM kills.

### D. Raspberry Pi 4/5 & Fanless Mini-PCs (`aarch64`)
- Passive heatsinks can throttle above `80°C`. Configure an explicit conservative thermal ceiling:
  ```bash
  cocursive service install --user --profile balanced --max-temp-c 72
  ```
  When the SoC reaches `72.0°C`, compute pauses automatically and resumes cleanly once cooled to `62.0°C` (`-10°C` hysteresis band).
