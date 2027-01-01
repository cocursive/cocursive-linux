// /crates/cocursive-cli/src/systemd_tui.rs
#![forbid(unsafe_code)]

use crate::config_vault::{DaemonStatusSnapshot, NodePaths};
use linux_mesh_client::protocol::format_micro_tokens;
use std::path::Path;

/// Generates a hardened rootless `systemd --user` unit file for 24/7 background operation.
/// Enforces `NoNewPrivileges=yes`, `PrivateTmp=yes`, `ProtectSystem=strict`, and scoped `ReadWritePaths`.
pub fn generate_hardened_systemd_user_unit(
    binary_path: &Path,
    paths: &NodePaths,
    extra_flags: &str,
) -> String {
    let bin = binary_path.display();
    let cfg_dir = paths.config_dir.display();
    let data_dir = paths.data_dir.display();
    let flags = if extra_flags.trim().is_empty() {
        "--headless".to_string()
    } else {
        format!("--headless {}", extra_flags.trim())
    };

    format!(
        "[Unit]\n\
         Description=CoCursive / AetherMesh Zero-Trust Distributed AI Compute Node\n\
         Documentation=https://github.com/cocursive/cocursive-linux\n\
         After=network-online.target\n\
         Wants=network-online.target\n\
         \n\
         [Service]\n\
         Type=simple\n\
         ExecStart=\"{bin}\" start {flags}\n\
         ExecStop=\"{bin}\" stop\n\
         Restart=on-failure\n\
         RestartSec=8\n\
         Environment=NO_COLOR=1\n\
         \n\
         # Zero-Trust OS Sandboxing (100% Rootless — Home tmpfs isolation hides ~/.ssh, ~/.aws, ~/.gnupg)\n\
         NoNewPrivileges=yes\n\
         PrivateTmp=yes\n\
         PrivateDevices=yes\n\
         ProtectSystem=strict\n\
         ProtectHome=tmpfs\n\
         BindPaths=\"{cfg_dir}\" \"{data_dir}\"\n\
         BindReadOnlyPaths=\"{bin}\"\n\
         ProtectControlGroups=yes\n\
         ProtectKernelTunables=yes\n\
         ProtectKernelModules=yes\n\
         ProtectHostname=yes\n\
         ProtectClock=yes\n\
         RestrictRealtime=yes\n\
         RestrictSUIDSGID=yes\n\
         LockPersonality=yes\n\
         SystemCallArchitectures=native\n\
         ReadWritePaths=\"{cfg_dir}\" \"{data_dir}\"\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    )
}

fn render_ascii_sparkline(values: &[f32], width: usize) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() {
        return "·".repeat(width);
    }
    let slice = if values.len() > width {
        &values[values.len() - width..]
    } else {
        values
    };
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        return "·".repeat(width);
    }
    let span = (max_v - min_v).max(1e-4);
    let pad = width.saturating_sub(slice.len());
    let mut out = String::with_capacity(width * 3);
    for _ in 0..pad {
        out.push('·');
    }
    for &v in slice {
        let norm = ((v - min_v) / span).clamp(0.0, 1.0);
        let idx = ((norm * 7.0).round() as usize).min(7);
        out.push(BARS[idx]);
    }
    out
}

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

/// Renders a clean, Task-Manager-style terminal dashboard frame (ANSI or plain ASCII when `no_color`).
pub fn render_tui_frame(snap: &DaemonStatusSnapshot, no_color: bool) -> String {
    let (c_reset, c_cyan, c_green, c_amber, c_dim, c_bold) = if no_color {
        ("", "", "", "", "", "")
    } else {
        (
            "\x1b[0m",
            "\x1b[36m",
            "\x1b[32m",
            "\x1b[33m",
            "\x1b[90m",
            "\x1b[1m",
        )
    };

    let state_badge = if !snap.running {
        format!("{c_amber}[STOPPED]{c_reset}")
    } else if snap.paused {
        format!("{c_amber}[PAUSED]{c_reset}")
    } else if snap.thermal_state != "ActiveCompute" {
        format!("{c_amber}[THERMAL COOLDOWN]{c_reset}")
    } else {
        format!("{c_green}[ACTIVE COMPUTE]{c_reset}")
    };

    let acct_str = match (&snap.account_handle, snap.account_balance_micro) {
        (Some(h), Some(bal)) => format!("{h}  |  Balance: {c_green}{c_bold}{}{c_reset}", format_micro_tokens(bal)),
        (Some(h), None) => format!("{h}  |  Linked ({})", snap.device_id.as_deref().unwrap_or("-")),
        _ => "Unlinked (Anonymous Mesh Contribution — run `cocursive pair <CODE>` to earn Ŧ)".to_string(),
    };

    let temp_str = match snap.cpu_temp_c {
        Some(t) => format!("{t:.1}°C ({})", snap.thermal_state),
        None => format!("Virtual/VPS ({})", snap.thermal_state),
    };

    let ws_str = if snap.ws_quorum_connected {
        format!("{c_green}VERIFIED QUORUM PEER{c_reset}")
    } else {
        format!("{c_dim}HTTP PoUC Mode{c_reset}")
    };

    let infer_str = match (&snap.hosted_model, &snap.hosted_layers) {
        (Some(m), Some(l)) => {
            let badge = if snap.native_split_infer_ready {
                format!("{c_green}NATIVE SPLIT READY{c_reset}")
            } else {
                format!("{c_amber}LOCAL LOADED (pair account to serve mesh){c_reset}")
            };
            format!(
                "{badge} [{m} L{l}]  |  {} reqs  |  {} tokens",
                snap.infer_requests_served, snap.infer_tokens_generated
            )
        }
        _ => format!("{c_dim}PoUC-Only (run `cocursive models sync` to host split-LLM layers){c_reset}"),
    };

    let spark_tps = render_ascii_sparkline(&snap.tps_history, 36);
    let spark_evals = render_ascii_sparkline(&snap.evals_sec_history, 36);

    format!(
        "{c_bold}{c_cyan}==============================================================================={c_reset}\n\
         {c_bold} COCURSIVE LINUX NODE v{}{c_reset}  {state_badge}  Uptime: {}\n\
         {c_cyan}-------------------------------------------------------------------------------{c_reset}\n\
          Account   : {acct_str}\n\
          Session + : {c_green}{}{c_reset}  ({} verified batches  |  {} MAP-Elites discoveries)\n\
          Identity  : {}  [{}]  ({})\n\
         {c_cyan}-------------------------------------------------------------------------------{c_reset}\n\
          CPU & SIMD: {}  [{}]\n\
          Threads   : {c_bold}{} worker threads{c_reset}  (Profile: {}  |  CPU Cap: {}%)\n\
          Memory/Thm: {:.1} / {:.0} MB RSS  |  Thermal: {}\n\
          Network   : {}  |  RTT {:.1} ms (±{:.1} ms)  |  {}\n\
          Inference : {infer_str}\n\
          Target    : {c_cyan}{}{c_reset}  |  Cosine {:.4} (>= 0.9650)  |  {} total evals\n\
         {c_cyan}-------------------------------------------------------------------------------{c_reset}\n\
          Regime TPS [{:>6.2} tok/s ] {c_green}{spark_tps}{c_reset}\n\
          Tournament [{:>6.0} eval/s] {c_cyan}{spark_evals}{c_reset}\n\
         {c_cyan}-------------------------------------------------------------------------------{c_reset}\n\
          Last Event: {}\n\
          {c_dim}Controls: `cocursive tune --threads <N> --cpu-limit <%>` | `cocursive stop` | Ctrl+C{c_reset}\n\
         {c_bold}{c_cyan}==============================================================================={c_reset}",
        snap.version,
        format_uptime(snap.uptime_secs),
        format_micro_tokens(snap.session_minted_micro),
        snap.verified_batches_session,
        snap.promotions_won_session,
        snap.node_id,
        snap.platform,
        snap.node_pubkey_fingerprint,
        snap.cpu_model,
        snap.simd_features.join(", "),
        snap.active_threads,
        snap.profile,
        snap.cpu_limit_pct,
        snap.rss_mb,
        snap.ram_cap_mb,
        temp_str,
        snap.server_url,
        snap.rtt_ms,
        snap.jitter_ms,
        ws_str,
        snap.active_regime,
        snap.latest_cosine,
        snap.candidates_evaluated_total,
        snap.latest_effective_tps,
        snap.latest_evals_per_sec,
        snap.last_event
    )
}

/// Generates the Unix manual page `cocursive(1)` in standard roff format.
pub fn generate_manpage_roff() -> String {
    format!(
        ".TH COCURSIVE 1 \"2026\" \"cocursive {}\" \"CoCursive Linux User Manual\"\n\
         .SH NAME\n\
         cocursive \\- Zero-Trust multi-threaded Linux compute & split-LLM node for cocursive.com\n\
         .SH SYNOPSIS\n\
         .B cocursive\n\
         .I <COMMAND>\n\
         [\\fIOPTIONS\\fR] [\\fB--json\\fR]\n\
         .SH DESCRIPTION\n\
         Native Rust multi-threaded Linux client for distributed MAP-Elites Policy VM optimization,\n\
         Radix-4 Fast Walsh-Hadamard Transform (FWHT) activation compression, and BLAKE3-verified\n\
         GGUF split-model inference on https://cocursive.com.\n\
         .SH COMMANDS\n\
         .TP\n\
         .B init\n\
         Initialize rootless configuration (0600) and Ed25519 cryptographic node identity.\n\
         .TP\n\
         .B pair <CODE>\n\
         Claim a 6-character pairing code from cocursive.com to earn Compute Tokens (U+0166).\n\
         .TP\n\
         .B start\n\
         Run the multi-threaded compute daemon (--threads, --profile, --cpu-limit, --cpuset, --headless).\n\
         .TP\n\
         .B top\n\
         Display live terminal Task-Manager telemetry for a running background node.\n\
         .TP\n\
         .B status / balance\n\
         Print node health, thread utilization, and verified Compute Token balance (--json supported).\n\
         .TP\n\
         .B tune\n\
         Hot-reload active worker threads, CPU limit percentage, or pause/resume state without restart.\n\
         .TP\n\
         .B models <list|sync|verify|clean>\n\
         Resumable HTTP 206 GGUF shard synchronization with pre-commit BLAKE3 verification.\n\
         .TP\n\
         .B service <install|uninstall|status|logs>\n\
         Manage hardened rootless systemd --user background service.\n\
         .TP\n\
         .B bench / doctor / update\n\
         Multi-thread CPU scaling benchmark, security/hardware audit, and SHA-256 release verification.\n",
        env!("CARGO_PKG_VERSION")
    )
}

/// Generates shell completion scripts (`bash`, `zsh`, or `fish`).
pub fn generate_shell_completions(shell: &str) -> Result<String, String> {
    let cmds = "init pair whoami balance unlink start top status tune pause resume stop service models infer infer-local bench doctor update completions man self-test";
    match shell.trim().to_ascii_lowercase().as_str() {
        "bash" => Ok(format!(
            "_cocursive_completions() {{\n  local cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n  if [ $COMP_CWORD -eq 1 ]; then\n    COMPREPLY=( $(compgen -W \"{cmds}\" -- \"$cur\") )\n  else\n    COMPREPLY=( $(compgen -W \"--json --model --layers --threads --profile --cpu-limit --cpuset --headless --enable-inference --server-url --help\" -- \"$cur\") )\n  fi\n}}\ncomplete -F _cocursive_completions cocursive\n"
        )),
        "zsh" => Ok(format!(
            "#compdef cocursive\n_cocursive() {{\n  local -a subcmds\n  subcmds=({cmds})\n  _describe 'command' subcmds\n}}\ncompdef _cocursive cocursive\n"
        )),
        "fish" => {
            let mut out = String::new();
            for c in cmds.split_whitespace() {
                out.push_str(&format!(
                    "complete -c cocursive -n '__fish_use_subcommand' -a '{c}'\n"
                ));
            }
            out.push_str("complete -c cocursive -l json -d 'Emit machine-readable JSON output'\n");
            out.push_str("complete -c cocursive -l threads -d 'Set worker thread count'\n");
            out.push_str("complete -c cocursive -l profile -d 'Set eco, balanced, performance, or max'\n");
            Ok(out)
        }
        other => Err(format!("unsupported shell '{other}' (expected bash, zsh, or fish)")),
    }
}
