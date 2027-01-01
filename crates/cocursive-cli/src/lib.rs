// /crates/cocursive-cli/src/lib.rs
#![forbid(unsafe_code)]

pub mod config_vault;
pub mod daemon_loop;
pub mod self_test;
pub mod systemd_tui;

use config_vault::{
    now_unix_ms, DaemonStatusSnapshot, NodeConfig, NodePaths, RuntimeControlCommand,
    StoredCredentials, CURRENT_LINUX_VERSION_CODE, CURRENT_LINUX_VERSION_NAME,
};
use daemon_loop::{run_node_daemon, StartOptions};
use linux_compute_engine::policy_tournament::{
    evaluate_full_8trial_suite, run_parallel_policy_tournament, CellEliteEntry, PolicyProgram,
    RegimeCell, TournamentConfig, DETERMINISTIC_SEED,
};
use linux_compute_engine::qwen_mt::{
    benchmark_quantized_matmul_scaling, LayerSliceSpec, MultiThreadQwenEngine,
    DEFAULT_SESSION_RING_CAP,
};
use linux_crypto_trust::blake3_pure::blake3_hash_reader;
use linux_crypto_trust::ed25519_trust::NodeIdentity;
use linux_crypto_trust::secret_scrubber::{mask_bearer_token, scan_prompt_for_secrets};
use linux_hardware_guard::os_affinity::verify_file_mode_0600;
use linux_hardware_guard::simd_kernels::active_simd_backend_name;
use linux_hardware_guard::topology::ComputeProfile;
use linux_hardware_guard::LinuxHardwareSupervisor;
use linux_mesh_client::protocol::{
    format_micro_tokens, is_shard_required_for_slice, normalize_allowlisted_model_id,
    LinuxMeshClient, ALLOWLISTED_MODEL_IDS,
};
use self_test::run_full_zero_trust_self_test;
use serde::Serialize;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;
use systemd_tui::{
    generate_hardened_systemd_user_unit, generate_manpage_roff, generate_shell_completions,
    render_tui_frame,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_AUTH: i32 = 3;
pub const EXIT_NETWORK: i32 = 4;
pub const EXIT_SECURITY: i32 = 5;

fn print_out<T: Serialize>(json_mode: bool, payload: &T, human_text: &str) {
    if json_mode {
        if let Ok(s) = serde_json::to_string_pretty(payload) {
            println!("{s}");
        }
    } else {
        println!("{human_text}");
    }
}

fn emit_cli_error(json_mode: bool, code: i32, msg: &str) -> i32 {
    if json_mode {
        println!(
            "{}",
            serde_json::json!({
                "ok": false,
                "exit_code": code,
                "error": msg,
            })
        );
    } else {
        eprintln!("error: {msg}");
    }
    code
}

pub fn print_global_help() {
    println!(
        "CoCursive Linux Node v{CURRENT_LINUX_VERSION_NAME} — Zero-Trust Multi-Threaded Distributed AI Client\n\
         Repository: https://github.com/cocursive/cocursive-linux  |  Network: https://cocursive.com\n\
         \n\
         USAGE:\n\
           cocursive <COMMAND> [OPTIONS] [--json]\n\
         \n\
         ACCOUNT & PAIRING COMMANDS:\n\
           init               Initialize rootless config (0600) & Ed25519 node cryptographic identity\n\
           pair <XXX-XXX>     Link this Linux server/PC to your cocursive.com account to earn Ŧ\n\
           balance / whoami   Query live verified Compute Token (Ŧ) balance & node statistics\n\
           unlink             Securely shred & delete local MINE_ONLY worker token\n\
         \n\
         COMPUTE NODE & MULTI-THREAD CONTROL:\n\
           start              Start multi-threaded PoUC + Quorum node (TUI or --headless / --json)\n\
           top                Attach live Task-Manager terminal TUI to a running background node\n\
           status             Show local daemon state, active threads, RAM RSS, temp & earnings\n\
           tune               Hot-reload --threads, --cpu-limit, or --profile on a running daemon\n\
           pause / resume     Temporarily suspend or resume compute cycles without stopping daemon\n\
           stop               Request graceful checkpoint & shutdown of running background daemon\n\
         \n\
         24/7 SYSTEMD SERVICE (ROOTLESS):\n\
           service <ACTION>   install | uninstall | status | logs | print-unit (systemd --user)\n\
         \n\
         MODELS, INFERENCE & AUDIT:\n\
           models <ACTION>    list | sync | verify | clean (HTTP 206 Range + BLAKE3 verification)\n\
           infer-local        Run local multi-threaded Qwen2.5 codegen (--prompt \"...\" --max-tokens 32)\n\
           bench              Benchmark 1..N thread scaling (Policy VM Tournament + Q4_K MatMul)\n\
           doctor             Full hardware, SIMD, cgroups v2, 0600 permissions & TLS audit\n\
           update --check     Verify official release SHA-256 manifest (never auto-executes binaries)\n\
           self-test          Run offline deterministic Zero-Trust end-to-end verification suite\n\
           completions <SH>   Generate shell completions for bash, zsh, or fish\n\
           man                Emit Unix roff manual page cocursive(1)\n\
         \n\
         MULTI-THREAD & HARDWARE FLAGS (for `init`, `start`, `tune`, `bench`, `service install`):\n\
           --threads <N|auto>         Explicit worker thread count (1..256 or auto)\n\
           --profile <NAME>           eco | balanced (default) | performance | max\n\
           --model <MODEL_ID>         qwen2.5-coder-0.5b (default) | qwen2.5-coder-1.5b | qwen2.5-coder-3b\n\
           --layers <auto|START..END> Bounded layer slice to host in RAM (e.g. auto, 0..24, 0..12)\n\
           --enable-inference         Auto-sync & host split-inference shards on `cocursive start`\n\
           --cpu-limit <10..100>      Average CPU duty-cycle cap percentage\n\
           --cpuset <LIST>            Pin worker threads to specific CPUs (e.g. 0-3,8-11)\n\
           --max-ram-mb <MB>          Hard resident memory ceiling (also honors cgroup memory.max)\n\
           --max-temp-c <CELSIUS>     Thermal pause ceiling with -10°C cooldown hysteresis\n\
           --mode <hybrid|forge|split> Compute workload mode (default: hybrid)\n\
           --server-url <HTTPS_URL>   Coordinator URL (default: https://cocursive.com)\n\
           --json                     Structured JSON output (ideal for Claude / AI agents & scripts)"
    );
}

fn flag_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    for i in 0..args.len().saturating_sub(1) {
        if args[i] == flag {
            return Some(args[i + 1].as_str());
        }
    }
    for a in args {
        if let Some(rest) = a.strip_prefix(&format!("{flag}=")) {
            return Some(rest);
        }
    }
    None
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn extract_infer_prompt(sub_args: &[String]) -> Option<&str> {
    if let Some(p) = flag_val(sub_args, "--prompt").or_else(|| flag_val(sub_args, "-p")) {
        return Some(p);
    }
    const BOOL_FLAGS: &[&str] = &[
        "--json",
        "--allow-secrets-local-only",
        "--headless",
        "--no-tui",
        "--enable-inference",
    ];
    const VAL_FLAGS: &[&str] = &[
        "--threads",
        "--max-tokens",
        "--profile",
        "--cpuset",
        "--cpu-limit",
        "--max-ram-mb",
        "--max-temp-c",
        "--server-url",
        "--name",
        "--region",
        "--mode",
        "--proposals-per-thread",
        "--model",
        "--layers",
        "--power-tier",
    ];
    let mut i = 0usize;
    while i < sub_args.len() {
        let a = sub_args[i].as_str();
        if a == "--" {
            return sub_args.get(i + 1).map(String::as_str);
        }
        if BOOL_FLAGS.contains(&a) {
            i += 1;
            continue;
        }
        if VAL_FLAGS.contains(&a) {
            i += 2;
            continue;
        }
        if VAL_FLAGS
            .iter()
            .any(|vf| a.starts_with(vf) && a[vf.len()..].starts_with('='))
        {
            i += 1;
            continue;
        }
        return Some(a);
    }
    None
}

fn apply_cli_overrides_to_config(cfg: &mut NodeConfig, args: &[String]) -> Result<(), String> {
    if let Some(u) = flag_val(args, "--server-url") {
        cfg.server_url = u.trim().to_string();
    }
    if let Some(n) = flag_val(args, "--name") {
        cfg.node_name = n.trim().to_string();
    }
    if let Some(r) = flag_val(args, "--region") {
        cfg.region = r.trim().to_string();
    }
    if let Some(m) = flag_val(args, "--mode") {
        let low = m.trim().to_ascii_lowercase();
        if !matches!(low.as_str(), "hybrid" | "auto" | "forge" | "split") {
            return Err(format!("invalid --mode '{m}' (expected hybrid, forge, or split)"));
        }
        cfg.mode = if low == "auto" { "hybrid".into() } else { low };
    }
    if let Some(p) = flag_val(args, "--profile") {
        let prof = ComputeProfile::from_str_loose(p)?;
        cfg.profile = prof.as_str().to_string();
    }
    if let Some(t) = flag_val(args, "--threads") {
        if t.eq_ignore_ascii_case("auto") {
            cfg.threads = 0;
        } else {
            let n: usize = t
                .parse()
                .map_err(|_| format!("invalid --threads '{t}' (expected 1..256 or auto)"))?;
            if n == 0 || n > 256 {
                return Err("--threads must be between 1 and 256 (or 'auto')".to_string());
            }
            cfg.threads = n;
        }
    }
    if let Some(cs) = flag_val(args, "--cpuset") {
        let _ = linux_hardware_guard::topology::parse_cpuset_list(cs)?;
        cfg.cpuset = cs.trim().to_string();
    }
    if let Some(lim) = flag_val(args, "--cpu-limit") {
        let pct: u8 = lim
            .parse()
            .map_err(|_| format!("invalid --cpu-limit '{lim}' (expected 10..100)"))?;
        if !(10..=100).contains(&pct) {
            return Err("--cpu-limit must be between 10 and 100".to_string());
        }
        cfg.cpu_limit_pct = pct;
    }
    if let Some(ram) = flag_val(args, "--max-ram-mb") {
        cfg.max_ram_mb = ram
            .parse()
            .map_err(|_| format!("invalid --max-ram-mb '{ram}'"))?;
    }
    if let Some(tmp) = flag_val(args, "--max-temp-c") {
        cfg.max_temp_c = tmp
            .parse()
            .map_err(|_| format!("invalid --max-temp-c '{tmp}'"))?;
    }
    if let Some(ppt) = flag_val(args, "--proposals-per-thread") {
        cfg.proposals_per_thread = ppt
            .parse::<usize>()
            .map_err(|_| format!("invalid --proposals-per-thread '{ppt}'"))?
            .clamp(4, 256);
    }
    if let Some(mdl) = flag_val(args, "--model") {
        let canon = normalize_allowlisted_model_id(mdl)?;
        cfg.model_id = canon.to_string();
    }
    if let Some(ly) = flag_val(args, "--layers") {
        let _ = LayerSliceSpec::parse(ly)?;
        cfg.layers = ly.trim().to_string();
    }
    if let Some(pt) = flag_val(args, "--power-tier") {
        let low = pt.trim().to_ascii_lowercase();
        if !matches!(
            low.as_str(),
            "backbone_24x7" | "docked_wifi_ac" | "battery_mobile"
        ) {
            return Err(format!(
                "invalid --power-tier '{pt}' (expected backbone_24x7, docked_wifi_ac, or battery_mobile)"
            ));
        }
        cfg.power_tier = low;
    }
    Ok(())
}

pub fn run_cli_from_args(args: &[String], custom_home: Option<&Path>) -> i32 {
    let json_mode = has_flag(args, "--json");
    if args.len() <= 1 || has_flag(&args[1..2], "--help") || has_flag(&args[1..2], "-h") || args[1] == "help" {
        print_global_help();
        return EXIT_OK;
    }
    if args[1] == "--version" || args[1] == "-V" || args[1] == "version" {
        let v = serde_json::json!({
            "name": "cocursive",
            "version": CURRENT_LINUX_VERSION_NAME,
            "version_code": CURRENT_LINUX_VERSION_CODE,
            "arch": std::env::consts::ARCH,
            "os": std::env::consts::OS,
        });
        print_out(
            json_mode,
            &v,
            &format!("cocursive {CURRENT_LINUX_VERSION_NAME} ({}/{})", std::env::consts::OS, std::env::consts::ARCH),
        );
        return EXIT_OK;
    }

    let subcmd = args[1].as_str();
    let sub_args = &args[2..];
    if has_flag(sub_args, "--help") || has_flag(sub_args, "-h") {
        print_global_help();
        return EXIT_OK;
    }

    let paths = NodePaths::resolve(custom_home);

    match subcmd {
        "init" => {
            if let Err(e) = paths.ensure_dirs() {
                return emit_cli_error(json_mode, EXIT_SECURITY, &e);
            }
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            if let Err(e) = cfg.save(&paths.config_file) {
                return emit_cli_error(json_mode, EXIT_SECURITY, &e);
            }
            let ident = match NodeIdentity::load_or_create(&paths.identity_key_file) {
                Ok(id) => id,
                Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
            };
            let ctrl = match cfg.to_thread_control() {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };
            let sup = match LinuxHardwareSupervisor::probe(&ctrl, None, None) {
                Ok(s) => s,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };

            let resp = serde_json::json!({
                "ok": true,
                "config_file": paths.config_file,
                "model_id": cfg.model_id,
                "identity_fingerprint": ident.fingerprint,
                "public_key_hex": ident.public_key_hex,
                "profile": sup.thread_plan.profile.as_str(),
                "active_threads": sup.thread_plan.active_threads,
                "cpu_limit_pct": sup.thread_plan.cpu_limit_pct,
                "cpu_model": sup.thread_plan.cpu_model,
                "simd_features": sup.thread_plan.simd_features,
                "ram_budget_mb": sup.ram_budget.effective_cap_mb,
            });
            print_out(
                json_mode,
                &resp,
                &format!(
                    "Initialized CoCursive Linux node!\n\
                     - Config (0600) : {}\n\
                     - Node Identity : {} ({})\n\
                     - Hardware Plan : {} ({}) -> {} worker threads @ {}% CPU limit ({:.0} MB RAM cap)\n\
                     Next step: pair your account with `cocursive pair <6-CHAR-CODE>` or run `cocursive start`.",
                    paths.config_file.display(),
                    ident.fingerprint,
                    &ident.public_key_hex[..16],
                    sup.thread_plan.cpu_model,
                    sup.thread_plan.simd_features.join(", "),
                    sup.thread_plan.active_threads,
                    sup.thread_plan.cpu_limit_pct,
                    sup.ram_budget.effective_cap_mb
                ),
            );
            EXIT_OK
        }

        "pair" => {
            let Some(code_arg) = sub_args.iter().find(|a| !a.starts_with('-')) else {
                return emit_cli_error(
                    json_mode,
                    EXIT_USAGE,
                    "missing 6-character pairing code (usage: `cocursive pair K9P-4X2 [--name my-server]`)",
                );
            };
            if let Err(e) = paths.ensure_dirs() {
                return emit_cli_error(json_mode, EXIT_SECURITY, &e);
            }
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            let _ = cfg.save(&paths.config_file);
            let ident = match NodeIdentity::load_or_create(&paths.identity_key_file) {
                Ok(id) => id,
                Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
            };

            let mut client = match LinuxMeshClient::new(&cfg.server_url, None) {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
            };
            let platform = linux_hardware_guard::topology::canonical_platform_tag();
            let claimed = match client.claim_pairing_code_with_identity(
                code_arg,
                &cfg.node_name,
                platform,
                Some(&ident.public_key_hex),
            ) {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_AUTH, &e),
            };
            let creds = StoredCredentials {
                worker_token: claimed.worker_token.clone(),
                account_handle: claimed.account_handle.clone(),
                device_id: claimed.device_id.clone(),
                device_label: claimed.label.clone(),
                platform: platform.to_string(),
                paired_at_unix_ms: now_unix_ms(),
            };
            if let Err(e) = creds.save_secure(&paths.credentials_file) {
                return emit_cli_error(json_mode, EXIT_SECURITY, &e);
            }

            let out = serde_json::json!({
                "ok": true,
                "paired": true,
                "account_handle": creds.account_handle,
                "device_id": creds.device_id,
                "device_label": creds.device_label,
                "platform": creds.platform,
                "node_public_key_ed25519": ident.public_key_hex,
                "worker_token_masked": mask_bearer_token(&creds.worker_token),
                "credentials_file": paths.credentials_file,
            });
            print_out(
                json_mode,
                &out,
                &format!(
                    "Successfully paired Linux node to account {}!\n\
                     - Device ID   : {} ({})\n\
                     - Platform    : {}\n\
                     - Token Scope : {} (MINE_ONLY, stored 0600)\n\
                     Run `cocursive start` or `cocursive service install --user` to start earning Compute Tokens (Ŧ).",
                    creds.account_handle,
                    creds.device_id,
                    creds.device_label,
                    creds.platform,
                    mask_bearer_token(&creds.worker_token)
                ),
            );
            EXIT_OK
        }

        "balance" | "whoami" => {
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            let _ = apply_cli_overrides_to_config(&mut cfg, sub_args);
            let Some(creds) = StoredCredentials::load_optional(&paths.credentials_file) else {
                return emit_cli_error(
                    json_mode,
                    EXIT_AUTH,
                    "this Linux node is not paired yet; generate a 6-char code on https://cocursive.com and run `cocursive pair <CODE>`",
                );
            };
            let mut client = match LinuxMeshClient::new(&cfg.server_url, Some(creds.worker_token.clone())) {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
            };
            let st = match client.fetch_worker_status() {
                Ok(s) => s,
                Err(e) => return emit_cli_error(json_mode, EXIT_NETWORK, &e),
            };
            let out = serde_json::json!({
                "ok": true,
                "account_handle": st.account_handle,
                "device_id": st.device_id,
                "device_label": st.device_label,
                "platform": creds.platform,
                "account_balance_micro": st.account_balance_micro,
                "account_balance_display": format_micro_tokens(st.account_balance_micro),
                "device_earned_micro": st.device_earned_micro,
                "device_earned_display": format_micro_tokens(st.device_earned_micro),
                "verified_batches": st.verified_batches,
                "promotions_won": st.promotions_won,
            });
            print_out(
                json_mode,
                &out,
                &format!(
                    "Account Handle  : {}\n\
                     Account Balance : {}\n\
                     This Linux Node : {} ({} / {})\n\
                     Node Earned     : {} ({} verified batches | {} MAP-Elites discoveries)",
                    st.account_handle,
                    format_micro_tokens(st.account_balance_micro),
                    st.device_label,
                    st.device_id,
                    creds.platform,
                    format_micro_tokens(st.device_earned_micro),
                    st.verified_batches,
                    st.promotions_won
                ),
            );
            EXIT_OK
        }

        "unlink" => {
            match StoredCredentials::shred_and_remove(&paths.credentials_file) {
                Ok(removed) => {
                    let out = serde_json::json!({ "ok": true, "unlinked": removed });
                    print_out(
                        json_mode,
                        &out,
                        if removed {
                            "Shredded and removed local worker credentials (0600)."
                        } else {
                            "No local worker credentials found."
                        },
                    );
                    EXIT_OK
                }
                Err(e) => emit_cli_error(json_mode, EXIT_SECURITY, &e),
            }
        }

        "start" | "up" => {
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            let max_iterations = flag_val(sub_args, "--iterations")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let headless = has_flag(sub_args, "--headless") || has_flag(sub_args, "--no-tui") || json_mode;
            let auto_sync_shards = has_flag(sub_args, "--enable-inference");
            let opts = StartOptions {
                headless,
                json_stream: json_mode,
                quiet: false,
                max_iterations,
                fast_test_pacing_ms: None,
                auto_sync_shards,
            };
            match run_node_daemon(&paths, cfg, &opts) {
                Ok(_) => EXIT_OK,
                Err(e) => emit_cli_error(json_mode, EXIT_NETWORK, &e),
            }
        }

        "status" => {
            let cfg = NodeConfig::load_or_default(&paths.config_file);
            let mut snap = DaemonStatusSnapshot::load_optional(&paths.status_file)
                .unwrap_or_else(|| DaemonStatusSnapshot::empty_stopped(&cfg));
            // Mark stale snapshot (> 30s without heartbeat) as stopped if daemon crashed/exited
            if snap.running && now_unix_ms().saturating_sub(snap.updated_unix_ms) > 30_000 {
                snap.running = false;
                snap.last_event = "Stale status file (daemon not actively updating)".to_string();
            }
            let human = render_tui_frame(&snap, std::env::var("NO_COLOR").is_ok());
            print_out(json_mode, &snap, &human);
            EXIT_OK
        }

        "top" => {
            let cfg = NodeConfig::load_or_default(&paths.config_file);
            let cycles = flag_val(sub_args, "--frames")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let no_color = std::env::var("NO_COLOR").is_ok();
            let mut frame_idx = 0usize;
            loop {
                let snap = DaemonStatusSnapshot::load_optional(&paths.status_file)
                    .unwrap_or_else(|| DaemonStatusSnapshot::empty_stopped(&cfg));
                if json_mode {
                    print_out(true, &snap, "");
                } else {
                    println!("\x1b[2J\x1b[H{}", render_tui_frame(&snap, no_color));
                }
                frame_idx += 1;
                if cycles > 0 && frame_idx >= cycles {
                    break;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
            EXIT_OK
        }

        "tune" | "pause" | "resume" | "stop" => {
            if let Err(e) = paths.ensure_dirs() {
                return emit_cli_error(json_mode, EXIT_SECURITY, &e);
            }
            let mut cmd = RuntimeControlCommand {
                issued_unix_ms: now_unix_ms(),
                ..Default::default()
            };
            if subcmd == "stop" {
                cmd.stop_requested = true;
            } else if subcmd == "pause" || has_flag(sub_args, "--pause") {
                cmd.paused = Some(true);
            } else if subcmd == "resume" || has_flag(sub_args, "--resume") {
                cmd.paused = Some(false);
            }

            if subcmd == "tune" {
                let mut cfg = NodeConfig::load_or_default(&paths.config_file);
                if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                    return emit_cli_error(json_mode, EXIT_USAGE, &e);
                }
                let _ = cfg.save(&paths.config_file);
                if flag_val(sub_args, "--threads").is_some() {
                    cmd.threads = Some(cfg.threads);
                }
                if flag_val(sub_args, "--cpu-limit").is_some() {
                    cmd.cpu_limit_pct = Some(cfg.cpu_limit_pct);
                }
                if flag_val(sub_args, "--profile").is_some() {
                    cmd.profile = Some(cfg.profile);
                }
            }

            let daemon_running = DaemonStatusSnapshot::load_optional(&paths.status_file)
                .map(|s| s.running && now_unix_ms().saturating_sub(s.updated_unix_ms) <= 30_000)
                .unwrap_or(false);

            if daemon_running {
                if let Err(e) = cmd.write_atomic(&paths.control_file) {
                    return emit_cli_error(json_mode, EXIT_SECURITY, &e);
                }
            }
            let out = serde_json::json!({
                "ok": true,
                "action": subcmd,
                "daemon_running": daemon_running,
                "persisted_to_config": subcmd == "tune",
                "control_command": cmd,
            });
            let human_msg = if daemon_running {
                format!("Dispatched live `{subcmd}` command to running CoCursive daemon.")
            } else if subcmd == "tune" {
                "Daemon is not currently running — saved updated tuning profile to config.toml for next start.".to_string()
            } else {
                format!("No active CoCursive daemon detected (`{subcmd}` skipped).")
            };
            print_out(json_mode, &out, &human_msg);
            EXIT_OK
        }

        "service" => {
            let action = sub_args
                .iter()
                .find(|a| !a.starts_with('-'))
                .map(String::as_str)
                .unwrap_or("status");
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            let exe_path = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("/usr/local/bin/cocursive"));

            match action {
                "print-unit" | "install" => {
                    // Do NOT bake `--threads` / `--profile` / `--cpu-limit` into `ExecStart=`, so
                    // runtime `cocursive tune` changes saved in `config.toml` persist across restarts!
                    let unit_text =
                        generate_hardened_systemd_user_unit(&exe_path, &paths, "");

                    if action == "print-unit" {
                        let out = serde_json::json!({
                            "ok": true,
                            "unit_path": paths.systemd_user_unit,
                            "unit_content": unit_text,
                        });
                        print_out(json_mode, &out, &unit_text);
                        return EXIT_OK;
                    }

                    let _ = paths.ensure_dirs();
                    let _ = cfg.save(&paths.config_file);
                    if let Some(p) = paths.systemd_user_unit.parent() {
                        if let Err(e) = std::fs::create_dir_all(p) {
                            return emit_cli_error(json_mode, EXIT_SECURITY, &e.to_string());
                        }
                    }
                    if let Err(e) = std::fs::write(&paths.systemd_user_unit, &unit_text) {
                        return emit_cli_error(json_mode, EXIT_SECURITY, &e.to_string());
                    }

                    let mut systemctl_activated = false;
                    if cfg!(target_os = "linux") && !has_flag(sub_args, "--no-start") {
                        let _ = Command::new("systemctl").args(["--user", "daemon-reload"]).status();
                        if let Ok(st) = Command::new("systemctl")
                            .args(["--user", "enable", "--now", "cocursive.service"])
                            .status()
                        {
                            systemctl_activated = st.success();
                        }
                    }

                    let out = serde_json::json!({
                        "ok": true,
                        "unit_path": paths.systemd_user_unit,
                        "systemctl_activated": systemctl_activated,
                        "linger_hint": "loginctl enable-linger $USER",
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Installed hardened rootless systemd unit: {}\n\
                             - Activated via systemctl --user : {}\n\
                             - To keep running after SSH logout: `loginctl enable-linger $USER`\n\
                             - Inspect logs anytime           : `cocursive service logs`",
                            paths.systemd_user_unit.display(),
                            systemctl_activated
                        ),
                    );
                    EXIT_OK
                }
                "uninstall" => {
                    if cfg!(target_os = "linux") {
                        let _ = Command::new("systemctl")
                            .args(["--user", "disable", "--now", "cocursive.service"])
                            .status();
                    }
                    let existed = paths.systemd_user_unit.exists();
                    if existed {
                        let _ = std::fs::remove_file(&paths.systemd_user_unit);
                    }
                    let out = serde_json::json!({ "ok": true, "removed": existed });
                    print_out(json_mode, &out, "Removed cocursive.service user unit.");
                    EXIT_OK
                }
                "logs" => {
                    if cfg!(target_os = "linux") && !json_mode {
                        let _ = Command::new("journalctl")
                            .args(["--user", "-u", "cocursive.service", "-n", "60", "--no-pager"])
                            .status();
                    } else {
                        let out = serde_json::json!({
                            "ok": true,
                            "unit_path": paths.systemd_user_unit,
                            "note": "journalctl --user -u cocursive.service is available on Linux systemd hosts",
                        });
                        print_out(
                            json_mode,
                            &out,
                            "journalctl --user -u cocursive.service is only available on Linux hosts.",
                        );
                    }
                    EXIT_OK
                }
                _ => {
                    if cfg!(target_os = "linux") && !json_mode {
                        let _ = Command::new("systemctl")
                            .args(["--user", "status", "cocursive.service", "--no-pager"])
                            .status();
                    } else {
                        let out = serde_json::json!({
                            "ok": true,
                            "unit_path": paths.systemd_user_unit,
                            "installed": paths.systemd_user_unit.exists(),
                        });
                        print_out(
                            json_mode,
                            &out,
                            &format!("Unit path: {}", paths.systemd_user_unit.display()),
                        );
                    }
                    EXIT_OK
                }
            }
        }

        "models" => {
            let action = sub_args
                .iter()
                .find(|a| !a.starts_with('-'))
                .map(String::as_str)
                .unwrap_or("list");
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            let canon_model = match normalize_allowlisted_model_id(&cfg.model_id) {
                Ok(m) => m,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };
            let _ = paths.ensure_dirs();
            let model_shards_dir = paths.shards_dir_for_model(canon_model);

            match action {
                "clean" => {
                    let _ = std::fs::remove_dir_all(&model_shards_dir);
                    let _ = std::fs::create_dir_all(&model_shards_dir);
                    let out = serde_json::json!({
                        "ok": true,
                        "model_id": canon_model,
                        "cleaned_dir": model_shards_dir,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!("Cleaned local GGUF shards cache for {canon_model}."),
                    );
                    EXIT_OK
                }
                "sync" => {
                    let _ = std::fs::create_dir_all(&model_shards_dir);
                    let mut client = match LinuxMeshClient::new(&cfg.server_url, None) {
                        Ok(c) => c,
                        Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                    };
                    if !cfg.trusted_manifest_pubkey_hex.is_empty() {
                        client.set_trusted_manifest_pubkey(Some(cfg.trusted_manifest_pubkey_hex.clone()));
                    }
                    let mut manifest = match client.fetch_and_verify_shard_manifest_for_model(canon_model) {
                        Ok(m) => m,
                        Err(e) => return emit_cli_error(json_mode, EXIT_NETWORK, &e),
                    };
                    manifest.model_id = Some(canon_model.to_string());
                    let slice_spec = match LayerSliceSpec::parse(&cfg.layers) {
                        Ok(s) => s,
                        Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
                    };
                    let total_layers = manifest
                        .extra
                        .get("config")
                        .and_then(|c| c.get("num_layers"))
                        .and_then(|n| n.as_u64())
                        .map(|n| n as usize)
                        .unwrap_or_else(|| {
                            manifest
                                .shards
                                .iter()
                                .filter(|s| s.kind == "transformer_layer")
                                .count()
                                .max(1)
                        });
                    let target_shards: Vec<_> = manifest
                        .shards
                        .iter()
                        .filter(|e| is_shard_required_for_slice(e, slice_spec, total_layers))
                        .collect();
                    let mut downloaded = 0usize;
                    let mut cached = 0usize;
                    let total = target_shards.len();
                    for (idx, entry) in target_shards.iter().enumerate() {
                        if !json_mode {
                            println!(
                                "[{}/{}] Verifying / syncing {} for {} ({:.2} MB, BLAKE3 {}...)",
                                idx + 1,
                                total,
                                entry.filename,
                                canon_model,
                                (entry.byte_size as f64) / (1024.0 * 1024.0),
                                &entry.blake3[..12]
                            );
                        }
                        match client.download_and_verify_single_shard_for_model(
                            canon_model,
                            entry,
                            &model_shards_dir,
                        ) {
                            Ok(true) => downloaded += 1,
                            Ok(false) => cached += 1,
                            Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                        }
                    }
                    // Save verified manifest copy locally
                    if let Ok(m_json) = serde_json::to_string_pretty(&manifest) {
                        let _ = std::fs::write(model_shards_dir.join("manifest.json"), m_json);
                    }
                    let out = serde_json::json!({
                        "ok": true,
                        "model_id": canon_model,
                        "source_gguf": manifest.source_gguf,
                        "total_shards": total,
                        "downloaded": downloaded,
                        "already_verified_cached": cached,
                        "shards_dir": model_shards_dir,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "All {total} shards for {canon_model} ({}) verified via BLAKE3 ({downloaded} downloaded, {cached} cached).",
                            manifest.source_gguf
                        ),
                    );
                    EXIT_OK
                }
                "verify" => {
                    let mut rows = Vec::new();
                    if let Ok(rd) = std::fs::read_dir(&model_shards_dir) {
                        for e in rd.flatten() {
                            let p = e.path();
                            if p.is_file() {
                                if let Ok(f) = File::open(&p) {
                                    if let Ok((len, b3)) = blake3_hash_reader(f) {
                                        rows.push(serde_json::json!({
                                            "filename": p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                            "byte_size": len,
                                            "blake3": b3,
                                        }));
                                    }
                                }
                            }
                        }
                    }
                    let out = serde_json::json!({
                        "ok": true,
                        "model_id": canon_model,
                        "shards_dir": model_shards_dir,
                        "local_verified_files": rows.len(),
                        "files": rows,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Local shards directory for {canon_model}: {} ({} BLAKE3-hashed files cached)",
                            model_shards_dir.display(),
                            out["local_verified_files"]
                        ),
                    );
                    EXIT_OK
                }
                "list" => {
                    let remote_catalog = if !has_flag(sub_args, "--offline")
                        && (has_flag(sub_args, "--remote") || flag_val(sub_args, "--server-url").is_some())
                    {
                        LinuxMeshClient::new(&cfg.server_url, None)
                            .ok()
                            .and_then(|mut c| c.fetch_models_catalog().ok())
                    } else {
                        None
                    };

                    let mut active_files = Vec::new();
                    if let Ok(rd) = std::fs::read_dir(&model_shards_dir) {
                        for e in rd.flatten() {
                            let p = e.path();
                            if p.is_file() {
                                if let Ok(f) = File::open(&p) {
                                    if let Ok((len, b3)) = blake3_hash_reader(f) {
                                        active_files.push(serde_json::json!({
                                            "filename": p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                                            "byte_size": len,
                                            "blake3": b3,
                                        }));
                                    }
                                }
                            }
                        }
                    }

                    let mut catalog_rows = Vec::with_capacity(ALLOWLISTED_MODEL_IDS.len());
                    let mut human_lines = Vec::new();
                    for &mid in &ALLOWLISTED_MODEL_IDS {
                        let mdir = paths.effective_shards_dir_for_model(mid);
                        let manifest_present = mdir.join("manifest.json").exists();
                        let local_count = std::fs::read_dir(&mdir)
                            .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
                            .unwrap_or(0);
                        let (layers, hidden, base_micro, tok_micro) = match mid {
                            "qwen2.5-coder-1.5b" => (28usize, 1536usize, 100_000i64, 4_000i64),
                            "qwen2.5-coder-3b" => (36usize, 2048usize, 175_000i64, 7_000i64),
                            _ => (24usize, 896usize, 50_000i64, 2_000i64),
                        };
                        let rem = remote_catalog
                            .as_ref()
                            .and_then(|v| v.iter().find(|r| r.model_id == mid));
                        human_lines.push(format!(
                            "  - {mid:<20} ({layers}L / {hidden}d | {} + {}/tok) -> local: {} files{}",
                            format_micro_tokens(base_micro),
                            format_micro_tokens(tok_micro),
                            local_count,
                            if manifest_present { " [READY]" } else { "" }
                        ));
                        catalog_rows.push(serde_json::json!({
                            "model_id": mid,
                            "num_layers": layers,
                            "hidden_size": hidden,
                            "base_cost_micro": base_micro,
                            "per_token_cost_micro": tok_micro,
                            "shards_dir": mdir,
                            "local_manifest_present": manifest_present,
                            "local_files_cached": local_count,
                            "server_provisioned": rem.map(|r| r.provisioned_on_server),
                            "server_online_workers": rem.map(|r| r.online_workers),
                        }));
                    }

                    let out = serde_json::json!({
                        "ok": true,
                        "active_model_id": canon_model,
                        "shards_dir": model_shards_dir,
                        "local_verified_files": active_files.len(),
                        "files": active_files,
                        "models": catalog_rows,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Allowlisted Qwen2.5-Coder Models (active: {canon_model}):\n{}",
                            human_lines.join("\n")
                        ),
                    );
                    EXIT_OK
                }
                "sign-manifest" => {
                    let Some(key_str) = flag_val(sub_args, "--key") else {
                        return emit_cli_error(
                            json_mode,
                            EXIT_USAGE,
                            "missing --key <ed25519_key_file> for `cocursive models sign-manifest`",
                        );
                    };
                    let manifest_path = flag_val(sub_args, "--manifest-file")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| model_shards_dir.join("manifest.json"));
                    let ident = match NodeIdentity::load_or_create(Path::new(key_str)) {
                        Ok(id) => id,
                        Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                    };
                    let raw = match std::fs::read_to_string(&manifest_path) {
                        Ok(s) => s,
                        Err(e) => {
                            return emit_cli_error(
                                json_mode,
                                EXIT_USAGE,
                                &format!("failed reading {}: {e}", manifest_path.display()),
                            )
                        }
                    };
                    let parsed: linux_mesh_client::protocol::ShardManifestWire =
                        match serde_json::from_str(&raw) {
                            Ok(m) => m,
                            Err(e) => {
                                return emit_cli_error(
                                    json_mode,
                                    EXIT_USAGE,
                                    &format!("invalid manifest JSON: {e}"),
                                )
                            }
                        };
                    let tuples: Vec<(String, u64, String)> = parsed
                        .shards
                        .iter()
                        .map(|s| (s.filename.clone(), s.byte_size, s.blake3.clone()))
                        .collect();
                    let sig = match ident.sign_shard_manifest(&parsed.source_gguf, &tuples) {
                        Ok(s) => s,
                        Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                    };
                    let out = serde_json::json!({
                        "ok": true,
                        "source_gguf": parsed.source_gguf,
                        "shards_count": tuples.len(),
                        "public_key_hex": ident.public_key_hex,
                        "fingerprint": ident.fingerprint,
                        "ed25519_signature": sig,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Signed {} ({} shards)\nPublic Key: {}\nEd25519 Signature: {}",
                            parsed.source_gguf,
                            tuples.len(),
                            ident.public_key_hex,
                            sig
                        ),
                    );
                    EXIT_OK
                }
                other => emit_cli_error(
                    json_mode,
                    EXIT_USAGE,
                    &format!("unknown models action '{other}' (expected list, sync, verify, clean, or sign-manifest)"),
                ),
            }
        }

        "infer" | "infer-local" => {
            let Some(prompt) = extract_infer_prompt(sub_args) else {
                return emit_cli_error(
                    json_mode,
                    EXIT_USAGE,
                    "missing prompt string (usage: `cocursive infer-local --prompt \"fn binary_search(\" --max-tokens 32 [--json]`)",
                );
            };
            if !has_flag(sub_args, "--allow-secrets-local-only") {
                let scan = scan_prompt_for_secrets(prompt);
                if !scan.clean {
                    return emit_cli_error(
                        json_mode,
                        EXIT_SECURITY,
                        &format!(
                            "Client-Side Secret Scrubber blocked prompt containing sensitive credential(s): {:?}",
                            scan.findings
                        ),
                    );
                }
            }

            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            if let Err(e) = apply_cli_overrides_to_config(&mut cfg, sub_args) {
                return emit_cli_error(json_mode, EXIT_USAGE, &e);
            }
            let ctrl = match cfg.to_thread_control() {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };
            let user_ram = (cfg.max_ram_mb > 0).then_some(cfg.max_ram_mb);
            let user_temp = (cfg.max_temp_c > 0.0).then_some(cfg.max_temp_c);
            let mut sup = match LinuxHardwareSupervisor::probe(&ctrl, user_ram, user_temp) {
                Ok(s) => s,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };
            let max_tokens = flag_val(sub_args, "--max-tokens")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32)
                .clamp(1, 512);

            let active_shards_dir = paths.effective_shards_dir_for_model(&cfg.model_id);
            let mut engine = match MultiThreadQwenEngine::load_from_shards_dir_supervised(
                &active_shards_dir,
                DEFAULT_SESSION_RING_CAP.max(512),
                Some(&sup),
            ) {
                Ok(e) => e,
                Err(e) => {
                    return emit_cli_error(
                        json_mode,
                        EXIT_USAGE,
                        &format!(
                            "{e} — run `cocursive models sync --model {}` first to cache BLAKE3-verified Qwen2.5 shards",
                            cfg.model_id
                        ),
                    )
                }
            };
            let active_th = sup.thread_plan.active_threads;
            match engine.generate_greedy_supervised(prompt, max_tokens, active_th, Some(&mut sup)) {
                Ok((completion, count, decode_tps)) => {
                    let out = serde_json::json!({
                        "ok": true,
                        "model_id": engine.model_id(),
                        "hosted_layers": format!("{}..{}", engine.hosted_layer_start(), engine.hosted_layer_end()),
                        "threads": active_th,
                        "active_simd_kernel": active_simd_backend_name(),
                        "layers": engine.num_layers(),
                        "generated_tokens": count,
                        "decode_tps": decode_tps,
                        "prompt": prompt,
                        "completion": completion,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "{prompt}{completion}\n\n--- [{count} tokens @ {decode_tps:.2} tok/s across {active_th} Linux threads ({})] ---",
                            active_simd_backend_name()
                        ),
                    );
                    EXIT_OK
                }
                Err(e) => emit_cli_error(json_mode, EXIT_USAGE, &e),
            }
        }

        "bench" => {
            let max_hw = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 64);
            let thread_list: Vec<usize> = if let Some(raw_list) = flag_val(sub_args, "--threads") {
                raw_list
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .filter(|&n| (1..=256).contains(&n))
                    .collect()
            } else {
                let mut v = vec![1];
                for cand in [2, 4, 8, 16, 32] {
                    if cand <= max_hw && !v.contains(&cand) {
                        v.push(cand);
                    }
                }
                if !v.contains(&max_hw) {
                    v.push(max_hw);
                }
                v
            };

            let cell = RegimeCell::TranscontinentalMobile;
            let telem = cell.canonical_inputs();
            let g0 = PolicyProgram::baseline_g0();
            let g0_ev = evaluate_full_8trial_suite(&g0, cell, &telem, &[]).expect("G0 eval");
            let inc = CellEliteEntry {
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

            let mut rows = Vec::new();
            let mut best_threads = 1usize;
            let mut best_score = 0.0f64;

            for &th in &thread_list {
                let tour = run_parallel_policy_tournament(
                    cell,
                    &telem,
                    &inc,
                    &[],
                    &TournamentConfig {
                        num_threads: th,
                        proposals_per_thread: 14,
                        cpu_limit_pct: 100,
                        node_author: "lnx-bench".into(),
                        seed: DETERMINISTIC_SEED,
                        ..Default::default()
                    },
                )
                .expect("bench tournament");
                let (q4k_gflops, q4k_steps_s, _) = benchmark_quantized_matmul_scaling(th, 12);
                let combined = tour.evals_per_sec + q4k_gflops * 10.0;
                if combined > best_score {
                    best_score = combined;
                    best_threads = th;
                }
                rows.push(serde_json::json!({
                    "threads": th,
                    "policy_evals_per_sec": (tour.evals_per_sec * 10.0).round() / 10.0,
                    "best_wan_tps": (tour.evaluation.effective_tokens_per_sec * 1000.0).round() / 1000.0,
                    "anchor_cosine": (tour.evaluation.anchor_cosine * 10_000.0).round() / 10_000.0,
                    "q4k_matmul_gflops": (q4k_gflops * 100.0).round() / 100.0,
                    "q4k_layer_projs_per_sec": (q4k_steps_s * 10.0).round() / 10.0,
                }));
            }

            let out = serde_json::json!({
                "ok": true,
                "host_logical_cpus": max_hw,
                "active_simd_kernel": active_simd_backend_name(),
                "recommended_performance_threads": best_threads,
                "results": rows,
            });

            if json_mode {
                print_out(true, &out, "");
            } else {
                println!("COCURSIVE LINUX MULTI-THREAD SCALING BENCHMARK (seed=0xAE742026)");
                println!("-------------------------------------------------------------------------");
                println!("Threads | Policy Tournament (eval/s) | Q4_K MatMul (GFLOP/s) | Best WAN TPS");
                println!("-------------------------------------------------------------------------");
                for r in &rows {
                    println!(
                        " {:>6} | {:>26.1} | {:>21.2} | {:>10.3}",
                        r["threads"],
                        r["policy_evals_per_sec"].as_f64().unwrap_or(0.0),
                        r["q4k_matmul_gflops"].as_f64().unwrap_or(0.0),
                        r["best_wan_tps"].as_f64().unwrap_or(0.0),
                    );
                }
                println!("-------------------------------------------------------------------------");
                println!("Recommended high-throughput setting: `cocursive start --threads {best_threads}`");
            }
            EXIT_OK
        }

        "doctor" => {
            let cfg = NodeConfig::load_or_default(&paths.config_file);
            let ctrl = match cfg.to_thread_control() {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };
            let sup = match LinuxHardwareSupervisor::probe(&ctrl, None, None) {
                Ok(s) => s,
                Err(e) => return emit_cli_error(json_mode, EXIT_USAGE, &e),
            };

            let creds_0600_ok = if paths.credentials_file.exists() {
                verify_file_mode_0600(&paths.credentials_file).unwrap_or(false)
            } else {
                true
            };
            let ident_0600_ok = if paths.identity_key_file.exists() {
                verify_file_mode_0600(&paths.identity_key_file).unwrap_or(false)
            } else {
                true
            };

            let tls_probe = if has_flag(sub_args, "--offline") {
                Ok("skipped (--offline)".to_string())
            } else {
                LinuxMeshClient::new(&cfg.server_url, None).and_then(|mut c| {
                    if c.check_linux_update(CURRENT_LINUX_VERSION_CODE).is_err() {
                        let _ = c.fetch_forge_job(
                            "doctor-probe",
                            &sup.thread_plan.platform_tag,
                            &cfg.region,
                        )?;
                    }
                    let (rtt, _) = c.observed_rtt_and_jitter();
                    Ok(format!("OK (RTT {rtt:.1} ms)"))
                })
            };

            let healthy = creds_0600_ok && ident_0600_ok && tls_probe.is_ok();
            let tls_msg = match &tls_probe {
                Ok(m) => m.clone(),
                Err(e) => format!("ERROR: {e}"),
            };

            let out = serde_json::json!({
                "ok": healthy,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "platform_tag": sup.thread_plan.platform_tag,
                "cpu_model": sup.thread_plan.cpu_model,
                "simd_features": sup.thread_plan.simd_features,
                "active_simd_kernel": active_simd_backend_name(),
                "logical_cpus": sup.thread_plan.logical_cpus_total,
                "physical_cores": sup.thread_plan.physical_cores_allowed,
                "active_threads": sup.thread_plan.active_threads,
                "cgroup_cpu_quota": sup.cgroups.cpu_quota_cores,
                "ram_total_mb": sup.ram_budget.host_total_mb.round(),
                "ram_effective_cap_mb": sup.ram_budget.effective_cap_mb.round(),
                "cpu_temp_c": sup.thermal.last_reading().map(|r| r.temp_celsius),
                "credentials_paired": paths.credentials_file.exists(),
                "credentials_0600_secure": creds_0600_ok,
                "identity_0600_secure": ident_0600_ok,
                "server_url": cfg.server_url,
                "server_tls_connectivity": tls_msg,
            });

            print_out(
                json_mode,
                &out,
                &format!(
                    "CoCursive Linux Doctor Audit:\n\
                     - Host & CPU       : {} [{}] ({} physical / {} logical cores)\n\
                     - SIMD Extensions  : {}\n\
                     - Thread Plan      : {} threads (profile '{}', {}% CPU limit)\n\
                     - Memory & Cgroups : {:.0} MB safe cap (host {:.0} MB, cgroup quota {:?})\n\
                     - Thermal Sensor   : {:?}\n\
                     - Secret Perms 0600: credentials={} | node_identity={}\n\
                     - Server Reachable : {} -> {}",
                    sup.thread_plan.cpu_model,
                    sup.thread_plan.platform_tag,
                    sup.thread_plan.physical_cores_allowed,
                    sup.thread_plan.logical_cpus_total,
                    sup.thread_plan.simd_features.join(", "),
                    sup.thread_plan.active_threads,
                    sup.thread_plan.profile.as_str(),
                    sup.thread_plan.cpu_limit_pct,
                    sup.ram_budget.effective_cap_mb,
                    sup.ram_budget.host_total_mb,
                    sup.cgroups.cpu_quota_cores,
                    sup.thermal.last_reading(),
                    creds_0600_ok,
                    ident_0600_ok,
                    cfg.server_url,
                    tls_msg
                ),
            );
            if healthy { EXIT_OK } else { EXIT_NETWORK }
        }

        "update" => {
            let mut cfg = NodeConfig::load_or_default(&paths.config_file);
            let _ = apply_cli_overrides_to_config(&mut cfg, sub_args);
            let mut client = match LinuxMeshClient::new(&cfg.server_url, None) {
                Ok(c) => c,
                Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
            };
            match client.check_linux_update(CURRENT_LINUX_VERSION_CODE) {
                Ok(Some(upd)) => {
                    let out = serde_json::json!({
                        "ok": true,
                        "update_available": true,
                        "current_version": CURRENT_LINUX_VERSION_NAME,
                        "latest": upd,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Update available: v{} (current v{CURRENT_LINUX_VERSION_NAME})\n\
                             - GitHub Release : {}\n\
                             - x86_64 URL     : {}\n\
                             - Expected SHA256: {}\n\
                             - Notes          : {}\n\
                             (Zero auto-install by design: verify with `sha256sum` before replacing binary.)",
                            upd.version_name,
                            upd.github_release_url,
                            upd.download_url_x86_64,
                            upd.sha256_x86_64,
                            upd.notes
                        ),
                    );
                    EXIT_OK
                }
                Ok(None) => {
                    let out = serde_json::json!({
                        "ok": true,
                        "update_available": false,
                        "current_version": CURRENT_LINUX_VERSION_NAME,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!("cocursive v{CURRENT_LINUX_VERSION_NAME} is up to date."),
                    );
                    EXIT_OK
                }
                Err(e) => emit_cli_error(json_mode, EXIT_NETWORK, &e),
            }
        }

        "self-test" => match run_full_zero_trust_self_test() {
            Ok(rep) => {
                print_out(
                    json_mode,
                    &rep,
                    &format!(
                        "ZERO-TRUST SELF-TEST PASSED!\n\
                         - Ed25519 Node Identity : {}\n\
                         - Paired Worker Device  : {} (0600 masked)\n\
                         - /ws/signal FWHT Proof : verified (101 Switching Protocols)\n\
                         - Multi-Thread Cycles   : {} cycles ({} evals, {} promotions, +{})\n\
                         - BLAKE3 Tamper Guard   : passed (corrupt shard blocked & deleted)\n\
                         - Client Secret Scrubber: passed (API keys blocked)",
                        rep.identity_fingerprint,
                        rep.paired_device_id,
                        rep.cycles_completed,
                        rep.candidates_evaluated,
                        rep.promotions_won,
                        format_micro_tokens(rep.minted_micro)
                    ),
                );
                EXIT_OK
            }
            Err(e) => emit_cli_error(json_mode, EXIT_SECURITY, &e),
        },

        "completions" => {
            let sh = sub_args.first().map(String::as_str).unwrap_or("bash");
            match generate_shell_completions(sh) {
                Ok(script) => {
                    print!("{script}");
                    EXIT_OK
                }
                Err(e) => emit_cli_error(json_mode, EXIT_USAGE, &e),
            }
        }

        "man" => {
            print!("{}", generate_manpage_roff());
            EXIT_OK
        }

        other => emit_cli_error(
            json_mode,
            EXIT_USAGE,
            &format!("unknown subcommand '{other}' (run `cocursive --help` for usage)"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_end_to_end_init_doctor_bench_tune_systemd_and_zero_trust_selftest() {
        let tmp_home = std::env::temp_dir().join(format!("cocursive_cli_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_home);

        // 1. `cocursive init --profile performance --threads 2 --json`
        let rc_init = run_cli_from_args(
            &[
                "cocursive".into(),
                "init".into(),
                "--profile".into(),
                "performance".into(),
                "--threads".into(),
                "2".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_init, EXIT_OK);

        // 2. `cocursive doctor --offline --json`
        let rc_doc = run_cli_from_args(
            &[
                "cocursive".into(),
                "doctor".into(),
                "--offline".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_doc, EXIT_OK);

        // 3. `cocursive tune --threads 4 --cpu-limit 65 --json`
        let rc_tune = run_cli_from_args(
            &[
                "cocursive".into(),
                "tune".into(),
                "--threads".into(),
                "4".into(),
                "--cpu-limit".into(),
                "65".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_tune, EXIT_OK);

        // 4. `cocursive service print-unit` verifies systemd hardening directives & clean ExecStart
        let paths = NodePaths::resolve(Some(&tmp_home));
        let unit = generate_hardened_systemd_user_unit(Path::new("/usr/local/bin/cocursive"), &paths, "");
        assert!(unit.contains("NoNewPrivileges=yes"));
        assert!(unit.contains("ProtectSystem=strict"));
        assert!(unit.contains("PrivateTmp=yes"));
        assert!(unit.contains("ExecStart=\"/usr/local/bin/cocursive\" start --headless"));

        // 5. `cocursive bench --threads 1,2 --json`
        let rc_bench = run_cli_from_args(
            &[
                "cocursive".into(),
                "bench".into(),
                "--threads".into(),
                "1,2".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_bench, EXIT_OK);

        // 6. Full Zero-Trust loopback self-test (`cocursive self-test --json`)
        let rc_st = run_cli_from_args(
            &["cocursive".into(), "self-test".into(), "--json".into()],
            Some(&tmp_home),
        );
        assert_eq!(rc_st, EXIT_OK);

        // 7. Leading-dash PEM secret prompt on `cocursive infer-local` must return EXIT_SECURITY (5), not EXIT_USAGE (2)
        let rc_pem = run_cli_from_args(
            &[
                "cocursive".into(),
                "infer-local".into(),
                "--prompt".into(),
                "-----BEGIN OPENSSH PRIVATE KEY-----".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_pem, EXIT_SECURITY);

        let _ = std::fs::remove_dir_all(&tmp_home);
    }

    #[test]
    fn non_blocking_ws_inference_dispatch_while_pouc_forge_runs_and_infer_local() {
        use linux_compute_engine::fwht_split::{DeterministicRng, f32_to_f16_bits, QWEN_05B_HIDDEN};
        use linux_crypto_trust::blake3_pure::blake3_hash_hex;
        use linux_mesh_client::ws_quorum::{compute_ws_accept_header, WsSignalEnvelope};
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        let tmp_home = std::env::temp_dir().join(format!(
            "cocursive_ws_infer_dispatch_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_home);
        let paths = NodePaths::resolve(Some(&tmp_home));
        paths.ensure_dirs().unwrap();

        // Synthesize a compact 4-layer 896-dim Qwen shard set in `paths.shards_dir`
        {
            let dir = &paths.shards_dir;
            let hidden = QWEN_05B_HIDDEN;
            let inter = 256usize;
            let num_q_heads = 14usize;
            let num_kv_heads = 2usize;
            let head_dim = 64usize;
            let kv_dim = num_kv_heads * head_dim;
            let vocab_size = 320usize;
            let eps = 1e-6f32;
            let theta = 1_000_000.0f32;
            let mut rng = DeterministicRng::new(0xAE74_2026);
            let pack_f32 = |vals: &[f32]| -> Vec<u8> {
                vals.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let pack_q8 = |in_d: usize, out_d: usize, sc: f32, r: &mut DeterministicRng| -> Vec<u8> {
                let d_f16 = f32_to_f16_bits(sc / 127.0);
                let mut out = Vec::with_capacity(out_d * (in_d / 32) * 34);
                for _ in 0..(out_d * (in_d / 32)) {
                    out.extend_from_slice(&d_f16.to_le_bytes());
                    for _ in 0..32 {
                        out.push((((r.next_u32() % 101) as i32 - 50) as i8) as u8);
                    }
                }
                out
            };
            let mut m_shards = Vec::new();
            let mut save = |name: &str, kind: &str, l: Option<usize>, p: Option<usize>, b: &[u8]| {
                std::fs::write(dir.join(name), b).unwrap();
                m_shards.push(serde_json::json!({
                    "filename": name,
                    "kind": kind,
                    "layer_index": l,
                    "part_index": p,
                    "byte_size": b.len() as u64,
                    "blake3": blake3_hash_hex(b),
                }));
            };
            let emb_w = pack_q8(hidden, vocab_size, 0.2, &mut rng);
            let mut emb = Vec::from(&b"AMESHEMB"[..]);
            emb.extend_from_slice(&(vocab_size as u32).to_le_bytes());
            emb.extend_from_slice(&(hidden as u32).to_le_bytes());
            emb.extend_from_slice(&8u32.to_le_bytes());
            emb.extend_from_slice(&(emb_w.len() as u32).to_le_bytes());
            emb.extend_from_slice(&emb_w);
            save("embed_tokens.bin", "embed_tokens", None, None, &emb);

            let ones_h = vec![1.0f32; hidden];
            let zero_h = vec![0.0f32; hidden];
            let zero_kv = vec![0.0f32; kv_dim];
            for l in 0..4usize {
                let tensors: [(u32, usize, usize, Vec<u8>); 12] = [
                    (0, hidden, 1, pack_f32(&ones_h)),
                    (8, hidden, hidden, pack_q8(hidden, hidden, 0.08, &mut rng)),
                    (0, hidden, 1, pack_f32(&zero_h)),
                    (8, hidden, kv_dim, pack_q8(hidden, kv_dim, 0.08, &mut rng)),
                    (0, kv_dim, 1, pack_f32(&zero_kv)),
                    (8, hidden, kv_dim, pack_q8(hidden, kv_dim, 0.08, &mut rng)),
                    (0, kv_dim, 1, pack_f32(&zero_kv)),
                    (8, hidden, hidden, pack_q8(hidden, hidden, 0.06, &mut rng)),
                    (0, hidden, 1, pack_f32(&ones_h)),
                    (8, hidden, inter, pack_q8(hidden, inter, 0.08, &mut rng)),
                    (8, hidden, inter, pack_q8(hidden, inter, 0.08, &mut rng)),
                    (8, inter, hidden, pack_q8(inter, hidden, 0.06, &mut rng)),
                ];
                let mut lb = Vec::from(&b"AMESHLYR"[..]);
                for v in [l, hidden, inter, num_q_heads, num_kv_heads, head_dim] {
                    lb.extend_from_slice(&(v as u32).to_le_bytes());
                }
                lb.extend_from_slice(&eps.to_le_bytes());
                lb.extend_from_slice(&theta.to_le_bytes());
                lb.extend_from_slice(&12u32.to_le_bytes());
                let mut off = 44 + 12 * 20;
                for (gt, id, od, d) in &tensors {
                    lb.extend_from_slice(&gt.to_le_bytes());
                    lb.extend_from_slice(&(*id as u32).to_le_bytes());
                    lb.extend_from_slice(&(*od as u32).to_le_bytes());
                    lb.extend_from_slice(&(off as u32).to_le_bytes());
                    lb.extend_from_slice(&(d.len() as u32).to_le_bytes());
                    off += d.len();
                }
                for (_, _, _, d) in &tensors {
                    lb.extend_from_slice(d);
                }
                save(&format!("layer_{l:02}.bin"), "transformer_layer", Some(l), None, &lb);
            }
            let norm_b = pack_f32(&ones_h);
            let lmw = pack_q8(hidden, vocab_size, 0.2, &mut rng);
            let mut lmb = Vec::from(&b"AMESHLMH"[..]);
            for v in [0u32, 1, 0, vocab_size as u32, hidden as u32] {
                lmb.extend_from_slice(&v.to_le_bytes());
            }
            lmb.extend_from_slice(&eps.to_le_bytes());
            lmb.extend_from_slice(&8u32.to_le_bytes());
            lmb.extend_from_slice(&(lmw.len() as u32).to_le_bytes());
            lmb.extend_from_slice(&norm_b);
            lmb.extend_from_slice(&lmw);
            save("norm_lm_head_part0.bin", "partitioned_lm_head", None, Some(0), &lmb);

            let mut byte_to_char = ['\0'; 256];
            let mut extra = 0u32;
            for b in 0u16..256 {
                let direct = (33..=126).contains(&b)
                    || (161..=172).contains(&b)
                    || (174..=255).contains(&b);
                let cp = if direct { b as u32 } else { 256 + extra };
                if !direct {
                    extra += 1;
                }
                byte_to_char[b as usize] = char::from_u32(cp).unwrap_or('?');
            }
            let mut tokens: Vec<String> = (0..256).map(|b| byte_to_char[b].to_string()).collect();
            while tokens.len() < vocab_size - 2 {
                tokens.push(format!("tok_{}", tokens.len()));
            }
            tokens.push("<|endoftext|>".into());
            tokens.push("<|im_end|>".into());
            let tj = serde_json::to_vec(&serde_json::json!({
                "eos_token_id": (vocab_size - 1) as u32,
                "tokens": tokens,
                "merges": [],
            }))
            .unwrap();
            save("tokenizer.json", "bpe_tokenizer", None, None, &tj);
            let man = serde_json::json!({
                "source_gguf": "qwen2.5-coder-0.5b-synth.gguf",
                "config": { "num_layers": 4, "hidden_size": hidden, "eos_token_id": (vocab_size - 1) as u32 },
                "shards": m_shards,
            });
            std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&man).unwrap()).unwrap();
        }

        // 1. Verify `cocursive infer-local --prompt "fn x(" --max-tokens 3 --json` succeeds offline
        let rc_local = run_cli_from_args(
            &[
                "cocursive".into(),
                "infer-local".into(),
                "--prompt".into(),
                "fn x(".into(),
                "--max-tokens".into(),
                "3".into(),
                "--threads".into(),
                "2".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_local, EXIT_OK);

        // 2. Verify non-blocking WS `InferStageRequest` dispatch while a 1,800 ms PoUC cycle is active!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _ = listener.set_nonblocking(true);
        let addr = listener.local_addr().unwrap();
        let ident = NodeIdentity::load_or_create(&paths.identity_key_file).unwrap();
        let expected_pubkey = ident.public_key_hex.clone();

        let creds = StoredCredentials {
            worker_token: "ccw_abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".into(),
            account_handle: "cc1_test234567892345".into(),
            device_id: "dev_wsdisp01".into(),
            device_label: "ws-disp-node".into(),
            platform: "LINUX-X64".into(),
            paired_at_unix_ms: 1,
        };
        creds.save_secure(&paths.credentials_file).unwrap();

        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_c = Arc::clone(&stop_srv);
        let verified_stage_resp = Arc::new(AtomicBool::new(false));
        let verified_stage_c = Arc::clone(&verified_stage_resp);

        let srv_thread = std::thread::spawn(move || {
            while !stop_srv_c.load(Ordering::Relaxed) {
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
                let mut buf = [0u8; 16_384];
                let Ok(n) = stream.read(&mut buf) else { continue };
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");

                if first.starts_with("GET /ws/signal") {
                    assert!(
                        req.to_ascii_lowercase().contains("authorization: bearer ccw_"),
                        "WS upgrade must carry Authorization: Bearer ccw_... header"
                    );
                    let ws_key = req
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("sec-websocket-key")
                                .then(|| v.trim())
                        })
                        .unwrap_or("");
                    let acc = compute_ws_accept_header(ws_key);
                    let hs = format!(
                        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {acc}\r\n\r\n"
                    );
                    stream.write_all(hs.as_bytes()).unwrap();

                    // Read masked Register frame and verify `"native_split_infer"` is advertised (and NEVER `"webrtc_split"`)!
                    let mut rbuf = [0u8; 4096];
                    let rn = stream.read(&mut rbuf).unwrap();
                    let decode_masked = |raw: &[u8]| -> Vec<u8> {
                        let len_code = (raw[1] & 0x7F) as usize;
                        let (hdr, plen) = if len_code <= 125 {
                            (2, len_code)
                        } else {
                            (4, u16::from_be_bytes([raw[2], raw[3]]) as usize)
                        };
                        let mask = [raw[hdr], raw[hdr + 1], raw[hdr + 2], raw[hdr + 3]];
                        raw[hdr + 4..hdr + 4 + plen]
                            .iter()
                            .enumerate()
                            .map(|(i, b)| b ^ mask[i % 4])
                            .collect()
                    };
                    let reg_json = String::from_utf8_lossy(&decode_masked(&rbuf[..rn])).into_owned();
                    assert!(reg_json.contains("native_split_infer"), "reg_json: {reg_json}");
                    assert!(reg_json.contains("fwht_adaptive_v1"), "reg_json: {reg_json}");
                    assert!(!reg_json.contains("webrtc_split"), "reg_json: {reg_json}");
                    assert!(!reg_json.contains("ccw_"), "WS JSON must never leak raw ccw_ token");

                    // Wait 120 ms so the daemon is mid-PoUC cycle, then dispatch a unicast InferStageRequest
                    // and assert round-trip dispatch + Ed25519 signing finishes well below the 1,800 ms PoUC pacing!
                    std::thread::sleep(Duration::from_millis(120));
                    let t_req = Instant::now();
                    let stage_req = WsSignalEnvelope::InferStageRequest {
                        stage_req_id: "sreq_1".into(),
                        request_id: "req_ws_fast_01".into(),
                        model_id: "qwen2.5-coder-0.5b".into(),
                        layer_start: 0,
                        layer_end: 4,
                        total_model_layers: 4,
                        start_pos: 0,
                        batch_len: 3,
                        token_ids: vec![65, 66, 67],
                        fwht_packets_hex: None,
                        packet_wire_len: None,
                        output_mode: "sample_token".into(),
                        temperature: 0.0,
                        sample_seed: 0,
                        error_beta: None,
                    };
                    let payload = serde_json::to_vec(&stage_req).unwrap();
                    let mut frame = vec![0x81];
                    if payload.len() <= 125 {
                        frame.push(payload.len() as u8);
                    } else {
                        frame.push(126);
                        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
                    }
                    frame.extend_from_slice(&payload);
                    stream.write_all(&frame).unwrap();
                    stream.flush().unwrap();

                    let mut resp_buf = [0u8; 8192];
                    let sn = stream.read(&mut resp_buf).unwrap();
                    let rtt_ms = t_req.elapsed().as_millis();
                    assert!(
                        rtt_ms < 600,
                        "WS InferStageRequest must not wait for 1,800 ms PoUC cycle (took {rtt_ms} ms)"
                    );
                    let decoded_resp = decode_masked(&resp_buf[..sn]);
                    let parsed_resp: WsSignalEnvelope =
                        serde_json::from_slice(&decoded_resp).expect("parse InferStageResponse");
                    if let WsSignalEnvelope::InferStageResponse {
                        ok,
                        sampled_token_id,
                        hop_commitment: Some(comm),
                        ..
                    } = parsed_resp
                    {
                        assert!(ok);
                        assert!(sampled_token_id.is_some());
                        assert_eq!(comm.signer_pubkey_hex, expected_pubkey);
                        comm.verify().expect("verify Ed25519 SignedHopCommitment");
                        verified_stage_c.store(true, Ordering::SeqCst);
                    } else {
                        panic!("unexpected WS response: {parsed_resp:?}");
                    }
                    // Keep WS socket alive until daemon finishes iteration 1
                    while !stop_srv_c.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    continue;
                }

                let body = if first.starts_with("POST /api/miner/worker/pubkey") {
                    "{\"ok\":true}".to_string()
                } else if first.starts_with("GET /api/miner/worker/status") {
                    serde_json::json!({
                        "account_handle": "cc1_test234567892345",
                        "device_id": "dev_wsdisp01",
                        "device_label": "ws-disp-node",
                        "account_balance_micro": 500_000,
                        "device_earned_micro": 50_000,
                        "verified_batches": 1,
                        "promotions_won": 0,
                        "display_symbol": "\u{0166}"
                    })
                    .to_string()
                } else if first.starts_with("GET /api/miner/split-challenge") {
                    serde_json::json!({
                        "job_id": "job_s1",
                        "job_nonce": "wasm_split.L1_123.00000000ae742026.9999999999999.sig",
                        "challenge_seed": 0xAE74_2026u32,
                        "layer_index": 1,
                        "hidden_dim": 896,
                        "quant_bits": 4,
                        "error_beta": 0.15
                    })
                    .to_string()
                } else if first.starts_with("POST /api/miner/split-verify") {
                    serde_json::json!({
                        "verified": true,
                        "measured_cosine": 0.9965,
                        "reward_minted_micro": 50_000,
                        "account_balance_micro": 550_000,
                        "display_symbol": "\u{0166}"
                    })
                    .to_string()
                } else {
                    "{\"accepted\":true}".to_string()
                };
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(http.as_bytes());
            }
        });

        let cfg = NodeConfig {
            server_url: format!("http://{addr}"),
            node_name: "ws-disp-node".into(),
            region: "EuEast".into(),
            mode: "split".into(),
            profile: "balanced".into(),
            threads: 2,
            layers: "0..4".into(),
            ..Default::default()
        };
        let snap = run_node_daemon(
            &paths,
            cfg,
            &StartOptions {
                headless: true,
                json_stream: false,
                quiet: true,
                max_iterations: 2,
                fast_test_pacing_ms: Some(450),
                auto_sync_shards: false,
            },
        )
        .expect("run daemon with live WS inference");

        stop_srv.store(true, Ordering::SeqCst);
        let _ = srv_thread.join();

        assert!(verified_stage_resp.load(Ordering::SeqCst));
        assert_eq!(snap.hosted_model.as_deref(), Some("qwen2.5-coder-0.5b"));
        assert_eq!(snap.hosted_layers.as_deref(), Some("0..4"));
        assert_eq!(snap.infer_requests_served, 1);
        assert_eq!(snap.infer_tokens_generated, 1);

        // 3. [P2-3 Audit Regression]: Verify WS inference dispatcher preserves CPU pinning (`pin_cpus`)
        //    and `nice_increment` (`+19` eco / `+10` balanced), and immediately rejects stages when
        //    `cocursive pause` (`RuntimeControlCommand`) or thermal throttling is active!
        {
            use crate::daemon_loop::{
                handle_inbound_stage_request, WorkerPoolScheduleConfig, WsDispatcherShared,
            };
            use linux_hardware_guard::thermal::LinuxThermalController;
            use linux_mesh_client::ws_quorum::WsSignalEnvelope;
            use std::sync::{
                atomic::{AtomicBool, AtomicU64},
                Mutex,
            };

            let mut eng = MultiThreadQwenEngine::load_slice_from_shards_dir_supervised(
                &paths.shards_dir,
                LayerSliceSpec::Auto,
                64,
                None,
            )
            .expect("load 4-layer engine for P2-3 check");
            eng.ensure_pool_threads(2, &[0, 1], 19);
            assert_eq!(eng.pool_schedule_snapshot(), (2, vec![0, 1], 19));

            let eng_arc = Arc::new(Mutex::new(eng));
            let shared = WsDispatcherShared {
                stop: AtomicBool::new(false),
                allow_compute: AtomicBool::new(true),
                paused: AtomicBool::new(false),
                thermal_throttled: AtomicBool::new(false),
                ws_connected: AtomicBool::new(true),
                pool_schedule: Mutex::new(WorkerPoolScheduleConfig {
                    active_threads: 2,
                    target_pin_cpus: vec![0, 1],
                    nice_increment: 19,
                    cpu_limit_pct: 75,
                }),
                control_file: paths.control_file.clone(),
                rtt_ms_x10: AtomicU64::new(120),
                pause_temp_c_x10: AtomicU64::new(750),
                infer_requests_served: AtomicU64::new(0),
                infer_tokens_generated: AtomicU64::new(0),
                last_infer_event: Mutex::new(None),
            };
            let mut therm = LinuxThermalController::new(75.0);

            let stage_req = WsSignalEnvelope::InferStageRequest {
                stage_req_id: "sreq_p23_1".into(),
                request_id: "inf_p23_check".into(),
                model_id: "qwen2.5-coder-0.5b".into(),
                layer_start: 0,
                layer_end: 4,
                total_model_layers: 4,
                start_pos: 0,
                batch_len: 2,
                token_ids: vec![65, 66],
                fwht_packets_hex: None,
                packet_wire_len: None,
                output_mode: "sample_token".into(),
                temperature: 0.0,
                sample_seed: 42,
                error_beta: None,
            };

            let resp_ok = handle_inbound_stage_request(
                stage_req.clone(),
                &Some(Arc::clone(&eng_arc)),
                &ident,
                &mut therm,
                &shared,
            )
            .expect("stage response");
            match resp_ok {
                WsSignalEnvelope::InferStageResponse { ok, .. } => assert!(ok),
                other => panic!("expected InferStageResponse, got {other:?}"),
            }
            assert_eq!(
                eng_arc.lock().unwrap().pool_schedule_snapshot(),
                (2, vec![0, 1], 19),
                "InferStageRequest MUST preserve pin_cpus [0, 1] and nice_increment 19"
            );

            // Simulate `cocursive pause` writing `runtime_control.json` mid-tournament
            let pause_cmd = RuntimeControlCommand {
                issued_unix_ms: now_unix_ms(),
                paused: Some(true),
                ..Default::default()
            };
            pause_cmd.write_atomic(&paths.control_file).unwrap();

            let resp_paused = handle_inbound_stage_request(
                stage_req,
                &Some(Arc::clone(&eng_arc)),
                &ident,
                &mut therm,
                &shared,
            )
            .expect("paused stage response");
            match resp_paused {
                WsSignalEnvelope::InferStageResponse { ok, error, .. } => {
                    assert!(!ok, "paused node MUST reject stage execution");
                    assert_eq!(error.as_deref(), Some("node paused or thermally throttled"));
                }
                other => panic!("expected paused InferStageResponse, got {other:?}"),
            }
        }

        let _ = std::fs::remove_dir_all(&tmp_home);
    }

    #[test]
    fn v061_fwht_8bit_dynamic_error_beta_and_15b_namespaced_model_sync_and_load() {
        use crate::daemon_loop::{
            handle_inbound_stage_request, WorkerPoolScheduleConfig, WsDispatcherShared,
        };
        use linux_compute_engine::fwht_split::{
            estimate_packet_wire_bytes, f32_to_f16_bits, CompressedResidualPacket,
            DeterministicRng, QuantBits,
        };
        use linux_crypto_trust::blake3_pure::{blake3_hash_hex, hex_to_bytes};
        use linux_hardware_guard::thermal::LinuxThermalController;
        use linux_mesh_client::ws_quorum::WsSignalEnvelope;
        use std::collections::HashMap;
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc, Mutex,
        };

        let tmp_home = std::env::temp_dir().join(format!(
            "cocursive_v061_15b_and_8bit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_home);
        let paths = NodePaths::resolve(Some(&tmp_home));
        paths.ensure_dirs().unwrap();

        // Build a synthetic 2-layer `qwen2.5-coder-1.5b` (`hidden = 1536`, `kv_dim = 256`) model on a mock HTTP server
        let hidden = 1536usize;
        let inter = 256usize;
        let num_q_heads = 12usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let kv_dim = num_kv_heads * head_dim;
        let vocab_size = 320usize;
        let eps = 1e-6f32;
        let theta = 1_000_000.0f32;
        let mut rng = DeterministicRng::new(0xAE74_0610);

        let pack_f32 = |vals: &[f32]| -> Vec<u8> {
            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        let pack_q8 = |in_d: usize, out_d: usize, sc: f32, r: &mut DeterministicRng| -> Vec<u8> {
            let d_f16 = f32_to_f16_bits(sc / 127.0);
            let mut out = Vec::with_capacity(out_d * (in_d / 32) * 34);
            for _ in 0..(out_d * (in_d / 32)) {
                out.extend_from_slice(&d_f16.to_le_bytes());
                for _ in 0..32 {
                    out.push((((r.next_u32() % 101) as i32 - 50) as i8) as u8);
                }
            }
            out
        };

        let mut served_files: HashMap<String, Vec<u8>> = HashMap::new();
        let mut m_shards = Vec::new();
        {
            let mut register = |name: &str, kind: &str, l: Option<usize>, p: Option<usize>, b: Vec<u8>| {
                m_shards.push(serde_json::json!({
                    "filename": name,
                    "kind": kind,
                    "layer_index": l,
                    "part_index": p,
                    "byte_size": b.len() as u64,
                    "blake3": blake3_hash_hex(&b),
                }));
                served_files.insert(name.to_string(), b);
            };

            let emb_w = pack_q8(hidden, vocab_size, 0.2, &mut rng);
            let mut emb = Vec::from(&b"AMESHEMB"[..]);
            emb.extend_from_slice(&(vocab_size as u32).to_le_bytes());
            emb.extend_from_slice(&(hidden as u32).to_le_bytes());
            emb.extend_from_slice(&8u32.to_le_bytes());
            emb.extend_from_slice(&(emb_w.len() as u32).to_le_bytes());
            emb.extend_from_slice(&emb_w);
            register("embed_tokens.bin", "embed_tokens", None, None, emb);

            let ones_h = vec![1.0f32; hidden];
            let zero_h = vec![0.0f32; hidden];
            let zero_kv = vec![0.0f32; kv_dim];
            for l in 0..2usize {
                let tensors: [(u32, usize, usize, Vec<u8>); 12] = [
                    (0, hidden, 1, pack_f32(&ones_h)),
                    (8, hidden, hidden, pack_q8(hidden, hidden, 0.08, &mut rng)),
                    (0, hidden, 1, pack_f32(&zero_h)),
                    (8, hidden, kv_dim, pack_q8(hidden, kv_dim, 0.08, &mut rng)),
                    (0, kv_dim, 1, pack_f32(&zero_kv)),
                    (8, hidden, kv_dim, pack_q8(hidden, kv_dim, 0.08, &mut rng)),
                    (0, kv_dim, 1, pack_f32(&zero_kv)),
                    (8, hidden, hidden, pack_q8(hidden, hidden, 0.06, &mut rng)),
                    (0, hidden, 1, pack_f32(&ones_h)),
                    (8, hidden, inter, pack_q8(hidden, inter, 0.08, &mut rng)),
                    (8, hidden, inter, pack_q8(hidden, inter, 0.08, &mut rng)),
                    (8, inter, hidden, pack_q8(inter, hidden, 0.06, &mut rng)),
                ];
                let mut lb = Vec::from(&b"AMESHLYR"[..]);
                for v in [l, hidden, inter, num_q_heads, num_kv_heads, head_dim] {
                    lb.extend_from_slice(&(v as u32).to_le_bytes());
                }
                lb.extend_from_slice(&eps.to_le_bytes());
                lb.extend_from_slice(&theta.to_le_bytes());
                lb.extend_from_slice(&12u32.to_le_bytes());
                let mut off = 44 + 12 * 20;
                for (gt, id, od, d) in &tensors {
                    lb.extend_from_slice(&gt.to_le_bytes());
                    lb.extend_from_slice(&(*id as u32).to_le_bytes());
                    lb.extend_from_slice(&(*od as u32).to_le_bytes());
                    lb.extend_from_slice(&(off as u32).to_le_bytes());
                    lb.extend_from_slice(&(d.len() as u32).to_le_bytes());
                    off += d.len();
                }
                for (_, _, _, d) in &tensors {
                    lb.extend_from_slice(d);
                }
                register(
                    &format!("layer_{l:02}.bin"),
                    "transformer_layer",
                    Some(l),
                    None,
                    lb,
                );
            }

            let norm_b = pack_f32(&ones_h);
            let lmw = pack_q8(hidden, vocab_size, 0.2, &mut rng);
            let mut lmb = Vec::from(&b"AMESHLMH"[..]);
            for v in [0u32, 1, 0, vocab_size as u32, hidden as u32] {
                lmb.extend_from_slice(&v.to_le_bytes());
            }
            lmb.extend_from_slice(&eps.to_le_bytes());
            lmb.extend_from_slice(&8u32.to_le_bytes());
            lmb.extend_from_slice(&(lmw.len() as u32).to_le_bytes());
            lmb.extend_from_slice(&norm_b);
            lmb.extend_from_slice(&lmw);
            register("norm_lm_head_part0.bin", "partitioned_lm_head", None, Some(0), lmb);

            let mut byte_to_char = ['\0'; 256];
            let mut extra = 0u32;
            for b in 0u16..256 {
                let direct =
                    (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
                let cp = if direct { b as u32 } else { 256 + extra };
                if !direct {
                    extra += 1;
                }
                byte_to_char[b as usize] = char::from_u32(cp).unwrap_or('?');
            }
            let mut tokens: Vec<String> = (0..256).map(|b| byte_to_char[b].to_string()).collect();
            while tokens.len() < vocab_size - 2 {
                tokens.push(format!("tok_{}", tokens.len()));
            }
            tokens.push("<|endoftext|>".into());
            tokens.push("<|im_end|>".into());
            let tj = serde_json::to_vec(&serde_json::json!({
                "eos_token_id": (vocab_size - 1) as u32,
                "tokens": tokens,
                "merges": [],
            }))
            .unwrap();
            register("tokenizer.json", "bpe_tokenizer", None, None, tj);
        }

        let manifest_json = serde_json::to_vec(&serde_json::json!({
            "model_id": "qwen2.5-coder-1.5b",
            "source_gguf": "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
            "config": {
                "num_layers": 2,
                "hidden_size": hidden,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "eos_token_id": (vocab_size - 1) as u32,
            },
            "shards": m_shards,
        }))
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _ = listener.set_nonblocking(true);
        let addr = listener.local_addr().unwrap();
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_c = Arc::clone(&stop_srv);
        let saw_15b_manifest_query = Arc::new(AtomicBool::new(false));
        let saw_15b_manifest_c = Arc::clone(&saw_15b_manifest_query);
        let saw_15b_shard_route = Arc::new(AtomicBool::new(false));
        let saw_15b_shard_c = Arc::clone(&saw_15b_shard_route);

        let srv_handle = std::thread::spawn(move || {
            while !stop_srv_c.load(Ordering::Relaxed) {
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
                let mut buf = [0u8; 8192];
                let Ok(n) = stream.read(&mut buf) else { continue };
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("GET /api/shards/manifest?model=qwen2.5-coder-1.5b ") {
                    saw_15b_manifest_c.store(true, Ordering::SeqCst);
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        manifest_json.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&manifest_json);
                } else if let Some(rest) =
                    first.strip_prefix("GET /api/shards/qwen2.5-coder-1.5b/")
                {
                    let fname = rest.split_whitespace().next().unwrap_or("");
                    if let Some(bytes) = served_files.get(fname) {
                        saw_15b_shard_c.store(true, Ordering::SeqCst);
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            bytes.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(bytes);
                    }
                } else {
                    let body = b"{\"error\":\"not_found\"}";
                    let hdr = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(body);
                }
            }
        });

        // 1. Sync namespaced 1.5B shards via `--model qwen2.5-coder-1.5b`
        let rc_sync = run_cli_from_args(
            &[
                "cocursive".into(),
                "models".into(),
                "sync".into(),
                "--model".into(),
                "qwen2.5-coder-1.5b".into(),
                "--server-url".into(),
                format!("http://{addr}"),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        stop_srv.store(true, Ordering::SeqCst);
        let _ = srv_handle.join();
        assert_eq!(rc_sync, EXIT_OK);
        assert!(saw_15b_manifest_query.load(Ordering::SeqCst));
        assert!(saw_15b_shard_route.load(Ordering::SeqCst));

        // Verify namespaced path `<data_dir>/models/shards/qwen2.5-coder-1.5b` is populated while legacy `0.5b` root has no manifest
        let dir_15b = paths.shards_dir_for_model("qwen2.5-coder-1.5b");
        assert!(dir_15b.join("manifest.json").exists());
        assert!(dir_15b.join("layer_00.bin").exists());
        assert!(!paths.shards_dir.join("manifest.json").exists());

        // 2. Verify `cocursive models list --offline --json` & `cocursive infer-local --model qwen2.5-coder-1.5b`
        let rc_list = run_cli_from_args(
            &[
                "cocursive".into(),
                "models".into(),
                "list".into(),
                "--model".into(),
                "1.5b".into(),
                "--offline".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_list, EXIT_OK);

        let rc_infer = run_cli_from_args(
            &[
                "cocursive".into(),
                "infer-local".into(),
                "--model".into(),
                "qwen2.5-coder-1.5b".into(),
                "--prompt".into(),
                "fn add(".into(),
                "--max-tokens".into(),
                "2".into(),
                "--threads".into(),
                "2".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_infer, EXIT_OK);

        // 3. Verify `"fwht_8bit"` output mode + dynamic `error_beta` update on 1.5B (`hidden = 1536`) engine!
        let ident = NodeIdentity::load_or_create(&paths.identity_key_file).unwrap();
        let eng = MultiThreadQwenEngine::load_slice_from_shards_dir_supervised(
            &dir_15b,
            LayerSliceSpec::Auto,
            64,
            None,
        )
        .expect("load 1.5b engine");
        assert_eq!(eng.model_id(), "qwen2.5-coder-1.5b");
        let eng_arc = Arc::new(Mutex::new(eng));
        let shared = WsDispatcherShared {
            stop: AtomicBool::new(false),
            allow_compute: AtomicBool::new(true),
            paused: AtomicBool::new(false),
            thermal_throttled: AtomicBool::new(false),
            ws_connected: AtomicBool::new(true),
            pool_schedule: Mutex::new(WorkerPoolScheduleConfig {
                active_threads: 2,
                target_pin_cpus: Vec::new(),
                nice_increment: 0,
                cpu_limit_pct: 100,
            }),
            control_file: paths.control_file.clone(),
            rtt_ms_x10: AtomicU64::new(40),
            pause_temp_c_x10: AtomicU64::new(850),
            infer_requests_served: AtomicU64::new(0),
            infer_tokens_generated: AtomicU64::new(0),
            last_infer_event: Mutex::new(None),
        };
        let mut therm = LinuxThermalController::new(85.0);

        let stage_req_8bit = WsSignalEnvelope::InferStageRequest {
            stage_req_id: "sreq_8bit_15b".into(),
            request_id: "inf_8bit_beta_01".into(),
            model_id: "qwen2.5-coder-1.5b".into(),
            layer_start: 0,
            layer_end: 1,
            total_model_layers: 2,
            start_pos: 0,
            batch_len: 3,
            token_ids: vec![65, 66, 67],
            fwht_packets_hex: None,
            packet_wire_len: None,
            output_mode: "fwht_8bit".into(),
            temperature: 0.0,
            sample_seed: 0,
            error_beta: Some(0.82),
        };
        let resp = handle_inbound_stage_request(
            stage_req_8bit,
            &Some(Arc::clone(&eng_arc)),
            &ident,
            &mut therm,
            &shared,
        )
        .expect("8bit stage response");
        match resp {
            WsSignalEnvelope::InferStageResponse {
                ok,
                fwht_packets_hex: Some(hex_out),
                packet_wire_len: Some(pkt_len),
                hop_commitment: Some(comm),
                ..
            } => {
                assert!(ok);
                let expected_pkt_len = estimate_packet_wire_bytes(hidden, QuantBits::Bits8);
                assert_eq!(pkt_len, expected_pkt_len);
                let raw = hex_to_bytes(&hex_out).unwrap();
                assert_eq!(raw.len(), 3 * expected_pkt_len);
                let decoded_pkt =
                    CompressedResidualPacket::from_wire_bytes(&raw[..expected_pkt_len]).unwrap();
                assert_eq!(decoded_pkt.bits, QuantBits::Bits8);
                assert_eq!(decoded_pkt.orig_dim, hidden);
                comm.verify().expect("valid Ed25519 signature on 8-bit 1.5B hop");
            }
            other => panic!("unexpected 8-bit stage response: {other:?}"),
        }
        let beta_now = eng_arc
            .lock()
            .unwrap()
            .session_codec_beta("inf_8bit_beta_01")
            .expect("session present");
        assert!(
            (beta_now - 0.82).abs() < 1e-5,
            "expected dynamic error_beta 0.82, got {beta_now}"
        );

        let _ = std::fs::remove_dir_all(&tmp_home);
    }

    #[test]
    fn v062_redteam_overflow_284b_shard_repeatblock_dce_manifest_pin_and_systemd_tmpfs() {
        use linux_compute_engine::policy_tournament::{
            dce_behavioral_fingerprint_u64, prune_dead_vm_instructions, VmOp,
        };
        use linux_compute_engine::qwen_mt::{
            PartitionedLmHead, QwenEmbeddings, QwenLayerWeights, DEFAULT_SPLIT_FWHT_BETA,
        };
        use linux_mesh_client::protocol::OFFICIAL_COCURSIVE_MANIFEST_PUBKEY_HEX;

        // 1. Verify memoryless orthonormal Dyadic FWHT default (`beta = 0.0`) on distinct-token LLM split cuts
        assert!(DEFAULT_SPLIT_FWHT_BETA.abs() < 1e-7);

        // 2. Red-Team PoC: 284-byte `layer_00.bin` with `in_dim = 2^31, out_dim = 2^31, len = 0`
        //    (`row_stride * out_dim == 2^64 == 0 mod 2^64`) MUST fail closed without capacity-overflow panic!
        let mut crafted_284 = vec![0u8; 44 + 12 * 20];
        crafted_284[0..8].copy_from_slice(b"AMESHLYR");
        crafted_284[12..16].copy_from_slice(&896u32.to_le_bytes()); // hidden_size
        crafted_284[16..20].copy_from_slice(&4864u32.to_le_bytes()); // intermediate_size
        crafted_284[20..24].copy_from_slice(&14u32.to_le_bytes()); // num_q_heads
        crafted_284[24..28].copy_from_slice(&2u32.to_le_bytes()); // num_kv_heads
        crafted_284[28..32].copy_from_slice(&64u32.to_le_bytes()); // head_dim
        crafted_284[32..36].copy_from_slice(&1e-6f32.to_le_bytes());
        crafted_284[36..40].copy_from_slice(&1_000_000.0f32.to_le_bytes());
        crafted_284[40..44].copy_from_slice(&12u32.to_le_bytes());
        for idx in 0..12usize {
            let base = 44 + idx * 20;
            crafted_284[base..base + 4].copy_from_slice(&0u32.to_le_bytes()); // F32
            crafted_284[base + 4..base + 8].copy_from_slice(&(1u32 << 31).to_le_bytes());
            crafted_284[base + 8..base + 12].copy_from_slice(&(1u32 << 31).to_le_bytes());
            crafted_284[base + 12..base + 16].copy_from_slice(&284u32.to_le_bytes());
            crafted_284[base + 16..base + 20].copy_from_slice(&0u32.to_le_bytes());
        }
        assert!(
            QwenLayerWeights::from_shard_bytes(crafted_284).is_err(),
            "284-byte 64-bit integer overflow PoC shard MUST return Err without panicking"
        );

        let mut bad_emb = vec![0u8; 24];
        bad_emb[0..8].copy_from_slice(b"AMESHEMB");
        bad_emb[8..12].copy_from_slice(&(1u32 << 31).to_le_bytes());
        bad_emb[12..16].copy_from_slice(&(1u32 << 30).to_le_bytes());
        bad_emb[16..20].copy_from_slice(&0u32.to_le_bytes()); // F32 (4 B) -> overflow to 0
        bad_emb[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(QwenEmbeddings::from_shard_bytes(bad_emb).is_err());

        let mut bad_lm = vec![0u8; 40];
        bad_lm[0..8].copy_from_slice(b"AMESHLMH");
        bad_lm[16..20].copy_from_slice(&0u32.to_le_bytes());
        bad_lm[20..24].copy_from_slice(&(1u32 << 31).to_le_bytes());
        bad_lm[24..28].copy_from_slice(&(1u32 << 30).to_le_bytes());
        assert!(PartitionedLmHead::from_shard_bytes(bad_lm).is_err());

        // 3. Red-Team RepeatBlock DCE Bypass: `RepeatBlock { span: 0, count: 0 }` + 49 dead `r14` overwrites
        //    MUST collapse to identical pruned bytecode and identical behavioral fingerprint!
        let clean_g0 = PolicyProgram::baseline_g0();
        let mut bloated = clean_g0.clone();
        bloated
            .instructions
            .insert(0, VmOp::RepeatBlock { span: 0, count: 0 });
        for i in 0..49 {
            bloated.instructions.insert(
                1,
                VmOp::LoadConst {
                    dst: 14,
                    val: 0.901 + (i as f32) * 0.001,
                },
            );
        }
        let pruned_clean = prune_dead_vm_instructions(&clean_g0.instructions);
        let pruned_bloated = prune_dead_vm_instructions(&bloated.instructions);
        assert_eq!(pruned_clean, pruned_bloated);
        assert_eq!(
            dce_behavioral_fingerprint_u64(&clean_g0, RegimeCell::TranscontinentalMobile),
            dce_behavioral_fingerprint_u64(&bloated, RegimeCell::TranscontinentalMobile)
        );

        // 4. Hardened `systemd --user` unit MUST enforce `ProtectHome=tmpfs` + `BindPaths=`
        let test_paths = NodePaths::resolve(Some(Path::new("/home/alice/cc_home")));
        let unit = generate_hardened_systemd_user_unit(
            Path::new("/home/alice/.local/bin/cocursive"),
            &test_paths,
            "--headless",
        );
        assert!(unit.contains("ProtectHome=tmpfs"));
        assert!(unit.contains("BindPaths="));
        assert!(unit.contains("BindReadOnlyPaths=\"/home/alice/.local/bin/cocursive\""));
        assert_eq!(OFFICIAL_COCURSIVE_MANIFEST_PUBKEY_HEX.len(), 64);
    }
}
