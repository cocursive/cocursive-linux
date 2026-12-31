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
use linux_compute_engine::qwen_mt::{benchmark_quantized_matmul_scaling, MultiThreadQwenEngine};
use linux_crypto_trust::blake3_pure::blake3_hash_reader;
use linux_crypto_trust::ed25519_trust::NodeIdentity;
use linux_crypto_trust::secret_scrubber::{mask_bearer_token, scan_prompt_for_secrets};
use linux_hardware_guard::os_affinity::verify_file_mode_0600;
use linux_hardware_guard::simd_kernels::active_simd_backend_name;
use linux_hardware_guard::topology::ComputeProfile;
use linux_hardware_guard::LinuxHardwareSupervisor;
use linux_mesh_client::protocol::{format_micro_tokens, LinuxMeshClient};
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
           infer <PROMPT>     Run local multi-threaded Qwen2.5 codegen (with Client Secret Scrubber)\n\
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
    const BOOL_FLAGS: &[&str] = &["--json", "--allow-secrets-local-only", "--headless", "--no-tui"];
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
            let opts = StartOptions {
                headless,
                json_stream: json_mode,
                quiet: false,
                max_iterations,
                fast_test_pacing_ms: None,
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
            let _ = apply_cli_overrides_to_config(&mut cfg, sub_args);
            let _ = paths.ensure_dirs();

            match action {
                "clean" => {
                    let _ = std::fs::remove_dir_all(&paths.shards_dir);
                    let _ = std::fs::create_dir_all(&paths.shards_dir);
                    let out = serde_json::json!({ "ok": true, "cleaned_dir": paths.shards_dir });
                    print_out(json_mode, &out, "Cleaned local GGUF shards cache.");
                    EXIT_OK
                }
                "sync" => {
                    let mut client = match LinuxMeshClient::new(&cfg.server_url, None) {
                        Ok(c) => c,
                        Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                    };
                    if !cfg.trusted_manifest_pubkey_hex.is_empty() {
                        client.set_trusted_manifest_pubkey(Some(cfg.trusted_manifest_pubkey_hex.clone()));
                    }
                    let manifest = match client.fetch_and_verify_shard_manifest() {
                        Ok(m) => m,
                        Err(e) => return emit_cli_error(json_mode, EXIT_NETWORK, &e),
                    };
                    let mut downloaded = 0usize;
                    let mut cached = 0usize;
                    let total = manifest.shards.len();
                    for (idx, entry) in manifest.shards.iter().enumerate() {
                        if !json_mode {
                            println!(
                                "[{}/{}] Verifying / syncing {} ({:.2} MB, BLAKE3 {}...)",
                                idx + 1,
                                total,
                                entry.filename,
                                (entry.byte_size as f64) / (1024.0 * 1024.0),
                                &entry.blake3[..12]
                            );
                        }
                        match client.download_and_verify_single_shard(entry, &paths.shards_dir) {
                            Ok(true) => downloaded += 1,
                            Ok(false) => cached += 1,
                            Err(e) => return emit_cli_error(json_mode, EXIT_SECURITY, &e),
                        }
                    }
                    // Save verified manifest copy locally
                    if let Ok(m_json) = serde_json::to_string_pretty(&manifest) {
                        let _ = std::fs::write(paths.shards_dir.join("manifest.json"), m_json);
                    }
                    let out = serde_json::json!({
                        "ok": true,
                        "source_gguf": manifest.source_gguf,
                        "total_shards": total,
                        "downloaded": downloaded,
                        "already_verified_cached": cached,
                        "shards_dir": paths.shards_dir,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "All {total} shards for {} verified via BLAKE3 ({downloaded} downloaded, {cached} cached).",
                            manifest.source_gguf
                        ),
                    );
                    EXIT_OK
                }
                "verify" | "list" => {
                    let mut rows = Vec::new();
                    if let Ok(rd) = std::fs::read_dir(&paths.shards_dir) {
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
                        "shards_dir": paths.shards_dir,
                        "local_verified_files": rows.len(),
                        "files": rows,
                    });
                    print_out(
                        json_mode,
                        &out,
                        &format!(
                            "Local shards directory: {} ({} BLAKE3-hashed files cached)",
                            paths.shards_dir.display(),
                            out["local_verified_files"]
                        ),
                    );
                    EXIT_OK
                }
                other => emit_cli_error(
                    json_mode,
                    EXIT_USAGE,
                    &format!("unknown models action '{other}' (expected list, sync, verify, or clean)"),
                ),
            }
        }

        "infer" => {
            let Some(prompt) = extract_infer_prompt(sub_args) else {
                return emit_cli_error(
                    json_mode,
                    EXIT_USAGE,
                    "missing prompt string (usage: `cocursive infer \"fn binary_search(\" [--threads 4]`)",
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

            let mut engine = match MultiThreadQwenEngine::load_from_shards_dir_supervised(
                &paths.shards_dir,
                512,
                Some(&sup),
            ) {
                Ok(e) => e,
                Err(e) => {
                    return emit_cli_error(
                        json_mode,
                        EXIT_USAGE,
                        &format!("{e} — run `cocursive models sync` first to cache BLAKE3-verified Qwen2.5 shards"),
                    )
                }
            };
            let active_th = sup.thread_plan.active_threads;
            match engine.generate_greedy_supervised(prompt, max_tokens, active_th, Some(&mut sup)) {
                Ok((completion, count, decode_tps)) => {
                    let out = serde_json::json!({
                        "ok": true,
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

        // 7. Leading-dash PEM secret prompt on `cocursive infer` must return EXIT_SECURITY (5), not EXIT_USAGE (2)
        let rc_pem = run_cli_from_args(
            &[
                "cocursive".into(),
                "infer".into(),
                "-----BEGIN OPENSSH PRIVATE KEY-----".into(),
                "--json".into(),
            ],
            Some(&tmp_home),
        );
        assert_eq!(rc_pem, EXIT_SECURITY);

        let _ = std::fs::remove_dir_all(&tmp_home);
    }
}
