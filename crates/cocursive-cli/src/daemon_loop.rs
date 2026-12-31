// /crates/cocursive-cli/src/daemon_loop.rs
#![forbid(unsafe_code)]

use crate::config_vault::{
    now_unix_ms, DaemonStatusSnapshot, NodeConfig, NodePaths, RuntimeControlCommand,
    StoredCredentials, CURRENT_LINUX_VERSION_NAME,
};
use crate::systemd_tui::render_tui_frame;
use linux_compute_engine::fwht_split::execute_split_challenge;
use linux_compute_engine::policy_tournament::{
    dce_behavioral_fingerprint_u64, run_parallel_policy_tournament, TournamentConfig,
    DETERMINISTIC_SEED,
};
use linux_crypto_trust::ed25519_trust::NodeIdentity;
use linux_crypto_trust::secret_scrubber::mask_bearer_token;
use linux_hardware_guard::os_affinity::{
    install_posix_signal_handlers, signal_stop_requested, DaemonFileLock,
};
use linux_hardware_guard::topology::ComputeProfile;
use linux_hardware_guard::LinuxHardwareSupervisor;
use linux_mesh_client::protocol::{format_micro_tokens, LinuxMeshClient, RgoTelemetryPostWire};
use linux_mesh_client::ws_quorum::LinuxQuorumWsSession;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Rate-limit-safe PoUC submission pacing floor (`5,400 ms` -> ~11.1 batches/min, staying cleanly
/// below `aethermesh-server`'s `MAX_DEVICE_REWARDED_BATCHES_PER_MIN = 12`).
pub const MIN_POUC_CYCLE_INTERVAL_MS: u64 = 5_400;

static GLOBAL_STOP_FLAG: AtomicBool = AtomicBool::new(false);

pub fn request_process_stop() {
    GLOBAL_STOP_FLAG.store(true, Ordering::SeqCst);
}

#[derive(Clone, Debug)]
pub struct StartOptions {
    pub headless: bool,
    pub json_stream: bool,
    pub quiet: bool,
    pub max_iterations: usize,
    pub fast_test_pacing_ms: Option<u64>,
}

fn push_bounded(vec: &mut Vec<f32>, val: f32, cap: usize) {
    if vec.len() >= cap {
        vec.remove(0);
    }
    vec.push(if val.is_finite() { val } else { 0.0 });
}

fn derive_cycle_seed(node_id: &str, pubkey_fp: &str, cycle: u64) -> u64 {
    let mut h = DETERMINISTIC_SEED ^ cycle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for b in node_id.bytes().chain(pubkey_fp.bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h ^ (now_unix_ms().rotate_left(13))
}

/// Runs the multi-threaded Linux compute & PoUC daemon loop.
pub fn run_node_daemon(
    paths: &NodePaths,
    mut cfg: NodeConfig,
    opts: &StartOptions,
) -> Result<DaemonStatusSnapshot, String> {
    GLOBAL_STOP_FLAG.store(false, Ordering::SeqCst);
    install_posix_signal_handlers();
    paths.ensure_dirs()?;
    // Acquire exclusive single-instance PID flock (`daemon.lock`) so `systemd --user` and a manual
    // SSH `cocursive start` can never race on the same `worker_token` or trigger HTTP 429s.
    let _daemon_lock = DaemonFileLock::try_acquire(&paths.lock_file)?;
    // Clear any stale stop command left from a prior shutdown
    let _ = RuntimeControlCommand::take_if_present(&paths.control_file);

    let identity = NodeIdentity::load_or_create(&paths.identity_key_file)?;
    let creds = StoredCredentials::load_optional(&paths.credentials_file);
    let mut thread_ctrl = cfg.to_thread_control()?;
    let user_ram = (cfg.max_ram_mb > 0).then_some(cfg.max_ram_mb);
    let user_temp = (cfg.max_temp_c > 0.0).then_some(cfg.max_temp_c);

    let mut supervisor = LinuxHardwareSupervisor::probe(&thread_ctrl, user_ram, user_temp)?;
    let mem_meter = supervisor.memory_meter();
    // Coordinator thread stays at `nice(0)` so live `cocursive tune --profile eco <-> performance`
    // can adjust worker-thread `nice()` bidirectionally without requiring `CAP_SYS_NICE`!

    let mut client = LinuxMeshClient::new(
        &cfg.server_url,
        creds.as_ref().map(|c| c.worker_token.clone()),
    )?;
    if !cfg.trusted_manifest_pubkey_hex.trim().is_empty() {
        client.set_trusted_manifest_pubkey(Some(cfg.trusted_manifest_pubkey_hex.clone()));
    }

    let started_ms = now_unix_ms();
    let started_inst = Instant::now();
    let mut paused = false;
    let node_peer_id = creds
        .as_ref()
        .map(|c| format!("lnx-{}", c.device_id.trim_start_matches("dev_")))
        .unwrap_or_else(|| format!("lnx-{}", &identity.public_key_hex[..8]));

    // Attempt initial `/ws/signal` active verified quorum registration
    let est_ms_per_layer = (18.0 / (supervisor.thread_plan.active_threads.max(1) as f32)).clamp(0.4, 24.0);
    let mut ws_session = LinuxQuorumWsSession::connect_and_register(
        client.endpoint(),
        &node_peer_id,
        &cfg.region,
        24.0,
        (supervisor.ram_budget.effective_cap_mb as u32).clamp(64, 65_535),
        est_ms_per_layer,
        50.0,
    )
    .ok();

    let mut snap = DaemonStatusSnapshot {
        pid: std::process::id(),
        version: CURRENT_LINUX_VERSION_NAME.to_string(),
        running: true,
        paused: false,
        started_unix_ms: started_ms,
        updated_unix_ms: started_ms,
        uptime_secs: 0,
        server_url: cfg.server_url.clone(),
        node_id: node_peer_id.clone(),
        node_pubkey_fingerprint: identity.fingerprint.clone(),
        platform: supervisor.thread_plan.platform_tag.clone(),
        cpu_model: supervisor.thread_plan.cpu_model.clone(),
        simd_features: supervisor.thread_plan.simd_features.clone(),
        region: cfg.region.clone(),
        mode: cfg.mode.clone(),
        profile: supervisor.thread_plan.profile.as_str().to_string(),
        active_threads: supervisor.thread_plan.active_threads,
        cpu_limit_pct: supervisor.thread_plan.cpu_limit_pct,
        rss_mb: mem_meter.current_mb(),
        ram_cap_mb: supervisor.ram_budget.effective_cap_mb,
        cpu_temp_c: supervisor.thermal.last_reading().map(|r| r.temp_celsius),
        thermal_state: format!("{:?}", supervisor.thermal.state()),
        rtt_ms: 24.0,
        jitter_ms: 4.0,
        ws_quorum_connected: ws_session.is_some(),
        active_regime: "TranscontinentalMobile".to_string(),
        cycles_completed: 0,
        candidates_evaluated_total: 0,
        latest_evals_per_sec: 0.0,
        latest_effective_tps: 0.0,
        latest_cosine: 0.9990,
        promotions_won_session: 0,
        verified_batches_session: 0,
        session_minted_micro: 0,
        paired: creds.is_some(),
        account_handle: creds.as_ref().map(|c| c.account_handle.clone()),
        device_id: creds.as_ref().map(|c| c.device_id.clone()),
        worker_token_masked: creds.as_ref().map(|c| mask_bearer_token(&c.worker_token)),
        account_balance_micro: None,
        last_event: "Node initialized & ready".to_string(),
        tps_history: Vec::with_capacity(40),
        evals_sec_history: Vec::with_capacity(40),
    };

    if let Some(ref c) = creds {
        if let Ok(st) = client.fetch_worker_status() {
            snap.account_balance_micro = Some(st.account_balance_micro);
            snap.last_event = format!(
                "Linked to {} ({}) — balance {}",
                c.account_handle,
                c.device_id,
                format_micro_tokens(st.account_balance_micro)
            );
        }
    }
    let _ = snap.write_atomic(&paths.status_file);

    let pacing_ms = opts
        .fast_test_pacing_ms
        .unwrap_or(MIN_POUC_CYCLE_INTERVAL_MS);
    let no_color = std::env::var("NO_COLOR").is_ok();
    let mut recent_behavioral_fps: VecDeque<u64> = VecDeque::with_capacity(512);

    let mut cycle_idx = 0u64;
    loop {
        if GLOBAL_STOP_FLAG.load(Ordering::Relaxed) || signal_stop_requested() {
            snap.last_event = "Graceful POSIX signal shutdown (SIGINT/SIGTERM)".to_string();
            break;
        }

        // 1. Check live `cocursive tune / pause / resume / stop` commands
        if let Some(cmd) = RuntimeControlCommand::take_if_present(&paths.control_file) {
            if cmd.stop_requested {
                snap.last_event = "Graceful stop requested via CLI".to_string();
                break;
            }
            if let Some(p) = cmd.paused {
                paused = p;
                snap.paused = paused;
            }
            let mut changed_ctrl = false;
            if let Some(ref prof_str) = cmd.profile {
                if let Ok(p) = ComputeProfile::from_str_loose(prof_str) {
                    thread_ctrl.profile = p;
                    cfg.profile = p.as_str().to_string();
                    changed_ctrl = true;
                }
            }
            if let Some(th) = cmd.threads {
                thread_ctrl.explicit_threads = (th > 0).then_some(th);
                cfg.threads = th;
                changed_ctrl = true;
            }
            if let Some(lim) = cmd.cpu_limit_pct {
                thread_ctrl.explicit_cpu_limit_pct = Some(lim.clamp(10, 100));
                cfg.cpu_limit_pct = lim.clamp(10, 100);
                changed_ctrl = true;
            }
            if changed_ctrl {
                let _ = supervisor.reconfigure_live(&thread_ctrl, user_temp);
                snap.profile = supervisor.thread_plan.profile.as_str().to_string();
                snap.active_threads = supervisor.thread_plan.active_threads;
                snap.cpu_limit_pct = supervisor.thread_plan.cpu_limit_pct;
                snap.last_event = format!(
                    "Live-tuned to {} threads ({}% CPU limit, profile {})",
                    snap.active_threads, snap.cpu_limit_pct, snap.profile
                );
            }
        }

        let cycle_t0 = Instant::now();
        let verdict = supervisor.evaluate_cycle(paused);
        snap.cpu_temp_c = verdict.thermal_reading.as_ref().map(|r| r.temp_celsius);
        snap.thermal_state = format!("{:?}", verdict.thermal_state);
        snap.rss_mb = mem_meter.current_mb();

        // Keep `/ws/signal` quorum heartbeat alive or reconnect if dropped
        if let Some(ref mut ws) = ws_session {
            if ws.send_keepalive_ping(now_unix_ms()).is_err() {
                ws_session = None;
            }
        } else if verdict.allow_compute {
            let (rtt, _) = client.observed_rtt_and_jitter();
            ws_session = LinuxQuorumWsSession::connect_and_register(
                client.endpoint(),
                &node_peer_id,
                &cfg.region,
                rtt,
                (supervisor.ram_budget.effective_cap_mb as u32).clamp(64, 65_535),
                (18.0 / (verdict.active_threads.max(1) as f32)).clamp(0.4, 24.0),
                50.0,
            )
            .ok();
        }
        snap.ws_quorum_connected = ws_session.is_some();

        if !verdict.allow_compute {
            snap.last_event = if paused {
                "Paused by user (`cocursive resume` to continue)".to_string()
            } else {
                format!(
                    "Thermal cooldown active ({:.1}°C) — waiting for safe temperature",
                    snap.cpu_temp_c.unwrap_or(0.0)
                )
            };
        } else {
            let run_split_this_cycle = match cfg.mode.as_str() {
                "split" => creds.is_some(),
                "forge" => false,
                _ => creds.is_some() && (cycle_idx % 2 == 0),
            };

            if run_split_this_cycle {
                match client.fetch_split_challenge() {
                    Ok(chal) => {
                        let t_k = Instant::now();
                        let (wire_hex, wire_len, local_cos) = execute_split_challenge(
                            chal.challenge_seed,
                            chal.layer_index,
                            chal.quant_bits,
                            chal.error_beta,
                        );
                        let kernel_ms = (t_k.elapsed().as_secs_f64() * 1000.0).max(0.02);
                        snap.latest_evals_per_sec = 1000.0 / kernel_ms;
                        match client.submit_split_verify(&chal, &wire_hex) {
                            Ok(ver) => {
                                snap.cycles_completed += 1;
                                snap.candidates_evaluated_total += 1;
                                snap.latest_cosine = ver.measured_cosine;
                                if ver.verified {
                                    snap.verified_batches_session += 1;
                                }
                                if ver.reward_minted_micro > 0 {
                                    snap.session_minted_micro += ver.reward_minted_micro;
                                }
                                snap.account_balance_micro = Some(ver.account_balance_micro);
                                let (rtt, jit) = client.observed_rtt_and_jitter();
                                snap.rtt_ms = rtt;
                                snap.jitter_ms = jit;
                                let _ = client.post_rgo_telemetry(&RgoTelemetryPostWire {
                                    peer_id: &node_peer_id,
                                    rtt_ms: rtt,
                                    jitter_ms: jit,
                                    upload_mbps: 50.0,
                                    free_ram_mb: supervisor.ram_budget.effective_cap_mb as f32,
                                    rollback_hit_rate: 1.0,
                                    observed_tps: 0.0,
                                    ema_accept_rate: 0.78,
                                    raw_bytes_delta: 3584,
                                    wire_bytes_delta: wire_len as u64,
                                    frames_delta: 1,
                                    cosine: local_cos,
                                    activation_steps_per_sec: (1000.0 / (pacing_ms.max(1) as f32)).max(0.18),
                                    region: &cfg.region,
                                    mode: "linux_pouc_split",
                                });
                                snap.last_event = format!(
                                    "Split L{:02} FWHT verified (cos {:.4}) -> +{}",
                                    chal.layer_index,
                                    ver.measured_cosine,
                                    format_micro_tokens(ver.reward_minted_micro)
                                );
                            }
                            Err(e) => snap.last_event = format!("Split verify error: {e}"),
                        }
                    }
                    Err(e) => snap.last_event = format!("Split challenge fetch error: {e}"),
                }
            } else {
                // Multi-Threaded Policy VM + 8-Trial FWHT Tournament Cycle
                match client.fetch_forge_job(&node_peer_id, &snap.platform, &cfg.region) {
                    Ok(job) => {
                        let eff_tel = job.effective_telemetry();
                        let tabu = job.parsed_tabu_fingerprints();
                        let cycle_budget_ms = if opts.fast_test_pacing_ms.is_some() {
                            None
                        } else {
                            Some(((420 * (verdict.cpu_limit_pct as u64)) / 100).clamp(45, 900))
                        };
                        let t_cfg = TournamentConfig {
                            num_threads: verdict.active_threads,
                            proposals_per_thread: cfg.proposals_per_thread.max(6),
                            cpu_limit_pct: verdict.cpu_limit_pct,
                            nice_increment: supervisor.thread_plan.nice_increment,
                            time_budget_ms: cycle_budget_ms,
                            pin_cpus: supervisor.thread_plan.target_pin_cpus.clone(),
                            tabu_behavioral_fps: recent_behavioral_fps.iter().copied().collect(),
                            node_author: node_peer_id.clone(),
                            seed: derive_cycle_seed(&node_peer_id, &identity.fingerprint, cycle_idx),
                        };
                        match run_parallel_policy_tournament(
                            job.weakest_cell,
                            &eff_tel,
                            &job.current_elite,
                            &tabu,
                            &t_cfg,
                        ) {
                            Ok(tour) => {
                                if let Some(bfp) =
                                    dce_behavioral_fingerprint_u64(&tour.winner, job.weakest_cell)
                                {
                                    if recent_behavioral_fps.len() >= 512 {
                                        recent_behavioral_fps.pop_front();
                                    }
                                    recent_behavioral_fps.push_back(bfp);
                                }
                                snap.active_regime = job.weakest_cell.as_str().to_string();
                                snap.candidates_evaluated_total +=
                                    tour.total_candidates_evaluated as u64;
                                snap.latest_evals_per_sec = tour.evals_per_sec;
                                snap.latest_effective_tps =
                                    tour.evaluation.effective_tokens_per_sec;
                                snap.latest_cosine = tour.evaluation.anchor_cosine;

                                match client.submit_forge_candidate(
                                    job.weakest_cell,
                                    &tour.winner,
                                    &node_peer_id,
                                    &snap.platform,
                                    &cfg.region,
                                    snap.rss_mb as f32,
                                    job.job_id.as_deref(),
                                    job.job_nonce.as_deref(),
                                ) {
                                    Ok(sub) => {
                                        snap.cycles_completed += 1;
                                        let minted = sub.reward_minted_micro.unwrap_or(0);
                                        if minted > 0 {
                                            snap.verified_batches_session += 1;
                                            snap.session_minted_micro += minted;
                                        }
                                        if sub.promoted {
                                            snap.promotions_won_session += 1;
                                        }
                                        if let Some(bal) = sub.account_balance_micro {
                                            snap.account_balance_micro = Some(bal);
                                        }
                                        let (rtt, jit) = client.observed_rtt_and_jitter();
                                        snap.rtt_ms = rtt;
                                        snap.jitter_ms = jit;

                                        let tag = if sub.promoted {
                                            "DISCOVERY PROMOTED!"
                                        } else {
                                            "Tournament verified"
                                        };
                                        snap.last_event = format!(
                                            "{tag} [{}x threads, {} evals] {} {:.2} tok/s (cos {:.4}) -> +{}",
                                            tour.threads_used,
                                            tour.total_candidates_evaluated,
                                            job.weakest_cell.as_str(),
                                            tour.evaluation.effective_tokens_per_sec,
                                            tour.evaluation.anchor_cosine,
                                            format_micro_tokens(minted)
                                        );
                                    }
                                    Err(e) => snap.last_event = format!("Forge submit error: {e}"),
                                }
                            }
                            Err(e) => snap.last_event = format!("Tournament error: {e}"),
                        }
                    }
                    Err(e) => snap.last_event = format!("Forge job fetch error: {e}"),
                }
            }
        }

        cycle_idx += 1;
        snap.updated_unix_ms = now_unix_ms();
        snap.uptime_secs = started_inst.elapsed().as_secs();
        let latest_tps = snap.latest_effective_tps;
        let latest_eps = snap.latest_evals_per_sec as f32;
        push_bounded(&mut snap.tps_history, latest_tps, 40);
        push_bounded(&mut snap.evals_sec_history, latest_eps, 40);
        let _ = snap.write_atomic(&paths.status_file);

        if !opts.quiet {
            if opts.json_stream {
                if let Ok(line) = serde_json::to_string(&snap) {
                    println!("{line}");
                }
            } else if opts.headless {
                println!(
                    "[cycle {} | {} threads | {:.1} MB RSS] {}",
                    snap.cycles_completed, snap.active_threads, snap.rss_mb, snap.last_event
                );
            } else {
                // Clear terminal screen cleanly and draw TUI frame
                println!("\x1b[2J\x1b[H{}", render_tui_frame(&snap, no_color));
            }
        }

        if opts.max_iterations > 0 && (cycle_idx as usize) >= opts.max_iterations {
            break;
        }

        // Adaptive sleep keeping total cycle wall-clock >= 5,400 ms while checking control commands
        // AND non-blockingly draining `/ws/signal` (`MetronomePulse` + RFC-6455 `Ping`/`Pong`) every 250 ms!
        let elapsed_ms = cycle_t0.elapsed().as_millis() as u64;
        let remaining_ms = pacing_ms.saturating_sub(elapsed_ms);
        let mut slept = 0u64;
        while slept < remaining_ms {
            if GLOBAL_STOP_FLAG.load(Ordering::Relaxed)
                || signal_stop_requested()
                || paths.control_file.exists()
            {
                break;
            }
            if let Some(ref mut ws) = ws_session {
                if ws.drain_inbound_frames().is_err() {
                    ws_session = None;
                    snap.ws_quorum_connected = false;
                }
            }
            let step = (remaining_ms - slept).min(250);
            std::thread::sleep(Duration::from_millis(step));
            slept += step;
        }
    }

    snap.running = false;
    snap.updated_unix_ms = now_unix_ms();
    snap.uptime_secs = started_inst.elapsed().as_secs();
    let _ = snap.write_atomic(&paths.status_file);
    Ok(snap)
}
