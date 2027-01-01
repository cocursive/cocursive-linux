// /crates/cocursive-cli/src/daemon_loop.rs
#![forbid(unsafe_code)]

use crate::config_vault::{
    now_unix_ms, DaemonStatusSnapshot, NodeConfig, NodePaths, RuntimeControlCommand,
    StoredCredentials, CURRENT_LINUX_VERSION_NAME,
};
use crate::systemd_tui::render_tui_frame;
use linux_compute_engine::fwht_split::{execute_split_challenge, QuantBits};
use linux_compute_engine::policy_tournament::{
    dce_behavioral_fingerprint_u64, run_parallel_policy_tournament, TournamentConfig,
    DETERMINISTIC_SEED,
};
use linux_compute_engine::qwen_mt::{
    LayerSliceSpec, MultiThreadQwenEngine, StageInputTokensOrHidden, StageOutputAction,
    DEFAULT_SESSION_RING_CAP,
};
use linux_crypto_trust::blake3_pure::{bytes_to_hex, hex_to_bytes};
use linux_crypto_trust::ed25519_trust::NodeIdentity;
use linux_crypto_trust::secret_scrubber::mask_bearer_token;
use linux_hardware_guard::os_affinity::{
    install_posix_signal_handlers, signal_stop_requested, DaemonFileLock,
};
use linux_hardware_guard::thermal::{
    probe_linux_cpu_temperature, LinuxThermalController, ThermalGuardState,
};
use linux_hardware_guard::topology::{compute_duty_cycle_sleep_ms, ComputeProfile};
use linux_hardware_guard::LinuxHardwareSupervisor;
use linux_mesh_client::http_tls::ParsedEndpoint;
use linux_mesh_client::protocol::{
    format_micro_tokens, is_shard_required_for_slice, normalize_allowlisted_model_id,
    LinuxMeshClient, RgoTelemetryPostWire,
};
use linux_mesh_client::ws_quorum::{
    LinuxQuorumWsSession, NativeSplitCapabilityConfig, WsSignalEnvelope,
};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Rate-limit-safe PoUC submission pacing floor (`5,400 ms` -> ~11.1 batches/min, staying cleanly
/// below `aethermesh-server`'s `MAX_DEVICE_REWARDED_BATCHES_PER_MIN = 12`).
pub const MIN_POUC_CYCLE_INTERVAL_MS: u64 = 5_400;
/// Fast OS-socket polling quantum (`25 ms`) guaranteeing `< 30 ms` `InferStageRequest` dispatch
/// even while a multi-hundred-ms Policy VM tournament runs on the main PoUC Forge thread.
pub const WS_INFER_POLL_TIMEOUT_MS: u64 = 25;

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
    pub auto_sync_shards: bool,
}

fn push_bounded(vec: &mut Vec<f32>, val: f32, cap: usize) {
    if vec.len() >= cap {
        vec.remove(0);
    }
    vec.push(if val.is_finite() { val } else { 0.0 });
}

fn derive_cycle_seed(node_id: &str, pubkey_fp: &str, cycle: u64, deterministic_test: bool) -> u64 {
    let base = DETERMINISTIC_SEED ^ cycle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if deterministic_test {
        return if base == 0 { DETERMINISTIC_SEED } else { base };
    }
    let mut h = base;
    for b in node_id.bytes().chain(pubkey_fp.bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h ^ (now_unix_ms().rotate_left(13))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerPoolScheduleConfig {
    pub active_threads: usize,
    pub target_pin_cpus: Vec<usize>,
    pub nice_increment: i32,
    pub cpu_limit_pct: u8,
}

pub(crate) struct WsDispatcherShared {
    pub(crate) stop: AtomicBool,
    pub(crate) allow_compute: AtomicBool,
    pub(crate) paused: AtomicBool,
    pub(crate) thermal_throttled: AtomicBool,
    pub(crate) ws_connected: AtomicBool,
    pub(crate) pool_schedule: Mutex<WorkerPoolScheduleConfig>,
    pub(crate) control_file: PathBuf,
    pub(crate) rtt_ms_x10: AtomicU64,
    pub(crate) pause_temp_c_x10: AtomicU64,
    pub(crate) infer_requests_served: AtomicU64,
    pub(crate) infer_tokens_generated: AtomicU64,
    pub(crate) last_infer_event: Mutex<Option<String>>,
}

impl WsDispatcherShared {
    fn sync_pending_control_peek(&self) {
        if let Some(cmd) = RuntimeControlCommand::peek_if_present(&self.control_file) {
            if cmd.stop_requested {
                self.stop.store(true, Ordering::Release);
                self.allow_compute.store(false, Ordering::Release);
            }
            if let Some(p) = cmd.paused {
                self.paused.store(p, Ordering::Release);
                if p {
                    self.allow_compute.store(false, Ordering::Release);
                } else if !self.thermal_throttled.load(Ordering::Acquire) {
                    self.allow_compute.store(true, Ordering::Release);
                }
            }
        }
    }

    pub(crate) fn is_infer_allowed(&self) -> bool {
        self.sync_pending_control_peek();
        !self.stop.load(Ordering::Acquire)
            && !self.paused.load(Ordering::Acquire)
            && !self.thermal_throttled.load(Ordering::Acquire)
            && self.allow_compute.load(Ordering::Acquire)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_inbound_stage_request(
    req: WsSignalEnvelope,
    engine_opt: &Option<Arc<Mutex<MultiThreadQwenEngine>>>,
    identity: &NodeIdentity,
    thermal_ctrl: &mut LinuxThermalController,
    shared: &WsDispatcherShared,
) -> Option<WsSignalEnvelope> {
    match req {
        WsSignalEnvelope::InferSessionRelease { request_id } => {
            if let Some(ref eng_arc) = engine_opt {
                if let Ok(mut eng) = eng_arc.lock() {
                    let _ = eng.release_session(&request_id);
                }
            }
            None
        }
        WsSignalEnvelope::InferStageRequest {
            stage_req_id,
            request_id,
            model_id,
            layer_start,
            layer_end,
            start_pos,
            batch_len,
            token_ids,
            fwht_packets_hex,
            output_mode,
            temperature,
            sample_seed,
            error_beta,
            ..
        } => {
            let t0 = Instant::now();
            let make_err = |msg: String| WsSignalEnvelope::InferStageResponse {
                stage_req_id: stage_req_id.clone(),
                request_id: request_id.clone(),
                ok: false,
                error: Some(msg),
                fwht_packets_hex: None,
                packet_wire_len: None,
                sampled_token_id: None,
                is_eos: false,
                elapsed_ms: (t0.elapsed().as_secs_f64() * 1000.0) as f32,
                hop_commitment: None,
            };

            let pause_c = (shared.pause_temp_c_x10.load(Ordering::Relaxed) as f32) / 10.0;
            thermal_ctrl.set_pause_temp_c(pause_c.max(60.0));
            let therm_throttled = thermal_ctrl.observe(probe_linux_cpu_temperature())
                != ThermalGuardState::ActiveCompute;
            shared
                .thermal_throttled
                .store(therm_throttled, Ordering::Release);

            if therm_throttled || !shared.is_infer_allowed() {
                return Some(make_err("node paused or thermally throttled".to_string()));
            }

            let Some(ref eng_arc) = engine_opt else {
                return Some(make_err(
                    "native_split_infer engine not loaded on this worker".to_string(),
                ));
            };

            let out_action = match output_mode.trim() {
                "fwht_4bit" => StageOutputAction::EmitFwhtPackets {
                    quant_bits: QuantBits::Bits4,
                },
                "fwht_6bit" => StageOutputAction::EmitFwhtPackets {
                    quant_bits: QuantBits::Bits6,
                },
                "fwht_8bit" => StageOutputAction::EmitFwhtPackets {
                    quant_bits: QuantBits::Bits8,
                },
                "prefill_kv_only" => StageOutputAction::PrefillKvOnly,
                "sample_token" => StageOutputAction::SampleNextToken {
                    temperature,
                    seed: sample_seed,
                },
                other => {
                    return Some(make_err(format!(
                        "unsupported stage output_mode '{other}'"
                    )));
                }
            };

            let decoded_wire = if layer_start > 0 {
                let Some(ref hex_str) = fwht_packets_hex else {
                    return Some(make_err(
                        "missing fwht_packets_hex for non-initial stage".to_string(),
                    ));
                };
                match hex_to_bytes(hex_str) {
                    Ok(b) => b,
                    Err(e) => return Some(make_err(format!("invalid fwht_packets_hex: {e}"))),
                }
            } else {
                Vec::new()
            };

            let sched = shared
                .pool_schedule
                .lock()
                .map(|g| g.clone())
                .unwrap_or(WorkerPoolScheduleConfig {
                    active_threads: 1,
                    target_pin_cpus: Vec::new(),
                    nice_increment: 10,
                    cpu_limit_pct: 100,
                });

            let exec_res = {
                let Ok(mut eng) = eng_arc.lock() else {
                    return Some(make_err("engine mutex poisoned".to_string()));
                };
                if !eng.model_id().eq_ignore_ascii_case(model_id.trim()) {
                    return Some(make_err(format!(
                        "model_id mismatch: worker hosts '{}', request asked for '{}'",
                        eng.model_id(),
                        model_id
                    )));
                }
                eng.ensure_pool_threads(
                    sched.active_threads.max(1),
                    &sched.target_pin_cpus,
                    sched.nice_increment,
                );

                let stage_inp = if layer_start == 0 {
                    StageInputTokensOrHidden::Tokens(&token_ids)
                } else {
                    StageInputTokensOrHidden::FwhtWireBytes {
                        concat_bytes: &decoded_wire,
                        batch_len,
                    }
                };
                eng.execute_stage_step_batch_with_beta(
                    &request_id,
                    layer_start,
                    layer_end,
                    start_pos,
                    stage_inp,
                    out_action,
                    error_beta,
                    None,
                )
            };

            let exec_out = match exec_res {
                Ok(o) => o,
                Err(e) => return Some(make_err(e)),
            };

            let commitment = match identity.sign_hop_digests(
                &request_id,
                model_id.trim(),
                layer_start,
                layer_end,
                &exec_out.cumulative_input_blake3,
                &exec_out.cumulative_output_blake3,
                now_unix_ms(),
            ) {
                Ok(c) => c,
                Err(e) => return Some(make_err(format!("Ed25519 hop signing error: {e}"))),
            };

            let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0) as f32;
            if sched.cpu_limit_pct < 100 {
                let work_ms = (elapsed_ms.round() as u64).max(1);
                let sleep_ms = compute_duty_cycle_sleep_ms(work_ms, sched.cpu_limit_pct);
                if sleep_ms > 0 {
                    std::thread::sleep(Duration::from_millis(sleep_ms.min(250)));
                }
            }
            if start_pos == 0 {
                shared.infer_requests_served.fetch_add(1, Ordering::Relaxed);
            }
            if exec_out.sampled_token_id.is_some() && !exec_out.is_eos {
                shared
                    .infer_tokens_generated
                    .fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(mut ev_guard) = shared.last_infer_event.lock() {
                *ev_guard = Some(format!(
                    "Served split-infer {request_id} L{layer_start}..{layer_end} pos={start_pos}..{} in {elapsed_ms:.1} ms [Ed25519 signed]",
                    start_pos + batch_len
                ));
            }

            let out_hex = if exec_out.fwht_wire_bytes.is_empty() {
                None
            } else {
                Some(bytes_to_hex(&exec_out.fwht_wire_bytes))
            };
            let pkt_len = (exec_out.packet_wire_len > 0).then_some(exec_out.packet_wire_len);

            Some(WsSignalEnvelope::InferStageResponse {
                stage_req_id,
                request_id,
                ok: true,
                error: None,
                fwht_packets_hex: out_hex,
                packet_wire_len: pkt_len,
                sampled_token_id: exec_out.sampled_token_id,
                is_eos: exec_out.is_eos,
                elapsed_ms,
                hop_commitment: Some(commitment),
            })
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_ws_inference_dispatcher(
    initial_ws: Option<LinuxQuorumWsSession>,
    endpoint: ParsedEndpoint,
    worker_token: Option<String>,
    node_peer_id: String,
    region: String,
    safe_ram_mb: u32,
    native_cap: Option<NativeSplitCapabilityConfig>,
    engine_opt: Option<Arc<Mutex<MultiThreadQwenEngine>>>,
    identity: NodeIdentity,
    initial_pause_temp_c: f32,
    shared: Arc<WsDispatcherShared>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut ws_opt = initial_ws;
        shared
            .ws_connected
            .store(ws_opt.is_some(), Ordering::Release);
        let mut last_ping = Instant::now();
        let mut last_thermal_probe = Instant::now();
        let mut last_reconnect_attempt = Instant::now()
            .checked_sub(Duration::from_secs(10))
            .unwrap_or_else(Instant::now);
        let mut thermal_ctrl = LinuxThermalController::new(initial_pause_temp_c);
        let mut currently_advertising_infer = ws_opt.is_some() && native_cap.is_some();

        while !shared.stop.load(Ordering::Relaxed) && !signal_stop_requested() {
            if last_thermal_probe.elapsed() >= Duration::from_secs(1) {
                let pause_c = (shared.pause_temp_c_x10.load(Ordering::Relaxed) as f32) / 10.0;
                thermal_ctrl.set_pause_temp_c(pause_c.max(60.0));
                let throttled = thermal_ctrl.observe(probe_linux_cpu_temperature())
                    != ThermalGuardState::ActiveCompute;
                shared.thermal_throttled.store(throttled, Ordering::Release);
                last_thermal_probe = Instant::now();
            }

            let allow_now = shared.is_infer_allowed();

            if let Some(ref mut ws) = ws_opt {
                // Dynamically withdraw or re-announce `"native_split_infer"` readiness whenever
                // `cocursive pause/resume` or thermal cooldown toggles `allow_now`.
                if native_cap.is_some() && (allow_now != currently_advertising_infer) {
                    let threads = shared
                        .pool_schedule
                        .lock()
                        .map(|g| g.active_threads.max(1))
                        .unwrap_or(1);
                    let est_ms = (18.0 / (threads as f32)).clamp(0.4, 24.0);
                    let rtt_ms = ((shared.rtt_ms_x10.load(Ordering::Relaxed) as f32) / 10.0)
                        .clamp(1.0, 2500.0);
                    let mut cap_now = native_cap.clone();
                    if let Some(ref mut c) = cap_now {
                        c.active_threads = threads;
                    }
                    if ws
                        .send_register_update(
                            &region,
                            rtt_ms,
                            safe_ram_mb,
                            est_ms,
                            50.0,
                            allow_now,
                            if allow_now { cap_now.as_ref() } else { None },
                        )
                        .is_err()
                    {
                        ws_opt = None;
                        currently_advertising_infer = false;
                        shared.ws_connected.store(false, Ordering::Release);
                        continue;
                    }
                    currently_advertising_infer = allow_now;
                }

                if last_ping.elapsed() >= Duration::from_secs(18) {
                    if ws.send_keepalive_ping(now_unix_ms()).is_err() {
                        ws_opt = None;
                        currently_advertising_infer = false;
                        shared.ws_connected.store(false, Ordering::Release);
                        continue;
                    }
                    last_ping = Instant::now();
                }

                match ws.poll_inbound_envelopes(Some(Duration::from_millis(WS_INFER_POLL_TIMEOUT_MS)))
                {
                    Ok(envelopes) => {
                        let mut dropped = false;
                        for env in envelopes {
                            if let Some(resp) = handle_inbound_stage_request(
                                env,
                                &engine_opt,
                                &identity,
                                &mut thermal_ctrl,
                                &shared,
                            ) {
                                if ws.send_envelope(&resp).is_err() {
                                    dropped = true;
                                    break;
                                }
                            }
                        }
                        if dropped {
                            ws_opt = None;
                            currently_advertising_infer = false;
                            shared.ws_connected.store(false, Ordering::Release);
                        }
                    }
                    Err(_) => {
                        ws_opt = None;
                        currently_advertising_infer = false;
                        shared.ws_connected.store(false, Ordering::Release);
                    }
                }
            } else {
                if !allow_now {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                if last_reconnect_attempt.elapsed() < Duration::from_millis(800) {
                    std::thread::sleep(Duration::from_millis(40));
                    continue;
                }
                last_reconnect_attempt = Instant::now();
                let threads = shared
                    .pool_schedule
                    .lock()
                    .map(|g| g.active_threads.max(1))
                    .unwrap_or(1);
                let est_ms = (18.0 / (threads as f32)).clamp(0.4, 24.0);
                let rtt_ms = ((shared.rtt_ms_x10.load(Ordering::Relaxed) as f32) / 10.0)
                    .clamp(1.0, 2500.0);
                let mut cap_now = native_cap.clone();
                if let Some(ref mut c) = cap_now {
                    c.active_threads = threads;
                }
                ws_opt = LinuxQuorumWsSession::connect_and_register_authenticated(
                    &endpoint,
                    worker_token.as_deref(),
                    &node_peer_id,
                    &region,
                    rtt_ms,
                    safe_ram_mb,
                    est_ms,
                    50.0,
                    cap_now.as_ref(),
                )
                .ok();
                if ws_opt.is_some() {
                    last_ping = Instant::now();
                    currently_advertising_infer = native_cap.is_some();
                    shared.ws_connected.store(true, Ordering::Release);
                }
            }
        }
    })
}

/// Runs the multi-threaded Linux compute, PoUC, and low-latency `"native_split_infer"` daemon loop.
pub fn run_node_daemon(
    paths: &NodePaths,
    mut cfg: NodeConfig,
    opts: &StartOptions,
) -> Result<DaemonStatusSnapshot, String> {
    GLOBAL_STOP_FLAG.store(false, Ordering::SeqCst);
    install_posix_signal_handlers();
    paths.ensure_dirs()?;
    let _daemon_lock = DaemonFileLock::try_acquire(&paths.lock_file)?;
    let _ = RuntimeControlCommand::take_if_present(&paths.control_file);

    let identity = NodeIdentity::load_or_create(&paths.identity_key_file)?;
    let creds = StoredCredentials::load_optional(&paths.credentials_file);
    let mut thread_ctrl = cfg.to_thread_control()?;
    let user_ram = (cfg.max_ram_mb > 0).then_some(cfg.max_ram_mb);
    let user_temp = (cfg.max_temp_c > 0.0).then_some(cfg.max_temp_c);

    let mut supervisor = LinuxHardwareSupervisor::probe(&thread_ctrl, user_ram, user_temp)?;
    let mem_meter = supervisor.memory_meter();

    let mut client = LinuxMeshClient::new(
        &cfg.server_url,
        creds.as_ref().map(|c| c.worker_token.clone()),
    )?;
    if !cfg.trusted_manifest_pubkey_hex.trim().is_empty() {
        client.set_trusted_manifest_pubkey(Some(cfg.trusted_manifest_pubkey_hex.clone()));
    }

    // Backfill Ed25519 public key once if an upgraded v0.5.0 paired device had NULL in SQLite.
    if creds.is_some() {
        let _ = client.announce_worker_pubkey(&identity.public_key_hex);
    }

    let slice_spec = LayerSliceSpec::parse(&cfg.layers)?;
    let canon_model = normalize_allowlisted_model_id(&cfg.model_id)?;
    let target_shards_dir = paths.shards_dir_for_model(canon_model);
    let active_shards_dir = paths.effective_shards_dir_for_model(canon_model);

    if opts.auto_sync_shards && !active_shards_dir.join("manifest.json").exists() {
        let _ = std::fs::create_dir_all(&target_shards_dir);
        if let Ok(mut manifest) = client.fetch_and_verify_shard_manifest_for_model(canon_model) {
            manifest.model_id = Some(canon_model.to_string());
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
            let mut all_ok = true;
            for entry in &manifest.shards {
                if is_shard_required_for_slice(entry, slice_spec, total_layers)
                    && client
                        .download_and_verify_single_shard_for_model(
                            canon_model,
                            entry,
                            &target_shards_dir,
                        )
                        .is_err()
                {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                if let Ok(m_json) = serde_json::to_string_pretty(&manifest) {
                    let _ = std::fs::write(target_shards_dir.join("manifest.json"), m_json);
                }
            }
        }
    }

    let resolved_shards_dir = paths.effective_shards_dir_for_model(canon_model);
    let (engine_opt, native_cap_opt, infer_load_note) =
        if resolved_shards_dir.join("manifest.json").exists() {
            match MultiThreadQwenEngine::load_slice_from_shards_dir_supervised(
                &resolved_shards_dir,
                slice_spec,
                DEFAULT_SESSION_RING_CAP,
                Some(&supervisor),
            ) {
                Ok(eng) => {
                    let cap = NativeSplitCapabilityConfig {
                        model_id: eng.model_id().to_string(),
                        total_model_layers: eng.total_model_layers(),
                        hosted_layer_start: eng.hosted_layer_start(),
                        hosted_layer_end: eng.hosted_layer_end(),
                        has_embeddings: eng.has_embeddings(),
                        has_lm_head: eng.has_lm_head(),
                        power_tier: cfg.power_tier.clone(),
                        active_threads: supervisor.thread_plan.active_threads,
                        max_context_tokens: eng.ring_cap(),
                    };
                    let note = format!(
                        "Loaded {} layers {}..{}/{} (embed={}, lm_head={})",
                        cap.model_id,
                        cap.hosted_layer_start,
                        cap.hosted_layer_end,
                        cap.total_model_layers,
                        cap.has_embeddings,
                        cap.has_lm_head
                    );
                    (Some(Arc::new(Mutex::new(eng))), Some(cap), Some(note))
                }
                Err(e) => (None, None, Some(format!("Split-LLM standby ({e})"))),
            }
        } else {
            (None, None, None)
        };

    let started_ms = now_unix_ms();
    let started_inst = Instant::now();
    let mut paused = false;
    let node_peer_id = creds
        .as_ref()
        .map(|c| format!("lnx-{}", c.device_id.trim_start_matches("dev_")))
        .unwrap_or_else(|| format!("lnx-{}", &identity.public_key_hex[..8]));

    let safe_ram_mb = (supervisor.ram_budget.effective_cap_mb as u32).clamp(64, 65_535);
    let est_ms_per_layer =
        (18.0 / (supervisor.thread_plan.active_threads.max(1) as f32)).clamp(0.4, 24.0);
    let worker_tok_opt = creds.as_ref().map(|c| c.worker_token.clone());

    let initial_ws = LinuxQuorumWsSession::connect_and_register_authenticated(
        client.endpoint(),
        worker_tok_opt.as_deref(),
        &node_peer_id,
        &cfg.region,
        24.0,
        safe_ram_mb,
        est_ms_per_layer,
        50.0,
        native_cap_opt.as_ref(),
    )
    .ok();

    let hosted_model = native_cap_opt.as_ref().map(|c| c.model_id.clone());
    let hosted_layers = native_cap_opt
        .as_ref()
        .map(|c| format!("{}..{}", c.hosted_layer_start, c.hosted_layer_end));
    let pause_temp_c = user_temp.unwrap_or_else(|| thread_ctrl.profile.default_max_temp_c());

    let ws_shared = Arc::new(WsDispatcherShared {
        stop: AtomicBool::new(false),
        allow_compute: AtomicBool::new(true),
        paused: AtomicBool::new(false),
        thermal_throttled: AtomicBool::new(
            supervisor.thermal.state() != ThermalGuardState::ActiveCompute,
        ),
        ws_connected: AtomicBool::new(initial_ws.is_some()),
        pool_schedule: Mutex::new(WorkerPoolScheduleConfig {
            active_threads: supervisor.thread_plan.active_threads.max(1),
            target_pin_cpus: supervisor.thread_plan.target_pin_cpus.clone(),
            nice_increment: supervisor.thread_plan.nice_increment,
            cpu_limit_pct: supervisor.thread_plan.cpu_limit_pct,
        }),
        control_file: paths.control_file.clone(),
        rtt_ms_x10: AtomicU64::new(240),
        pause_temp_c_x10: AtomicU64::new((pause_temp_c * 10.0).round() as u64),
        infer_requests_served: AtomicU64::new(0),
        infer_tokens_generated: AtomicU64::new(0),
        last_infer_event: Mutex::new(None),
    });

    let ws_handle = spawn_ws_inference_dispatcher(
        initial_ws,
        client.endpoint().clone(),
        worker_tok_opt,
        node_peer_id.clone(),
        cfg.region.clone(),
        safe_ram_mb,
        native_cap_opt.clone(),
        engine_opt.clone(),
        identity.clone(),
        pause_temp_c,
        Arc::clone(&ws_shared),
    );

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
        ws_quorum_connected: ws_shared.ws_connected.load(Ordering::Acquire),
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
        last_event: infer_load_note.unwrap_or_else(|| "Node initialized & ready".to_string()),
        tps_history: Vec::with_capacity(40),
        evals_sec_history: Vec::with_capacity(40),
        native_split_infer_ready: native_cap_opt.is_some() && creds.is_some(),
        hosted_model,
        hosted_layers,
        infer_requests_served: 0,
        infer_tokens_generated: 0,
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
                ws_shared.paused.store(paused, Ordering::Release);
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
                if let Ok(mut sched) = ws_shared.pool_schedule.lock() {
                    *sched = WorkerPoolScheduleConfig {
                        active_threads: supervisor.thread_plan.active_threads.max(1),
                        target_pin_cpus: supervisor.thread_plan.target_pin_cpus.clone(),
                        nice_increment: supervisor.thread_plan.nice_increment,
                        cpu_limit_pct: supervisor.thread_plan.cpu_limit_pct,
                    };
                }
                let new_pause_c =
                    user_temp.unwrap_or_else(|| thread_ctrl.profile.default_max_temp_c());
                ws_shared
                    .pause_temp_c_x10
                    .store((new_pause_c * 10.0).round() as u64, Ordering::Relaxed);
                snap.last_event = format!(
                    "Live-tuned to {} threads ({}% CPU limit, profile {})",
                    snap.active_threads, snap.cpu_limit_pct, snap.profile
                );
            }
        }

        let cycle_t0 = Instant::now();
        let verdict = supervisor.evaluate_cycle(paused);
        ws_shared.paused.store(paused, Ordering::Release);
        ws_shared.thermal_throttled.store(
            verdict.thermal_state != ThermalGuardState::ActiveCompute,
            Ordering::Release,
        );
        ws_shared
            .allow_compute
            .store(verdict.allow_compute, Ordering::Release);
        if let Ok(mut sched) = ws_shared.pool_schedule.lock() {
            sched.active_threads = verdict.active_threads.max(1);
            sched.cpu_limit_pct = verdict.cpu_limit_pct;
            sched.target_pin_cpus = supervisor.thread_plan.target_pin_cpus.clone();
            sched.nice_increment = supervisor.thread_plan.nice_increment;
        }
        snap.native_split_infer_ready =
            native_cap_opt.is_some() && creds.is_some() && verdict.allow_compute && !paused;
        snap.cpu_temp_c = verdict.thermal_reading.as_ref().map(|r| r.temp_celsius);
        snap.thermal_state = format!("{:?}", verdict.thermal_state);
        snap.rss_mb = mem_meter.current_mb();
        snap.ws_quorum_connected = ws_shared.ws_connected.load(Ordering::Acquire);
        snap.infer_requests_served = ws_shared.infer_requests_served.load(Ordering::Relaxed);
        snap.infer_tokens_generated = ws_shared.infer_tokens_generated.load(Ordering::Relaxed);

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
                _ => creds.is_some() && (cycle_idx.is_multiple_of(2)),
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
                                ws_shared
                                    .rtt_ms_x10
                                    .store((rtt * 10.0).round() as u64, Ordering::Relaxed);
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
                                    activation_steps_per_sec: (1000.0 / (pacing_ms.max(1) as f32))
                                        .max(0.18),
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
                            seed: derive_cycle_seed(
                                &node_peer_id,
                                &identity.fingerprint,
                                cycle_idx,
                                opts.fast_test_pacing_ms.is_some(),
                            ),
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
                                        ws_shared
                                            .rtt_ms_x10
                                            .store((rtt * 10.0).round() as u64, Ordering::Relaxed);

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

        if let Ok(mut ev_guard) = ws_shared.last_infer_event.lock() {
            if let Some(infer_ev) = ev_guard.take() {
                snap.last_event = infer_ev;
            }
        }
        snap.ws_quorum_connected = ws_shared.ws_connected.load(Ordering::Acquire);
        snap.infer_requests_served = ws_shared.infer_requests_served.load(Ordering::Relaxed);
        snap.infer_tokens_generated = ws_shared.infer_tokens_generated.load(Ordering::Relaxed);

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
                println!("\x1b[2J\x1b[H{}", render_tui_frame(&snap, no_color));
            }
        }

        if opts.max_iterations > 0 && (cycle_idx as usize) >= opts.max_iterations {
            break;
        }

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
            let prev_served = snap.infer_requests_served;
            let prev_toks = snap.infer_tokens_generated;
            snap.ws_quorum_connected = ws_shared.ws_connected.load(Ordering::Acquire);
            snap.infer_requests_served = ws_shared.infer_requests_served.load(Ordering::Relaxed);
            snap.infer_tokens_generated = ws_shared.infer_tokens_generated.load(Ordering::Relaxed);
            if snap.infer_requests_served != prev_served || snap.infer_tokens_generated != prev_toks
            {
                if let Ok(mut ev_guard) = ws_shared.last_infer_event.lock() {
                    if let Some(infer_ev) = ev_guard.take() {
                        snap.last_event = infer_ev;
                    }
                }
                snap.updated_unix_ms = now_unix_ms();
                let _ = snap.write_atomic(&paths.status_file);
            }
            let step = (remaining_ms - slept).min(50);
            std::thread::sleep(Duration::from_millis(step));
            slept += step;
        }
    }

    ws_shared.stop.store(true, Ordering::SeqCst);
    let _ = ws_handle.join();

    snap.running = false;
    snap.ws_quorum_connected = false;
    snap.infer_requests_served = ws_shared.infer_requests_served.load(Ordering::Relaxed);
    snap.infer_tokens_generated = ws_shared.infer_tokens_generated.load(Ordering::Relaxed);
    snap.updated_unix_ms = now_unix_ms();
    snap.uptime_secs = started_inst.elapsed().as_secs();
    let _ = snap.write_atomic(&paths.status_file);
    Ok(snap)
}
