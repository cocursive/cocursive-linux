// /crates/linux-compute-engine/src/policy_tournament.rs
#![forbid(unsafe_code)]

use crate::fwht_split::{
    cosine_similarity, estimate_packet_wire_bytes, generate_outlier_residual, DeterministicRng,
    FwhtErrorFeedbackCodec, QuantBits,
};
pub use crate::fwht_split::{DETERMINISTIC_SEED, IMMUTABLE_ANCHOR_MIN_COSINE};
use linux_crypto_trust::blake3_pure::blake3_hash;
use linux_hardware_guard::os_affinity::{
    apply_unprivileged_nice_hint, pin_current_thread_to_cores,
};
use linux_hardware_guard::topology::compute_duty_cycle_sleep_ms;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const MAX_VM_STEPS: usize = 150;
pub const NUM_VM_REGISTERS: usize = 16;
pub const MIN_NONTRIVIAL_VM_INSTRUCTIONS: usize = 4;
pub const PARETO_TRIAL_COUNT: usize = 8;
pub const PARETO_TPS_EPSILON: f32 = 1e-3;
pub const PARETO_COSINE_GAIN_MIN: f32 = 5e-4;
pub const PARETO_COSINE_TOLERANCE: f32 = 1e-4;
pub const MIN_TICK_MS: f32 = 80.0;
pub const MAX_TICK_MS: f32 = 450.0;
pub const MIN_IN_FLIGHT: usize = 2;
pub const MAX_IN_FLIGHT: usize = 6;
pub const MIN_LOOKAHEAD_NODES: usize = 2;
pub const MAX_LOOKAHEAD_NODES: usize = 28;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RegimeCell {
    #[serde(alias = "local_lan_fiber", alias = "LAN")]
    LocalLanFiber,
    #[serde(alias = "regional_cellular", alias = "REGIONAL")]
    RegionalCellular,
    #[default]
    #[serde(alias = "transcontinental_mobile", alias = "WAN_MOBILE")]
    TranscontinentalMobile,
    #[serde(alias = "constrained_upload", alias = "LOW_UPLOAD")]
    ConstrainedUpload,
}

impl RegimeCell {
    pub const ALL: [RegimeCell; 4] = [
        RegimeCell::LocalLanFiber,
        RegimeCell::RegionalCellular,
        RegimeCell::TranscontinentalMobile,
        RegimeCell::ConstrainedUpload,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RegimeCell::LocalLanFiber => "LocalLanFiber",
            RegimeCell::RegionalCellular => "RegionalCellular",
            RegimeCell::TranscontinentalMobile => "TranscontinentalMobile",
            RegimeCell::ConstrainedUpload => "ConstrainedUpload",
        }
    }

    pub fn as_index(self) -> usize {
        match self {
            RegimeCell::LocalLanFiber => 0,
            RegimeCell::RegionalCellular => 1,
            RegimeCell::TranscontinentalMobile => 2,
            RegimeCell::ConstrainedUpload => 3,
        }
    }

    pub fn canonical_inputs(self) -> PolicyInputs {
        match self {
            RegimeCell::LocalLanFiber => PolicyInputs {
                rtt_ms: 8.0,
                jitter_ms: 1.5,
                upload_mbps: 250.0,
                free_ram_mb: 2048.0,
                ema_accept_rate: 0.78,
            },
            RegimeCell::RegionalCellular => PolicyInputs {
                rtt_ms: 48.0,
                jitter_ms: 16.0,
                upload_mbps: 32.0,
                free_ram_mb: 768.0,
                ema_accept_rate: 0.75,
            },
            RegimeCell::TranscontinentalMobile => PolicyInputs {
                rtt_ms: 550.0,
                jitter_ms: 95.0,
                upload_mbps: 18.0,
                free_ram_mb: 512.0,
                ema_accept_rate: 0.72,
            },
            RegimeCell::ConstrainedUpload => PolicyInputs {
                rtt_ms: 210.0,
                jitter_ms: 45.0,
                upload_mbps: 8.5,
                free_ram_mb: 256.0,
                ema_accept_rate: 0.70,
            },
        }
    }

    pub fn boundary_profiles(self) -> [PolicyInputs; 3] {
        match self {
            RegimeCell::LocalLanFiber => [
                PolicyInputs { rtt_ms: 2.2, jitter_ms: 0.4, upload_mbps: 420.0, free_ram_mb: 4096.0, ema_accept_rate: 0.84 },
                PolicyInputs { rtt_ms: 14.2, jitter_ms: 5.8, upload_mbps: 24.0, free_ram_mb: 1024.0, ema_accept_rate: 0.72 },
                PolicyInputs { rtt_ms: 9.5, jitter_ms: 2.6, upload_mbps: 16.5, free_ram_mb: 1536.0, ema_accept_rate: 0.76 },
            ],
            RegimeCell::RegionalCellular => [
                PolicyInputs { rtt_ms: 18.5, jitter_ms: 4.2, upload_mbps: 72.0, free_ram_mb: 1024.0, ema_accept_rate: 0.81 },
                PolicyInputs { rtt_ms: 78.0, jitter_ms: 30.0, upload_mbps: 16.2, free_ram_mb: 512.0, ema_accept_rate: 0.69 },
                PolicyInputs { rtt_ms: 54.0, jitter_ms: 24.0, upload_mbps: 26.0, free_ram_mb: 768.0, ema_accept_rate: 0.74 },
            ],
            RegimeCell::TranscontinentalMobile => [
                PolicyInputs { rtt_ms: 118.0, jitter_ms: 19.0, upload_mbps: 40.0, free_ram_mb: 1024.0, ema_accept_rate: 0.79 },
                PolicyInputs { rtt_ms: 680.0, jitter_ms: 132.0, upload_mbps: 16.0, free_ram_mb: 512.0, ema_accept_rate: 0.68 },
                PolicyInputs { rtt_ms: 360.0, jitter_ms: 70.0, upload_mbps: 22.0, free_ram_mb: 512.0, ema_accept_rate: 0.74 },
            ],
            RegimeCell::ConstrainedUpload => [
                PolicyInputs { rtt_ms: 30.0, jitter_ms: 6.5, upload_mbps: 4.5, free_ram_mb: 512.0, ema_accept_rate: 0.77 },
                PolicyInputs { rtt_ms: 330.0, jitter_ms: 78.0, upload_mbps: 2.8, free_ram_mb: 256.0, ema_accept_rate: 0.66 },
                PolicyInputs { rtt_ms: 125.0, jitter_ms: 28.0, upload_mbps: 13.8, free_ram_mb: 512.0, ema_accept_rate: 0.74 },
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PolicyInputs {
    pub rtt_ms: f32,
    pub jitter_ms: f32,
    pub upload_mbps: f32,
    pub free_ram_mb: f32,
    pub ema_accept_rate: f32,
}

impl PolicyInputs {
    pub fn is_valid_live(&self) -> bool {
        self.rtt_ms.is_finite()
            && self.rtt_ms > 0.0
            && self.jitter_ms.is_finite()
            && self.jitter_ms >= 0.0
            && self.upload_mbps.is_finite()
            && self.upload_mbps > 0.0
            && self.free_ram_mb.is_finite()
            && self.free_ram_mb > 0.0
            && self.ema_accept_rate.is_finite()
            && self.ema_accept_rate > 0.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyOutputs {
    pub quant_bits: u8,
    pub error_beta: f32,
    pub tick_ms: f32,
    pub lookahead_nodes: usize,
    pub rollback_threshold: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum VmOp {
    LoadConst { dst: u8, val: f32 },
    Move { dst: u8, src: u8 },
    Add { dst: u8, a: u8, b: u8 },
    Sub { dst: u8, a: u8, b: u8 },
    Mul { dst: u8, a: u8, b: u8 },
    Div { dst: u8, a: u8, b: u8 },
    Min { dst: u8, a: u8, b: u8 },
    Max { dst: u8, a: u8, b: u8 },
    Clamp { dst: u8, src: u8, lo: f32, hi: f32 },
    Sqrt { dst: u8, src: u8 },
    Abs { dst: u8, src: u8 },
    SelectGt {
        dst: u8,
        lhs: u8,
        rhs: u8,
        if_true: u8,
        if_false: u8,
    },
    RepeatBlock { span: u8, count: u8 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PolicyProgram {
    pub policy_id: String,
    pub generation: u32,
    pub author: String,
    pub instructions: Vec<VmOp>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AnchorRejectReason {
    EmptyProgram,
    InvalidRegister { reg: u8 },
    FuelExhausted { executed_steps: usize, limit: usize },
    NonFiniteOutput { step: usize },
    CosineBelowAnchor { measured: f32, minimum: f32 },
    DidNotBeatElite {
        candidate_tps: f32,
        current_elite_tps: f32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub cell: RegimeCell,
    pub outputs: PolicyOutputs,
    pub vm_steps: usize,
    pub anchor_cosine: f32,
    pub effective_tokens_per_sec: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FailedHypothesis {
    pub policy_id: String,
    #[serde(alias = "regime", alias = "weakest_regime")]
    pub target_cell: RegimeCell,
    pub reason: AnchorRejectReason,
    pub measured_cosine: Option<f32>,
    pub measured_tps: Option<f32>,
    #[serde(default)]
    pub vm_steps: usize,
    #[serde(default)]
    pub bytecode_fingerprint: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellEliteEntry {
    #[serde(alias = "regime")]
    pub cell: RegimeCell,
    pub telemetry: PolicyInputs,
    pub program: PolicyProgram,
    pub active_outputs: PolicyOutputs,
    pub anchor_cosine: f32,
    pub effective_tokens_per_sec: f32,
    pub vm_steps: usize,
    #[serde(default)]
    pub promotions_count: u32,
    #[serde(default)]
    pub samples_ingested: u64,
    #[serde(default)]
    pub forge_evaluations: u64,
    #[serde(default)]
    pub telemetry_window: Vec<PolicyInputs>,
}

#[inline]
fn canonical_f32_bits(val: f32) -> u32 {
    if val == 0.0 {
        0.0f32.to_bits()
    } else if val.is_nan() {
        0x7FC0_0000
    } else {
        val.to_bits()
    }
}

pub fn bytecode_fingerprint_u64(instructions: &[VmOp]) -> u64 {
    let mut buf = Vec::with_capacity(20 + instructions.len() * 10);
    buf.extend_from_slice(b"cocursive-vm-fp-v1|");
    buf.extend_from_slice(&(instructions.len() as u32).to_le_bytes());
    for op in instructions {
        match *op {
            VmOp::LoadConst { dst, val } => {
                buf.push(0x01);
                buf.push(dst);
                buf.extend_from_slice(&canonical_f32_bits(val).to_le_bytes());
            }
            VmOp::Move { dst, src } => {
                buf.push(0x02);
                buf.push(dst);
                buf.push(src);
            }
            VmOp::Add { dst, a, b } => {
                let (r0, r1) = if a <= b { (a, b) } else { (b, a) };
                buf.extend_from_slice(&[0x03, dst, r0, r1]);
            }
            VmOp::Sub { dst, a, b } => buf.extend_from_slice(&[0x04, dst, a, b]),
            VmOp::Mul { dst, a, b } => {
                let (r0, r1) = if a <= b { (a, b) } else { (b, a) };
                buf.extend_from_slice(&[0x05, dst, r0, r1]);
            }
            VmOp::Div { dst, a, b } => buf.extend_from_slice(&[0x06, dst, a, b]),
            VmOp::Min { dst, a, b } => {
                let (r0, r1) = if a <= b { (a, b) } else { (b, a) };
                buf.extend_from_slice(&[0x07, dst, r0, r1]);
            }
            VmOp::Max { dst, a, b } => {
                let (r0, r1) = if a <= b { (a, b) } else { (b, a) };
                buf.extend_from_slice(&[0x08, dst, r0, r1]);
            }
            VmOp::Clamp { dst, src, lo, hi } => {
                buf.extend_from_slice(&[0x09, dst, src]);
                buf.extend_from_slice(&canonical_f32_bits(lo).to_le_bytes());
                buf.extend_from_slice(&canonical_f32_bits(hi).to_le_bytes());
            }
            VmOp::Sqrt { dst, src } => buf.extend_from_slice(&[0x0A, dst, src]),
            VmOp::Abs { dst, src } => buf.extend_from_slice(&[0x0B, dst, src]),
            VmOp::SelectGt { dst, lhs, rhs, if_true, if_false } => {
                buf.extend_from_slice(&[0x0C, dst, lhs, rhs, if_true, if_false]);
            }
            VmOp::RepeatBlock { span, count } => buf.extend_from_slice(&[0x0D, span, count]),
        }
    }
    let digest = blake3_hash(&buf);
    let mut b = [0u8; 8];
    b.copy_from_slice(&digest[..8]);
    let fp = u64::from_le_bytes(b);
    if fp == 0 { 1 } else { fp }
}

fn op_dst_and_reads(op: &VmOp) -> (Option<u8>, [Option<u8>; 4]) {
    match *op {
        VmOp::LoadConst { dst, .. } => (Some(dst), [None, None, None, None]),
        VmOp::Move { dst, src }
        | VmOp::Clamp { dst, src, .. }
        | VmOp::Sqrt { dst, src }
        | VmOp::Abs { dst, src } => (Some(dst), [Some(src), None, None, None]),
        VmOp::Add { dst, a, b }
        | VmOp::Sub { dst, a, b }
        | VmOp::Mul { dst, a, b }
        | VmOp::Div { dst, a, b }
        | VmOp::Min { dst, a, b }
        | VmOp::Max { dst, a, b } => (Some(dst), [Some(a), Some(b), None, None]),
        VmOp::SelectGt { dst, lhs, rhs, if_true, if_false } => {
            (Some(dst), [Some(lhs), Some(rhs), Some(if_true), Some(if_false)])
        }
        VmOp::RepeatBlock { .. } => (None, [None, None, None, None]),
    }
}

fn unroll_repeat_blocks_bounded(instructions: &[VmOp]) -> Option<Vec<VmOp>> {
    let len = instructions.len();
    let mut out = Vec::with_capacity(len.min(MAX_VM_STEPS));
    let mut steps = 0usize;
    let mut pc = 0usize;
    let mut loop_stack: Vec<(usize, usize, u8)> = Vec::new();

    while pc < len {
        steps += 1;
        if steps > MAX_VM_STEPS {
            return None;
        }
        match instructions[pc] {
            VmOp::RepeatBlock { span, count } => {
                if span > 0 && count > 0 {
                    let start = pc + 1;
                    let end = (start + (span as usize)).min(len);
                    if start < end {
                        loop_stack.push((start, end, count));
                    }
                }
            }
            ref op => out.push(op.clone()),
        }
        pc += 1;
        while let Some(&(start, end, rem)) = loop_stack.last() {
            if pc == end {
                loop_stack.pop();
                if rem > 1 {
                    loop_stack.push((start, end, rem - 1));
                    pc = start;
                    break;
                } else if rem == 1 {
                    pc = start;
                    break;
                }
            } else {
                break;
            }
        }
    }
    Some(out)
}

pub fn prune_dead_vm_instructions(instructions: &[VmOp]) -> Vec<VmOp> {
    if instructions.is_empty() {
        return Vec::new();
    }
    let linear_cow: std::borrow::Cow<'_, [VmOp]> = if instructions
        .iter()
        .any(|op| matches!(op, VmOp::RepeatBlock { .. }))
    {
        match unroll_repeat_blocks_bounded(instructions) {
            Some(unrolled) => std::borrow::Cow::Owned(unrolled),
            None => return Vec::new(),
        }
    } else {
        std::borrow::Cow::Borrowed(instructions)
    };

    let mut live_mask: u16 = (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14);
    let mut kept_rev = Vec::with_capacity(linear_cow.len());
    for op in linear_cow.iter().rev() {
        let (dst_opt, reads) = op_dst_and_reads(op);
        if let Some(dst) = dst_opt {
            if (dst as usize) >= NUM_VM_REGISTERS || (live_mask & (1u16 << dst)) == 0 {
                continue;
            }
            live_mask &= !(1u16 << dst);
        }
        kept_rev.push(op.clone());
        for src in reads.into_iter().flatten() {
            if (src as usize) < NUM_VM_REGISTERS {
                live_mask |= 1u16 << src;
            }
        }
    }
    kept_rev.reverse();
    kept_rev
}

pub fn program_has_live_telemetry_adaptation(program: &PolicyProgram) -> bool {
    let pruned = prune_dead_vm_instructions(&program.instructions);
    if pruned.len() < MIN_NONTRIVIAL_VM_INSTRUCTIONS || pruned.len() > MAX_VM_STEPS {
        return false;
    }
    let mut tainted: u16 = 0b0001_1111;
    for op in &pruned {
        let (dst_opt, reads) = op_dst_and_reads(op);
        if let Some(dst) = dst_opt {
            if (dst as usize) < NUM_VM_REGISTERS {
                let any_tainted = reads
                    .into_iter()
                    .flatten()
                    .any(|s| (s as usize) < NUM_VM_REGISTERS && (tainted & (1u16 << s)) != 0);
                if any_tainted {
                    tainted |= 1u16 << dst;
                } else if !matches!(op, VmOp::RepeatBlock { .. }) {
                    tainted &= !(1u16 << dst);
                }
            }
        }
    }
    let out_mask: u16 = (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13) | (1 << 14);
    if (tainted & out_mask) == 0 {
        return false;
    }

    const PROBES: [PolicyInputs; 5] = [
        PolicyInputs { rtt_ms: 6.0, jitter_ms: 1.0, upload_mbps: 240.0, free_ram_mb: 2048.0, ema_accept_rate: 0.86 },
        PolicyInputs { rtt_ms: 42.0, jitter_ms: 14.0, upload_mbps: 34.0, free_ram_mb: 768.0, ema_accept_rate: 0.76 },
        PolicyInputs { rtt_ms: 220.0, jitter_ms: 52.0, upload_mbps: 19.0, free_ram_mb: 512.0, ema_accept_rate: 0.71 },
        PolicyInputs { rtt_ms: 580.0, jitter_ms: 125.0, upload_mbps: 16.0, free_ram_mb: 384.0, ema_accept_rate: 0.66 },
        PolicyInputs { rtt_ms: 310.0, jitter_ms: 75.0, upload_mbps: 3.5, free_ram_mb: 256.0, ema_accept_rate: 0.68 },
    ];
    let Ok((first, _)) = program.evaluate(&PROBES[0]) else {
        return false;
    };
    for p in &PROBES[1..] {
        let Ok((out, _)) = program.evaluate(p) else {
            return false;
        };
        if out.quant_bits != first.quant_bits
            || (out.error_beta - first.error_beta).abs() > 1e-4
            || (out.tick_ms - first.tick_ms).abs() > 0.25
            || out.lookahead_nodes != first.lookahead_nodes
            || (out.rollback_threshold - first.rollback_threshold).abs() > 1e-4
        {
            return true;
        }
    }
    false
}

#[inline]
fn check_reg(r: u8) -> Result<(), AnchorRejectReason> {
    if (r as usize) < NUM_VM_REGISTERS {
        Ok(())
    } else {
        Err(AnchorRejectReason::InvalidRegister { reg: r })
    }
}

#[inline]
fn check_reg3(a: u8, b: u8, c: u8) -> Result<(), AnchorRejectReason> {
    check_reg(a)?;
    check_reg(b)?;
    check_reg(c)
}

impl PolicyProgram {
    pub fn bytecode_fingerprint(&self) -> u64 {
        bytecode_fingerprint_u64(&self.instructions)
    }

    pub fn baseline_g0() -> Self {
        Self {
            policy_id: "chrono-g0-baseline".to_string(),
            generation: 0,
            author: "seed-g0".to_string(),
            instructions: vec![
                VmOp::LoadConst { dst: 10, val: 6.0 },
                VmOp::LoadConst { dst: 11, val: 0.60 },
                VmOp::LoadConst { dst: 5, val: 0.45 },
                VmOp::Mul { dst: 6, a: 0, b: 5 },
                VmOp::LoadConst { dst: 5, val: 0.50 },
                VmOp::Mul { dst: 7, a: 1, b: 5 },
                VmOp::Add { dst: 8, a: 6, b: 7 },
                VmOp::Clamp { dst: 12, src: 8, lo: 95.0, hi: 340.0 },
                VmOp::LoadConst { dst: 13, val: 4.0 },
                VmOp::LoadConst { dst: 14, val: 0.985 },
            ],
        }
    }

    pub fn evaluate(&self, inputs: &PolicyInputs) -> Result<(PolicyOutputs, usize), AnchorRejectReason> {
        if self.instructions.is_empty() {
            return Err(AnchorRejectReason::EmptyProgram);
        }
        for v in [
            inputs.rtt_ms,
            inputs.jitter_ms,
            inputs.upload_mbps,
            inputs.free_ram_mb,
            inputs.ema_accept_rate,
        ] {
            if !v.is_finite() {
                return Err(AnchorRejectReason::NonFiniteOutput { step: 0 });
            }
        }
        let mut regs = [0.0f32; NUM_VM_REGISTERS];
        regs[0] = inputs.rtt_ms;
        regs[1] = inputs.jitter_ms;
        regs[2] = inputs.upload_mbps;
        regs[3] = inputs.free_ram_mb;
        regs[4] = inputs.ema_accept_rate;

        let mut steps = 0usize;
        let len = self.instructions.len();
        let mut pc = 0usize;
        let mut loop_stack: Vec<(usize, usize, u8)> = Vec::new();

        while pc < len {
            steps += 1;
            if steps > MAX_VM_STEPS {
                return Err(AnchorRejectReason::FuelExhausted {
                    executed_steps: steps,
                    limit: MAX_VM_STEPS,
                });
            }
            match self.instructions[pc] {
                VmOp::LoadConst { dst, val } => {
                    check_reg(dst)?;
                    if !val.is_finite() {
                        return Err(AnchorRejectReason::NonFiniteOutput { step: steps });
                    }
                    regs[dst as usize] = val;
                }
                VmOp::Move { dst, src } => {
                    check_reg(dst)?;
                    check_reg(src)?;
                    regs[dst as usize] = regs[src as usize];
                }
                VmOp::Add { dst, a, b }
                | VmOp::Sub { dst, a, b }
                | VmOp::Mul { dst, a, b }
                | VmOp::Div { dst, a, b }
                | VmOp::Min { dst, a, b }
                | VmOp::Max { dst, a, b } => {
                    check_reg3(dst, a, b)?;
                    let (lhs, rhs) = (regs[a as usize], regs[b as usize]);
                    let v = match self.instructions[pc] {
                        VmOp::Add { .. } => lhs + rhs,
                        VmOp::Sub { .. } => lhs - rhs,
                        VmOp::Mul { .. } => lhs * rhs,
                        VmOp::Div { .. } => lhs / rhs,
                        VmOp::Min { .. } => if lhs < rhs { lhs } else { rhs },
                        _ => if lhs > rhs { lhs } else { rhs },
                    };
                    if !v.is_finite() {
                        return Err(AnchorRejectReason::NonFiniteOutput { step: steps });
                    }
                    regs[dst as usize] = v;
                }
                VmOp::Clamp { dst, src, lo, hi } => {
                    check_reg(dst)?;
                    check_reg(src)?;
                    if !lo.is_finite() || !hi.is_finite() || lo > hi {
                        return Err(AnchorRejectReason::NonFiniteOutput { step: steps });
                    }
                    regs[dst as usize] = regs[src as usize].clamp(lo, hi);
                }
                VmOp::Sqrt { dst, src } => {
                    check_reg(dst)?;
                    check_reg(src)?;
                    let v = regs[src as usize].sqrt();
                    if !v.is_finite() {
                        return Err(AnchorRejectReason::NonFiniteOutput { step: steps });
                    }
                    regs[dst as usize] = v;
                }
                VmOp::Abs { dst, src } => {
                    check_reg(dst)?;
                    check_reg(src)?;
                    regs[dst as usize] = regs[src as usize].abs();
                }
                VmOp::SelectGt { dst, lhs, rhs, if_true, if_false } => {
                    check_reg3(dst, lhs, rhs)?;
                    check_reg(if_true)?;
                    check_reg(if_false)?;
                    regs[dst as usize] = if regs[lhs as usize] > regs[rhs as usize] {
                        regs[if_true as usize]
                    } else {
                        regs[if_false as usize]
                    };
                }
                VmOp::RepeatBlock { span, count } => {
                    if span > 0 && count > 0 {
                        let start = pc + 1;
                        let end = (start + (span as usize)).min(len);
                        if start < end {
                            loop_stack.push((start, end, count));
                        }
                    }
                }
            }
            pc += 1;
            while let Some(&(start, end, rem)) = loop_stack.last() {
                if pc == end {
                    loop_stack.pop();
                    if rem > 1 {
                        loop_stack.push((start, end, rem - 1));
                        pc = start;
                        break;
                    } else if rem == 1 {
                        pc = start;
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        for &reg_val in &regs[10..=14] {
            if !reg_val.is_finite() {
                return Err(AnchorRejectReason::NonFiniteOutput { step: steps });
            }
        }
        Ok((
            PolicyOutputs {
                quant_bits: QuantBits::snap_from_f32(regs[10]).as_u8(),
                error_beta: regs[11].clamp(0.0, 0.98),
                tick_ms: regs[12].clamp(MIN_TICK_MS, MAX_TICK_MS),
                lookahead_nodes: (regs[13].round() as isize)
                    .clamp(MIN_LOOKAHEAD_NODES as isize, MAX_LOOKAHEAD_NODES as isize)
                    as usize,
                rollback_threshold: regs[14].clamp(0.90, 0.999),
            },
            steps,
        ))
    }
}

// ============================================================================
// EXACT SERVER-PARITY 8-TRIAL ANCHOR GUARD & SEQUOIA METRONOME EVALUATOR
// ============================================================================

fn compute_metronome(rtt_ms: f32, jitter_ms: f32, upload_mbps: f32, tick_override: f32) -> (f32, f32, usize) {
    let target_cover_ms = (1.24 * rtt_ms.max(1.0) + 1.50 * jitter_ms.max(0.0)).max(MIN_TICK_MS);
    let min_bdp_tick = target_cover_ms / (MAX_IN_FLIGHT as f32);
    let global_tick_ms = tick_override.max(min_bdp_tick).clamp(MIN_TICK_MS, MAX_TICK_MS);
    let raw_window = (target_cover_ms / global_tick_ms).ceil() as usize;
    let in_flight = raw_window.clamp(MIN_IN_FLIGHT, MAX_IN_FLIGHT);
    let deadline_window_ms = global_tick_ms * (in_flight as f32);
    let bytes_per_sec = upload_mbps.max(0.25) * 125_000.0 * 0.90;
    let upload_budget = ((bytes_per_sec * (global_tick_ms / 1000.0)) as usize).max(256);
    (global_tick_ms, deadline_window_ms, upload_budget)
}

fn sequoia_tree_wire_and_expected_tokens(
    desired_lookahead: usize,
    bytes_per_node: usize,
    upload_budget: usize,
    base_accept_rate: f32,
    fidelity_cosine: f32,
) -> (usize, usize, f32) {
    let target = desired_lookahead.clamp(MIN_LOOKAHEAD_NODES, MAX_LOOKAHEAD_NODES);
    let node_cost = bytes_per_node.max(16) + 12;
    let usable = upload_budget.saturating_sub(16);
    let fit_count = (usable / node_cost).clamp(MIN_LOOKAHEAD_NODES, target);

    let alpha = base_accept_rate.clamp(0.05, 0.99);
    let rank_priors = [alpha, (1.0 - alpha) * 0.62, (1.0 - alpha) * 0.23];
    let mut node_parents: Vec<Option<usize>> = Vec::with_capacity(fit_count);
    let mut node_priors: Vec<f32> = Vec::with_capacity(fit_count);
    let mut node_reach: Vec<f32> = Vec::with_capacity(fit_count);

    let mut frontier: Vec<(Option<usize>, usize)> = vec![(None, 0)];
    let mut slot_unclaimed: Vec<f32> = vec![1.0];

    while node_parents.len() < fit_count && !frontier.is_empty() {
        let mut best_f = 0usize;
        let mut best_m = -1.0f32;
        for (fi, &(p_opt, rank)) in frontier.iter().enumerate() {
            let p_parent = p_opt.map_or(1.0, |p| node_reach[p]);
            let slot = p_opt.map_or(0, |p| p + 1);
            let m = p_parent * slot_unclaimed[slot] * rank_priors[rank];
            if m > best_m {
                best_m = m;
                best_f = fi;
            }
        }
        let (p_opt, rank) = frontier.remove(best_f);
        let slot = p_opt.map_or(0, |p| p + 1);
        let p_parent = p_opt.map_or(1.0, |p| node_reach[p]);
        let b_prob = rank_priors[rank];
        let reach = p_parent * slot_unclaimed[slot] * b_prob;
        slot_unclaimed[slot] *= (1.0 - b_prob).clamp(0.0, 1.0);

        let idx = node_parents.len();
        node_parents.push(p_opt);
        node_priors.push(b_prob);
        node_reach.push(reach);
        slot_unclaimed.push(1.0);

        frontier.push((Some(idx), 0));
        if rank + 1 < rank_priors.len() {
            frontier.push((p_opt, rank + 1));
        }
    }

    let total_wire = 16 + fit_count * node_cost;
    let quality = (1.0 - 3.8 * (1.0 - fidelity_cosine).max(0.0)).clamp(0.0, 1.0);
    let mut eval_reach = vec![0.0f32; node_parents.len()];
    let mut eval_unclaimed = vec![1.0f32; node_parents.len() + 1];
    let mut expected_extra = 0.0f32;

    for i in 0..node_parents.len() {
        let p_node = (node_priors[i] * quality).clamp(0.0, 0.98);
        let slot = node_parents[i].map_or(0, |p| p + 1);
        let p_parent = node_parents[i].map_or(1.0, |p| eval_reach[p]);
        let pr = p_parent * eval_unclaimed[slot] * p_node;
        eval_unclaimed[slot] *= 1.0 - p_node;
        eval_reach[i] = pr;
        expected_extra += pr;
    }

    (fit_count, total_wire, 1.0 + expected_extra)
}

pub fn evaluate_anchor_guard_with_seed(
    program: &PolicyProgram,
    cell: RegimeCell,
    telemetry: &PolicyInputs,
    sim_seed: u64,
) -> Result<CandidateEvaluation, AnchorRejectReason> {
    let (outputs, vm_steps) = program.evaluate(telemetry)?;
    let bits = QuantBits::from_u8(outputs.quant_bits).unwrap_or(QuantBits::Bits4);
    let dim = 256usize;
    let hops = 4usize;
    let seq_steps = 8usize;
    let mut rng = DeterministicRng::new(if sim_seed == 0 {
        DETERMINISTIC_SEED
    } else {
        sim_seed
    });

    let mut codecs: Vec<FwhtErrorFeedbackCodec> = (0..hops)
        .map(|_| FwhtErrorFeedbackCodec::new(dim, outputs.error_beta))
        .collect();
    let anchors: Vec<Vec<f32>> = (0..hops)
        .map(|_| generate_outlier_residual(&mut rng, dim, 0.01, 25.0))
        .collect();

    let mut cos_sum = 0.0f32;
    for _ in 0..seq_steps {
        let mut h_true = generate_outlier_residual(&mut rng, dim, 0.0, 1.0);
        let mut h_hat = h_true.clone();
        for hop in 0..hops {
            let drift = generate_outlier_residual(&mut rng, dim, 0.01, 25.0);
            let mut delta = vec![0.0f32; dim];
            for i in 0..dim {
                delta[i] = 0.62 * anchors[hop][i] + 0.38 * drift[i];
                h_true[i] += delta[i];
            }
            let (pkt, _) = codecs[hop].encode_residual(&delta, bits);
            let dec = FwhtErrorFeedbackCodec::decode_residual(&pkt);
            for i in 0..dim {
                h_hat[i] += dec[i];
            }
        }
        cos_sum += cosine_similarity(&h_true, &h_hat);
    }
    let anchor_cosine = cos_sum / (seq_steps as f32);
    if !anchor_cosine.is_finite() {
        return Err(AnchorRejectReason::NonFiniteOutput { step: vm_steps });
    }
    if anchor_cosine < IMMUTABLE_ANCHOR_MIN_COSINE {
        return Err(AnchorRejectReason::CosineBelowAnchor {
            measured: anchor_cosine,
            minimum: IMMUTABLE_ANCHOR_MIN_COSINE,
        });
    }

    let (global_tick_ms, deadline_window_ms, upload_budget) = compute_metronome(
        telemetry.rtt_ms,
        telemetry.jitter_ms,
        telemetry.upload_mbps,
        outputs.tick_ms,
    );
    let bytes_per_node = 3 * estimate_packet_wire_bytes(1536, bits);
    let (node_count, total_wire_bytes, expected_toks) = sequoia_tree_wire_and_expected_tokens(
        outputs.lookahead_nodes,
        bytes_per_node,
        upload_budget,
        telemetry.ema_accept_rate,
        anchor_cosine,
    );

    let wire_tx_ms =
        ((total_wire_bytes as f32) * 8.0) / (telemetry.upload_mbps.max(0.25) * 1_000.0);
    let stage_compute_ms = 36.0 * (1.0 + 0.045 * (node_count as f32));
    let intra_cluster_rtt_ms = telemetry.rtt_ms.min(116.0);

    let mut sim_ticks_ms = 0.0f32;
    let mut sim_tokens = 0.0f32;

    for _ in 0..32 {
        let jitter_draw = rng.next_gaussian_f32().abs() * telemetry.jitter_ms;
        let roundtrip_arrival_ms =
            telemetry.rtt_ms + intra_cluster_rtt_ms + jitter_draw + wire_tx_ms + stage_compute_ms;
        let tick_step_ms = global_tick_ms.max(wire_tx_ms).max(stage_compute_ms);

        if roundtrip_arrival_ms <= deadline_window_ms {
            sim_ticks_ms += tick_step_ms;
            sim_tokens += expected_toks;
        } else {
            let over_ratio =
                (roundtrip_arrival_ms - deadline_window_ms) / telemetry.rtt_ms.max(20.0);
            let pred_cos = (anchor_cosine - 0.012 * (1.0 + over_ratio)
                + 0.004 * rng.next_signed_f32())
            .clamp(0.0, 1.0);
            if pred_cos >= outputs.rollback_threshold {
                let lax_penalty = (0.975 - outputs.rollback_threshold).max(0.0) * 3.2;
                let quality_factor = (1.0 - lax_penalty).clamp(0.35, 1.0);
                sim_ticks_ms += tick_step_ms;
                sim_tokens += expected_toks * quality_factor;
            } else {
                sim_ticks_ms += tick_step_ms + 0.55 * telemetry.rtt_ms + wire_tx_ms;
                sim_tokens += 1.0;
            }
        }
    }

    let effective_tokens_per_sec = (sim_tokens * 1000.0) / sim_ticks_ms.max(1.0);
    Ok(CandidateEvaluation {
        cell,
        outputs,
        vm_steps,
        anchor_cosine,
        effective_tokens_per_sec,
    })
}

pub fn build_cell_trial_suite(
    cell: RegimeCell,
    rep_telemetry: &PolicyInputs,
    window: &[PolicyInputs],
) -> [(PolicyInputs, u64); PARETO_TRIAL_COUNT] {
    let rep = if rep_telemetry.is_valid_live() {
        *rep_telemetry
    } else {
        cell.canonical_inputs()
    };
    let base_seed = DETERMINISTIC_SEED ^ (cell as u64).wrapping_mul(0x9E37);
    let boundaries = cell.boundary_profiles();

    let mut trials = [(rep, base_seed); PARETO_TRIAL_COUNT];
    let pert_scales: [(f32, f32, f32, f32); 4] = [
        (0.84, 0.80, 1.16, 0.02),
        (1.18, 1.24, 0.86, -0.02),
        (0.92, 1.30, 0.94, -0.01),
        (1.10, 0.76, 1.08, 0.02),
    ];

    for (slot, &(sr, sj, su, da)) in pert_scales.iter().enumerate() {
        let trial_idx = slot + 1;
        let seed_m = base_seed
            ^ ((trial_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ 0x517C_C1B7_2722_0A95;
        let inp = if window.len() > slot + 1 {
            let win_idx = ((slot + 1) * (window.len() - 1)) / 4;
            let cand = window[win_idx];
            if cand.is_valid_live() { cand } else { rep }
        } else {
            PolicyInputs {
                rtt_ms: (rep.rtt_ms * sr).max(0.5),
                jitter_ms: (rep.jitter_ms * sj).max(0.1),
                upload_mbps: (rep.upload_mbps * su).max(0.25),
                free_ram_mb: rep.free_ram_mb.max(64.0),
                ema_accept_rate: (rep.ema_accept_rate + da).clamp(0.10, 0.98),
            }
        };
        trials[trial_idx] = (inp, if seed_m == 0 { DETERMINISTIC_SEED } else { seed_m });
    }

    for (b_idx, boundary) in boundaries.into_iter().enumerate() {
        let trial_idx = 5 + b_idx;
        let seed_m = base_seed
            ^ ((trial_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ 0x94D0_49BB_1331_11EB;
        trials[trial_idx] = (
            boundary,
            if seed_m == 0 { DETERMINISTIC_SEED } else { seed_m },
        );
    }
    trials
}

/// Evaluates all 8 paired server trials (`build_cell_trial_suite`), returning mean TPS and mean cosine.
pub fn evaluate_full_8trial_suite(
    program: &PolicyProgram,
    cell: RegimeCell,
    rep_telemetry: &PolicyInputs,
    window: &[PolicyInputs],
) -> Result<CandidateEvaluation, AnchorRejectReason> {
    let trials = build_cell_trial_suite(cell, rep_telemetry, window);
    let mut sum_tps = 0.0f32;
    let mut sum_cos = 0.0f32;
    let mut max_steps = 0usize;
    let mut rep_outputs = None;

    for (idx, &(ref inp, seed)) in trials.iter().enumerate() {
        let ev = evaluate_anchor_guard_with_seed(program, cell, inp, seed)?;
        if idx == 0 {
            rep_outputs = Some(ev.outputs);
        }
        sum_tps += ev.effective_tokens_per_sec;
        sum_cos += ev.anchor_cosine;
        if ev.vm_steps > max_steps {
            max_steps = ev.vm_steps;
        }
    }

    let inv = 1.0 / (PARETO_TRIAL_COUNT as f32);
    Ok(CandidateEvaluation {
        cell,
        outputs: rep_outputs.expect("8 non-empty trials"),
        vm_steps: max_steps,
        anchor_cosine: sum_cos * inv,
        effective_tokens_per_sec: sum_tps * inv,
    })
}

// ============================================================================
// MULTI-THREADED ISLAND-MODEL COMPOSITIONAL AST POLICY TOURNAMENT ENGINE
// ============================================================================

/// Computes the exact server-parity dead-code-invariant + 8-trial behavioral fingerprint (`u64`)
/// used by `aethermesh-core` for anti-farming deduplication across all 4 MAP-Elites cells.
pub fn dce_behavioral_fingerprint_u64(program: &PolicyProgram, cell: RegimeCell) -> Option<u64> {
    let pruned = prune_dead_vm_instructions(&program.instructions);
    if pruned.is_empty() || pruned.len() > MAX_VM_STEPS {
        return None;
    }
    let code_fp = bytecode_fingerprint_u64(&pruned);
    let canonical = cell.canonical_inputs();
    let suite = build_cell_trial_suite(cell, &canonical, &[canonical]);
    let mut buf = Vec::with_capacity(24 + PARETO_TRIAL_COUNT * 16);
    buf.extend_from_slice(b"cocursive-pouc-beh-v1|");
    buf.push(cell.as_index() as u8);
    buf.extend_from_slice(&code_fp.to_le_bytes());
    for (inp, _) in &suite {
        let (out, _) = program.evaluate(inp).ok()?;
        buf.push(out.quant_bits);
        buf.extend_from_slice(&((out.error_beta * 10_000.0).round() as i32).to_le_bytes());
        buf.extend_from_slice(&((out.tick_ms * 100.0).round() as i32).to_le_bytes());
        buf.extend_from_slice(&(out.lookahead_nodes as u16).to_le_bytes());
        buf.extend_from_slice(&((out.rollback_threshold * 10_000.0).round() as i32).to_le_bytes());
    }
    let digest = blake3_hash(&buf);
    let mut out_bytes = [0u8; 8];
    out_bytes.copy_from_slice(&digest[..8]);
    let fp = u64::from_le_bytes(out_bytes);
    Some(if fp == 0 { 1 } else { fp })
}

/// Exact 3-tier server-parity Pareto dominance comparison (`tok/s` -> `anchor_cosine` -> `vm_steps` parsimony).
pub fn beats_eval_pareto(
    cand: &CandidateEvaluation,
    inc_tps: f32,
    inc_cos: f32,
    inc_steps: usize,
) -> bool {
    let tps_diff = cand.effective_tokens_per_sec - inc_tps;
    if tps_diff > PARETO_TPS_EPSILON {
        return true;
    }
    if tps_diff.abs() <= PARETO_TPS_EPSILON {
        let cos_diff = cand.anchor_cosine - inc_cos;
        if cos_diff > PARETO_COSINE_GAIN_MIN {
            return true;
        }
        if cos_diff >= -PARETO_COSINE_TOLERANCE && cand.vm_steps < inc_steps {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug)]
pub struct TournamentConfig {
    pub num_threads: usize,
    pub proposals_per_thread: usize,
    pub cpu_limit_pct: u8,
    pub nice_increment: i32,
    pub time_budget_ms: Option<u64>,
    pub pin_cpus: Vec<usize>,
    pub tabu_behavioral_fps: Vec<u64>,
    pub node_author: String,
    pub seed: u64,
}

impl Default for TournamentConfig {
    fn default() -> Self {
        Self {
            num_threads: 4,
            proposals_per_thread: 16,
            cpu_limit_pct: 100,
            nice_increment: 0,
            time_budget_ms: None,
            pin_cpus: Vec::new(),
            tabu_behavioral_fps: Vec::new(),
            node_author: "lnx-worker".to_string(),
            seed: DETERMINISTIC_SEED,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TournamentOutcome {
    pub winner: PolicyProgram,
    pub evaluation: CandidateEvaluation,
    pub beats_incumbent: bool,
    pub total_candidates_evaluated: usize,
    pub valid_anchor_survivors: usize,
    pub threads_used: usize,
    #[serde(default)]
    pub generations_completed: usize,
    #[serde(default)]
    pub behavioral_fp_hex: String,
    pub elapsed_ms: f64,
    pub evals_per_sec: f64,
}

fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

/// Synthesizes a compositional register-DAG program assembling independent sub-trees for
/// `r10..r14` from all 13 VM opcodes (`LoadConst`, `Move`, `Add`, `Sub`, `Mul`, `Div`, `Min`,
/// `Max`, `Clamp`, `Sqrt`, `Abs`, `SelectGt`, and bounded `RepeatBlock`).
fn synthesize_compositional_ast(rng: &mut DeterministicRng) -> Vec<VmOp> {
    let mut ops = Vec::with_capacity(48);

    // 1. Sub-tree for `r10` (`quant_bits`) & `r11` (`error_beta`)
    match rng.next_range_usize(0, 3) {
        0 => {
            // Sqrt(upload_mbps) vs bandwidth knee + jitter-modulated error_beta
            let knee = round4(2.4 + 4.8 * rng.next_f32());
            let hi_q = [4.0f32, 6.0, 8.0][rng.next_range_usize(0, 3)];
            let beta_base = round4(0.14 + 0.24 * rng.next_f32());
            let beta_gain = round4(0.05 + 0.16 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::Clamp { dst: 5, src: 2, lo: 0.25, hi: 1000.0 },
                VmOp::Sqrt { dst: 5, src: 5 },
                VmOp::LoadConst { dst: 6, val: knee },
                VmOp::LoadConst { dst: 7, val: hi_q },
                VmOp::LoadConst { dst: 8, val: 4.0 },
                VmOp::SelectGt { dst: 10, lhs: 5, rhs: 6, if_true: 7, if_false: 8 },
                VmOp::LoadConst { dst: 5, val: 0.75 },
                VmOp::Sub { dst: 6, a: 4, b: 5 },
                VmOp::Abs { dst: 6, src: 6 },
                VmOp::LoadConst { dst: 7, val: beta_gain },
                VmOp::Mul { dst: 6, a: 6, b: 7 },
                VmOp::LoadConst { dst: 8, val: beta_base },
                VmOp::Add { dst: 9, a: 8, b: 6 },
                VmOp::Clamp { dst: 11, src: 9, lo: 0.10, hi: 0.54 },
            ]);
        }
        1 => {
            // Effective SNR proxy: upload_mbps / max(sqrt(jitter + 1), 1)
            let snr_gate = round4(3.0 + 11.0 * rng.next_f32());
            let hi_q = [4.0f32, 6.0, 6.0, 8.0][rng.next_range_usize(0, 4)];
            let beta_hi = round4(0.22 + 0.22 * rng.next_f32());
            let beta_lo = round4(0.11 + 0.14 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::LoadConst { dst: 5, val: 1.0 },
                VmOp::Max { dst: 6, a: 1, b: 5 },
                VmOp::Sqrt { dst: 6, src: 6 },
                VmOp::Div { dst: 7, a: 2, b: 6 },
                VmOp::LoadConst { dst: 8, val: snr_gate },
                VmOp::LoadConst { dst: 5, val: hi_q },
                VmOp::LoadConst { dst: 9, val: 4.0 },
                VmOp::SelectGt { dst: 10, lhs: 7, rhs: 8, if_true: 5, if_false: 9 },
                VmOp::LoadConst { dst: 5, val: beta_lo },
                VmOp::LoadConst { dst: 9, val: beta_hi },
                VmOp::SelectGt { dst: 11, lhs: 7, rhs: 8, if_true: 5, if_false: 9 },
            ]);
        }
        _ => {
            let q_bits = [4.0f32, 4.0, 6.0, 8.0][rng.next_range_usize(0, 4)];
            let beta_c = round4(0.12 + 0.30 * rng.next_f32());
            let jit_w = round4(0.02 + 0.12 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::LoadConst { dst: 10, val: q_bits },
                VmOp::Clamp { dst: 5, src: 0, lo: 2.0, hi: 5000.0 },
                VmOp::Div { dst: 6, a: 1, b: 5 },
                VmOp::LoadConst { dst: 7, val: jit_w },
                VmOp::Mul { dst: 6, a: 6, b: 7 },
                VmOp::LoadConst { dst: 8, val: beta_c },
                VmOp::Add { dst: 9, a: 8, b: 6 },
                VmOp::Clamp { dst: 11, src: 9, lo: 0.10, hi: 0.52 },
            ]);
        }
    }

    // 2. Sub-tree for `r12` (`tick_ms`)
    match rng.next_range_usize(0, 3) {
        0 => {
            // Geometric mean damping: a*rtt + b*jitter + c*sqrt(rtt * max(jitter, 0.5))
            let a = round4(0.10 + 0.24 * rng.next_f32());
            let b = round4(0.12 + 0.52 * rng.next_f32());
            let c = round4(0.08 + 0.38 * rng.next_f32());
            let floor_t = (80.0 + 30.0 * rng.next_f32()).round();
            ops.extend_from_slice(&[
                VmOp::LoadConst { dst: 5, val: 0.5 },
                VmOp::Max { dst: 6, a: 1, b: 5 },
                VmOp::Mul { dst: 6, a: 0, b: 6 },
                VmOp::Sqrt { dst: 6, src: 6 },
                VmOp::LoadConst { dst: 7, val: c },
                VmOp::Mul { dst: 6, a: 6, b: 7 },
                VmOp::LoadConst { dst: 7, val: a },
                VmOp::Mul { dst: 8, a: 0, b: 7 },
                VmOp::LoadConst { dst: 7, val: b },
                VmOp::Mul { dst: 9, a: 1, b: 7 },
                VmOp::Add { dst: 8, a: 8, b: 9 },
                VmOp::Add { dst: 8, a: 8, b: 6 },
                VmOp::Clamp { dst: 12, src: 8, lo: floor_t, hi: 445.0 },
            ]);
        }
        1 => {
            // Iterative RepeatBlock affine contraction toward BDP-optimal tick cover
            let rtt_k = round4(0.18 + 0.18 * rng.next_f32());
            let jit_k = round4(0.22 + 0.44 * rng.next_f32());
            let damp = round4(0.55 + 0.28 * rng.next_f32());
            let bias = round4(14.0 + 36.0 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::LoadConst { dst: 5, val: rtt_k },
                VmOp::Mul { dst: 6, a: 0, b: 5 },
                VmOp::LoadConst { dst: 5, val: jit_k },
                VmOp::Mul { dst: 7, a: 1, b: 5 },
                VmOp::Add { dst: 8, a: 6, b: 7 },
                VmOp::LoadConst { dst: 5, val: damp },
                VmOp::LoadConst { dst: 9, val: bias },
                VmOp::RepeatBlock { span: 2, count: 1 },
                VmOp::Mul { dst: 8, a: 8, b: 5 },
                VmOp::Add { dst: 8, a: 8, b: 9 },
                VmOp::Clamp { dst: 12, src: 8, lo: 80.0, hi: 440.0 },
            ]);
        }
        _ => {
            // Dual-slope Min/Max envelope with piecewise jitter gate
            let jit_gate = round4(0.10 + 0.25 * rng.next_f32());
            let calm_s = round4(0.11 + 0.17 * rng.next_f32());
            let storm_s = round4((calm_s + 0.05 + 0.15 * rng.next_f32()).min(0.46));
            let jit_s = round4(0.16 + 0.50 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::Clamp { dst: 5, src: 0, lo: 1.0, hi: 5000.0 },
                VmOp::Div { dst: 6, a: 1, b: 5 },
                VmOp::LoadConst { dst: 7, val: jit_gate },
                VmOp::LoadConst { dst: 8, val: storm_s },
                VmOp::LoadConst { dst: 9, val: calm_s },
                VmOp::SelectGt { dst: 5, lhs: 6, rhs: 7, if_true: 8, if_false: 9 },
                VmOp::Mul { dst: 6, a: 0, b: 5 },
                VmOp::LoadConst { dst: 7, val: jit_s },
                VmOp::Mul { dst: 8, a: 1, b: 7 },
                VmOp::Add { dst: 9, a: 6, b: 8 },
                VmOp::Clamp { dst: 12, src: 9, lo: 80.0, hi: 445.0 },
            ]);
        }
    }

    // 3. Sub-tree for `r13` (`lookahead_nodes`)
    match rng.next_range_usize(0, 2) {
        0 => {
            // RAM-capped BDP * accept_rate lookahead tree sizing
            let bdp_k = round4(0.0055 + 0.023 * rng.next_f32());
            let ram_div = (32.0 + 48.0 * rng.next_f32()).round();
            ops.extend_from_slice(&[
                VmOp::Mul { dst: 5, a: 2, b: 12 },
                VmOp::LoadConst { dst: 6, val: bdp_k },
                VmOp::Mul { dst: 7, a: 5, b: 6 },
                VmOp::Mul { dst: 7, a: 7, b: 4 },
                VmOp::LoadConst { dst: 8, val: ram_div },
                VmOp::Div { dst: 9, a: 3, b: 8 },
                VmOp::Min { dst: 7, a: 7, b: 9 },
                VmOp::Clamp { dst: 13, src: 7, lo: 2.0, hi: 28.0 },
            ]);
        }
        _ => {
            // Nonlinear Sqrt(BDP) + linear BDP blend modulated by ema_accept_rate
            let lin_k = round4(0.004 + 0.016 * rng.next_f32());
            let sq_k = round4(0.18 + 0.55 * rng.next_f32());
            ops.extend_from_slice(&[
                VmOp::Mul { dst: 5, a: 2, b: 12 },
                VmOp::Clamp { dst: 5, src: 5, lo: 1.0, hi: 500_000.0 },
                VmOp::Sqrt { dst: 6, src: 5 },
                VmOp::LoadConst { dst: 7, val: sq_k },
                VmOp::Mul { dst: 6, a: 6, b: 7 },
                VmOp::LoadConst { dst: 8, val: lin_k },
                VmOp::Mul { dst: 5, a: 5, b: 8 },
                VmOp::Add { dst: 7, a: 5, b: 6 },
                VmOp::Mul { dst: 7, a: 7, b: 4 },
                VmOp::Clamp { dst: 13, src: 7, lo: 2.0, hi: 28.0 },
            ]);
        }
    }

    // 4. Sub-tree for `r14` (`rollback_threshold`)
    let rb_base = round4(0.968 + 0.023 * rng.next_f32());
    let rb_jit = round4(0.003 + 0.015 * rng.next_f32());
    ops.extend_from_slice(&[
        VmOp::Clamp { dst: 5, src: 0, lo: 2.0, hi: 5000.0 },
        VmOp::Div { dst: 6, a: 1, b: 5 },
        VmOp::Abs { dst: 6, src: 6 },
        VmOp::LoadConst { dst: 7, val: rb_jit },
        VmOp::Mul { dst: 6, a: 6, b: 7 },
        VmOp::LoadConst { dst: 8, val: rb_base },
        VmOp::Sub { dst: 9, a: 8, b: 6 },
        VmOp::Move { dst: 15, src: 9 },
        VmOp::Clamp { dst: 14, src: 15, lo: 0.966, hi: 0.994 },
    ]);

    ops
}

/// Performs two-parent register-slice crossover between two island elites (`parent_a`, `parent_b`),
/// followed by structural or parametric mutation while respecting the 150-step VM fuel budget.
fn crossover_and_mutate_programs(
    rng: &mut DeterministicRng,
    parent_a: &PolicyProgram,
    parent_b: &PolicyProgram,
) -> Vec<VmOp> {
    let mut ops = if parent_a.instructions.len() + parent_b.instructions.len() <= 136
        && !parent_a.instructions.iter().any(|o| matches!(o, VmOp::RepeatBlock { .. }))
        && !parent_b.instructions.iter().any(|o| matches!(o, VmOp::RepeatBlock { .. }))
    {
        // Concatenate `parent_a` (providing base `r10..r14`) with a tail slice of `parent_b`
        // that overrides a subset of output registers (`r12..r14`), then let DCE prune shadowed ops!
        let split = parent_b.instructions.len() / 2;
        let mut merged = parent_a.instructions.clone();
        merged.extend_from_slice(&parent_b.instructions[split..]);
        merged
    } else {
        parent_a.instructions.clone()
    };

    mutate_instruction_vec(rng, &mut ops);
    ops
}

fn mutate_instruction_vec(rng: &mut DeterministicRng, ops: &mut [VmOp]) {
    if ops.is_empty() {
        return;
    }
    let edits = 1 + rng.next_range_usize(0, 4);
    for _ in 0..edits {
        let idx = rng.next_range_usize(0, ops.len());
        match &mut ops[idx] {
            VmOp::LoadConst { dst, val } => match *dst {
                10 => *val = [4.0f32, 4.0, 6.0, 8.0][rng.next_range_usize(0, 4)],
                11 => *val = round4((*val + 0.05 * rng.next_signed_f32()).clamp(0.10, 0.52)),
                14 => *val = round4((*val + 0.006 * rng.next_signed_f32()).clamp(0.966, 0.994)),
                _ => {
                    let delta = val.abs().max(0.01) * 0.16 * rng.next_signed_f32();
                    *val = round4(*val + delta);
                }
            },
            VmOp::Clamp { dst, lo, hi, .. } => {
                if *dst == 12 {
                    *lo = (*lo + 8.0 * rng.next_signed_f32()).clamp(80.0, 165.0).round();
                    *hi = (*hi + 18.0 * rng.next_signed_f32()).clamp(*lo + 30.0, 450.0).round();
                } else if *dst == 13 {
                    *hi = (*hi + 3.0 * rng.next_signed_f32())
                        .clamp((*lo + 2.0).max(6.0), 28.0)
                        .round();
                }
            }
            VmOp::Add { dst, a, b } if rng.next_f32() < 0.18 && !matches!(*dst, 10..=14) => {
                ops[idx] = VmOp::Max { dst: *dst, a: *a, b: *b };
            }
            VmOp::Min { dst, a, b } if rng.next_f32() < 0.15 => {
                ops[idx] = VmOp::Max { dst: *dst, a: *a, b: *b };
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_adaptive_candidate(
    rng: &mut DeterministicRng,
    primary_parent: &PolicyProgram,
    mate_parent: Option<&PolicyProgram>,
    elite_out: &PolicyOutputs,
    generation: u32,
    author: &str,
    thread_idx: usize,
    step_idx: usize,
) -> PolicyProgram {
    let mode = rng.next_range_usize(0, 6);
    let raw_ops = match mode {
        0 | 1 => synthesize_compositional_ast(rng),
        2 if mate_parent.is_some() => {
            crossover_and_mutate_programs(rng, primary_parent, mate_parent.unwrap())
        }
        3 if primary_parent.instructions.len() >= 6 => {
            let mut ops = primary_parent.instructions.clone();
            mutate_instruction_vec(rng, &mut ops);
            if ops.len() + 7 <= 140
                && !ops.iter().any(|o| matches!(o, VmOp::RepeatBlock { .. }))
                && rng.next_f32() < 0.45
            {
                let rb_base = round4(
                    (elite_out.rollback_threshold + 0.005 * rng.next_signed_f32())
                        .clamp(0.967, 0.992),
                );
                let jit_w = round4(0.004 + 0.015 * rng.next_f32());
                ops.extend_from_slice(&[
                    VmOp::Clamp { dst: 15, src: 0, lo: 2.0, hi: 5000.0 },
                    VmOp::Div { dst: 15, a: 1, b: 15 },
                    VmOp::LoadConst { dst: 9, val: jit_w },
                    VmOp::Mul { dst: 15, a: 15, b: 9 },
                    VmOp::LoadConst { dst: 9, val: rb_base },
                    VmOp::Sub { dst: 15, a: 9, b: 15 },
                    VmOp::Clamp { dst: 14, src: 15, lo: 0.966, hi: 0.993 },
                ]);
            }
            ops
        }
        4 => {
            // Multi-Regime SelectGt(upload > gate) & SelectGt(jitter_ratio > gate) AST
            let bw_gate = round4(7.0 + 16.0 * rng.next_f32());
            let hi_bits = [4.0f32, 6.0, 8.0][rng.next_range_usize(0, 3)];
            let beta = round4(0.14 + 0.28 * rng.next_f32());
            let calm_rtt = round4(0.10 + 0.19 * rng.next_f32());
            let burst_rtt = round4((calm_rtt + 0.04 + 0.14 * rng.next_f32()).min(0.45));
            let jit_c = round4(0.12 + 0.58 * rng.next_f32());
            let jit_gate = round4(0.09 + 0.24 * rng.next_f32());
            let bdp_scale = round4(0.006 + 0.023 * rng.next_f32());
            let rb = round4(0.967 + 0.023 * rng.next_f32());

            vec![
                VmOp::LoadConst { dst: 5, val: bw_gate },
                VmOp::LoadConst { dst: 6, val: hi_bits },
                VmOp::LoadConst { dst: 7, val: 4.0 },
                VmOp::SelectGt { dst: 10, lhs: 2, rhs: 5, if_true: 6, if_false: 7 },
                VmOp::LoadConst { dst: 11, val: beta },
                VmOp::Clamp { dst: 5, src: 0, lo: 1.0, hi: 5000.0 },
                VmOp::Div { dst: 6, a: 1, b: 5 },
                VmOp::LoadConst { dst: 7, val: jit_gate },
                VmOp::LoadConst { dst: 8, val: burst_rtt },
                VmOp::LoadConst { dst: 9, val: calm_rtt },
                VmOp::SelectGt { dst: 5, lhs: 6, rhs: 7, if_true: 8, if_false: 9 },
                VmOp::Mul { dst: 6, a: 0, b: 5 },
                VmOp::LoadConst { dst: 7, val: jit_c },
                VmOp::Mul { dst: 8, a: 1, b: 7 },
                VmOp::Add { dst: 9, a: 6, b: 8 },
                VmOp::Clamp { dst: 12, src: 9, lo: 80.0, hi: 445.0 },
                VmOp::Mul { dst: 5, a: 2, b: 12 },
                VmOp::LoadConst { dst: 6, val: bdp_scale },
                VmOp::Mul { dst: 7, a: 5, b: 6 },
                VmOp::Mul { dst: 8, a: 7, b: 4 },
                VmOp::Clamp { dst: 13, src: 8, lo: 2.0, hi: 27.0 },
                VmOp::LoadConst { dst: 14, val: rb },
            ]
        }
        _ => synthesize_compositional_ast(rng),
    };

    let pruned = prune_dead_vm_instructions(&raw_ops);
    let tag = rng.next_u32() & 0xFFFFF;
    PolicyProgram {
        policy_id: format!("lnx-g{generation}-t{thread_idx}s{step_idx}-{tag:05x}"),
        generation,
        author: author.to_string(),
        instructions: pruned,
    }
}

/// Runs a parallel `N`-thread multi-generation island-model Policy VM + 8-trial FWHT Anchor Guard
/// tournament with cross-island elite migration, two-parent AST crossover, `dce_behavioral_fingerprint_u64`
/// anti-farming deduplication, and worker-thread-scoped `nice()` scheduling.
pub fn run_parallel_policy_tournament(
    target_cell: RegimeCell,
    telemetry: &PolicyInputs,
    incumbent_entry: &CellEliteEntry,
    tabu_fingerprints: &[u64],
    cfg: &TournamentConfig,
) -> Result<TournamentOutcome, String> {
    let t0 = Instant::now();
    let threads = cfg.num_threads.clamp(1, 128);
    let min_per_thread = cfg.proposals_per_thread.max(4);
    let batch_per_gen = (min_per_thread / 2).clamp(3, 12);
    let incumbent_fp = incumbent_entry.program.bytecode_fingerprint();

    let mut tabu_set: HashSet<u64> = tabu_fingerprints.iter().copied().collect();
    tabu_set.insert(incumbent_fp);
    let tabu_ref = &tabu_set;

    let mut init_beh: HashSet<u64> = cfg.tabu_behavioral_fps.iter().copied().collect();
    if let Some(inc_beh) = dce_behavioral_fingerprint_u64(&incumbent_entry.program, target_cell) {
        init_beh.insert(inc_beh);
    }
    let shared_beh_seen = Mutex::new(init_beh);
    let island_elites: Mutex<Vec<(PolicyProgram, CandidateEvaluation)>> = Mutex::new(Vec::new());
    let next_gen = incumbent_entry.program.generation.saturating_add(1);
    let budget_deadline = cfg.time_budget_ms.map(Duration::from_millis);

    type ThreadTournamentResult = (
        Option<(PolicyProgram, CandidateEvaluation)>,
        usize,
        usize,
        usize,
    );
    let thread_results: Vec<ThreadTournamentResult> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        let shared_beh_ref = &shared_beh_seen;
        let elites_ref = &island_elites;

        for t_idx in 0..threads {
            let pin_core = cfg.pin_cpus.get(t_idx).copied();
            let limit_pct = cfg.cpu_limit_pct;
            let nice_inc = cfg.nice_increment;
            let author = cfg.node_author.as_str();
            let t_seed = cfg
                .seed
                .wrapping_add((t_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

            handles.push(scope.spawn(move || {
                if let Some(core_id) = pin_core {
                    let _ = pin_current_thread_to_cores(&[core_id]);
                }
                if nice_inc > 0 {
                    let _ = apply_unprivileged_nice_hint(nice_inc);
                }
                let mut rng = DeterministicRng::new(if t_seed == 0 {
                    DETERMINISTIC_SEED
                } else {
                    t_seed
                });
                let mut best_local: Option<(PolicyProgram, CandidateEvaluation)> = None;
                let mut evaluated = 0usize;
                let mut survivors = 0usize;
                let mut proposed = 0usize;
                let mut gen_rounds = 0usize;

                loop {
                    gen_rounds += 1;
                    // Pull a migrant elite discovered by a sibling island in previous generations
                    let migrant_mate: Option<PolicyProgram> = elites_ref
                        .lock()
                        .ok()
                        .and_then(|pool| {
                            if pool.is_empty() {
                                None
                            } else {
                                let pick = (t_idx + gen_rounds) % pool.len();
                                Some(pool[pick].0.clone())
                            }
                        });

                    for _ in 0..batch_per_gen {
                        let step_t0 = Instant::now();
                        let s_idx = proposed;
                        proposed += 1;

                        let primary_parent = best_local
                            .as_ref()
                            .map(|(p, _)| p)
                            .unwrap_or(&incumbent_entry.program);
                        let cand = synthesize_adaptive_candidate(
                            &mut rng,
                            primary_parent,
                            migrant_mate.as_ref(),
                            &incumbent_entry.active_outputs,
                            next_gen,
                            author,
                            t_idx,
                            s_idx,
                        );
                        let fp = cand.bytecode_fingerprint();
                        if tabu_ref.contains(&fp) || !program_has_live_telemetry_adaptation(&cand) {
                            continue;
                        }
                        if let Some(beh_fp) = dce_behavioral_fingerprint_u64(&cand, target_cell) {
                            if let Ok(mut guard) = shared_beh_ref.lock() {
                                if !guard.insert(beh_fp) {
                                    continue;
                                }
                            }
                        } else {
                            continue;
                        }

                        evaluated += 1;
                        if let Ok(ev) = evaluate_full_8trial_suite(
                            &cand,
                            target_cell,
                            telemetry,
                            &incumbent_entry.telemetry_window,
                        ) {
                            survivors += 1;
                            let is_better = match best_local {
                                None => true,
                                Some((_, ref cur)) => beats_eval_pareto(
                                    &ev,
                                    cur.effective_tokens_per_sec,
                                    cur.anchor_cosine,
                                    cur.vm_steps,
                                ),
                            };
                            if is_better {
                                if let Ok(mut pool) = elites_ref.lock() {
                                    if pool.len() < threads * 2 {
                                        pool.push((cand.clone(), ev.clone()));
                                    } else {
                                        let slot = t_idx % pool.len();
                                        pool[slot] = (cand.clone(), ev.clone());
                                    }
                                }
                                best_local = Some((cand, ev));
                            }
                        }

                        if limit_pct < 100 && (proposed % 4 == 0) {
                            let work_ms = step_t0.elapsed().as_millis() as u64;
                            let sleep_ms = compute_duty_cycle_sleep_ms(work_ms.max(1), limit_pct);
                            if sleep_ms > 0 {
                                std::thread::sleep(Duration::from_millis(sleep_ms));
                            }
                        }
                    }

                    let met_min_proposals = proposed >= min_per_thread;
                    let met_time_budget = match budget_deadline {
                        None => true,
                        Some(budget) => t0.elapsed() >= budget || gen_rounds >= 48,
                    };
                    if met_min_proposals && met_time_budget {
                        break;
                    }
                }

                (best_local, evaluated, survivors, gen_rounds)
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().unwrap_or((None, 0, 0, 0)))
            .collect()
    });

    let mut global_best: Option<(PolicyProgram, CandidateEvaluation)> = None;
    let mut total_evals = 0usize;
    let mut total_survivors = 0usize;
    let mut max_generations = 0usize;

    for (cand_opt, ev_cnt, surv_cnt, gens) in thread_results {
        total_evals += ev_cnt;
        total_survivors += surv_cnt;
        max_generations = max_generations.max(gens);
        if let Some((prog, ev)) = cand_opt {
            let take = match global_best {
                None => true,
                Some((_, ref cur)) => beats_eval_pareto(
                    &ev,
                    cur.effective_tokens_per_sec,
                    cur.anchor_cosine,
                    cur.vm_steps,
                ),
            };
            if take {
                global_best = Some((prog, ev));
            }
        }
    }

    let (winner, evaluation) = match global_best {
        Some(pair) => pair,
        None => {
            let mut rng = DeterministicRng::new(cfg.seed ^ 0xCAFE_BABE);
            let prog = synthesize_adaptive_candidate(
                &mut rng,
                &PolicyProgram::baseline_g0(),
                None,
                &incumbent_entry.active_outputs,
                next_gen,
                &cfg.node_author,
                0,
                999,
            );
            let ev = evaluate_full_8trial_suite(
                &prog,
                target_cell,
                telemetry,
                &incumbent_entry.telemetry_window,
            )
            .map_err(|e| format!("fallback evaluation failed: {e:?}"))?;
            total_evals += 1;
            total_survivors += 1;
            (prog, ev)
        }
    };

    let beh_hex = dce_behavioral_fingerprint_u64(&winner, target_cell)
        .map(|fp| format!("{fp:016x}"))
        .unwrap_or_default();
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.05);
    let evals_per_sec = (total_evals as f64) * 1000.0 / elapsed_ms;
    let beats_incumbent = beats_eval_pareto(
        &evaluation,
        incumbent_entry.effective_tokens_per_sec,
        incumbent_entry.anchor_cosine,
        incumbent_entry.vm_steps,
    );

    Ok(TournamentOutcome {
        winner,
        evaluation,
        beats_incumbent,
        total_candidates_evaluated: total_evals,
        valid_anchor_survivors: total_survivors,
        threads_used: threads,
        generations_completed: max_generations.max(1),
        behavioral_fp_hex: beh_hex,
        elapsed_ms,
        evals_per_sec,
    })
}
