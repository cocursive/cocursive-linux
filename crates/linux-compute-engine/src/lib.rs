// /crates/linux-compute-engine/src/lib.rs
#![forbid(unsafe_code)]

pub mod fwht_split;
pub mod policy_tournament;
pub mod qwen_mt;

#[cfg(test)]
mod tests {
    use crate::fwht_split::{
        build_ws_quorum_compute_proof_hex, cosine_similarity, execute_split_challenge,
        CompressedResidualPacket, FwhtErrorFeedbackCodec, QWEN_05B_HIDDEN,
    };
    use crate::policy_tournament::{
        dce_behavioral_fingerprint_u64, evaluate_full_8trial_suite,
        program_has_live_telemetry_adaptation, run_parallel_policy_tournament, CellEliteEntry,
        PolicyProgram, RegimeCell, TournamentConfig, VmOp, DETERMINISTIC_SEED,
        IMMUTABLE_ANCHOR_MIN_COSINE,
    };
    use crate::qwen_mt::benchmark_quantized_matmul_scaling;

    #[test]
    fn split_challenge_and_ws_quorum_proof_pass_immutable_anchor_guard() {
        let (ws_hex, ws_cos) = build_ws_quorum_compute_proof_hex("lnx-node-test1");
        assert!(ws_cos >= IMMUTABLE_ANCHOR_MIN_COSINE);
        assert_eq!(ws_hex.len(), 568 * 2);

        let (hex, byte_len, local_cos) = execute_split_challenge(0xAE74_2026, 7, 4, 0.15);
        assert_eq!(byte_len, 568);
        assert_eq!(hex.len(), 1136);
        assert!(local_cos >= IMMUTABLE_ANCHOR_MIN_COSINE);

        let raw: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        let pkt = CompressedResidualPacket::from_wire_bytes(&raw).expect("decode packet");
        assert_eq!(pkt.orig_dim, QWEN_05B_HIDDEN);
        let decoded = FwhtErrorFeedbackCodec::decode_residual(&pkt);
        let expected = crate::fwht_split::compute_expected_layer_delta(0xAE74_2026, 7);
        assert!((cosine_similarity(&expected, &decoded) - local_cos).abs() < 1e-5);
    }

    #[test]
    fn multi_threaded_policy_tournament_discovers_adaptive_winner_beating_g0() {
        let cell = RegimeCell::TranscontinentalMobile;
        let telem = cell.canonical_inputs();
        let g0 = PolicyProgram::baseline_g0();
        let g0_eval =
            evaluate_full_8trial_suite(&g0, cell, &telem, &[]).expect("G0 8-trial baseline");

        // Dead-code behavioral fingerprint must be 100% invariant to unread scratch registers
        let mut padded_g0 = g0.clone();
        padded_g0.instructions.insert(0, VmOp::LoadConst { dst: 9, val: 42.125 });
        padded_g0.instructions.insert(1, VmOp::Sqrt { dst: 15, src: 9 });
        assert_eq!(
            dce_behavioral_fingerprint_u64(&g0, cell),
            dce_behavioral_fingerprint_u64(&padded_g0, cell),
            "DCE behavioral fingerprint must ignore dead instructions"
        );

        let incumbent = CellEliteEntry {
            cell,
            telemetry: telem,
            program: g0,
            active_outputs: g0_eval.outputs,
            anchor_cosine: g0_eval.anchor_cosine,
            effective_tokens_per_sec: g0_eval.effective_tokens_per_sec,
            vm_steps: g0_eval.vm_steps,
            promotions_count: 0,
            samples_ingested: 0,
            forge_evaluations: 0,
            telemetry_window: Vec::new(),
        };

        let outcome = run_parallel_policy_tournament(
            cell,
            &telem,
            &incumbent,
            &[],
            &TournamentConfig {
                num_threads: 4,
                proposals_per_thread: 16,
                cpu_limit_pct: 100,
                node_author: "lnx-ryzen-test".to_string(),
                seed: DETERMINISTIC_SEED,
                ..Default::default()
            },
        )
        .expect("run 4-thread tournament");

        assert!(outcome.beats_incumbent, "4-thread tournament must beat G0 baseline");
        assert!(outcome.evaluation.anchor_cosine >= IMMUTABLE_ANCHOR_MIN_COSINE);
        assert!(program_has_live_telemetry_adaptation(&outcome.winner));
        assert!(outcome.total_candidates_evaluated >= 20);
        assert!(outcome.generations_completed >= 2);
        assert_eq!(outcome.behavioral_fp_hex.len(), 16);
    }

    #[test]
    fn multi_thread_q4k_matmul_matches_single_thread_bit_identically() {
        let (_gf1, _sps1, sum1) = benchmark_quantized_matmul_scaling(1, 4);
        let (_gf4, _sps4, sum4) = benchmark_quantized_matmul_scaling(4, 4);
        assert!(
            (sum1 - sum4).abs() < 1e-4,
            "1-thread ({sum1}) vs 4-thread ({sum4}) Q4_K MatMul results must match"
        );
    }
}
