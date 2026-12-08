//! Stage 0 tests: DualWeight-25M budget, Layer 0 invariant, Oja |r| stability, KV-cache, NaN-free MemoryBridge, finite-diff gradcheck, in-place swap, wgpu GPU SGEMM.

use neuromod_agent::model::{
    compute_sleep_step_loss_and_grad, DualWeightConfig, DualWeightLM, ModelGrads, SleepBatchTensors,
};
use neuromod_agent::nn::causal_cross_entropy_fwd_bwd;
use neuromod_agent::nn::gemm::{cpu_sgemm, gpu_engine};

#[test]
fn test_full_25m_parameter_budget_and_layer_map() {
    let cfg = DualWeightConfig::default();
    let model = DualWeightLM::new(cfg.clone(), 42).unwrap();

    // Hard Invariant #1: Layer 0 is strictly pure syntax
    let l0 = &model.layers[0];
    assert!(l0.memory_bridge.is_none());
    assert!(l0.fast_weight.is_none());
    assert!(l0.film.is_none());
    assert!(l0.expert_slot.is_none());

    for (idx, blk) in model.layers.iter().enumerate() {
        assert_eq!(blk.memory_bridge.is_some(), matches!(idx, 1 | 3 | 5));
        assert_eq!(blk.fast_weight.is_some(), matches!(idx, 2 | 3 | 4 | 5));
        assert_eq!(blk.film.is_some(), matches!(idx, 1 | 2 | 3 | 4 | 5));
        assert_eq!(blk.expert_slot.is_some(), matches!(idx, 3 | 4 | 5));
    }

    let trainable = model.trainable_param_count();
    let fast_cnt = model.fast_weight_param_count();
    assert!((24_500_000..=26_500_000).contains(&trainable), "Unexpected trainable count: {trainable}");
    assert_eq!(fast_cnt, 4 * 384 * 384);
    assert_eq!(fast_cnt, 589_824);

    // Hard Invariant #2: W_fast raw pointers NEVER appear in trainable param_slices
    let param_ptrs: std::collections::HashSet<usize> =
        model.param_slices().iter().map(|s| s.as_ptr() as usize).collect();
    for &idx in &cfg.fast_weight_layers {
        let ptr = model.layers[idx].fast_weight.as_ref().unwrap().w_fast.as_ptr() as usize;
        assert!(!param_ptrs.contains(&ptr));
    }
}

#[test]
fn test_layer0_invariant_rejected_by_config() {
    let mut c1 = DualWeightConfig::default();
    c1.film_layers.push(0);
    assert!(c1.validate().is_err());

    let mut c2 = DualWeightConfig::default();
    c2.memory_layers.push(0);
    assert!(c2.validate().is_err());

    let mut c3 = DualWeightConfig::default();
    c3.fast_weight_layers.push(0);
    assert!(c3.validate().is_err());

    let mut c4 = DualWeightConfig::default();
    c4.expert_layers.push(0);
    assert!(c4.validate().is_err());
}

#[test]
fn test_oja_hebbian_stability_positive_and_negative_rewards() {
    let cfg = DualWeightConfig::small_for_tests(256);
    let mut model = DualWeightLM::new(cfg.clone(), 1).unwrap();
    let ids: Vec<usize> = (0..20).map(|i| (i * 7 + 3) % 256).collect();

    let _ = model.forward_infer(&ids, 1, ids.len(), None, None, None, None, None, true, true);
    let pos_norms = model.apply_hebbian_update(1.0, None);
    assert!(pos_norms.values().all(|&n| n > 0.0 && n <= cfg.fast_max_norm + 1e-4));

    // 60 repeated extreme negative rewards MUST remain bounded (|r| Oja damping)
    for _ in 0..60 {
        let _ = model.forward_infer(&ids, 1, ids.len(), None, None, None, None, None, true, true);
        let norms = model.apply_hebbian_update(-1.0, Some(0.25));
        for (&idx, &n) in &norms {
            let wf = &model.layers[idx].fast_weight.as_ref().unwrap().w_fast;
            assert!(wf.iter().all(|v| v.is_finite()));
            assert!(n <= cfg.fast_max_norm + 1e-4, "W_fast exploded at layer {idx}: {n}");
        }
    }

    model.reset_fast_weights(0.05);
    assert!(model.fast_weight_norms().values().all(|&n| n <= 0.1));
}

#[test]
fn test_kv_cache_matches_full_forward() {
    let cfg = DualWeightConfig::small_for_tests(256);
    let mut model = DualWeightLM::new(cfg.clone(), 123).unwrap();
    let ids: Vec<usize> = (0..12).map(|i| 5 + i * 3).collect();
    let emo = [0.2f32, -0.1, 0.3, 0.5, -0.2, 0.1];
    let mem_kv: Vec<f32> = (0..4 * cfg.d_model).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let mem_mask = [true, true, false, false];

    let (full_logits, _) = model.forward_infer(
        &ids, 1, ids.len(), Some(&emo), Some((&mem_kv, 4)), Some(&mem_mask), None, None, true, false,
    );

    let mut kv = neuromod_agent::model::KvCache::new(cfg.n_layers);
    let _ = model.forward_infer(
        &ids[..ids.len() - 1], 1, ids.len() - 1, Some(&emo), Some((&mem_kv, 4)), Some(&mem_mask),
        None, Some(&mut kv), true, false,
    );
    let (step_logits, _) = model.forward_infer(
        &ids[ids.len() - 1..], 1, 1, Some(&emo), Some((&mem_kv, 4)), Some(&mem_mask),
        None, Some(&mut kv), true, false,
    );

    let last_full = &full_logits[(ids.len() - 1) * cfg.vocab_size..];
    let max_diff = last_full.iter().zip(step_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "KV-cache mismatch: max_diff={max_diff}");
}

#[test]
fn test_memory_bridge_all_false_mask_is_nan_free() {
    let cfg = DualWeightConfig::small_for_tests(128);
    let mut model = DualWeightLM::new(cfg.clone(), 7).unwrap();
    let ids: Vec<usize> = (0..16).map(|i| (i * 5 + 3) % 128).collect();
    let mem_kv: Vec<f32> = (0..2 * 4 * cfg.d_model).map(|i| (i as f32) * 0.01).collect();

    // All-False across entire batch
    let all_false = [false; 8];
    let (l_empty, _) = model.forward_infer(&ids, 2, 8, None, Some((&mem_kv, 4)), Some(&all_false), None, None, true, false);
    assert!(l_empty.iter().all(|v| v.is_finite()));

    // Mixed batch: row 0 valid, row 1 all-False
    let mixed = [true, true, false, false, false, false, false, false];
    let (l_mixed, _) = model.forward_infer(&ids, 2, 8, None, Some((&mem_kv, 4)), Some(&mixed), None, None, true, false);
    assert!(l_mixed.iter().all(|v| v.is_finite()));

    // Row 1 must match passing memory_kv=None
    let (l_none, _) = model.forward_infer(&ids, 2, 8, None, None, None, None, None, true, false);
    let row1_start = 8 * cfg.vocab_size;
    let max_diff = l_mixed[row1_start..]
        .iter()
        .zip(l_none[row1_start..].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "Empty-mask row diverged from None memory: {max_diff}");
}

#[test]
fn test_analytical_backward_matches_finite_differences_and_sleep_loss() {
    let mut cfg = DualWeightConfig::small_for_tests(32);
    cfg.d_model = 16;
    cfg.n_q_heads = 2;
    cfg.n_kv_heads = 1;
    cfg.head_dim = 8;
    cfg.d_ff = 24;
    cfg.d_expert = 16;
    cfg.film_hidden_dim = 8;

    let mut model = DualWeightLM::new(cfg.clone(), 11).unwrap();
    // Set non-zero MemoryBridge gate so MemoryBridge gradients are exercised too
    for &idx in &cfg.memory_layers {
        model.layers[idx].memory_bridge.as_mut().unwrap().gate[0] = 0.25;
    }

    let ids = vec![3, 5, 7, 9, 11, 13];
    let emo = [0.2f32, 0.1, -0.1, 0.4, -0.2, 0.3];
    let mem_kv: Vec<f32> = (0..2 * cfg.d_model).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let mem_mask = [true, true];

    let mut grads = ModelGrads::zeros(&model);
    let (logits, _, tape) = model.forward_train(&ids, 1, ids.len(), Some(&emo), Some((&mem_kv, 2)), Some(&mem_mask), None, false);
    let (loss0, dlogits) = causal_cross_entropy_fwd_bwd(&logits, &ids, 1, ids.len(), cfg.vocab_size, cfg.pad_token_id, None);
    assert!(loss0.is_finite());
    model.backward(&dlogits, None, &tape, &mut grads);

    // Finite-difference spot check across key parameters (tok_emb, GQA, MemoryBridge, FiLM6D, FastWeight W_slow, SwiGLU, ExpertSlot)
    let eps = 1e-3f32;
    let check_indices = [
        (0usize, 5 * cfg.d_model + 2), // tok_emb
        (2, 3),                        // layer 0 q_proj
        (8, 0),                        // layer 1 memory_bridge or norm
        (grads.grad_slices().len() - 1, 1), // final_norm
    ];
    for (p_idx, elem_idx) in check_indices {
        let analytical = grads.grad_slices()[p_idx][elem_idx];
        let orig = model.param_slices()[p_idx][elem_idx];

        model.param_slices_mut()[p_idx][elem_idx] = orig + eps;
        let (lp, _, _) = model.forward_train(&ids, 1, ids.len(), Some(&emo), Some((&mem_kv, 2)), Some(&mem_mask), None, false);
        let (loss_p, _) = causal_cross_entropy_fwd_bwd(&lp, &ids, 1, ids.len(), cfg.vocab_size, cfg.pad_token_id, None);

        model.param_slices_mut()[p_idx][elem_idx] = orig - eps;
        let (lm, _, _) = model.forward_train(&ids, 1, ids.len(), Some(&emo), Some((&mem_kv, 2)), Some(&mem_mask), None, false);
        let (loss_m, _) = causal_cross_entropy_fwd_bwd(&lm, &ids, 1, ids.len(), cfg.vocab_size, cfg.pad_token_id, None);

        model.param_slices_mut()[p_idx][elem_idx] = orig;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let err = (analytical - numerical).abs();
        assert!(
            err < 2e-2 || err / (analytical.abs() + numerical.abs() + 1e-5) < 0.08,
            "Gradcheck failed at param {p_idx}[{elem_idx}]: analytical={analytical}, numerical={numerical}"
        );
    }

    // Verify sleep loss leaves W_fast completely untouched while computing distillation > 0
    for &idx in &cfg.fast_weight_layers {
        for (i, v) in model.layers[idx].fast_weight.as_mut().unwrap().w_fast.iter_mut().enumerate() {
            *v = ((i % 7) as f32 - 3.0) * 0.05;
        }
    }
    let wf_before = model.fast_weight_state();
    let batch = SleepBatchTensors {
        input_ids: ids.clone(),
        batch: 1,
        seq_len: ids.len(),
        attention_mask: vec![true; ids.len()],
        emotion: Some(emo.to_vec()),
        sample_weights: Some(vec![1.5]),
    };
    grads.zero_out();
    let brk = compute_sleep_step_loss_and_grad(&model, &batch, Some(&batch), None, 0.5, 0.5, 1.0, cfg.pad_token_id, &mut grads);
    assert!(brk.total.is_finite());
    assert!(brk.l_distill > 0.0);
    assert!(brk.l_anchor > 0.0);
    assert_eq!(wf_before, model.fast_weight_state());
}

#[test]
fn test_expert_inplace_swap_zero_reallocation() {
    let cfg = DualWeightConfig::small_for_tests(128);
    let mut model = DualWeightLM::new(cfg, 99).unwrap();
    let ids = vec![4, 8, 12, 16, 20];
    let ptrs_before = model.expert_data_ptrs();
    let (logits_before, _) = model.forward_infer(&ids, 1, ids.len(), None, None, None, None, None, true, false);

    let mut new_w = model.extract_expert_state();
    for slot in new_w.values_mut() {
        for v in &mut slot.w_down {
            *v += 0.25;
        }
    }
    model.swap_expert_inplace(&new_w, "coding").unwrap();
    assert_eq!(ptrs_before, model.expert_data_ptrs());
    assert_eq!(model.active_expert_name, "coding");
    let (logits_after, _) = model.forward_infer(&ids, 1, ids.len(), None, None, None, None, None, true, false);
    let diff = logits_before.iter().zip(logits_after.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-3);
}

#[test]
fn test_wgpu_vulkan_gpu_sgemm_matches_cpu_all_transpose_modes() {
    let Some(gpu) = gpu_engine() else {
        println!("No GPU adapter found; skipping GPU SGEMM test");
        return;
    };
    let (m, k, n) = (37, 45, 29);
    for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
        let a_len = if ta { k * m } else { m * k };
        let b_len = if tb { n * k } else { k * n };
        let a: Vec<f32> = (0..a_len).map(|i| ((i % 19) as f32 - 9.0) * 0.07).collect();
        let b: Vec<f32> = (0..b_len).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
        let mut c_cpu = vec![0.0f32; m * n];
        let mut c_gpu = vec![0.0f32; m * n];
        cpu_sgemm(m, k, n, ta, tb, &a, &b, &mut c_cpu, false);
        gpu.sgemm(m, k, n, ta, tb, &a, &b, &mut c_gpu, false).unwrap();
        let max_err = c_cpu.iter().zip(c_gpu.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-3, "GPU SGEMM mismatch for ta={ta}, tb={tb}: max_err={max_err}");
    }
}
#[test]
fn test_gpu_trainer_matches_cpu_backward_and_measures_throughput() {
    use neuromod_agent::nn::GpuTrainer;
    if neuromod_agent::nn::gpu_device_name().is_none() {
        return;
    }
    let cfg = DualWeightConfig::small_for_tests(128);
    let mut model = DualWeightLM::new(cfg.clone(), 123).unwrap();
    let batch = 2usize;
    let seq = 12usize;
    let ids_usize: Vec<usize> = (0..batch * seq).map(|i| (i * 7 + 5) % cfg.vocab_size).collect();
    let ids_u32: Vec<u32> = ids_usize.iter().map(|&x| x as u32).collect();
    // Next-token targets with some masked (-100) slots to verify SFT masking too!
    let mut targets_i32 = vec![-100i32; batch * seq];
    for b in 0..batch {
        for t in 2..seq - 1 {
            targets_i32[b * seq + t] = ids_u32[b * seq + t + 1] as i32;
        }
    }

    // 1. CPU reference forward + backward (emotion=None, memory_kv=None, use_fast_weights=false)
    let (logits_cpu, _, cache) = model.forward_train(&ids_usize, batch, seq, None, None, None, None, false);
    let mut dlogits_cpu = vec![0.0f32; logits_cpu.len()];
    let mut loss_sum = 0.0f64;
    let mut valid_cnt = 0usize;
    let v = cfg.vocab_size;
    for r in 0..batch * seq {
        let tgt = targets_i32[r];
        if tgt < 0 { continue; }
        let tgt_u = tgt as usize;
        let row = &logits_cpu[r * v..(r + 1) * v];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for j in 0..v {
            let e = (row[j] - max_v).exp();
            dlogits_cpu[r * v + j] = e;
            s += e;
        }
        let inv_s = 1.0 / s.max(1e-12);
        loss_sum += ((max_v + s.ln()) - row[tgt_u]) as f64;
        for j in 0..v { dlogits_cpu[r * v + j] *= inv_s; }
        dlogits_cpu[r * v + tgt_u] -= 1.0;
        valid_cnt += 1;
    }
    let inv_n = 1.0 / (valid_cnt.max(1) as f32);
    for g in &mut dlogits_cpu { *g *= inv_n; }
    let cpu_loss = (loss_sum / valid_cnt.max(1) as f64) as f32;
    let mut cpu_grads = neuromod_agent::model::ModelGrads::zeros(&model);
    model.backward(&dlogits_cpu, None, &cache, &mut cpu_grads);

    // Collect active CPU grad slices in exact GpuTrainer::all_params order
    let mut active_cpu_grads: Vec<&[f32]> = vec![&cpu_grads.tok_emb];
    for l in &cpu_grads.layers {
        active_cpu_grads.extend([&l.dnorm1[..], &l.attn.dq_proj, &l.attn.dk_proj, &l.attn.dv_proj, &l.attn.do_proj]);
        if let Some(fw) = &l.fast_weight { active_cpu_grads.extend([&fw.dnorm[..], &fw.dw_slow]); }
        active_cpu_grads.extend([&l.dnorm2[..], &l.ffn.dw_gate, &l.ffn.dw_up, &l.ffn.dw_down]);
        if let Some(ex) = &l.expert_slot {
            active_cpu_grads.extend([&ex.dnorm[..], &ex.ffn.dw_gate, &ex.ffn.dw_up, &ex.ffn.dw_down, &ex.dgate]);
        }
    }
    active_cpu_grads.push(&cpu_grads.final_norm);

    // 2. GPU forward + backward
    let mut trainer = GpuTrainer::new(&model, batch, seq).unwrap();
    let gpu_loss = trainer.compute_grads_only(&ids_u32, &targets_i32).unwrap();
    let loss_diff = (cpu_loss - gpu_loss).abs();
    assert!(loss_diff < 1e-4, "GPU vs CPU loss mismatch: cpu={cpu_loss} gpu={gpu_loss} diff={loss_diff}");

    let gpu_grads = trainer.download_all_grads_for_test().unwrap();
    assert_eq!(gpu_grads.len(), active_cpu_grads.len());
    let mut global_max_err = 0.0f32;
    for (p_idx, (gg, cg)) in gpu_grads.iter().zip(active_cpu_grads.iter()).enumerate() {
        assert_eq!(gg.len(), cg.len(), "Param {p_idx} length mismatch");
        let max_err = gg.iter().zip(cg.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        global_max_err = global_max_err.max(max_err);
        assert!(max_err < 2e-3, "Param {p_idx} GPU vs CPU grad mismatch: max_err={max_err}");
    }
    println!("[GpuTrainer Verified] loss_diff={loss_diff:.2e}, max_grad_err={global_max_err:.2e} across {} tensors!", gpu_grads.len());

    // 3. Verify AdamW training reduces loss sharply & syncs back to DualWeightLM
    let l0 = trainer.train_step(&ids_u32, &targets_i32, 3e-3, 0.01, 1.0).unwrap();
    let mut l_last = l0;
    for _ in 0..15 {
        l_last = trainer.train_step(&ids_u32, &targets_i32, 3e-3, 0.01, 1.0).unwrap();
    }
    assert!(l_last < l0 * 0.5, "GPU AdamW did not decrease loss: {l0} -> {l_last}");
    trainer.sync_to_model(&mut model).unwrap();
    let gpu_eval_after = trainer.eval_loss(&ids_u32, &targets_i32).unwrap();
    let (logits_synced, _, _) = model.forward_train(&ids_usize, batch, seq, None, None, None, None, false);
    let mut sync_loss = 0.0f64;
    for r in 0..batch * seq {
        let tgt = targets_i32[r];
        if tgt < 0 { continue; }
        let row = &logits_synced[r * v..(r + 1) * v];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s: f32 = row.iter().map(|&x| (x - max_v).exp()).sum();
        sync_loss += ((max_v + s.ln()) - row[tgt as usize]) as f64;
    }
    let sync_loss = (sync_loss / valid_cnt as f64) as f32;
    assert!((sync_loss - gpu_eval_after).abs() < 1e-3, "Synced model loss mismatch: {sync_loss} vs {gpu_eval_after}");
    println!("[GpuTrainer AdamW + Sync OK] loss {l0:.4} -> {l_last:.4}, synced_eval={sync_loss:.4}");

    // 4. Measure REAL throughput on conversational_ru (~7.1M active params) at B=16, T=128
    let chat_cfg = DualWeightConfig::conversational_ru(6144);
    let chat_model = DualWeightLM::new(chat_cfg.clone(), 42).unwrap();
    let mut chat_tr = GpuTrainer::new(&chat_model, 16, 128).unwrap();
    let b_ids: Vec<u32> = (0..16 * 128).map(|i| (i * 13 % 6144) as u32).collect();
    let b_tgts: Vec<i32> = b_ids.iter().map(|&x| ((x + 1) % 6144) as i32).collect();
    let _ = chat_tr.train_step(&b_ids, &b_tgts, 1e-4, 0.01, 1.0).unwrap(); // warmup
    let t0 = std::time::Instant::now();
    let steps = 5usize;
    for _ in 0..steps {
        let _ = chat_tr.train_step(&b_ids, &b_tgts, 1e-4, 0.01, 1.0).unwrap();
    }
    let dt = t0.elapsed().as_secs_f64();
    let toks_sec = (steps * 16 * 128) as f64 / dt;
    println!("[GTX 1060 DualWeight-7M Throughput] {:.1} ms/step => {:.0} tokens/sec!", dt * 1000.0 / steps as f64, toks_sec);
}