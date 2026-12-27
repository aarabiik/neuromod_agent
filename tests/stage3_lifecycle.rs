//! Stages 3-5 lifecycle tests: Ontogenesis, AWAKE->SLEEP->EVAL COMMIT, atomic ROLLBACK of BOTH brains + Poison Marking, loop-breaker, 3-cycle stability.

use neuromod_agent::loop_engine::{AgentOrchestrator, EvalMetrics, SleepConfig};
use neuromod_agent::memory::{AffectiveMemory, BrainBridge, EndocrineCore};
use neuromod_agent::model::{AgentTokenizer, DualWeightConfig, DualWeightLM, ExpertBank};
use neuromod_agent::sandbox::build_default_registry;
use neuromod_agent::training::OntogenesisConfig;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn make_orchestrator(name: &str, fatigue_max: f32) -> (AgentOrchestrator, PathBuf) {
    let root = std::env::temp_dir().join(format!("neuromod_s3_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let tok = AgentTokenizer::train(512, &[]);
    let cfg = DualWeightConfig::small_for_tests(tok.vocab_size());
    let model = DualWeightLM::new(cfg.clone(), 42).unwrap();
    let endo = EndocrineCore::new(fatigue_max);
    let mem = AffectiveMemory::open(root.join("memory.bin")).unwrap();
    let brain = Arc::new(Mutex::new(BrainBridge::new(cfg.d_model, 128, 42)));
    let reg = build_default_registry(root.join("workspace"), brain.clone(), 5.0, false, None).unwrap();
    let bank = ExpertBank::new(root.join("experts"), cfg, 4).unwrap();
    let bench_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("eval_benchmarks");

    let orch = AgentOrchestrator::new(
        model, tok, endo, mem, brain, reg, bench_dir, root.join("checkpoints"),
        Some(bank),
        SleepConfig { batch_size: 2, k_steps: 4, max_seq_len: 128, base_lr: 1e-3, ..Default::default() },
        Some(root.join("metrics.jsonl")),
        6,
        0.40,
    )
    .unwrap();
    (orch, root)
}

#[test]
fn test_ontogenesis_reduces_loss_and_seeds_anchors() {
    let (mut orch, root) = make_orchestrator("onto", 5.0);
    let cfg = OntogenesisConfig {
        steps: 14, batch_size: 4, max_seq_len: 128, lr: 5e-3, n_synthetic_react: 10, ..Default::default()
    };
    let rep = orch.bootstrap_ontogenesis(&cfg, &[]).unwrap();
    assert_eq!(rep.steps, 14);
    assert_eq!(rep.anchors_added, 10);
    assert!(rep.kb_facts_added >= 8);
    assert!(rep.loss_history.iter().all(|v| v.is_finite()));
    assert!(rep.final_loss < rep.initial_loss, "Loss did not drop: {} -> {}", rep.initial_loss, rep.final_loss);
    assert!(orch.ewc.is_initialized());
    let base = orch.baseline_metrics.as_ref().unwrap();
    assert!((base.s_exec - 1.0).abs() < 1e-5, "s_exec was {}", base.s_exec);
    assert!((base.fsm_valid_rate - 1.0).abs() < 1e-5);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_full_awake_sleep_eval_commit() {
    let (mut orch, root) = make_orchestrator("commit", 1.5);
    orch.bootstrap_ontogenesis(
        &OntogenesisConfig { steps: 8, batch_size: 4, max_seq_len: 128, lr: 4e-3, n_synthetic_react: 8, ..Default::default() },
        &[],
    ).unwrap();

    let mut good_planner = |step_idx: usize, _goal: &str, _traces: &[_]| {
        if step_idx == 0 {
            Some(json!({"tool": "CodeExec", "args": {"code": "let s: i64 = (1..=5).sum(); assert_eq!(s, 15); println!(\"{s}\");"}}))
        } else {
            None
        }
    };
    let res = orch.run_awake_step(Some("Вычисли сумму от 1 до 5 на Rust"), None, Some(&mut good_planner), false).unwrap();
    assert!(res.verified && res.total_reward >= 0.5);
    assert_eq!(res.active_expert, "coding");

    let fast_before = orch.model.fast_weight_norms();
    assert!(fast_before.values().any(|&n| n > 0.0));
    let w_slow_before = orch.model.layers[2].ffn.w_down.clone();

    let target_s = orch.baseline_metrics.as_ref().unwrap().s_total + 0.02;
    let eval_ok = || EvalMetrics {
        s_total: target_s.max(0.95), s_regression: 0.85, s_exec: 1.0, s_kb_frontier: 1.0,
        mean_nll: 1.8, fsm_valid_rate: 1.0, exec_pass_count: 3, exec_total_count: 3, kb_recall_rate: 1.0,
    };
    let cycle = orch.run_sleep_eval_cycle(1, 1, Some(&eval_ok)).unwrap();
    assert!(cycle.decision.committed);
    assert!(!cycle.sleep_report.skipped_grad);
    assert_eq!(cycle.sleep_report.steps_executed, 4);
    assert_ne!(orch.model.layers[2].ffn.w_down, w_slow_before);
    assert!((orch.endocrine.fatigue - 0.0).abs() < 1e-6);

    let fast_after = orch.model.fast_weight_norms();
    for (k, &nb) in &fast_before {
        assert!(fast_after[k] < nb);
    }
    assert!(root.join("metrics.jsonl").exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_eval_failure_atomic_rollback_both_brains_and_poison_marking() {
    let (mut orch, root) = make_orchestrator("rollback", 10.0);
    orch.bootstrap_ontogenesis(
        &OntogenesisConfig { steps: 6, batch_size: 4, max_seq_len: 128, lr: 4e-3, n_synthetic_react: 6, ..Default::default() },
        &[],
    ).unwrap();

    let ep_id = orch.memory.add_episode(
        "<|bos|><|user|>Тестовый эпизод для проверки отката",
        "<|tool_call|>{\"tool\":\"CodeExec\",\"args\":{\"code\":\"println!(\\\"1\\\");\"}}<|tool_end|><|obs|>1<|obs_end|>",
        "<|assistant|>Результат 1.<|eos|>",
        0.8, [0.2, 0.2, 0.2, 0.7, 0.0, 0.1], true, false, 1.0, None,
    );
    // Add weak synapse (0.06) that SLEEP prunes (0.06 * 0.9 = 0.054 < 0.055)
    {
        let mut b = orch.brain.lock().unwrap();
        b.reinforce(&["alpha_rollback".into(), "beta_rollback".into()], 0.3, 0.2);
    }
    orch.sleep_config.rust_prune_threshold = 0.055;

    let params_pre: Vec<Vec<f32>> = orch.model.param_slices().iter().map(|s| s.to_vec()).collect();
    let (rust_snap_pre, rust_stats_pre) = {
        let b = orch.brain.lock().unwrap();
        (b.snapshot().unwrap(), b.stats())
    };
    let lr_pre = orch.current_sleep_lr;

    let eval_fail = || EvalMetrics {
        s_total: 0.10, s_regression: 0.10, s_exec: 0.0, s_kb_frontier: 0.0,
        mean_nll: 12.0, fsm_valid_rate: 0.0, exec_pass_count: 0, exec_total_count: 3, kb_recall_rate: 0.0,
    };

    // 1st failed SLEEP -> ROLLBACK #1
    let c1 = orch.run_sleep_eval_cycle(10, 0, Some(&eval_fail)).unwrap();
    assert!(!c1.decision.committed);
    assert!(c1.sleep_report.rust_pruned >= 1);
    {
        let b = orch.brain.lock().unwrap();
        assert_eq!(b.stats(), rust_stats_pre);
        assert_eq!(b.snapshot().unwrap(), rust_snap_pre);
    }
    let params_post: Vec<Vec<f32>> = orch.model.param_slices().iter().map(|s| s.to_vec()).collect();
    assert_eq!(params_pre, params_post);
    assert!((orch.current_sleep_lr - lr_pre * 0.5).abs() < 1e-7);
    assert_eq!(orch.memory.get_episode(ep_id).unwrap().fail_count, 1);
    assert!(!orch.memory.get_episode(ep_id).unwrap().poisoned);

    // 2nd failed SLEEP -> ROLLBACK #2 -> Poison Marking!
    let c2 = orch.run_sleep_eval_cycle(11, 0, Some(&eval_fail)).unwrap();
    assert!(!c2.decision.committed);
    assert!(c2.decision.poisoned_ids.contains(&ep_id));
    assert!(orch.memory.get_episode(ep_id).unwrap().poisoned);

    // 3rd SLEEP has ZERO trainable new episodes -> skips grad, zero rollback loop!
    let c3 = orch.run_sleep_eval_cycle(12, 0, Some(&eval_fail)).unwrap();
    assert!(c3.sleep_report.skipped_grad);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_awake_loop_breaker_stops_repeating_errors() {
    let (mut orch, root) = make_orchestrator("loop_break", 20.0);
    let threat_before = orch.endocrine.threat();
    let mut bad_planner = |_step: usize, _goal: &str, _traces: &[_]| {
        Some(json!({"tool": "FileRead", "args": {"path": "does_not_exist.txt"}}))
    };
    let res = orch.run_awake_step(Some("Застрянь в чтении"), None, Some(&mut bad_planner), false).unwrap();
    assert!(res.loop_broken);
    assert!(res.steps_taken < orch.awake.max_steps);
    assert!(orch.endocrine.threat() > threat_before);
    assert!(!res.verified);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_three_consecutive_sleep_cycles_stable() {
    let (mut orch, root) = make_orchestrator("three_cycles", 10.0);
    orch.bootstrap_ontogenesis(
        &OntogenesisConfig { steps: 6, batch_size: 4, max_seq_len: 96, lr: 3e-3, n_synthetic_react: 6, ..Default::default() },
        &[],
    ).unwrap();
    for i in 0..4 {
        orch.memory.add_episode(
            format!("<|bos|><|user|>Факт {i}: Rust гарантирует безопасность памяти."),
            "",
            format!("<|assistant|>Подтверждено {i}.<|eos|>"),
            0.6, [0.3, 0.1, 0.2, 0.5, -0.1, 0.2], true, false, 1.0, None,
        );
    }

    for cycle_idx in 0..3u64 {
        let target_s = orch.baseline_metrics.as_ref().unwrap().s_total.max(0.95) + 0.002;
        let eval_ok = || EvalMetrics {
            s_total: target_s, s_regression: 0.85, s_exec: 1.0, s_kb_frontier: 1.0,
            mean_nll: 1.5, fsm_valid_rate: 1.0, exec_pass_count: 3, exec_total_count: 3, kb_recall_rate: 1.0,
        };
        let c = orch.run_sleep_eval_cycle(50 + cycle_idx, 0, Some(&eval_ok)).unwrap();
        assert!(c.decision.committed);
        assert!(c.sleep_report.mean_loss.is_finite());
    }
    let _ = fs::remove_dir_all(&root);
}
#[test]
fn test_imagination_engine_bisociation_critic_and_eureka() {
    use neuromod_agent::loop_engine::ImaginationEngine;
    use neuromod_agent::memory::{BrainBridge, SomaticAffectCore};
    use neuromod_agent::model::{AgentTokenizer, DualWeightConfig, DualWeightLM};
    use std::sync::{Arc, Mutex};

    let cfg = DualWeightConfig::small_for_tests(256);
    let tok = AgentTokenizer::train(cfg.vocab_size, &[]);
    let mut model = DualWeightLM::new(cfg.clone(), 99).unwrap();
    let mut somatic = SomaticAffectCore::default();
    let mut brain_raw = BrainBridge::new(cfg.d_model, 64, 42);
    brain_raw.ingest("f1", "Маяк светит сквозь густой туман и ведет корабли домой.");
    brain_raw.ingest("f2", "Память сохраняет следы прошлого и помогает строить новые идеи.");
    brain_raw.ingest("f3", "Ветер переносит перемены над океаном и раздувает паруса.");
    let docs_before = brain_raw.stats().0;
    let brain = Arc::new(Mutex::new(brain_raw));

    // Trigger grief first so emotion-driven invention weaves loss + divergent concept!
    let _ = somatic.process_input("собака умерла");
    let dopa_before = somatic.chem.dopamine;
    let inv = ImaginationEngine::invent("придумай образ из того что чувствуешь", &mut model, &tok, &mut somatic, &brain, 777, 3).unwrap();

    assert_eq!(inv.candidates_tried, 3);
    assert!(!inv.text.is_empty());
    assert_eq!(inv.concepts.0, "собака");
    assert!(inv.novelty >= 0.0 && inv.novelty <= 1.0);
    assert!(inv.coherence >= 0.0 && inv.coherence <= 1.0);
    assert!(somatic.chem.dopamine > dopa_before, "Eureka must raise dopamine!");
    let docs_after = brain.lock().unwrap().stats().0;
    assert_eq!(docs_after, docs_before + 1, "New invention must be stored back into RustBrain!");
}
#[test]
fn test_python_code_inventor_zero_memorization_and_py312_verify() {
    use neuromod_agent::loop_engine::{parse_io_spec, PythonInventor};
    use neuromod_agent::memory::{BrainBridge, SomaticAffectCore};
    use std::sync::{Arc, Mutex};

    let mut inventor = PythonInventor::default();
    let mut somatic = SomaticAffectCore::default();
    let brain = Arc::new(Mutex::new(BrainBridge::new(64, 64, 42)));

    // 1. Sum of squares: f(n) = sum(k*k for k in 1..=n) — NOT hardcoded anywhere!
    let spec1 = parse_io_spec("1->1, 2->5, 3->14, 4->30, 5->55").unwrap();
    let rep1 = inventor.invent(&spec1, &mut somatic, &brain, 100, 42);
    assert!(rep1.solved && rep1.verified_by_python, "Failed sum-of-squares: {:?}", rep1);
    assert!(rep1.eureka_dopamine_delta > 0.0);
    println!("[Invented #1 Sum-of-Squares in {:.1}ms ({} evals)]:\n{}", rep1.elapsed_ms, rep1.candidates_evaluated, rep1.python_code);

    // 2. Two-argument nonlinear: f(x, y) = x*x + y*y
    let spec2 = parse_io_spec("(1,2)->5, (2,3)->13, (3,4)->25, (4,5)->41, (2,5)->29").unwrap();
    let rep2 = inventor.invent(&spec2, &mut somatic, &brain, 100, 99);
    assert!(rep2.solved && rep2.verified_by_python, "Failed x^2+y^2: {:?}", rep2);
    println!("[Invented #2 x^2+y^2 in {:.1}ms ({} evals)]:\n{}", rep2.elapsed_ms, rep2.candidates_evaluated, rep2.python_code);

    // 3. Piecewise Collatz step: x//2 if x%2==0 else 3*x+1
    let spec3 = parse_io_spec("1->4, 2->1, 3->10, 4->2, 5->16, 6->3, 7->22").unwrap();
    let rep3 = inventor.invent(&spec3, &mut somatic, &brain, 120, 123);
    assert!(rep3.solved && rep3.verified_by_python, "Failed Collatz step: {:?}", rep3);
    println!("[Invented #3 Collatz Step in {:.1}ms ({} evals)]:\n{}", rep3.elapsed_ms, rep3.candidates_evaluated, rep3.python_code);

    // 4. Filtered list transform: square only even elements!
    let spec4 = parse_io_spec("[1,2,3,4,5,6]->[4,16,36], [2,3,5,8]->[4,64], [1,3,5]->[]").unwrap();
    let rep4 = inventor.invent(&spec4, &mut somatic, &brain, 120, 321);
    assert!(rep4.solved && rep4.verified_by_python, "Failed filter-even-squares: {:?}", rep4);
    println!("[Invented #4 Filter Even Squares in {:.1}ms ({} evals)]:\n{}", rep4.elapsed_ms, rep4.candidates_evaluated, rep4.python_code);
}
#[test]
fn test_stem_physics_and_python_corpus_verified_in_py312() {
    use neuromod_agent::training::physics_curriculum::{
        curated_physics_python_sft, generate_procedural_physics_python_sft, PHYSICS_ENCYCLOPEDIA_SFT,
    };
    use neuromod_agent::training::python_corpus::{
        curated_python_sft, default_python_stdlib_dir, extract_python_code, load_python_stdlib_chunks,
        verify_python_code,
    };

    // 1. Validate DualWeight-Stem20M config & Layer 0 invariant
    let cfg = DualWeightConfig::stem_20m(8192);
    assert!(cfg.validate().is_ok(), "stem_20m config must be valid");
    let lm = DualWeightLM::new(cfg, 42).unwrap();
    let params = lm.trainable_param_count();
    assert!(params > 18_000_000 && params < 26_000_000, "unexpected stem_20m param count: {params}");

    // 2. Verify every single curated Python + Computational Physics SFT example in real Python 3.12!
    let mut verified = 0usize;
    for pair in curated_python_sft().iter().chain(curated_physics_python_sft().iter()) {
        if let Some(harness) = &pair.verify_assert {
            let code = extract_python_code(&pair.answer).expect("curated answer must contain python code");
            let res = verify_python_code(&code, Some(harness), 3000);
            if res.python_found {
                assert!(res.ok, "Curated Python failed ({}): {}", pair.prompt, res.stderr);
                verified += 1;
            }
        }
    }
    assert!(verified >= 30, "expected >=30 real Python 3.12 verified STEM examples, got {verified}");

    // 3. Sandbox safety check: dangerous imports must be blocked
    let blocked = verify_python_code("import os\nprint(os.listdir('.'))", None, 1000);
    assert!(!blocked.ok && blocked.stderr.contains("Safety block"));

    // 4. All-physics encyclopedia & procedural physics+Python generator
    assert!(PHYSICS_ENCYCLOPEDIA_SFT.len() >= 30);
    let proc = generate_procedural_physics_python_sft(77, 64);
    assert_eq!(proc.len(), 64);

    // 5. Real Python 3.12 stdlib loader
    if let Some(dir) = default_python_stdlib_dir() {
        let chunks = load_python_stdlib_chunks(&dir, 40);
        assert!(chunks.len() >= 20, "expected >=20 clean Python stdlib chunks");
    }
}
#[test]
fn test_minimal_web_ui_server_endpoints_and_clean_shutdown() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    let (orch, root) = make_orchestrator("web_ui_srv", 5.0);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let handle = std::thread::spawn(move || {
        neuromod_agent::server::serve_on_listener(listener, orch).unwrap();
    });

    let send_raw = |req: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    // 1. GET / serves minimalist ChatGPT-style HTML UI
    let html_resp = send_raw("GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(html_resp.starts_with("HTTP/1.1 200 OK"), "bad html resp: {}", &html_resp[..html_resp.len().min(80)]);
    assert!(html_resp.contains("DualWeight") && html_resp.contains("/ide.js"));
    let js_resp = send_raw("GET /ide.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(js_resp.contains("/api/chat-stream") && js_resp.contains("/api/shutdown"));

    // 2. GET /api/status returns JSON model & somatic stats
    let st_resp = send_raw("GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(st_resp.contains("\"params\"") && st_resp.contains("\"somatic\""));

    // 3. POST /api/chat works in `invent` mode cleanly
    let body = r#"{"message":"1->2, 2->4, 3->6, 4->8","mode":"invent"}"#;
    let chat_req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let chat_resp = send_raw(&chat_req);
    assert!(chat_resp.contains("200 OK") && chat_resp.contains("\"verified\":true"), "chat_resp={chat_resp}");

    // 4. POST /api/shutdown exits the server cleanly (no resident background process!)
    let shut_resp = send_raw("POST /api/shutdown HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    assert!(shut_resp.contains("shutting down"));
    handle.join().expect("server thread must exit cleanly after /api/shutdown");
    let _ = fs::remove_dir_all(&root);
}
#[test]
fn test_russian_stemmer_and_qwen4_somatic_bridge() {
    use neuromod_agent::memory::SomaticAffectCore;
    use neuromod_agent::qwen_bridge::{strip_think_tags, QwenBridge};
    use neuromod_agent::training::chat_trainer::ru_stem;
    use neuromod_agent::training::pick_memory_for_query;

    // 1. Russian stemmer properly matches inflected physics forms
    assert_eq!(ru_stem("квантового"), ru_stem("квантовый"));
    assert_eq!(ru_stem("компьютера"), ru_stem("компьютер"));
    assert_eq!(ru_stem("физике"), ru_stem("физика"));

    let mut brain = BrainBridge::new(64, 128, 42);
    brain.ingest("core_qc", "Квантовый компьютер — вычислительное устройство на кубитах и квантовых вентилях.");
    let hit = pick_memory_for_query(&brain, "объясни суть квантового компьютера");
    assert!(hit.as_deref().unwrap_or("").contains("Квантовый компьютер"), "hit={hit:?}");
    let hit2 = pick_memory_for_query(&brain, "квантовый компьютер чо это");
    assert!(hit2.as_deref().unwrap_or("").contains("Квантовый компьютер"), "hit2={hit2:?}");

    // 2. QwenBridge strips Alibaba identity & injects live SomaticAffectCore state and modulates sampling
    let mut som = SomaticAffectCore::default();
    som.add_or_strengthen_bond("Барсик", "Барсик", "кот", 0.95, Some("мурлыкал у окна"));
    let _ = som.process_input("у меня умер кот Барсик");
    let sys = QwenBridge::build_system_prompt(&som, None);
    assert!(sys.contains("DualWeight") && sys.contains("Барсик") && sys.contains("туман="));
    let (temp_fog, _top_p, max_tok_fog) = QwenBridge::sampling_for_somatic(&som, false);
    assert!(temp_fog < 0.72 && max_tok_fog <= 2048);

    // 3. Calm system prompt stays static across turns (for full KV-cache prefix reuse) & calibrated defaults
    let calm = SomaticAffectCore::default();
    let s_calm_a = QwenBridge::build_system_prompt(&calm, None);
    let s_calm_b = QwenBridge::build_system_prompt(&calm, None);
    assert_eq!(s_calm_a, s_calm_b);
    assert!(!s_calm_a.contains("туман="));
    let qcfg = neuromod_agent::qwen_bridge::QwenConfig::default();
    assert!(qcfg.n_cpu_moe >= 28 && qcfg.ctx_size >= 65536);
    assert_eq!(qcfg.threads, 6);

    // 4. Clean removal of <think>...</think> blocks
    assert_eq!(strip_think_tags("<think>внутренний ход</think>\nПривет!"), "Привет!");
}

#[test]
fn test_living_mind_amygdala_logprobs_realtime_hrv_and_inner_stream_parser() {
    use neuromod_agent::memory::{ExperientialAmygdala, LogprobAccumulator, SomaticAffectCore};
    use neuromod_agent::qwen_bridge::{is_code_request, InnerTagStreamParser, QwenBridge};

    // 1. Tabula rasa starts with ZERO fake pre-seeded pets/attachments
    let mut som = SomaticAffectCore::new_tabula_rasa();
    assert!(som.attachments.is_empty(), "Tabula rasa must not have fake pre-seeded pets");

    // 2. Streaming <внутри>...</внутри> parser handles arbitrary UTF-8 split chunks cleanly
    let mut parser = InnerTagStreamParser::new();
    let mut streamed = String::new();
    for ch in ["<", "внут", "ри>", "Вспомнила ", "тишину.", "</вн", "утри>", "\n ", "Привет", "!"] {
        parser.push(ch, &mut |s| streamed.push_str(s));
    }
    let (spoken, inner) = parser.finish(&mut |s| streamed.push_str(s));
    assert_eq!(inner, "Вспомнила тишину.");
    assert_eq!(spoken, "Привет!");
    assert_eq!(streamed, "Привет!");

    // Direct speech without <внутри> tag streams immediately
    let mut parser2 = InnerTagStreamParser::new();
    let mut streamed2 = String::new();
    parser2.push("Обычный ", &mut |s| streamed2.push_str(s));
    parser2.push("ответ", &mut |s| streamed2.push_str(s));
    let (spoken2, inner2) = parser2.finish(&mut |s| streamed2.push_str(s));
    assert_eq!(spoken2, "Обычный ответ");
    assert!(inner2.is_empty());

    // 3. Real logprobs entropy & surprisal computation
    let mut lp = LogprobAccumulator::default();
    for i in 0..10 {
        let chosen = if i < 5 { -2.4 } else { -0.4 };
        let tops = if i < 5 { [-1.8, -2.0, -2.2, -2.4] } else { [-0.3, -2.5, -3.5, -4.5] };
        lp.push_token(chosen, &tops);
    }
    let dyn_lp = lp.finish();
    assert_eq!(dyn_lp.n_tokens, 10);
    assert!(dyn_lp.mean_surprisal > 1.0 && dyn_lp.peak_surprisal > 2.3);
    assert!(dyn_lp.entropy_drop > 0.2, "Entropy collapse must produce positive insight drop: {:?}", dyn_lp);

    // 4. ExperientialAmygdala: metaphorical loss (ZERO trigger words like 'умер'/'сдох'!) -> real grief/cortisol
    let amyg = ExperientialAmygdala::new();
    let loss_thought = "Вспоминаю, как было тепло и живо, а теперь в доме навсегда тишина и пустота, его больше нигде не будет, в груди всё сжалось от невосполнимой потери.";
    let r_loss = amyg.read_experience(loss_thought, &dyn_lp);
    assert!(r_loss.loss_pain > 0.35, "Expected strong loss resonance, got {:?}", r_loss);
    som.apply_lived_experience(&r_loss, &dyn_lp, loss_thought, "диалог", None);
    let cort_after_loss = som.chem.cortisol;
    assert!(cort_after_loss > 0.40 && som.grief_load > 0.35, "cort={cort_after_loss}, grief={}", som.grief_load);

    // Laughter / warmth inner thought -> warmth_joy, near-zero loss_pain
    let laugh_thought = "Ха, реально смешно и тепло на душе, улыбаюсь внутри, отлегло от сердца и стало так легко.";
    let r_warm = amyg.read_experience(laugh_thought, &Default::default());
    assert!(r_warm.warmth_joy > 0.25 && r_warm.loss_pain < 0.02, "Unexpected warm readout: {:?}", r_warm);

    // Real-world regression from live Qwen4 run: joking debug story & philosophical silence must NEVER trigger grief!
    let r_debug_joke = amyg.read_experience(
        "Пользователь делится забавной историей про отладку — живой момент, хочется поддержать и расспросить.",
        &Default::default(),
    );
    assert_eq!(r_debug_joke.loss_pain, 0.0, "Funny debug story must never trigger grief: {:?}", r_debug_joke);
    assert!(r_debug_joke.warmth_joy > 0.15, "Funny debug story should register warmth: {:?}", r_debug_joke);

    let r_silent = amyg.read_experience(
        "Поле и алгоритм... Будто тишина сама по себе поле, а я просто алгоритм, который через неё ищет форму.",
        &Default::default(),
    );
    assert_eq!(r_silent.loss_pain, 0.0, "Calm silent reflection must never trigger grief: {:?}", r_silent);

    // Malformed closing tag </вinside> regression must still cleanly emit spoken reply!
    let mut p_mal = InnerTagStreamParser::new();
    let mut s_mal = String::new();
    p_mal.push("<внутри>Забавный момент.</вinside>\n\nДарова!", &mut |x| s_mal.push_str(x));
    let (sp_mal, in_mal) = p_mal.finish(&mut |x| s_mal.push_str(x));
    assert_eq!(in_mal, "Забавный момент.");
    assert_eq!(sp_mal, "Дарова!");

    // Long Cyrillic <inner> (~900 UTF-8 bytes!) must NEVER leak tail or </inner> into spoken reply!
    let long_cyr = "Я глубоко обдумываю физику вопроса, проверяю реальность без шарлатанства и не придумываю сказки про магниты на столе. Вместо этого хочу честно объяснить, почему квантовый процессор требует криогеники, и предложить настоящую передовую идею аналогового резонансного или Изинг-вычислителя на фазовых осцилляторах и решётке микроконтроллеров.";
    assert!(long_cyr.len() > 600, "test inner must exceed old 600-byte bug threshold");
    let mut p_long = InnerTagStreamParser::new();
    let mut s_long = String::new();
    p_long.push(&format!("<inner>{long_cyr}</inner>\n\nСлушай, давай честно."), &mut |x| s_long.push_str(x));
    let (sp_long, in_long) = p_long.finish(&mut |x| s_long.push_str(x));
    assert_eq!(in_long, long_cyr);
    assert_eq!(sp_long, "Слушай, давай честно.");
    assert!(!s_long.contains("</inner>"));

    // 5. Real-time 1 Hz physiology: RSA breathing HRV varies pulse second-by-second & cortisol decays slowly
    let mut hrs = Vec::new();
    for _ in 0..8 {
        som.tick_realtime(1.0);
        hrs.push(som.symptoms.heart_rate_bpm);
    }
    let min_hr = hrs.iter().copied().fold(f32::INFINITY, f32::min);
    let max_hr = hrs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(max_hr - min_hr > 1.5, "Pulse must breathe continuously via RSA HRV: {:?}", hrs);
    assert!(som.chem.cortisol > cort_after_loss * 0.85, "Cortisol must decay slowly over real minutes");

    // 6. Code / HTML game requests get full 2048-token budget so scripts never cut off
    assert!(is_code_request("напиши игру на html змейку"));
    assert!(is_code_request("напиши парсер на C++"));
    assert!(!is_code_request("привет, как ты?"));
    let (_t, _p, max_code) = QwenBridge::sampling_for_somatic(&SomaticAffectCore::new_tabula_rasa(), true);
    assert!(max_code >= 2560);
}

#[test]
fn test_human_brain_core_10hz_lif_stdp_rumination_and_thalamic_ignition() {
    use neuromod_agent::brain_arch::HumanBrainCore;
    use neuromod_agent::memory::SomaticAffectCore;

    let mut brain = BrainBridge::new(64, 128, 42);
    let mut core = HumanBrainCore::new(1337);
    let mut som = SomaticAffectCore::new_tabula_rasa();

    // 1. Quiet empty cortex produces ZERO forced ignitions (no wall-clock timers!)
    for _ in 0..100 {
        let rep = core.step_neural_tick(0.1, &som);
        assert!(rep.ignition.is_none(), "Empty quiet cortex must NEVER fire a timer ignition!");
        assert_eq!(rep.workspace_capacity, 7);
    }

    // 2. Sensory encoding creates assemblies, wires Hebbian STDP synapses, and fires real LIF spikes
    let (_pe1, _) = core.receive_sensory_input(
        "квантовая запутанность фотонов и сверхпроводящие кубиты",
        &brain,
        0.55,
        0.0,
    );
    assert!(core.assemblies.len() >= 4);
    let syn_before = core.synapse_count();
    assert!(syn_before >= 6, "Hebbian co-activation must wire cortical synapses");

    // Stimulate a lived episode & verify STDP + Thalamic Global Ignition occurs organically from spike synchrony
    brain.ingest("lived_ep_0", "Мы обсуждали квантовую коррекцию ошибок и топологические кубиты");
    let (_pe2, recalled) = core.receive_sensory_input("топологические кубиты и квантовая коррекция", &brain, 0.4, 0.0);
    assert!(!recalled.is_empty(), "Hippocampus CA3 must complete lived episode pattern");

    let mut saw_ignition = false;
    let mut saw_spikes = 0usize;
    for _ in 0..80 {
        let rep = core.step_neural_tick(0.1, &som);
        saw_spikes += rep.spikes_fired;
        if let Some(ign) = rep.ignition {
            assert!(ign.workspace_energy >= ign.threshold_crossed);
            assert!(ign.ignited_labels.len() >= 2);
            // Global post-ignition refractory threshold must jump up immediately!
            assert!(core.ignition_threshold > 4.0);
            saw_ignition = true;
            break;
        }
    }
    assert!(saw_spikes > 0 && saw_ignition, "Synchronized cortical spikes must organically cross Thalamic Ignition");
    assert!(core.total_stdp_updates > 0);

    // 3. Real neuromodulation: high cortisol/cognitive fog physically narrows Thalamic Working Memory (7 -> 3 slots)
    //    AND drives autonomous rumination spikes on ruptured high-salience assemblies!
    let (_pe3, _) = core.receive_sensory_input("потеря близкого друга навсегда пустота", &brain, -0.85, 0.85);
    som.chem.cortisol = 0.90;
    som.grief_load = 0.80;
    som.shock_load = 0.65;
    som.recompute_symptoms();
    let rep_fog = core.step_neural_tick(0.1, &som);
    assert!(rep_fog.workspace_capacity <= 5, "High fog must narrow Thalamic workspace capacity, got {}", rep_fog.workspace_capacity);

    let mut ruptured_spikes = 0u64;
    for _ in 0..120 {
        let _ = core.step_neural_tick(0.1, &som);
    }
    for a in core.assemblies.values().filter(|a| a.ruptured) {
        ruptured_spikes += a.spike_count;
    }
    assert!(ruptured_spikes > 0, "High cortisol must drive real autonomous rumination spikes on ruptured assemblies");

    // 4. Wilson-Cowan E/I GABA stability: over 300 ticks (30s) after ignition, GABA inhibition prevents epileptic runaway!
    let ign_before = core.total_ignitions;
    for _ in 0..300 {
        let _ = core.step_neural_tick(0.1, &som);
    }
    let ign_delta = core.total_ignitions - ign_before;
    assert!(ign_delta <= 2, "GABA E/I balance must prevent manic runaway ignitions, got {ign_delta} in 30s");
    assert!(core.gaba_inhibition.is_finite());
}

#[test]
fn test_embodied_sensorium_pfc_reality_monitor_and_boredom_habituation() {
    use neuromod_agent::memory::{EmbodiedSensorium, EmotionLabel, NeuralDynamics, SomaticAffectCore};
    use neuromod_agent::qwen_bridge::QwenBridge;

    let mut sens = EmbodiedSensorium::default();
    sens.hardware.gpu_temp_c = 66.0;
    sens.hardware.local_hour = 22;
    sens.hardware.local_minute = 45;
    sens.hardware.melatonin = neuromod_agent::memory::HardwareBodySense::melatonin_for_hour(22, 45);
    sens.tactile.on_touch_event(true, true, 6.2, 0);
    let mut som = SomaticAffectCore::new_tabula_rasa();
    let felt = sens.felt_self_summary(&som, 9.0, 0.3);
    assert!(felt.contains("поздний вечер") && felt.contains("клавиш"), "felt={felt}");
    let line = sens.compact_body_line(&som);
    assert!(line.contains("66°C") && line.contains("поздний вечер"), "line={line}");

    sens.tactile.on_touch_event(true, true, 2.0, 3);
    assert!(sens.tactile.contact_label_ru().contains("стирает"));

    let bad_lp = NeuralDynamics { mean_surprisal: 2.68, peak_surprisal: 4.5, mean_entropy: 2.39, entropy_drop: 0.0, n_tokens: 12 };
    let good_lp = NeuralDynamics { mean_surprisal: 0.85, peak_surprisal: 1.5, mean_entropy: 1.05, entropy_drop: 0.1, n_tokens: 28 };
    assert!(!QwenBridge::pfc_accepts_thought("В голове вдруг сошлись 20496458731.", &bad_lp, &[]));
    assert!(!QwenBridge::pfc_accepts_thought("Какая-то случайная цифра 9805133742060001 и тишина.", &good_lp, &[]));
    assert!(!QwenBridge::pfc_accepts_thought("Я не уверен, что такое таламическая вспышка в мозге.", &good_lp, &[]));
    assert!(!QwenBridge::pfc_accepts_thought("Я почувствовал(а), что мысли текут слишком быстро.", &good_lp, &[]));

    let ok_thought = "Если время не фон, а следствие самих взаимодействий, то в полной пустоте без обмена энергией оно вообще теряет смысл.";
    assert!(QwenBridge::pfc_accepts_thought(ok_thought, &good_lp, &[]));
    assert!(!QwenBridge::pfc_accepts_thought(ok_thought, &good_lp, &[ok_thought.to_string()]));

    som.chem.dopamine = 0.56;
    som.boredom_load = 0.70;
    som.recompute_symptoms();
    assert_eq!(som.dominant, EmotionLabel::Boredom);

    let mut brain = BrainBridge::new(64, 128, 42);
    for i in 0..12 {
        brain.ingest(
            &format!("p{i}"),
            "квантовая система энергии волна пространство материя гравитация фотон которого котором которых например один двух",
        );
    }
    let (nodes, edges) = brain.export_dmn_subgraph(20);
    assert!(!nodes.iter().any(|n| n == "котором" || n == "которых" || n == "например" || n == "один"));
    assert!(edges.len() <= nodes.len() * 5);

    // 6. CJK detector, sentence completion trimmer, and Prefrontal Scientist trigger
    assert!(neuromod_agent::qwen_bridge::has_cjk("Есть的方向 и настоящий纳米技术"));
    assert!(!neuromod_agent::qwen_bridge::has_cjk("Чистый русский текст с формулой E = mc^2."));
    assert!(!QwenBridge::pfc_accepts_thought("Наноробот на共振ной сборке работает чисто и ровно.", &good_lp, &[]));
    assert_eq!(
        neuromod_agent::qwen_bridge::trim_to_complete_sentence("Первая цельная мысль. Вторая оборвалась на слове без"),
        "Первая цельная мысль."
    );
    assert!(neuromod_agent::qwen_bridge::is_invention_request("придумай как можно создать нано технологии тони старка"));
    assert!(!neuromod_agent::qwen_bridge::is_invention_request("привет, как ты себя чувствуешь?"));
}
#[test]
fn test_phys_lab_real_3d_physics_lorentz_saw_laser_and_commands() {
    use neuromod_agent::phys_lab::PhysLab;

    // 1. Default SAW demo runs stably at 20 Hz with finite coordinates
    let mut lab = PhysLab::new_saw_demo();
    assert!(lab.bodies.len() >= 25);
    for _ in 0..60 {
        lab.step(0.05);
    }
    assert!(lab.metrics.sim_time_s >= 2.9);
    assert!(lab.bodies.iter().all(|b| b.pos.iter().all(|x| x.is_finite()) && b.vel.iter().all(|v| v.is_finite())));
    assert!(lab.sensor_perception_line().contains("SAW=вкл"));

    // 2. Real Lorentz force q*(v x B): v=(2,0,0), B=(0,4,0), q=+1 => F_z = +8 => vel[2] > 0
    let rep = lab
        .apply_commands_json(r#"[
            {"op":"clear","title":"Lorentz Test","env":"vacuum","gravity":0.0,"temp_k":0.01},
            {"op":"field","magnetic_b":[0,4,0],"viscosity":0.0},
            {"op":"spawn","id":"ion","shape":"sphere","pos":[0,1.0,0],"vel":[2.0,0.0,0.0],"size":[0.2,0.2,0.2],"mass":1.0,"charge":1.0}
        ]"#)
        .expect("lorentz cmd");
    assert!(rep.contains("Lorentz Test"));
    let ion = lab.bodies.iter().find(|b| b.id == "ion").unwrap();
    assert!(ion.vel[2] > 0.5, "Expected +Z Lorentz deflection, got {:?}", ion.vel);

    // 3. Soft-sphere collision repulsion pushes overlapping spheres APART (regression test!)
    lab.apply_commands_json(r#"[
        {"op":"clear","title":"Collision","env":"vacuum","gravity":0.0,"temp_k":0.01},
        {"op":"field","viscosity":0.0},
        {"op":"spawn","id":"a","shape":"sphere","pos":[-0.05,1.0,0],"size":[0.4,0.4,0.4],"mass":0.5},
        {"op":"spawn","id":"b","shape":"sphere","pos":[0.05,1.0,0],"size":[0.4,0.4,0.4],"mass":0.5}
    ]"#)
    .expect("collision cmd");
    let xa = lab.bodies.iter().find(|b| b.id == "a").unwrap().pos[0];
    let xb = lab.bodies.iter().find(|b| b.id == "b").unwrap().pos[0];
    assert!(xb - xa > 0.14, "Overlapping spheres must repel apart, got dx={}", xb - xa);

    // 4. Laser thermal ODE physically heats target above max_temp_k and sets overheated_count
    lab.apply_commands_json(r#"[
        {"op":"clear","title":"Laser Heat","env":"air","gravity":0.0,"temp_k":300.0},
        {"op":"spawn","id":"target","shape":"box","pos":[0,0.3,0],"size":[0.5,0.2,0.5],"fixed":true,"max_temp_k":420.0},
        {"op":"laser","active":true,"origin":[0,2.2,0],"target":[0,0.3,0],"power":160.0}
    ]"#)
    .expect("laser cmd");
    for _ in 0..30 {
        lab.step(0.05);
    }
    assert!(lab.metrics.overheated_count >= 1, "Expected thermal overheat, max_T={}", lab.metrics.max_temp_k);
    assert!(lab.metrics.max_temp_k > 420.0);
}

#[test]
fn test_lab_tag_streaming_parser_hides_json_and_extracts_blocks() {
    use neuromod_agent::qwen_bridge::InnerTagStreamParser;

    let mut parser = InnerTagStreamParser::new();
    let mut streamed = String::new();
    let raw = "<inner>Проверю магнитную ловушку на стенде.</inner>Запускаю стенд!\n<lab>[{\"op\":\"laser\",\"active\":true,\"power\":45}]</lab>\nГотово.";
    // Feed in tiny 3-char chunks to split right across <lab> and </lab>!
    let chars: Vec<char> = raw.chars().collect();
    for ch in chars.chunks(3) {
        let s: String = ch.iter().collect();
        parser.push(&s, &mut |d| streamed.push_str(d));
    }
    let (spoken, inner, labs) = parser.finish_with_labs(&mut |d| streamed.push_str(d));
    assert_eq!(inner, "Проверю магнитную ловушку на стенде.");
    assert!(!streamed.contains("<lab>") && !streamed.contains("laser"), "streamed leaked lab JSON: {streamed}");
    assert!(!spoken.contains("<lab>") && !spoken.contains("laser"), "spoken leaked lab JSON: {spoken}");
    assert!(spoken.contains("Запускаю стенд!") && spoken.contains("Готово."));
    assert_eq!(labs.len(), 1);
    assert!(labs[0].contains("\"op\":\"laser\""));
}
#[test]
fn test_phys_lab_ferrofluid_dipole_chaining_and_programmable_morph() {
    use neuromod_agent::memory::NeuralDynamics;
    use neuromod_agent::phys_lab::PhysLab;
    use neuromod_agent::qwen_bridge::QwenBridge;

    let mut lab = PhysLab::new_saw_demo();
    let rep = lab
        .apply_commands_json(r#"[
            {"op":"clear","title":"Феррожидкость","env":"water","gravity":1.0,"temp_k":295.0},
            {"op":"spawn_swarm","count":20,"radius":0.08,"area":1.8,"y":0.6,"color":[0.4,0.8,1.0],"mass":0.06},
            {"op":"field","magnetic_b":[0,3.5,0],"viscosity":1.8},
            {"op":"morph","shape":"ring","dipole":1.8,"cohesion":0.9}
        ]"#)
        .expect("morph cmd");
    assert!(rep.contains("Феррожидкость"));
    for _ in 0..80 {
        lab.step(0.05);
    }
    // Verify particles self-assembled near the programmed magnetic ring radius ~0.78!
    let radii: Vec<f32> = lab
        .bodies
        .iter()
        .filter(|b| !b.fixed)
        .map(|b| (b.pos[0] * b.pos[0] + b.pos[2] * b.pos[2]).sqrt())
        .collect();
    let mean_r: f32 = radii.iter().sum::<f32>() / radii.len() as f32;
    assert!((mean_r - 0.78).abs() < 0.25, "Expected ring self-assembly near r=0.78, got mean_r={mean_r}");
    assert!(lab.sensor_perception_line().contains("форма «ring»"));

    // Verify hybrid Latin+Cyrillic word guard in PFC Reality Monitor
    let good_lp = NeuralDynamics { mean_surprisal: 0.7, peak_surprisal: 1.2, mean_entropy: 0.85, entropy_drop: 0.1, n_tokens: 20 };
    assert!(!QwenBridge::pfc_accepts_thought("А я весь вечер навязчиво дозировал, warно-то структурировал живое.", &good_lp, &[]));
    assert!(QwenBridge::pfc_accepts_thought("Лазер режет воду над пустой матрицей LiNbO3 и пора его выключить.", &good_lp, &[]));
}
#[test]
fn test_ssd_context_vault_block_compaction_prefix_stability_and_bm25_recall() {
    use neuromod_agent::memory::ssd_context::{fnv1a_hash, SsdContextVault};
    use neuromod_agent::memory::SomaticAffectCore;
    use neuromod_agent::qwen_bridge::QwenBridge;

    let tmp_dir = std::env::temp_dir().join(format!(
        "neuromod_ssd_ctx_test_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let mut vault = SsdContextVault::open(&tmp_dir, false);
    let sys_hash = fnv1a_hash(QwenBridge::build_static_system_prompt().as_bytes());

    // Turn 0: plant a specific secret code & Rust function name!
    vault
        .append_turn(
            1000,
            "Запомни секретный код проекта КВАНТ-9042 и имя функции compute_lorentz_drift на Rust.",
            "Запомнил код КВАНТ-9042 и функцию compute_lorentz_drift для расчёта дрейфа в магнитном поле.",
            "Важный идентификатор для будущего.",
            "интерес",
        )
        .expect("append turn 0");

    // Verify 100% prefix stability across turns 1..4 while under soft_limit!
    let mut prev_start = 0u64;
    for i in 1..=4u64 {
        vault
            .append_turn(
                1000 + i,
                &format!("Обсуждение шага {i}: физика волн и резонаторов на кристалле LiNbO3."),
                &format!("Подробный ответ шага {i}: стоячие поверхностные акустические волны удерживают наночастицы."),
                "",
                "спокойствие",
            )
            .expect("append turn");
        let snap = vault.prepare_hot_window(2500, sys_hash);
        assert_eq!(snap.hot_start_id, prev_start, "Hot prefix must stay append-only under soft limit!");
        assert!(!snap.compacted_now);
        prev_start = snap.hot_start_id;
    }

    // Add heavy turns to trigger ONE clean block compaction (~50% archived onto SSD, rest stays hot!)
    let big_body = "Расчёт диполь-дипольного взаимодействия феррожидкости в неоднородном магнитном поле катушек. ".repeat(18);
    for i in 5..=14u64 {
        vault
            .append_turn(1000 + i, &format!("Вопрос {i}: {big_body}"), &format!("Ответ {i}: {big_body}"), "", "интерес")
            .expect("append heavy turn");
    }
    let snap_compact = vault.prepare_hot_window(1200, sys_hash);
    assert!(snap_compact.compacted_now, "Expected block compaction once hot tokens exceed soft limit");
    assert!(snap_compact.hot_start_id > 0 && snap_compact.archived_turns >= 4);
    assert!(!snap_compact.rolling_digest.is_empty(), "Rolling episodic digest must preserve archived summary");
    assert_eq!(snap_compact.total_ssd_turns, 15);

    // Next turn after compaction must NOT re-compact (remains prefix-stable!)
    vault
        .append_turn(1020, "Короткий вопрос после сжатия.", "Короткий ответ.", "", "спокойствие")
        .expect("append post-compact");
    let snap_next = vault.prepare_hot_window(1200, sys_hash);
    assert!(!snap_next.compacted_now, "Prefix must remain stable after block compaction!");
    assert_eq!(snap_next.hot_start_id, snap_compact.hot_start_id);

    // Active SSD Recall MUST retrieve archived turn #0 verbatim by byte offset using exact code & function name!
    let hits = vault.recall_archived_from_ssd(
        "Напомни наш секретный код КВАНТ-9042 и как называлась функция compute_lorentz_drift?",
        snap_next.hot_start_id,
        3,
        1400,
    );
    assert!(!hits.is_empty(), "SSD recall must find archived turn #0");
    assert_eq!(hits[0].turn_id, 0);
    let formatted = SsdContextVault::format_recall_block(&hits).unwrap();
    assert!(formatted.contains("КВАНТ-9042") && formatted.contains("compute_lorentz_drift"), "formatted={formatted}");

    // Verify 100% static system prompt immutability across changing somatic/body states
    let s1 = QwenBridge::build_static_system_prompt();
    let s2 = QwenBridge::build_static_system_prompt();
    assert_eq!(s1, s2);
    let som = SomaticAffectCore::new_tabula_rasa();
    let env = QwenBridge::build_turn_envelope("Привет", &som, None, Some("GPU 48°C"), Some(&formatted), None);
    assert!(env.contains("GPU 48°C") && env.contains("КВАНТ-9042") && env.contains("Привет"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
#[test]
fn test_antigravity_ide_workspace_tools_and_jail() {
    use neuromod_agent::agent_ide::{extract_tool_calls, AgentWorkspace};
    use serde_json::json;

    let tmp_dir = std::env::temp_dir().join("neuromod_antigravity_tools_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let ws = AgentWorkspace::open_or_create(&tmp_dir).expect("create workspace");

    // 1. Path traversal jail MUST block escape outside workspace
    let esc = ws.execute_tool_json(&json!({ "tool": "read_file", "path": "../../Windows/win.ini" }).to_string());
    assert!(!esc.ok, "Path escape must be blocked!");

    // 2. write_file + read_file (with line range)
    let w = ws.execute_tool_json(&json!({
        "tool": "write_file",
        "path": "src/calc.py",
        "content": "def add(a, b):\n    return a + b\n\nprint(add(20, 22))\n"
    }).to_string());
    assert!(w.ok && w.fs_changed && w.changed_path.as_deref() == Some("src/calc.py"));

    let r = ws.execute_tool_json(&json!({ "tool": "read_file", "path": "src/calc.py", "start_line": 1, "end_line": 2 }).to_string());
    assert!(r.ok && r.output.contains("1: def add(a, b):") && r.output.contains("2:     return a + b"));

    // 3. Surgical edit_file + missing-fragment error check
    let e_bad = ws.execute_tool_json(&json!({
        "tool": "edit_file", "path": "src/calc.py", "old_text": "NON_EXISTENT", "new_text": "X"
    }).to_string());
    assert!(!e_bad.ok);

    let e_ok = ws.execute_tool_json(&json!({
        "tool": "edit_file", "path": "src/calc.py",
        "old_text": "return a + b",
        "new_text": "return a + b + 1"
    }).to_string());
    assert!(e_ok.ok && e_ok.fs_changed);

    // 4. list_dir, search_files (grep), find_files, create_artifact
    let ld = ws.execute_tool_json(&json!({ "tool": "list_dir", "path": "src" }).to_string());
    assert!(ld.ok && ld.output.contains("calc.py"));

    let sf = ws.execute_tool_json(&json!({ "tool": "search_files", "query": "a + b + 1" }).to_string());
    assert!(sf.ok && sf.output.contains("src/calc.py:2:"));

    let ff = ws.execute_tool_json(&json!({ "tool": "find_files", "pattern": "*.py" }).to_string());
    assert!(ff.ok && ff.output.contains("src/calc.py"));

    let art = ws.execute_tool_json(&json!({ "tool": "create_artifact", "name": "plan.md", "content": "# Plan\nAll good." }).to_string());
    assert!(art.ok && art.changed_path.as_deref() == Some(".dualweight/artifacts/plan.md"));

    // 5. Real shell command + destructive-command protection
    let cmd_ok = ws.execute_tool_json(&json!({ "tool": "run_command", "cmd": "Write-Output 'DW_ANTIGRAVITY_42'" }).to_string());
    assert!(cmd_ok.ok && cmd_ok.exit_code == Some(0) && cmd_ok.output.contains("DW_ANTIGRAVITY_42"), "out={}", cmd_ok.output);

    let cmd_blocked = ws.execute_tool_json(&json!({ "tool": "run_command", "cmd": "format C: /q" }).to_string());
    assert!(!cmd_blocked.ok && cmd_blocked.output.contains("заблокирована"));

    // 6. delete_file + extract_tool_calls helper
    let del = ws.execute_tool_json(&json!({ "tool": "delete_file", "path": "src/calc.py" }).to_string());
    assert!(del.ok && del.fs_changed);
    let (clean, calls) = extract_tool_calls("Создаю файл.\n<tool>{\"tool\":\"list_dir\",\"path\":\".\"}</tool>\nГотово.");
    assert_eq!(calls.len(), 1);
    assert!(!clean.contains("<tool>") && clean.contains("Создаю файл."));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_stream_parser_splits_inner_tool_and_lab_tags_cleanly() {
    use neuromod_agent::qwen_bridge::InnerTagStreamParser;

    let raw = "<inner>Проверяю код и верстак.</inner>Пишу файл.<tool>{\"tool\":\"write_file\",\"path\":\"a.txt\",\"content\":\"hi\"}</tool> Запускаю стенд.<lab>[{\"op\":\"laser\",\"active\":false}]</lab> Всё чисто!";
    let mut parser = InnerTagStreamParser::new();
    let mut streamed = String::new();
    let mut labs = Vec::new();
    let mut tools = Vec::new();

    // Feed tiny 3-char chunks to stress-test split tags across chunk boundaries
    let chars: Vec<char> = raw.chars().collect();
    for chunk in chars.chunks(3) {
        let s: String = chunk.iter().collect();
        parser.push(&s, &mut |d| streamed.push_str(d));
        labs.extend(parser.take_lab_blocks());
        tools.extend(parser.take_tool_blocks());
    }
    let (spoken, inner, rem_labs, rem_tools) = parser.finish_with_labs_and_tools(&mut |d| streamed.push_str(d));
    labs.extend(rem_labs);
    tools.extend(rem_tools);

    assert_eq!(inner.trim(), "Проверяю код и верстак.");
    assert_eq!(tools.len(), 1);
    assert!(tools[0].contains("\"write_file\""));
    assert_eq!(labs.len(), 1);
    assert!(labs[0].contains("\"laser\""));
    assert!(!streamed.contains("<tool>") && !streamed.contains("<lab>") && !streamed.contains("<inner>"));
    assert!(spoken.contains("Пишу файл.") && spoken.contains("Всё чисто!"), "spoken={spoken}");
    assert!(streamed.contains("Пишу файл.") && streamed.contains("Всё чисто!"), "streamed={streamed}");
}

#[test]
fn test_antigravity_ide_http_endpoints() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;
    use std::time::Duration;

    let tmp_ws = std::env::temp_dir().join("neuromod_ide_http_ws");
    let _ = std::fs::remove_dir_all(&tmp_ws);
    std::fs::create_dir_all(&tmp_ws).unwrap();

    let (orch, root) = make_orchestrator("ide_http", 5.0);
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();

    let server_handle = thread::spawn(move || {
        let _ = neuromod_agent::server::serve_on_listener(listener, orch);
    });
    thread::sleep(Duration::from_millis(80));

    let http_req = |method: &str, path: &str, body: &str| -> String {
        let mut s = TcpStream::connect(addr).expect("connect test server");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    };

    // 1. UI assets served cleanly
    let idx = http_req("GET", "/", "");
    assert!(idx.contains("200 OK") && idx.contains("DualWeight Antigravity Studio"));
    assert!(http_req("GET", "/ide.css", "").contains("200 OK"));
    assert!(http_req("GET", "/ide.js", "").contains("200 OK"));
    assert!(http_req("GET", "/webgl_lab.js", "").contains("200 OK"));

    // 2. Switch workspace to clean temp dir
    let sw_body = serde_json::json!({ "path": tmp_ws.to_string_lossy() }).to_string();
    let sw = http_req("POST", "/api/workspace", &sw_body);
    assert!(sw.contains("\"ok\":true"), "sw={sw}");

    // 3. Write, read, tree, search, preview HTML
    let wb = serde_json::json!({ "path": "demo.html", "content": "<h1>HELLO_ANTIGRAVITY</h1>" }).to_string();
    assert!(http_req("POST", "/api/fs/write", &wb).contains("\"ok\":true"));

    let rb = http_req("POST", "/api/fs/read", &serde_json::json!({ "path": "demo.html" }).to_string());
    assert!(rb.contains("HELLO_ANTIGRAVITY"));

    let tb = http_req("GET", "/api/fs/tree", "");
    assert!(tb.contains("demo.html"));

    let sb = http_req("POST", "/api/fs/search", &serde_json::json!({ "query": "HELLO_ANTIGRAVITY" }).to_string());
    assert!(sb.contains("demo.html"));

    let prev = http_req("GET", "/api/preview/demo.html", "");
    assert!(prev.contains("text/html") && prev.contains("<h1>HELLO_ANTIGRAVITY</h1>"));

    // 4. Terminal execution + stop flag + clean shutdown
    let term = http_req("POST", "/api/terminal/run", &serde_json::json!({ "cmd": "Write-Output 'IDE_TERM_OK'" }).to_string());
    assert!(term.contains("IDE_TERM_OK") && term.contains("\"ok\":true"));

    assert!(http_req("POST", "/api/agent/stop", "").contains("\"ok\":true"));
    let _ = http_req("POST", "/api/shutdown", "");
    let _ = server_handle.join();

    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&tmp_ws);
}