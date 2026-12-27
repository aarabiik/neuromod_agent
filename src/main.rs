//! Fast native Rust CLI for neuromod_agent: train-chat, interactive, ontogenesis, autonomous, bench.

use neuromod_agent::loop_engine::{AgentOrchestrator, SleepConfig};
use neuromod_agent::memory::{AffectiveMemory, BrainBridge, EndocrineCore};
use neuromod_agent::model::{AgentTokenizer, DualWeightConfig, DualWeightLM, ExpertBank};
use neuromod_agent::nn::{gpu_device_name, set_compute_mode, ComputeMode};
use neuromod_agent::sandbox::build_default_registry;
use neuromod_agent::training::{
    load_saved_model_config, run_full_chat_training, run_stem_training, ChatTrainConfig, OntogenesisConfig, StemTrainConfig,
};
use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct CliArgs {
    command: String,
    state_dir: Option<PathBuf>,
    device: ComputeMode,
    small: bool,
    load_legacy_kb: bool,
    resume: bool,
    no_delay: bool,
    steps: usize,
    pretrain_steps: usize,
    sft_steps: usize,
    batch_size: usize,
    seq_len: usize,
    cycles: usize,
    awake_per_cycle: usize,
    fatigue_max: f32,
    max_articles: usize,
    no_fetch: bool,
    compact: bool,
    port: u16,
    qwen4: bool,
    cpu_moe: Option<usize>,
    ctx_size: Option<usize>,
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = env::args().collect();
    let mut cli = CliArgs {
        command: args.get(1).cloned().unwrap_or_else(|| "help".to_string()),
        state_dir: None,
        device: ComputeMode::Auto,
        small: false,
        load_legacy_kb: false,
        resume: false,
        no_delay: false,
        steps: 24,
        pretrain_steps: 1200,
        sft_steps: 700,
        batch_size: 16,
        seq_len: 192,
        cycles: 3,
        awake_per_cycle: 4,
        fatigue_max: 8.0,
        max_articles: 1200,
        no_fetch: false,
        compact: false,
        port: 8765,
        qwen4: false,
        cpu_moe: None,
        ctx_size: None,
    };
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--state-dir" if i + 1 < args.len() => { cli.state_dir = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--device" if i + 1 < args.len() => {
                cli.device = match args[i + 1].as_str() {
                    "cpu" => ComputeMode::Cpu,
                    "gpu" => ComputeMode::Gpu,
                    _ => ComputeMode::Auto,
                };
                i += 2;
            }
            "--small" => { cli.small = true; i += 1; }
            "--load-legacy-kb" => { cli.load_legacy_kb = true; i += 1; }
            "--resume" => { cli.resume = true; i += 1; }
            "--no-delay" => { cli.no_delay = true; i += 1; }
            "--steps" if i + 1 < args.len() => { cli.steps = args[i + 1].parse().unwrap_or(24); i += 2; }
            "--pretrain-steps" if i + 1 < args.len() => { cli.pretrain_steps = args[i + 1].parse().unwrap_or(1200); i += 2; }
            "--sft-steps" if i + 1 < args.len() => { cli.sft_steps = args[i + 1].parse().unwrap_or(700); i += 2; }
            "--batch-size" if i + 1 < args.len() => { cli.batch_size = args[i + 1].parse().unwrap_or(16); i += 2; }
            "--seq-len" if i + 1 < args.len() => { cli.seq_len = args[i + 1].parse().unwrap_or(192); i += 2; }
            "--cycles" if i + 1 < args.len() => { cli.cycles = args[i + 1].parse().unwrap_or(3); i += 2; }
            "--awake-per-cycle" if i + 1 < args.len() => { cli.awake_per_cycle = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--fatigue-max" if i + 1 < args.len() => { cli.fatigue_max = args[i + 1].parse().unwrap_or(8.0); i += 2; }
            "--max-articles" if i + 1 < args.len() => { cli.max_articles = args[i + 1].parse().unwrap_or(1200); i += 2; }
            "--no-fetch" => { cli.no_fetch = true; i += 1; }
            "--compact" => { cli.compact = true; i += 1; }
            "--port" if i + 1 < args.len() => { cli.port = args[i + 1].parse().unwrap_or(8765); i += 2; }
            "--qwen4" => { cli.qwen4 = true; i += 1; }
            "--cpu-moe" if i + 1 < args.len() => { cli.cpu_moe = args[i + 1].parse().ok(); i += 2; }
            "--ctx" if i + 1 < args.len() => { cli.ctx_size = args[i + 1].parse().ok(); i += 2; }
            _ => { i += 1; }
        }
    }
    cli
}

fn default_legacy_kb() -> Option<PathBuf> {
    let c1 = PathBuf::from("../event_driven_brain/data/knowledge.ebk");
    if c1.exists() { return Some(c1); }
    let c2 = PathBuf::from(r"C:\Users\kamil\.gemini\antigravity\scratch\event_driven_brain\data\knowledge.ebk");
    if c2.exists() { return Some(c2); }
    None
}

fn resolve_state_dir(cli: &CliArgs) -> PathBuf {
    if let Some(p) = &cli.state_dir {
        return p.clone();
    }
    // For interactive mode, prefer trained DualWeight-STEM (Physics+Python) if present, else DualWeight-RU!
    if (cli.command == "interactive" || cli.command == "serve") && !cli.small {
        if Path::new("agent_state_stem/checkpoints").exists() {
            return PathBuf::from("agent_state_stem");
        }
        if Path::new("agent_state_chat/checkpoints").exists() {
            return PathBuf::from("agent_state_chat");
        }
    }
    PathBuf::from("agent_state")
}

fn build_agent(cli: &CliArgs) -> Result<AgentOrchestrator, String> {
    set_compute_mode(cli.device);
    let state_dir = resolve_state_dir(cli);
    std::fs::create_dir_all(&state_dir).map_err(|e| e.to_string())?;

    let cfg = if let Some(saved_cfg) = load_saved_model_config(&state_dir) {
        saved_cfg
    } else if cli.small {
        DualWeightConfig::small_for_tests(512)
    } else {
        DualWeightConfig::default()
    };

    let tok_path = state_dir.join("tokenizer.json");
    let tokenizer = if tok_path.exists() {
        AgentTokenizer::load(&tok_path)?
    } else {
        let t = AgentTokenizer::train(cfg.vocab_size, &[]);
        t.save(&tok_path)?;
        t
    };

    let model = DualWeightLM::new(cfg.clone(), 42)?;
    let endocrine = EndocrineCore::new(cli.fatigue_max);
    let memory = AffectiveMemory::open(state_dir.join("affective_memory.bin"))?;
    let mut brain_raw = BrainBridge::new(cfg.d_model, 128, 42);
    if cli.load_legacy_kb {
        if let Some(ebk) = default_legacy_kb() {
            let loaded = brain_raw.load_event_driven_kb(&ebk, 500)?;
            println!("[BrainBridge] Loaded {loaded} passages from {}", ebk.display());
        }
    }
    let brain = Arc::new(Mutex::new(brain_raw));
    let registry = build_default_registry(Path::new("sandbox/workspace"), brain.clone(), 10.0, true, None)?;
    let mut expert_bank = ExpertBank::new(state_dir.join("experts"), cfg.clone(), 4)?;
    expert_bank.ensure_default_experts(&model)?;

    let mut orch = AgentOrchestrator::new(
        model, tokenizer, endocrine, memory, brain, registry,
        Path::new("eval_benchmarks"), state_dir.join("checkpoints"),
        Some(expert_bank), SleepConfig::default(),
        Some(state_dir.join("metrics.jsonl")), 8, 0.45,
    )?;

    let existing = orch.checkpoints.list_checkpoints();
    if let Some(latest) = existing.last().cloned() {
        let mut b = orch.brain.lock().map_err(|_| "Brain lock poisoned")?;
        orch.checkpoints.restore(&latest, &mut orch.model, &mut orch.endocrine, &mut b, &mut orch.ewc)?;
        println!(
            "[DualCheckpoint] Restored '{latest}' from {} (params={}, kb={:?})",
            state_dir.display(),
            orch.model.trainable_param_count(),
            b.stats()
        );
    }
    Ok(orch)
}

fn looks_like_tool_command(inp: &str) -> bool {
    let lc = inp.to_lowercase();
    lc.starts_with("/tool ")
        || lc.contains("codeexec")
        || lc.contains("filewrite")
        || lc.contains("fileread")
        || lc.contains("websearch")
        || lc.contains("запусти код")
        || lc.contains("выполни код")
        || lc.contains("запиши в файл")
        || lc.contains("прочитай файл")
}

fn run_bench() {
    println!("=== neuromod_agent Pure-Rust Speed Benchmark ===");
    println!("GPU adapter: {:?}", gpu_device_name());
    let m = 256usize;
    let k = 384usize;
    let n = 1024usize;
    let a: Vec<f32> = (0..m * k).map(|i| ((i % 97) as f32) * 0.01).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i % 89) as f32) * 0.01).collect();
    let mut c_cpu = vec![0.0f32; m * n];
    let mut c_gpu = vec![0.0f32; m * n];

    let t0 = Instant::now();
    neuromod_agent::nn::gemm::cpu_sgemm(m, k, n, false, false, &a, &b, &mut c_cpu, false);
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    println!("CPU Rayon SGEMM [{m}x{k}]x[{k}x{n}]: {cpu_ms:.2} ms ({:.1} GFLOP/s)", flops / (cpu_ms * 1e6));

    if let Some(gpu) = neuromod_agent::nn::gemm::gpu_engine() {
        let _ = gpu.sgemm(m, k, n, false, false, &a, &b, &mut c_gpu, false);
        let t1 = Instant::now();
        gpu.sgemm(m, k, n, false, false, &a, &b, &mut c_gpu, false).unwrap();
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let max_err = c_cpu.iter().zip(c_gpu.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!("GPU Vulkan SGEMM [{m}x{k}]x[{k}x{n}]: {gpu_ms:.2} ms ({:.1} GFLOP/s, max_err={max_err:.2e})", flops / (gpu_ms * 1e6));
        if let Ok(vram_gflops) = gpu.bench_vram_tflops(2048, 384, 1024, 40) {
            println!("GPU Vulkan VRAM-resident SGEMM [2048x384]x[384x1024]: {vram_gflops:.1} GFLOP/s");
        }
    }

    let cfg = DualWeightConfig::default();
    let mut model = DualWeightLM::new(cfg, 42).unwrap();
    println!(
        "DualWeight-25M: trainable_W_slow={} ({:.1} MB FP32), W_fast={} ({:.2} MB)",
        model.trainable_param_count(),
        (model.trainable_param_count() * 4) as f64 / (1024.0 * 1024.0),
        model.fast_weight_param_count(),
        (model.fast_weight_param_count() * 4) as f64 / (1024.0 * 1024.0),
    );
    let ids: Vec<usize> = (0..16).map(|i| 11 + i).collect();
    let _ = model.forward_infer(&ids, 1, ids.len(), Some(&[0.1; 6]), None, None, None, None, true, true);
    let mut kv = neuromod_agent::model::KvCache::new(model.config.n_layers);
    let t2 = Instant::now();
    let _ = model.forward_infer(&ids, 1, ids.len(), Some(&[0.1; 6]), None, None, None, Some(&mut kv), true, true);
    let prefill_ms = t2.elapsed().as_secs_f64() * 1000.0;
    println!("DualWeight-25M 16-tok prefill: {prefill_ms:.2} ms ({:.1} tok/s)", 16.0 / (prefill_ms / 1000.0));

    let t3 = Instant::now();
    let decode_steps = 16usize;
    for step in 0..decode_steps {
        let tok = [20 + step];
        let _ = model.forward_infer(&tok, 1, 1, Some(&[0.1; 6]), None, None, None, Some(&mut kv), true, true);
    }
    let decode_ms = t3.elapsed().as_secs_f64() * 1000.0;
    println!(
        "DualWeight-25M KV-cache decode ({decode_steps} toks): {:.2} ms/tok ({:.1} tok/s)",
        decode_ms / decode_steps as f64,
        (decode_steps as f64) / (decode_ms / 1000.0)
    );
}

fn main() {
    let cli = parse_args();
    match cli.command.as_str() {
        "bench" => run_bench(),
        "bench-100m" => {
            println!("=== DualWeight-100M GTX 1060 6GB VRAM Feasibility Benchmark ===");
            let cfg = DualWeightConfig::scale_100m(6144);
            let model = DualWeightLM::new(cfg, 42).expect("100M init failed");
            let pcnt = model.trainable_param_count();
            println!("DualWeight-100M: trainable={} params ({:.1} MB FP32 weights, ~{:.2} GB train state)",
                pcnt, (pcnt * 4) as f64 / 1048576.0, (pcnt * 16) as f64 / 1073741824.0);
            let mut tr = neuromod_agent::nn::GpuTrainer::new(&model, 4, 128).expect("GpuTrainer 100M failed");
            let ids: Vec<u32> = (0..4 * 128).map(|i| (i * 17 % 6144) as u32).collect();
            let tgts: Vec<i32> = ids.iter().map(|&x| ((x + 1) % 6144) as i32).collect();
            let l0 = tr.train_step(&ids, &tgts, 1e-4, 0.01, 1.0).expect("100M warmup failed");
            let t0 = Instant::now();
            let l1 = tr.train_step(&ids, &tgts, 1e-4, 0.01, 1.0).expect("100M step failed");
            let dt = t0.elapsed().as_secs_f64();
            let tps = (4 * 128) as f64 / dt;
            let days_2b = 2_000_000_000.0 / tps / 86400.0;
            println!("GTX 1060 6GB 100M step: {:.1} ms => {:.0} tok/s (loss {:.4} -> {:.4}) | Chinchilla 2B tokens ETA: {:.1} days",
                dt * 1000.0, tps, l0, l1, days_2b);
        }
        "train-stem" => {
            set_compute_mode(cli.device);
            let mut scfg = StemTrainConfig::default();
            if let Some(sd) = cli.state_dir {
                scfg.state_dir = sd;
            }
            scfg.pretrain_steps = cli.pretrain_steps;
            scfg.sft_steps = cli.sft_steps;
            if cli.batch_size != 16 {
                scfg.batch_size = cli.batch_size;
            }
            if cli.seq_len != 192 {
                scfg.seq_len = cli.seq_len;
            }
            scfg.target_physics_articles = cli.max_articles;
            scfg.fetch_physics_wiki = !cli.no_fetch;
            scfg.compact_model = cli.compact;
            scfg.resume = cli.resume;
            run_stem_training(&scfg).expect("STEM (Physics + Python) training failed");
        }
        "train-chat" => {
            set_compute_mode(cli.device);
            let mut tcfg = ChatTrainConfig::default();
            if let Some(sd) = cli.state_dir {
                tcfg.state_dir = sd;
            }
            tcfg.pretrain_steps = cli.pretrain_steps;
            tcfg.sft_steps = cli.sft_steps;
            tcfg.batch_size = cli.batch_size;
            tcfg.seq_len = cli.seq_len;
            tcfg.resume = cli.resume;
            run_full_chat_training(&tcfg).expect("Chat training failed");
        }
        "ontogenesis" => {
            let mut orch = build_agent(&cli).expect("Failed building agent");
            println!(
                "[DualWeightLM] trainable={}, W_fast={}, gpu={:?}",
                orch.model.trainable_param_count(),
                orch.model.fast_weight_param_count(),
                gpu_device_name()
            );
            let cfg = OntogenesisConfig { steps: cli.steps, ..Default::default() };
            let t0 = Instant::now();
            let rep = orch.bootstrap_ontogenesis(&cfg, &[]).expect("Ontogenesis failed");
            let mut meta = BTreeMap::new();
            meta.insert("final_loss".into(), format!("{:.4}", rep.final_loss));
            let b = orch.brain.lock().unwrap();
            let ckpt = orch.checkpoints.save(&orch.model, &orch.endocrine, &b, &orch.ewc, Some("ontogenesis"), meta).unwrap();
            println!(
                "[Ontogenesis] steps={} ({:.2}s) loss: {:.4} -> {:.4} | anchors={} kb_facts={} | saved={}",
                rep.steps, t0.elapsed().as_secs_f64(), rep.initial_loss, rep.final_loss,
                rep.anchors_added, rep.kb_facts_added, ckpt.path.display()
            );
            if let Some(m) = &orch.baseline_metrics {
                println!("[Baseline EVAL] S_total={:.4} (reg={:.4}, exec={:.4}, kb={:.4})",
                    m.s_total, m.s_regression, m.s_exec, m.s_kb_frontier);
            }
        }
        "autonomous" => {
            let mut orch = build_agent(&cli).expect("Failed building agent");
            if orch.memory.count_stats().anchors == 0 {
                println!("[Autonomous] Running quick Ontogenesis bootstrap...");
                let cfg = OntogenesisConfig { steps: 10, ..Default::default() };
                orch.bootstrap_ontogenesis(&cfg, &[]).expect("Ontogenesis failed");
            }
            let logs = orch.run_autonomous(cli.cycles, cli.awake_per_cycle).expect("Autonomous failed");
            for l in logs {
                let m = &l.decision.metrics_new;
                println!(
                    "[Cycle {}] awake_eps={} committed={} S_total={:.4} (reg={:.4}, exec={:.4}, kb={:.4}) rust={:?} mem={:?}",
                    l.cycle_idx, l.awake_episodes, l.decision.committed,
                    m.s_total, m.s_regression, m.s_exec, m.s_kb_frontier, l.rust_stats, l.memory_stats
                );
            }
        }
        "serve" => {
            let mut serve_cli = cli;
            serve_cli.device = ComputeMode::Cpu;
            let orch = build_agent(&serve_cli).expect("Failed building agent for web UI");
            let qwen = if serve_cli.qwen4 {
                let mut qcfg = neuromod_agent::qwen_bridge::QwenConfig::default();
                if let Some(m) = serve_cli.cpu_moe { qcfg.n_cpu_moe = m; }
                if let Some(cs) = serve_cli.ctx_size { qcfg.ctx_size = cs; }
                Some(neuromod_agent::qwen_bridge::QwenBridge::start(qcfg).expect("Failed to start Qwen4-35B-A3B"))
            } else {
                None
            };
            neuromod_agent::server::run_web_server(orch, serve_cli.port, qwen).expect("Web UI server failed");
        }
        "interactive" => {
            let mut orch = build_agent(&cli).expect("Failed building agent");
            println!("neuromod_agent (100% Pure Rust DualWeight + SomaticAffectCore)");
            println!("Команды: /py <задача> (нейросеть пишет Python + проверка в Py3.12), /invent-py <a->b, ...>, /dream <тема>, /body, /bond, /tool, /sleep, /quit");
            let stdin = io::stdin();
            let mut history: Vec<(String, String)> = Vec::new();
            let mut turn_idx = 0u64;
            let no_delay = cli.no_delay;
            loop {
                print!("you> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
                let inp = line.trim();
                if inp.is_empty() { continue; }
                if inp == "/quit" || inp == "/exit" { break; }
                if inp == "/clear" {
                    history.clear();
                    println!("[История диалога очищена]");
                    continue;
                }
                if inp == "/body" {
                    println!("{}", orch.somatic.detailed_panel());
                    continue;
                }
                if let Some(rest) = inp.strip_prefix("/bond ") {
                    let mut parts = rest.trim().splitn(2, ' ');
                    if let Some(name) = parts.next() {
                        let mem = parts.next().map(str::trim);
                        orch.somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                        println!("[Привязанность сформирована: '{name}' (связь=100%)]");
                    }
                    continue;
                }
                if inp == "/status" {
                    let rs = orch.brain.lock().map(|b| b.stats()).unwrap_or((0, 0));
                    println!(
                        "state={} params={} expert={} fatigue={:.2}/{:.2} kb={rs:?} mem={:?}\n{}",
                        orch.state, orch.model.trainable_param_count(), orch.model.active_expert_name,
                        orch.endocrine.fatigue, orch.endocrine.fatigue_max, orch.memory.count_stats(),
                        orch.somatic.status_line()
                    );
                    continue;
                }
                if inp == "/sleep" {
                    let l = orch.run_sleep_eval_cycle(42, 0, None).expect("Sleep failed");
                    println!("[SLEEP->EVAL] {}", l.decision.reason);
                    println!("{}", orch.somatic.status_line());
                    continue;
                }

                turn_idx += 1;
                if let Some(py_task) = inp.strip_prefix("/py ") {
                    match orch.generate_verified_python(py_task.trim(), 3, 15000 + turn_idx * 41) {
                        Ok((reply, code_opt, vr, attempts)) => {
                            println!(
                                "  [DualWeight->Python 3.12: ok={} | попыток={} | {:.1}ms]",
                                vr.ok, attempts, vr.elapsed_ms
                            );
                            println!("  {}", orch.somatic.status_line());
                            println!("ai[py]> {reply}");
                            if !vr.ok && !vr.stderr.is_empty() {
                                println!("  [Python stderr]: {}", vr.stderr.lines().last().unwrap_or(&vr.stderr));
                            } else if vr.ok && code_opt.is_some() {
                                println!("  [Python 3.12]: OK (сохранено в память для /sleep)");
                            }
                            history.push((inp.to_string(), reply));
                            if history.len() > 6 { history.drain(..history.len() - 6); }
                        }
                        Err(e) => eprintln!("Error: {e}"),
                    }
                } else if inp.starts_with("/invent-py") || inp.starts_with("/invent_py") || (inp.contains("->") && inp.contains(',')) {
                    match orch.run_python_invention(inp, 12000 + turn_idx * 53) {
                        Ok(rep) => {
                            println!(
                                "  [Python-Изобретатель: solved={} | py3.12_verified={} | поколений={} | проверено_программ={} | {:.1}ms | фрустраций={} | Эврика дофамин {:+.2}]",
                                rep.solved, rep.verified_by_python, rep.generations, rep.candidates_evaluated,
                                rep.elapsed_ms, rep.frustration_peaks, rep.eureka_dopamine_delta
                            );
                            if !rep.used_library_helpers.is_empty() {
                                println!("  [Использованы ранее изобретенные функции: {:?}]", rep.used_library_helpers);
                            }
                            println!("  {}", orch.somatic.status_line());
                            println!("```python\n{}\n```", rep.python_code);
                            if !rep.extrapolations.is_empty() {
                                let ex_str = rep.extrapolations.iter().map(|(c, v)| format!("{c} => {v}")).collect::<Vec<_>>().join(" | ");
                                println!("  [Проверка Python 3.12 на новых входах]: {ex_str}");
                            }
                        }
                        Err(e) => eprintln!("Ошибка парсинга примеров: {e}"),
                    }
                } else if neuromod_agent::loop_engine::ImaginationEngine::is_creative_request(inp) {
                    match orch.run_invention(inp, 9001 + turn_idx * 37) {
                        Ok(inv) => {
                            println!(
                                "  [воображение: {} | синтез: {} + {} | черновиков={} | новизна={:.0}% | связность={:.0}% | Эврика дофамин {:+.2}]",
                                inv.emotion.to_uppercase(),
                                inv.concepts.0,
                                inv.concepts.1,
                                inv.candidates_tried,
                                inv.novelty * 100.0,
                                inv.coherence * 100.0,
                                inv.eureka_dopamine_delta,
                            );
                            println!("  {}", orch.somatic.status_line());
                            print!("ai[идея]> ");
                            let _ = io::stdout().flush();
                            if no_delay || (orch.somatic.symptoms.motor_freeze < 0.25 && orch.somatic.symptoms.cognitive_fog < 0.30) {
                                println!("{}", inv.text);
                            } else {
                                for word in inv.text.split_inclusive(' ') {
                                    print!("{word}");
                                    let _ = io::stdout().flush();
                                    let ms = orch.somatic.token_delay_ms(word);
                                    if ms > 0 { std::thread::sleep(std::time::Duration::from_millis(ms)); }
                                }
                                println!();
                            }
                            history.push((inp.to_string(), inv.text));
                            if history.len() > 6 { history.drain(..history.len() - 6); }
                        }
                        Err(e) => eprintln!("Error: {e}"),
                    }
                } else if looks_like_tool_command(inp) {
                    // Real somatic motor freeze gate: at acute shock/numbness, motor tools are physically blocked!
                    if orch.somatic.blocks_motor_tools() {
                        println!("{}", orch.somatic.status_line());
                        println!("ai> ...руки совсем оцепенели ({:.0}%), в голове туман — я сейчас физически не могу запускать инструменты. Дай немного отойти или напиши /sleep.", orch.somatic.symptoms.motor_freeze * 100.0);
                        continue;
                    }
                    let task = inp.strip_prefix("/tool ").unwrap_or(inp).trim();
                    match orch.run_awake_step(Some(task), None, None, false) {
                        Ok(res) => {
                            println!("agent[tool/{}]> {}", res.active_expert, res.output_text);
                            println!("  (steps={}, reward={:.2}, verified={}, fatigue={:.2})",
                                res.steps_taken, res.total_reward, res.verified, orch.endocrine.fatigue);
                        }
                        Err(e) => eprintln!("Error: {e}"),
                    }
                } else {
                    let mut started_stream = false;
                    let somatic_snapshot_before = orch.somatic.clone();
                    let _ = somatic_snapshot_before;
                    let mut out_buf = String::new();
                    // Compute live somatic state inside run_chat_turn_streaming and stream chunks with real motor_freeze pauses
                    let mut freeze_delay_ref: Option<(f32, f32)> = None;
                    let mut print_prefix = false;
                    match orch.run_chat_turn_streaming(inp, &history, 777 + turn_idx * 17, |chunk| {
                        if !started_stream {
                            started_stream = true;
                            print_prefix = true;
                        }
                        out_buf.push_str(chunk);
                    }) {
                        Ok((reply, used_mem, _should_sleep)) => {
                            let _ = print_prefix;
                            let _ = freeze_delay_ref.take();
                            let tag = if used_mem { "ai+mem" } else { "ai" };
                            println!("  {}", orch.somatic.status_line());
                            print!("{tag}> ");
                            let _ = io::stdout().flush();
                            if no_delay || (orch.somatic.symptoms.motor_freeze < 0.25 && orch.somatic.symptoms.cognitive_fog < 0.30) {
                                println!("{reply}");
                            } else {
                                // Real embodied somatic delivery: motor_freeze induces trembling hesitations & pauses
                                for word in reply.split_inclusive(' ') {
                                    print!("{word}");
                                    let _ = io::stdout().flush();
                                    let ms = orch.somatic.token_delay_ms(word);
                                    if ms > 0 {
                                        std::thread::sleep(std::time::Duration::from_millis(ms));
                                    }
                                }
                                println!();
                            }
                            history.push((inp.to_string(), reply));
                            if history.len() > 6 {
                                history.drain(..history.len() - 6);
                            }
                        }
                        Err(e) => eprintln!("Error: {e}"),
                    }
                }
            }
        }
        _ => {
            println!("neuromod_agent (100% Pure Rust: DualWeight + Vulkan GPU + event_driven_brain)");
            println!("Usage: neuromod_agent <serve|train-stem|train-chat|interactive|ontogenesis|autonomous|bench> [options]");
            println!("Options:");
            println!("  --pretrain-steps <N>      Russian pretraining GPU steps (default: 1200)");
            println!("  --sft-steps <N>           Conversational + RAG SFT GPU steps (default: 700)");
            println!("  --batch-size <N>          GPU batch size (default: 16)");
            println!("  --seq-len <N>             GPU sequence length (default: 192)");
            println!("  --device <auto|cpu|gpu>   Compute backend (default: auto)");
            println!("  --state-dir <PATH>        Checkpoint & state directory");
        }
    }
}