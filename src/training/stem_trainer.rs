//! Pure-Rust GTX 1060 Vulkan STEM Training Pipeline (`DualWeight-Stem20M`):
//! Teaches the DualWeightLM neural network ALL major branches of Physics (Russian Wikipedia
//! 28 categories + 16-domain encyclopedia + computational physics) AND genuine Python 3.12
//! (real Python 3.12 stdlib + algorithms + verified Python execution exam), while preserving
//! Russian conversation, somatic feelings, and imagination.

use crate::memory::{AffectiveMemory, BrainBridge, EndocrineCore};
use crate::model::{AgentTokenizer, DualWeightConfig, DualWeightLM, ExpertBank, GenerateOptions};
use crate::nn::GpuTrainer;
use crate::training::chat_trainer::{load_saved_model_config, pick_memory_for_query};
use crate::training::corpus::{
    build_sft_datasets, default_raw_corpus_dir, format_chat_prompt, format_somatic_chat_prompt,
    load_clean_wiki_paragraphs, mine_wiki_qa_pairs, seed_brain_for_chat,
    tokenize_masked_multi_turn, tokenize_masked_single_turn, TokenizedSft,
};
use crate::training::affective_dialogues_ru::SOMATIC_DIALOGUES;
use crate::training::dialogues_ru::{CORE_DIALOGUES, MULTI_TURN_DIALOGUES};
use crate::training::dual_checkpoint::DualCheckpointManager;
use crate::training::ewc::EWCState;
use crate::training::physics_curriculum::{
    curated_physics_python_sft, generate_procedural_physics_python_sft, PHYSICS_ENCYCLOPEDIA_SFT,
};
use crate::training::physics_fetcher::{
    fetch_all_physics_wikipedia, load_cached_physics_articles, physics_articles_to_paragraphs,
    physics_articles_to_qa,
};
use crate::training::python_corpus::{
    curated_python_sft, default_python_stdlib_dir, extract_python_code, load_python_stdlib_chunks,
    verify_python_code,
};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct StemTrainConfig {
    pub state_dir: PathBuf,
    pub corpus_dir: Option<PathBuf>,
    pub python_stdlib_dir: Option<PathBuf>,
    pub vocab_size: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub pretrain_steps: usize,
    pub sft_steps: usize,
    pub pretrain_lr: f32,
    pub sft_lr: f32,
    pub fetch_physics_wiki: bool,
    pub target_physics_articles: usize,
    pub max_stdlib_chunks: usize,
    pub max_local_wiki_paragraphs: usize,
    pub procedural_physics_samples: usize,
    pub resume: bool,
    pub compact_model: bool,
    pub seed: u64,
}

impl Default for StemTrainConfig {
    fn default() -> Self {
        Self {
            state_dir: PathBuf::from("agent_state_stem"),
            corpus_dir: default_raw_corpus_dir(),
            python_stdlib_dir: default_python_stdlib_dir(),
            vocab_size: 8192,
            batch_size: 12,
            seq_len: 224,
            pretrain_steps: 1200,
            sft_steps: 900,
            pretrain_lr: 1.0e-3,
            sft_lr: 4.5e-4,
            fetch_physics_wiki: true,
            target_physics_articles: 1200,
            max_stdlib_chunks: 4500,
            max_local_wiki_paragraphs: 35_000,
            procedural_physics_samples: 640,
            resume: false,
            compact_model: false,
            seed: 2026,
        }
    }
}

fn cosine_lr(step: usize, total: usize, warmup: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup.max(1) as f32);
    }
    let prog = ((step - warmup) as f32 / total.saturating_sub(warmup).max(1) as f32).clamp(0.0, 1.0);
    let c = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
    min_lr + (max_lr - min_lr) * c
}

fn sample_stream_batch(
    stream: &[u32],
    batch_size: usize,
    seq_len: usize,
    rng: &mut StdRng,
    out_ids: &mut [u32],
    out_tgts: &mut [i32],
) {
    let max_start = stream.len().saturating_sub(seq_len + 2).max(1);
    for b in 0..batch_size {
        let s = rng.gen_range(0..max_start);
        let row = b * seq_len;
        for t in 0..seq_len {
            out_ids[row + t] = stream[s + t];
            out_tgts[row + t] = stream[s + t + 1] as i32;
        }
    }
}

fn sample_three_pool_sft(
    stem_sft: &[TokenizedSft],
    rag_sft: &[TokenizedSft],
    chat_sft: &[TokenizedSft],
    batch_size: usize,
    seq_len: usize,
    pad_id: u32,
    rng: &mut StdRng,
    out_ids: &mut [u32],
    out_tgts: &mut [i32],
) {
    out_ids.fill(pad_id);
    out_tgts.fill(-100);
    for b in 0..batch_size {
        let r: f32 = rng.gen();
        let sample = if r < 0.38 && !stem_sft.is_empty() {
            &stem_sft[rng.gen_range(0..stem_sft.len())]
        } else if r < 0.62 && !rag_sft.is_empty() {
            &rag_sft[rng.gen_range(0..rag_sft.len())]
        } else if !chat_sft.is_empty() {
            &chat_sft[rng.gen_range(0..chat_sft.len())]
        } else {
            &stem_sft[rng.gen_range(0..stem_sft.len())]
        };
        let row = b * seq_len;
        let len = sample.input_ids.len().min(seq_len);
        out_ids[row..row + len].copy_from_slice(&sample.input_ids[..len]);
        out_tgts[row..row + len].copy_from_slice(&sample.target_ids[..len]);
    }
}

pub fn run_stem_training(cfg: &StemTrainConfig) -> Result<(), String> {
    let t_total = Instant::now();
    std::fs::create_dir_all(&cfg.state_dir).map_err(|e| e.to_string())?;
    let corpus_cache_dir = cfg.state_dir.join("corpus");
    std::fs::create_dir_all(&corpus_cache_dir).map_err(|e| e.to_string())?;

    // 0. Sanity-verify all curated Python + Computational Physics training examples in real Python 3.12!
    let py_sft_pairs = curated_python_sft();
    let phy_py_pairs = curated_physics_python_sft();
    let mut verified_cnt = 0usize;
    let mut checked_cnt = 0usize;
    for pair in py_sft_pairs.iter().chain(phy_py_pairs.iter()) {
        if let Some(assert_code) = &pair.verify_assert {
            if let Some(code) = extract_python_code(&pair.answer) {
                checked_cnt += 1;
                let res = verify_python_code(&code, Some(assert_code), 2500);
                if res.ok {
                    verified_cnt += 1;
                } else if res.python_found {
                    eprintln!("  [Warn] Curated Python example failed verify ({}): {}", pair.prompt, res.stderr);
                }
            }
        }
    }
    println!(
        "[0/6] Verified {verified_cnt}/{checked_cnt} curated Python + Computational Physics solutions in real Python 3.12."
    );

    // 1. Collect All-Physics Wikipedia + Real Python 3.12 Stdlib + Local Russian Wiki
    println!("[1/6] Assembling All-Physics (16 branches) + Python 3.12 Stdlib corpus...");
    let wiki_cache = corpus_cache_dir.join("physics_wiki_ru.jsonl");
    let physics_articles = if cfg.fetch_physics_wiki {
        fetch_all_physics_wikipedia(&wiki_cache, cfg.target_physics_articles, 100)
    } else {
        load_cached_physics_articles(&wiki_cache)
    };
    let physics_paras = physics_articles_to_paragraphs(&physics_articles);
    let physics_qa = physics_articles_to_qa(&physics_articles);

    let py_stdlib_chunks = match &cfg.python_stdlib_dir {
        Some(dir) if dir.exists() => {
            let chunks = load_python_stdlib_chunks(dir, cfg.max_stdlib_chunks);
            let mb = chunks.iter().map(|s| s.len()).sum::<usize>() as f64 / (1024.0 * 1024.0);
            println!("  [PythonStdlib] Loaded {} clean Python 3.12 def/class blocks ({:.2} MB) from {}", chunks.len(), mb, dir.display());
            chunks
        }
        _ => {
            println!("  [PythonStdlib] Local Python stdlib not found; using curated + procedural Python corpus.");
            Vec::new()
        }
    };

    let local_wiki_paras = match &cfg.corpus_dir {
        Some(dir) if dir.exists() => load_clean_wiki_paragraphs(dir, cfg.max_local_wiki_paragraphs),
        _ => Vec::new(),
    };
    let local_mined_qa = mine_wiki_qa_pairs(&local_wiki_paras, 6_000);
    let procedural_pairs = generate_procedural_physics_python_sft(cfg.seed, cfg.procedural_physics_samples);

    println!(
        "  Corpus ready: {} full physics wiki articles ({} paras, {} physics Q&A) | {} Python stdlib blocks | {} local wiki paras | {} procedural Physics+Python problems",
        physics_articles.len(),
        physics_paras.len(),
        physics_qa.len(),
        py_stdlib_chunks.len(),
        local_wiki_paras.len(),
        procedural_pairs.len()
    );

    // 2. Train or resume balanced Russian + Physics + Python BPE tokenizer
    let tok_path = cfg.state_dir.join("tokenizer.json");
    let tokenizer = if cfg.resume && tok_path.exists() {
        let t = AgentTokenizer::load(&tok_path)?;
        println!("[2/6] Resumed existing STEM BPE tokenizer vocab={}", t.actual_vocab_size());
        t
    } else {
        println!("[2/6] Training balanced Physics + Python + Russian BPE tokenizer (vocab={})...", cfg.vocab_size);
        let t_tok = Instant::now();
        let mut bpe_texts: Vec<String> = Vec::with_capacity(14_000);
        // Upsample Physics Encyclopedia + Curated Python so code indentation, operators, and physics equations get crisp tokens
        for _ in 0..10 {
            for qa in PHYSICS_ENCYCLOPEDIA_SFT {
                bpe_texts.push(qa.question.to_string());
                bpe_texts.push(qa.answer.to_string());
            }
            for p in py_sft_pairs.iter().chain(phy_py_pairs.iter()) {
                bpe_texts.push(p.prompt.clone());
                bpe_texts.push(p.answer.clone());
            }
        }
        for _ in 0..4 {
            for d in CORE_DIALOGUES {
                bpe_texts.push(d.user.to_string());
                bpe_texts.push(d.assistant.to_string());
            }
            for turns in MULTI_TURN_DIALOGUES {
                for &(u, a) in *turns {
                    bpe_texts.push(u.to_string());
                    bpe_texts.push(a.to_string());
                }
            }
        }
        for p in physics_paras.iter().take(5_000) {
            bpe_texts.push(p.clone());
        }
        for c in py_stdlib_chunks.iter().take(4_000) {
            bpe_texts.push(c.clone());
        }
        for p in local_wiki_paras.iter().take(2_500) {
            bpe_texts.push(p.clone());
        }
        let t = AgentTokenizer::train_bpe_corpus(cfg.vocab_size, &bpe_texts, cfg.vocab_size);
        t.save(&tok_path)?;
        println!(
            "  Trained STEM BPE vocab={} (merges={}) in {:.2}s",
            t.actual_vocab_size(),
            t.merges.len(),
            t_tok.elapsed().as_secs_f64()
        );
        t
    };

    // 3. Build interleaved pretraining token stream & masked STEM+RAG+Chat SFT pools
    println!("[3/6] Tokenizing All-Physics + Python pretraining stream and masked SFT pools...");
    let t_enc = Instant::now();
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0x57E3_2026);
    let pretrain_stream: Vec<u32> = if cfg.pretrain_steps > 0 {
        let mut docs: Vec<String> = Vec::with_capacity(physics_paras.len() + py_stdlib_chunks.len() + 8_000);
        // Physics full articles (primary)
        docs.extend(physics_paras.iter().cloned());
        // Physics encyclopedia repeated for dense core coverage
        for _ in 0..8 {
            for qa in PHYSICS_ENCYCLOPEDIA_SFT {
                docs.push(format!("[Физика / {}] {}\n{}", qa.domain, qa.question, qa.answer));
            }
        }
        // Genuine Python 3.12 stdlib (repeated 2x to balance token share with Russian physics)
        for _ in 0..2 {
            docs.extend(py_stdlib_chunks.iter().cloned());
        }
        // Curated & procedural Python + Computational Physics
        for _ in 0..6 {
            for p in py_sft_pairs.iter().chain(phy_py_pairs.iter()) {
                docs.push(format!("{}{}{}", format_chat_prompt(None, &[], &p.prompt), p.answer, "<|eos|>"));
            }
        }
        for p in &procedural_pairs {
            docs.push(format!("{}{}{}", format_chat_prompt(None, &[], &p.prompt), p.answer, "<|eos|>"));
        }
        // Subset of general Russian science wiki for linguistic fluency
        for p in local_wiki_paras.iter().take(12_000) {
            docs.push(p.clone());
        }
        docs.shuffle(&mut rng);

        let encoded = tokenizer.encode_batch_u32(&docs);
        let mut stream = Vec::with_capacity(docs.len() * 110);
        let bos = tokenizer.bos_id as u32;
        let eos = tokenizer.eos_id as u32;
        for ids in encoded {
            stream.push(bos);
            stream.extend_from_slice(&ids);
            stream.push(eos);
        }
        stream
    } else {
        Vec::new()
    };

    // Build STEM SFT pool (Physics Encyclopedia + Python + Computational Physics + Procedural)
    let mut stem_sft: Vec<TokenizedSft> = Vec::new();
    for _ in 0..8 {
        for qa in PHYSICS_ENCYCLOPEDIA_SFT {
            let prompt = format_chat_prompt(None, &[], qa.question);
            if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt, qa.answer, cfg.seq_len) {
                stem_sft.push(ex);
            }
            // Also train with memory injection so grounded answers work seamlessly with RustBrain
            let prompt_mem = format_chat_prompt(Some(qa.answer), &[], qa.question);
            if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt_mem, qa.answer, cfg.seq_len) {
                stem_sft.push(ex);
            }
        }
        for pair in py_sft_pairs.iter().chain(phy_py_pairs.iter()) {
            let prompt = format_chat_prompt(None, &[], &pair.prompt);
            if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt, &pair.answer, cfg.seq_len) {
                stem_sft.push(ex);
            }
        }
    }
    for pair in &procedural_pairs {
        let prompt = format_chat_prompt(None, &[], &pair.prompt);
        if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt, &pair.answer, cfg.seq_len) {
            stem_sft.push(ex);
        }
    }
    // Add direct Physics-Wikipedia Q&A (without memory for parametric recall AND with memory for RAG!)
    let templates = [
        "Что такое ",
        "Объясни в физике: ",
        "Расскажи про ",
    ];
    let mut physics_rag_sft: Vec<TokenizedSft> = Vec::new();
    for (idx, qa) in physics_qa.iter().enumerate() {
        let q = format!("{}{}?", templates[idx % templates.len()], qa.term);
        let p_mem = format_chat_prompt(Some(&qa.passage), &[], &q);
        if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &p_mem, &qa.answer, cfg.seq_len) {
            physics_rag_sft.push(ex);
        }
        if idx < 220 {
            // Core foundational physics articles also trained parametrically (no memory prompt)
            let p_direct = format_chat_prompt(None, &[], &q);
            if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &p_direct, &qa.answer, cfg.seq_len) {
                stem_sft.push(ex);
            }
        }
    }

    let (_mixed_chat_sft, general_rag_sft) = build_sft_datasets(&tokenizer, &local_mined_qa, &local_wiki_paras, cfg.seq_len, cfg.seed);
    // Build pure, strong natural Russian conversation + multi-turn + somatic pool (no creative blends bleeding into casual chat!)
    let mut chat_sft: Vec<TokenizedSft> = Vec::new();
    for d in CORE_DIALOGUES {
        let prompt = format_chat_prompt(None, &[], d.user);
        if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt, d.assistant, cfg.seq_len) {
            for _ in 0..3 {
                chat_sft.push(ex.clone());
            }
        }
        let no_p = d.user.trim_end_matches(&['?', '!'][..]);
        if no_p != d.user {
            let p2 = format_chat_prompt(None, &[], no_p);
            if let Some(ex2) = tokenize_masked_single_turn(&tokenizer, &p2, d.assistant, cfg.seq_len) {
                chat_sft.push(ex2);
            }
        }
    }
    for turns in MULTI_TURN_DIALOGUES {
        if let Some(ex) = tokenize_masked_multi_turn(&tokenizer, turns, cfg.seq_len) {
            for _ in 0..6 {
                chat_sft.push(ex.clone());
            }
        }
    }
    for s in SOMATIC_DIALOGUES {
        let prompt = format_somatic_chat_prompt(Some(s.state_tag), None, &[], s.user);
        if let Some(ex) = tokenize_masked_single_turn(&tokenizer, &prompt, s.assistant, cfg.seq_len) {
            for _ in 0..2 {
                chat_sft.push(ex.clone());
            }
        }
    }
    // Keep Physics-RAG sharply focused on the 762 real all-physics Wikipedia articles (plus only 250 general science RAG)
    physics_rag_sft.extend(general_rag_sft.into_iter().take(250));

    println!(
        "  Ready in {:.2}s: {:.2}M pretrain tokens | {} STEM SFT | {} Physics-RAG SFT | {} Chat/Somatic SFT",
        t_enc.elapsed().as_secs_f64(),
        pretrain_stream.len() as f64 / 1e6,
        stem_sft.len(),
        physics_rag_sft.len(),
        chat_sft.len()
    );

    // 4. Initialize or resume DualWeight-Stem20M (19.5M params) on GTX 1060 Vulkan
    let model_cfg = if cfg.resume {
        load_saved_model_config(&cfg.state_dir).unwrap_or_else(|| {
            if cfg.compact_model {
                DualWeightConfig::conversational_ru(tokenizer.vocab_size())
            } else {
                DualWeightConfig::stem_20m(tokenizer.vocab_size())
            }
        })
    } else if cfg.compact_model {
        DualWeightConfig::conversational_ru(tokenizer.vocab_size())
    } else {
        DualWeightConfig::stem_20m(tokenizer.vocab_size())
    };
    let mut model = DualWeightLM::new(model_cfg.clone(), cfg.seed)?;

    let mut ckpts = DualCheckpointManager::new(cfg.state_dir.join("checkpoints"), 4)?;
    if cfg.resume {
        if let Some(latest) = ckpts.list_checkpoints().last().cloned() {
            let mut dummy_endo = EndocrineCore::new(4.0);
            let mut dummy_brain = BrainBridge::new(model.config.d_model, 128, cfg.seed);
            let mut dummy_ewc = EWCState::new(0.9, 10.0);
            ckpts.restore(&latest, &mut model, &mut dummy_endo, &mut dummy_brain, &mut dummy_ewc)?;
            println!("[4/6] Resumed DualWeight-STEM from '{latest}' ({} params)", model.trainable_param_count());
        } else {
            println!("[4/6] Fresh DualWeight-STEM ({} params / {:.1} MB FP32)", model.trainable_param_count(), (model.trainable_param_count() * 4) as f64 / (1024.0 * 1024.0));
        }
    } else {
        println!(
            "[4/6] Initializing DualWeight-STEM (trainable={} params / {:.1} MB FP32, layers={}, d_model={}, vocab={}) on Vulkan GPU...",
            model.trainable_param_count(),
            (model.trainable_param_count() * 4) as f64 / (1024.0 * 1024.0),
            model.config.n_layers,
            model.config.d_model,
            model.config.vocab_size
        );
    }

    let mut trainer = GpuTrainer::new(&model, cfg.batch_size, cfg.seq_len)?;
    let rows = cfg.batch_size * cfg.seq_len;
    let mut batch_ids = vec![0u32; rows];
    let mut batch_tgts = vec![-100i32; rows];

    if cfg.pretrain_steps > 0 && pretrain_stream.len() > cfg.seq_len + 4 {
        println!(
            "  [Stage A: All-Physics + Python 3.12 Pretraining] {} steps x {} tok/step = {:.2}M tokens",
            cfg.pretrain_steps,
            rows,
            (cfg.pretrain_steps * rows) as f64 / 1e6
        );
        let t_a = Instant::now();
        let warmup = (cfg.pretrain_steps / 12).clamp(20, 100);
        let max_lr = if cfg.resume { cfg.pretrain_lr * 0.45 } else { cfg.pretrain_lr };
        let mut ema = 0.0f32;
        for step in 0..cfg.pretrain_steps {
            sample_stream_batch(&pretrain_stream, cfg.batch_size, cfg.seq_len, &mut rng, &mut batch_ids, &mut batch_tgts);
            let lr = cosine_lr(step, cfg.pretrain_steps, warmup, max_lr, max_lr * 0.12);
            let loss = trainer.train_step(&batch_ids, &batch_tgts, lr, 0.04, 1.0)?;
            ema = if step == 0 { loss } else { 0.92 * ema + 0.08 * loss };
            if step == 0 || (step + 1) % 100 == 0 || step + 1 == cfg.pretrain_steps {
                let dt = t_a.elapsed().as_secs_f64();
                let tps = ((step + 1) * rows) as f64 / dt.max(1e-6);
                println!(
                    "    [STEM-Pretrain {:4}/{}] loss={loss:.4} ema={ema:.4} ppl={:.1} lr={lr:.2e} ({:.0} tok/s, {:.1}s)",
                    step + 1, cfg.pretrain_steps, ema.min(20.0).exp(), tps, dt
                );
            }
        }
    }

    if cfg.sft_steps > 0 {
        println!(
            "  [Stage B: Masked Physics + Python + Chat SFT] {} steps (38% Physics/Python, 24% Physics-RAG, 38% Pure Russian Dialogue & Somatic)",
            cfg.sft_steps
        );
        trainer.reset_optimizer_state();
        let t_b = Instant::now();
        let warmup = (cfg.sft_steps / 15).clamp(20, 60);
        let pad_u32 = tokenizer.pad_id as u32;
        let mut ema = 0.0f32;
        for step in 0..cfg.sft_steps {
            sample_three_pool_sft(
                &stem_sft,
                &physics_rag_sft,
                &chat_sft,
                cfg.batch_size,
                cfg.seq_len,
                pad_u32,
                &mut rng,
                &mut batch_ids,
                &mut batch_tgts,
            );
            let sft_peak = if cfg.resume && cfg.pretrain_steps == 0 { cfg.sft_lr * 0.65 } else { cfg.sft_lr };
            let lr = cosine_lr(step, cfg.sft_steps, warmup, sft_peak, sft_peak * 0.05);
            let loss = trainer.train_step(&batch_ids, &batch_tgts, lr, 0.01, 1.0)?;
            ema = if step == 0 { loss } else { 0.90 * ema + 0.10 * loss };
            if step == 0 || (step + 1) % 100 == 0 || step + 1 == cfg.sft_steps {
                let dt = t_b.elapsed().as_secs_f64();
                let tps = ((step + 1) * rows) as f64 / dt.max(1e-6);
                println!(
                    "    [STEM-SFT {:4}/{}] loss={loss:.4} ema={ema:.4} lr={lr:.2e} ({:.0} tok/s, {:.1}s)",
                    step + 1, cfg.sft_steps, tps, dt
                );
            }
        }
    }

    // 5. Sync GPU weights, seed RustBrain with ALL Physics + Python + general KB, save checkpoint
    println!("[5/6] Syncing weights from GPU, seeding RustBrain with All-Physics + Python KB, saving checkpoint...");
    trainer.sync_to_model(&mut model)?;

    let mut brain = BrainBridge::new(model.config.d_model, 128, cfg.seed);
    let mut kb_facts = 0usize;
    for (idx, qa) in PHYSICS_ENCYCLOPEDIA_SFT.iter().enumerate() {
        brain.ingest(&format!("core_phy_{idx}"), &format!("{} — {}", qa.question, qa.answer));
        kb_facts += 1;
    }
    for (idx, qa) in physics_qa.iter().enumerate() {
        brain.ingest(&format!("wiki_phy_{idx}"), &qa.passage);
        kb_facts += 1;
    }
    for (idx, p) in py_sft_pairs.iter().chain(phy_py_pairs.iter()).enumerate() {
        brain.ingest(&format!("core_py_{idx}"), &format!("{} — {}", p.prompt, p.answer));
        kb_facts += 1;
    }
    kb_facts += seed_brain_for_chat(&mut brain, &local_mined_qa, 3_500);
    println!("  Seeded RustBrain with {kb_facts} Physics + Python + Wiki facts ({:?})", brain.stats());

    let endocrine = EndocrineCore::new(8.0);
    let ewc = EWCState::new(0.9, 10.0);
    let mut expert_bank = ExpertBank::new(cfg.state_dir.join("experts"), model.config.clone(), 4)?;
    expert_bank.ensure_default_experts(&model)?;

    let cfg_json = serde_json::to_string_pretty(&model.config).map_err(|e| e.to_string())?;
    std::fs::write(cfg.state_dir.join("model_config.json"), cfg_json).map_err(|e| e.to_string())?;

    let mut meta = BTreeMap::new();
    meta.insert("stage".into(), "stem_ready".into());
    meta.insert("physics_articles".into(), physics_articles.len().to_string());
    meta.insert("python_stdlib_chunks".into(), py_stdlib_chunks.len().to_string());
    meta.insert("pretrain_steps".into(), cfg.pretrain_steps.to_string());
    meta.insert("sft_steps".into(), cfg.sft_steps.to_string());
    let saved = ckpts.save(&model, &endocrine, &brain, &ewc, Some("stem_ready"), meta)?;
    let _mem = AffectiveMemory::open(cfg.state_dir.join("affective_memory.bin"))?;

    println!(
        "  Saved trained DualWeight-STEM checkpoint: {} (total elapsed: {:.1}s)",
        saved.path.display(),
        t_total.elapsed().as_secs_f64()
    );

    // 6. Honest Live Physics + Real Python 3.12 Execution Exam on DualWeight-STEM!
    println!("\n[6/6] === Live Physics & Real Python 3.12 Exam (Own DualWeight-STEM Neural Network) ===");
    run_stem_exam(&mut model, &tokenizer, &brain);
    Ok(())
}

/// Run an honest live exam testing BOTH all-branch physics comprehension AND actual Python 3.12
/// code generation verified by executing the neural network's output in real `python.exe -I -S`.
pub fn run_stem_exam(model: &mut DualWeightLM, tokenizer: &AgentTokenizer, brain: &BrainBridge) {
    let physics_questions = [
        "Объясни все четыре уравнения Максвелла",
        "Что такое теорема Нётер в физике?",
        "Как общая теория относительности (ОТО) объясняет гравитацию?",
        "Объясни уравнение Шрёдингера и волновую функцию",
        "Что такое Стандартная модель физики элементарных частиц?",
        "Как устроен квантовый компьютер и в чём главная физическая проблема его создания?",
        "Что такое эффект Мейснера?",
        "Что такое эффект Джозефсона?",
    ];
    let dialog_questions = [
        "дарова",
        "как дела?",
        "что думаешь?",
        "кто ты?",
        "ты умеешь писать на python?",
        "мне сегодня тяжело и грустно",
    ];
    println!("--- Part 0: Strong Natural Dialogue Exam ---");
    for (idx, &q) in dialog_questions.iter().enumerate() {
        let mem = pick_memory_for_query(brain, q);
        let prompt = format_chat_prompt(mem.as_deref(), &[], q);
        let pids = tokenizer.encode(&prompt);
        let opts = GenerateOptions {
            max_new_tokens: 96,
            temperature: 0.25,
            top_p: 0.85,
            top_k: 20,
            repetition_penalty: 1.08,
            eos_token_id: Some(tokenizer.eos_id),
            use_fast_weights: false,
            record_hebbian: false,
            greedy: false,
            seed: 4000 + idx as u64,
            ..Default::default()
        };
        let gen = model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
        let reply = tokenizer.decode(&gen[pids.len().min(gen.len())..], true).trim().to_string();
        println!("U> {q}\nA> {reply}\n");
    }

    println!("--- Part A: Physics Exam ---");
    for (idx, &q) in physics_questions.iter().enumerate() {
        let mem = pick_memory_for_query(brain, q);
        let prompt = format_chat_prompt(mem.as_deref(), &[], q);
        let pids = tokenizer.encode(&prompt);
        let opts = GenerateOptions {
            max_new_tokens: 175,
            temperature: 0.25,
            top_p: 0.85,
            top_k: 20,
            repetition_penalty: 1.08,
            eos_token_id: Some(tokenizer.eos_id),
            use_fast_weights: false,
            record_hebbian: false,
            greedy: false,
            seed: 5000 + idx as u64,
            ..Default::default()
        };
        let gen = model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
        let reply = tokenizer.decode(&gen[pids.len().min(gen.len())..], true).trim().to_string();
        println!("Q> {q}\nA> {reply}\n");
    }

    let python_tasks: &[(&str, &str)] = &[
        ("Напиши на Python функцию факториала числа n", "assert factorial(5) == 120"),
        ("Напиши на Python бинарный поиск в отсортированном списке", "assert binary_search([1, 3, 5, 7, 9], 7) == 3 and binary_search([1, 3, 5, 7, 9], 1) == 0 and binary_search([1, 3, 5], 4) == -1"),
        ("Напиши на Python расчёт радиуса Шварцшильда чёрной дыры по её массе", "r = schwarzschild_radius(1.989e30); assert 2900.0 < r < 3000.0"),
        ("Напиши на Python расчёт лоренц-фактора и релятивистской кинетической энергии в СТО", "assert abs(lorentz_gamma(0.6 * C) - 1.25) < 1e-6"),
        ("Напиши на Python расчёт энергии фотона и длины волны де Бройля", "e = photon_energy(500e-9); assert 3.9e-19 < e < 4.0e-19"),
        ("Напиши на Python симулятор одного кубита с вентилем Адамара и вероятностями измерения", "p0, p1 = measure_probs(hadamard((1+0j, 0j))); assert abs(p0 - 0.5) < 1e-6"),
        ("Напиши на Python расчёт КПД цикла Карно и изменения энтропии идеального газа", "assert abs(carnot_efficiency(600.0, 300.0) - 0.5) < 1e-6"),
        ("Напиши на Python расчёт силы Лоренца в 3D (векторное произведение v x B)", "assert lorentz_force(2.0, (0, 0, 0), (1, 0, 0), (0, 3, 0)) == (0.0, 0.0, 6.0)"),
    ];
    println!("--- Part B: Real Python 3.12 Code Generation & Execution Exam ---");
    let mut passed = 0usize;
    for (idx, &(q, harness)) in python_tasks.iter().enumerate() {
        let prompt = format_chat_prompt(None, &[], q);
        let pids = tokenizer.encode(&prompt);
        let opts = GenerateOptions {
            max_new_tokens: 190,
            temperature: 0.15,
            top_p: 0.9,
            top_k: 16,
            repetition_penalty: 1.05,
            eos_token_id: Some(tokenizer.eos_id),
            use_fast_weights: false,
            record_hebbian: false,
            greedy: true,
            seed: 6000 + idx as u64,
            ..Default::default()
        };
        let gen = model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
        let reply = tokenizer.decode(&gen[pids.len().min(gen.len())..], true).trim().to_string();
        let (status, detail) = match extract_python_code(&reply) {
            Some(code) => {
                let vr = verify_python_code(&code, Some(harness), 2500);
                if vr.ok {
                    passed += 1;
                    ("PASS", format!("verified in {:.0}ms", vr.elapsed_ms))
                } else {
                    ("FAIL", vr.stderr.lines().last().unwrap_or("assert failed").to_string())
                }
            }
            None => ("NO_CODE", "no Python block extracted".to_string()),
        };
        println!("[{status}] {q} ({detail})\n{reply}\n");
    }
    println!(
        "=== Honest Python 3.12 Execution Score (DualWeight-STEM neural network): {passed}/{} passed ===",
        python_tasks.len()
    );
}