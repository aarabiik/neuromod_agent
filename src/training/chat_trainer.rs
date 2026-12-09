//! Pure-Rust GTX 1060 Vulkan 2-Stage Training Pipeline for Conversational DualWeightLM.
//! Stage A: Russian Language Pretraining (Wikipedia + science + dialogues)
//! Stage B: Masked Conversational + Memory-Grounded RAG SFT (supports --resume!)

use crate::memory::{AffectiveMemory, BrainBridge, EndocrineCore};
use crate::model::{
    AgentTokenizer, DualWeightConfig, DualWeightLM, ExpertBank, GenerateOptions,
};
use crate::nn::GpuTrainer;
use crate::training::corpus::{
    build_sft_datasets, default_raw_corpus_dir, format_chat_prompt, load_clean_wiki_paragraphs,
    mine_wiki_qa_pairs, seed_brain_for_chat, TokenizedSft,
};
use crate::training::dialogues_ru::{CORE_DIALOGUES, MULTI_TURN_DIALOGUES};
use crate::training::dual_checkpoint::DualCheckpointManager;
use crate::training::ewc::EWCState;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ChatTrainConfig {
    pub state_dir: PathBuf,
    pub corpus_dir: Option<PathBuf>,
    pub vocab_size: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub pretrain_steps: usize,
    pub sft_steps: usize,
    pub pretrain_lr: f32,
    pub sft_lr: f32,
    pub max_wiki_paragraphs: usize,
    pub max_mined_qa: usize,
    pub resume: bool,
    pub seed: u64,
}

impl Default for ChatTrainConfig {
    fn default() -> Self {
        Self {
            state_dir: PathBuf::from("agent_state_chat"),
            corpus_dir: default_raw_corpus_dir(),
            vocab_size: 6144,
            batch_size: 16,
            seq_len: 192,
            pretrain_steps: 1200,
            sft_steps: 900,
            pretrain_lr: 1.2e-3,
            sft_lr: 5.0e-4,
            max_wiki_paragraphs: 150_000,
            max_mined_qa: 12_000,
            resume: false,
            seed: 42,
        }
    }
}

fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup_steps {
        return max_lr * ((step + 1) as f32 / warmup_steps.max(1) as f32);
    }
    let progress = ((step - warmup_steps) as f32 / (total_steps.saturating_sub(warmup_steps).max(1)) as f32).clamp(0.0, 1.0);
    let cos_val = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    min_lr + (max_lr - min_lr) * cos_val
}

fn sample_pretrain_batch(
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
        let row_off = b * seq_len;
        for t in 0..seq_len {
            out_ids[row_off + t] = stream[s + t];
            out_tgts[row_off + t] = stream[s + t + 1] as i32;
        }
    }
}

fn sample_sft_batch(
    chat_sft: &[TokenizedSft],
    qa_sft: &[TokenizedSft],
    chat_ratio: f32,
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
        let use_chat = qa_sft.is_empty() || (!chat_sft.is_empty() && rng.gen::<f32>() < chat_ratio);
        let sample = if use_chat {
            &chat_sft[rng.gen_range(0..chat_sft.len())]
        } else {
            &qa_sft[rng.gen_range(0..qa_sft.len())]
        };
        let row_off = b * seq_len;
        let len = sample.input_ids.len().min(seq_len);
        out_ids[row_off..row_off + len].copy_from_slice(&sample.input_ids[..len]);
        out_tgts[row_off..row_off + len].copy_from_slice(&sample.target_ids[..len]);
    }
}

pub fn run_full_chat_training(cfg: &ChatTrainConfig) -> Result<(), String> {
    let t_total = Instant::now();
    std::fs::create_dir_all(&cfg.state_dir).map_err(|e| e.to_string())?;

    let corpus_dir = cfg
        .corpus_dir
        .clone()
        .or_else(default_raw_corpus_dir)
        .ok_or_else(|| "Russian raw corpus directory not found (event_driven_brain/data/raw/dict)".to_string())?;

    println!("[1/5] Loading and cleaning Russian corpus from {}...", corpus_dir.display());
    let t0 = Instant::now();
    let paragraphs = load_clean_wiki_paragraphs(&corpus_dir, cfg.max_wiki_paragraphs);
    let mined_qa = mine_wiki_qa_pairs(&paragraphs, cfg.max_mined_qa);
    println!(
        "  Loaded {} clean Russian paragraphs and mined {} Q&A definitions in {:.2}s",
        paragraphs.len(),
        mined_qa.len(),
        t0.elapsed().as_secs_f64()
    );

    let tok_path = cfg.state_dir.join("tokenizer.json");
    let tokenizer = if cfg.resume && tok_path.exists() {
        let t = AgentTokenizer::load(&tok_path)?;
        println!("[2/5] Resumed existing Russian BPE tokenizer vocab={}", t.actual_vocab_size());
        t
    } else {
        println!("[2/5] Training Russian+Code BPE tokenizer (target vocab={})...", cfg.vocab_size);
        let t_tok = Instant::now();
        let mut bpe_texts: Vec<String> = Vec::with_capacity(paragraphs.len().min(12_000) + 1024);
        for _ in 0..8 {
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
        for p in paragraphs.iter().take(12_000) {
            bpe_texts.push(p.clone());
        }
        let t = AgentTokenizer::train_bpe_corpus(cfg.vocab_size, &bpe_texts, cfg.vocab_size);
        t.save(&tok_path)?;
        println!(
            "  Trained BPE vocab={} (merges={}) in {:.2}s",
            t.actual_vocab_size(),
            t.merges.len(),
            t_tok.elapsed().as_secs_f64()
        );
        t
    };

    println!("[3/5] Tokenizing pretraining stream and clean grounded SFT datasets...");
    let t_enc = Instant::now();
    let pretrain_stream: Vec<u32> = if cfg.pretrain_steps > 0 {
        let encoded_paras = tokenizer.encode_batch_u32(&paragraphs);
        let mut stream = Vec::with_capacity(paragraphs.len() * 120);
        let eos_u32 = tokenizer.eos_id as u32;
        let bos_u32 = tokenizer.bos_id as u32;
        for (idx, p_ids) in encoded_paras.iter().enumerate() {
            stream.push(bos_u32);
            stream.extend_from_slice(p_ids);
            stream.push(eos_u32);
            if idx % 150 == 0 {
                let d = &CORE_DIALOGUES[(idx / 150) % CORE_DIALOGUES.len()];
                let txt = format!("{}{}{}", format_chat_prompt(None, &[], d.user), d.assistant, "<|eos|>");
                for id in tokenizer.encode(&txt) {
                    stream.push(id as u32);
                }
            }
        }
        stream
    } else {
        Vec::new()
    };

    let (chat_sft, qa_sft) = build_sft_datasets(&tokenizer, &mined_qa, &paragraphs, cfg.seq_len, cfg.seed);
    println!(
        "  Ready in {:.2}s: {:.2}M pretrain tokens | {} chat SFT | {} grounded Wiki-RAG SFT",
        t_enc.elapsed().as_secs_f64(),
        pretrain_stream.len() as f64 / 1e6,
        chat_sft.len(),
        qa_sft.len()
    );

    let model_cfg = if cfg.resume {
        load_saved_model_config(&cfg.state_dir).unwrap_or_else(|| DualWeightConfig::conversational_ru(tokenizer.vocab_size()))
    } else {
        DualWeightConfig::conversational_ru(tokenizer.vocab_size())
    };
    let mut model = DualWeightLM::new(model_cfg.clone(), cfg.seed)?;

    let mut ckpts = DualCheckpointManager::new(cfg.state_dir.join("checkpoints"), 4)?;
    if cfg.resume {
        if let Some(latest) = ckpts.list_checkpoints().last().cloned() {
            let mut dummy_endo = EndocrineCore::new(4.0);
            let mut dummy_brain = BrainBridge::new(model.config.d_model, 128, cfg.seed);
            let mut dummy_ewc = EWCState::new(0.9, 10.0);
            ckpts.restore(&latest, &mut model, &mut dummy_endo, &mut dummy_brain, &mut dummy_ewc)?;
            println!("[4/5] Resumed DualWeight-RU weights from checkpoint '{latest}' ({} params)", model.trainable_param_count());
        } else {
            println!("[4/5] --resume requested but no checkpoint found; starting fresh ({} params)", model.trainable_param_count());
        }
    } else {
        println!(
            "[4/5] Initializing DualWeight-RU (trainable={} params / {:.1} MB FP32, W_fast={}) on GTX 1060 Vulkan...",
            model.trainable_param_count(),
            (model.trainable_param_count() * 4) as f64 / (1024.0 * 1024.0),
            model.fast_weight_param_count()
        );
    }

    let mut trainer = GpuTrainer::new(&model, cfg.batch_size, cfg.seq_len)?;
    let mut rng = StdRng::seed_from_u64(cfg.seed ^ 0x55AA_5678);
    let rows = cfg.batch_size * cfg.seq_len;
    let mut batch_ids = vec![0u32; rows];
    let mut batch_tgts = vec![-100i32; rows];

    if cfg.pretrain_steps > 0 {
        println!(
            "  [Stage A: Russian Pretraining] {} steps x {} tok/step = {:.2}M tokens",
            cfg.pretrain_steps,
            rows,
            (cfg.pretrain_steps * rows) as f64 / 1e6
        );
        let t_stage_a = Instant::now();
        let warmup = (cfg.pretrain_steps / 12).clamp(20, 100);
        let max_lr = if cfg.resume { cfg.pretrain_lr * 0.4 } else { cfg.pretrain_lr };
        let mut ema_loss = 0.0f32;
        for step in 0..cfg.pretrain_steps {
            sample_pretrain_batch(&pretrain_stream, cfg.batch_size, cfg.seq_len, &mut rng, &mut batch_ids, &mut batch_tgts);
            let lr = cosine_lr(step, cfg.pretrain_steps, warmup, max_lr, max_lr * 0.12);
            let loss = trainer.train_step(&batch_ids, &batch_tgts, lr, 0.04, 1.0)?;
            ema_loss = if step == 0 { loss } else { 0.92 * ema_loss + 0.08 * loss };
            if step == 0 || (step + 1) % 100 == 0 || step + 1 == cfg.pretrain_steps {
                let dt = t_stage_a.elapsed().as_secs_f64();
                let tps = ((step + 1) * rows) as f64 / dt.max(1e-6);
                println!(
                    "    [Pretrain {:4}/{}] loss={loss:.4} ema={ema_loss:.4} ppl={:.1} lr={lr:.2e} ({:.0} tok/s, {:.1}s)",
                    step + 1, cfg.pretrain_steps, ema_loss.min(20.0).exp(), tps, dt
                );
            }
        }
    }

    if cfg.sft_steps > 0 {
        println!(
            "  [Stage B: Clean Conversational + Grounded RAG SFT] {} steps (65% chat/core/multi-turn, 35% grounded Wiki-RAG)",
            cfg.sft_steps
        );
        trainer.reset_optimizer_state();
        let t_stage_b = Instant::now();
        let warmup = (cfg.sft_steps / 15).clamp(20, 60);
        let pad_u32 = tokenizer.pad_id as u32;
        let mut ema_loss = 0.0f32;
        for step in 0..cfg.sft_steps {
            let chat_ratio = if step * 5 >= cfg.sft_steps * 4 { 0.58 } else { 0.50 };
            sample_sft_batch(
                &chat_sft,
                &qa_sft,
                chat_ratio,
                cfg.batch_size,
                cfg.seq_len,
                pad_u32,
                &mut rng,
                &mut batch_ids,
                &mut batch_tgts,
            );
            let lr = cosine_lr(step, cfg.sft_steps, warmup, cfg.sft_lr, cfg.sft_lr * 0.06);
            let loss = trainer.train_step(&batch_ids, &batch_tgts, lr, 0.01, 1.0)?;
            ema_loss = if step == 0 { loss } else { 0.90 * ema_loss + 0.10 * loss };
            if step == 0 || (step + 1) % 100 == 0 || step + 1 == cfg.sft_steps {
                let dt = t_stage_b.elapsed().as_secs_f64();
                let tps = ((step + 1) * rows) as f64 / dt.max(1e-6);
                println!(
                    "    [Chat-SFT {:4}/{}] loss={loss:.4} ema={ema_loss:.4} lr={lr:.2e} ({:.0} tok/s, {:.1}s)",
                    step + 1, cfg.sft_steps, tps, dt
                );
            }
        }
    }

    println!("[5/5] Syncing weights from GPU, seeding RustBrain KB, saving checkpoint...");
    trainer.sync_to_model(&mut model)?;

    let mut brain = BrainBridge::new(model.config.d_model, 128, cfg.seed);
    let kb_facts = seed_brain_for_chat(&mut brain, &mined_qa, 6_000);
    println!("  Seeded RustBrain with {kb_facts} clean Russian facts ({:?})", brain.stats());

    let endocrine = EndocrineCore::new(8.0);
    let ewc = EWCState::new(0.9, 10.0);
    let mut expert_bank = ExpertBank::new(cfg.state_dir.join("experts"), model.config.clone(), 4)?;
    expert_bank.ensure_default_experts(&model)?;

    let cfg_json = serde_json::to_string_pretty(&model.config).map_err(|e| e.to_string())?;
    std::fs::write(cfg.state_dir.join("model_config.json"), cfg_json).map_err(|e| e.to_string())?;

    let mut meta = BTreeMap::new();
    meta.insert("stage".into(), "chat_ready".into());
    meta.insert("pretrain_steps".into(), cfg.pretrain_steps.to_string());
    meta.insert("sft_steps".into(), cfg.sft_steps.to_string());
    let saved = ckpts.save(&model, &endocrine, &brain, &ewc, Some("chat_ready"), meta)?;
    let _mem = AffectiveMemory::open(cfg.state_dir.join("affective_memory.bin"))?;

    println!(
        "  Saved trained DualWeight-RU checkpoint: {} (total elapsed: {:.1}s)",
        saved.path.display(),
        t_total.elapsed().as_secs_f64()
    );

    println!("\n=== Live Conversation Probe (100% Own DualWeight-RU Neural Network) ===");
    let probe_questions = [
        "привет",
        "как дела?",
        "кто ты?",
        "расскажи о себе",
        "что такое ии?",
        "что такое физика?",
        "что такое гравитация?",
        "что такое фотосинтез?",
        "что такое космос?",
        "почему небо синее?",
        "что такое rust?",
        "кто такой эйнштейн?",
        "пошути",
        "спасибо, пока",
    ];
    for (idx, &q) in probe_questions.iter().enumerate() {
        let mem = pick_memory_for_query(&brain, q);
        let prompt = format_chat_prompt(mem.as_deref(), &[], q);
        let pids = tokenizer.encode(&prompt);
        let opts = GenerateOptions {
            max_new_tokens: 84,
            temperature: 0.35,
            top_p: 0.85,
            top_k: 24,
            repetition_penalty: 1.12,
            eos_token_id: Some(tokenizer.eos_id),
            use_fast_weights: false,
            record_hebbian: false,
            greedy: false,
            seed: 2000 + idx as u64,
            ..Default::default()
        };
        let gen = model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
        let new_ids = &gen[pids.len().min(gen.len())..];
        let reply = tokenizer.decode(new_ids, true).trim().to_string();
        let tag = if mem.is_some() { "ai+mem" } else { "ai" };
        println!("you> {q}");
        println!("{tag}> {reply}");
    }
    Ok(())
}

pub fn ru_stem(w: &str) -> String {
    let lc = w.to_lowercase().replace('ё', "е");
    let char_len = lc.chars().count();
    if char_len < 5 {
        return lc;
    }
    // Strip common Russian case/adjective/verb inflections so "квантового"=="квантовый", "компьютера"=="компьютер"
    const SUFFIXES: &[&str] = &[
        "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ее", "ие", "ые", "ое",
        "ей", "ий", "ый", "ой", "ем", "им", "ым", "ом", "ая", "яя", "ую", "юю", "ах", "ях",
        "ов", "ев", "ам", "ям", "ом", "ем", "ую", "а", "я", "о", "е", "у", "ю", "ы", "и", "ь",
    ];
    for &suf in SUFFIXES {
        if let Some(stem) = lc.strip_suffix(suf) {
            if stem.chars().count() >= 4 {
                return stem.to_string();
            }
        }
    }
    lc
}

/// Surgical relevance & title-priority filter for RustBrain memory injection during chat.
pub fn pick_memory_for_query(brain: &BrainBridge, query: &str) -> Option<String> {
    let lc = query.to_lowercase().replace('ё', "е");
    let trimmed = lc.trim().trim_matches(|c: char| matches!(c, '!' | '?' | '.' | ','));
    let casual_phrases = [
        "привет", "хай", "здарова", "дарова", "здорова", "ку", "чо как", "че как", "как сам", "что думаешь", "что скажешь", "погнали", "слушай", "поговорим", "норм", "ага", "хаха", "не тупи", "согласен", "не согласен", "почему", "объясни проще", "все заебало", "мне сегодня тяжело и грустно", "как ты себя чувствуешь", "у тебя есть чувства", "ты реально сам думаешь", "ты умеешь писать на python", "ты умеешь писать на питоне", "ты знаешь физику", "ты можешь писать код", "здравствуй", "здравствуйте", "приветик", "салют", "йоу",
        "доброе утро", "добрый день", "добрый вечер", "как дела", "как ты", "как жизнь",
        "как настроение", "что нового", "чем занимаешься", "что делаешь", "спасибо", "благодарю",
        "пока", "до встречи", "до свидания", "спокойной ночи", "ок", "понятно", "ладно", "круто",
        "молодец", "пошути", "расскажи шутку", "расскажи анекдот", "ты тут", "ты живой", "ау",
        "кто ты", "как тебя зовут", "расскажи о себе", "расскажи про себя", "что ты такое",
        "что ты умеешь", "как ты работаешь", "как ты учишься", "как твои дела",
    ];
    let casual_contains = ["кто ты", "как дела", "как жизнь", "как сам", "что думаешь", "что скажешь", "как ты себя чувствуешь", "грустно", "тяжело", "устал", "как настроение", "расскажи о себе", "расскажи про себя", "что ты такое", "спасибо", "пока"];
    if casual_phrases.iter().any(|&p| trimmed == p || (trimmed.starts_with(&format!("{p} ")) && trimmed.chars().count() < 26))
        || (trimmed.chars().count() < 42 && casual_contains.iter().any(|&p| trimmed.contains(p)))
    {
        return None;
    }

    let stop_words = [
        "что", "такое", "такой", "такая", "такие", "кто", "это", "про", "объясни",
        "расскажи", "скажи", "подскажи", "пожалуйста", "кратко", "простыми", "словами",
        "как", "работает", "устроен", "устроена", "значит", "означает", "мне", "помоги",
        "можешь", "знаешь", "привет", "спасибо", "дела", "жизнь", "себе", "себя",
        "тебя", "тебе", "твой", "твои", "почему", "зачем", "вообще", "можно", "нужно",
        "сам", "сама", "думаешь", "делаешь", "происходит", "бывает", "быть", "еще",
        "тут", "там", "где", "когда", "или", "для", "при", "под", "над", "без",
        "ты", "вы", "мы", "он", "она", "оно", "они", "его", "ее", "их", "меня", "мой", "моя", "мое", "мои",
        "наш", "ваш", "свой", "своя", "свои", "было", "будет", "были", "очень", "просто", "лучше", "хуже",
        "какой", "какая", "какие", "этом", "этого", "этой", "того", "если", "чтобы", "нибудь", "короче",
        "давай", "хочу", "хочешь", "могу", "может", "круто", "классно", "хорошо", "нормально", "чо", "че", "ваще", "суть", "типа", "разбираешься", "шаришь", "умеешь", "любишь",
    ];
    let mut clean_q: Vec<String> = trimmed
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '+')
        .filter(|w| w.chars().count() >= 2 && !stop_words.contains(w))
        .map(|w| w.to_string())
        .collect();
    if clean_q.is_empty() {
        return None;
    }
    // Expand common Russian tech abbreviations for accurate retrieval
    let mut expanded = clean_q.clone();
    for w in &clean_q {
        match w.as_str() {
            "ии" => { expanded.push("искусственный".into()); expanded.push("интеллект".into()); }
            "мл" => { expanded.push("машинное".into()); expanded.push("обучение".into()); }
            "раст" => { expanded.push("rust".into()); }
            "питон" => { expanded.push("python".into()); }
            _ => {}
        }
    }
    clean_q.sort();
    clean_q.dedup();
    let stems: Vec<String> = expanded.iter().map(|w| ru_stem(w)).collect();

    let focused_q = expanded.join(" ");
    let hits = brain.query(&focused_q, 10);
    let mut best: Option<(f32, String)> = None;

    for hit in hits {
        let h_lc = hit.text.to_lowercase().replace('ё', "е");
        let matched_stems = stems.iter().filter(|st| h_lc.contains(st.as_str())).count();
        if matched_stems == 0 {
            continue;
        }
        // Check if the candidate's opening subject (before " — " or "(") directly matches a query stem!
        let subject = h_lc.split(" — ").next().unwrap_or(&h_lc);
        let subject_matches = stems.iter().filter(|st| subject.contains(st.as_str())).count();
        // Require either a direct subject match or high BM25 overlap with all focused query keywords
        if subject_matches == 0 && (matched_stems < clean_q.len() || hit.score < 5.0) {
            continue;
        }
        let mut rerank = hit.score + (matched_stems as f32) * 2.0;
        if subject_matches > 0 {
            rerank += 12.0 + (subject_matches as f32) * 5.0;
        }
        if hit.doc_id.starts_with("core_") && subject_matches > 0 {
            rerank += 5.0;
        }
        if rerank >= 4.0 && best.as_ref().map(|b| rerank > b.0).unwrap_or(true) {
            best = Some((rerank, hit.text));
        }
    }

    best.map(|(_, text)| text.chars().take(280).collect())
}

pub fn load_saved_model_config(state_dir: &Path) -> Option<DualWeightConfig> {
    let p = state_dir.join("model_config.json");
    let txt = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(&txt).ok()
}