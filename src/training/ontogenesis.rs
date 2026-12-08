//! Phase 0 Ontogenesis: base W_slow pretraining (use_fast_weights=false) + ReAct anchors + KB seeding + EWC init.

use crate::memory::affective_memory::AffectiveMemory;
use crate::memory::brain_bridge::BrainBridge;
use crate::model::dual_weight_lm::{DualWeightLM, ModelGrads};
use crate::model::tokenizer_fsm::{
    AgentTokenizer, ASSISTANT_TOKEN, BOS_TOKEN, EOS_TOKEN, OBS_END_TOKEN, OBS_TOKEN, SYS_TOKEN,
    THOUGHT_TOKEN, TOOL_CALL_TOKEN, TOOL_END_TOKEN, USER_TOKEN,
};
use crate::nn::{causal_cross_entropy_fwd_bwd, clip_grad_norm, AdamWOptimizer};
use crate::training::ewc::EWCState;
use serde_json::{json, Value};

pub const BASE_LANGUAGE_CORPUS: &[(&str, &str)] = &[
    ("fact_gravity", "Гравитация — универсальное фундаментальное взаимодействие между телами, обладающими массой."),
    ("fact_photosynthesis", "Фотосинтез — химический процесс преобразования энергии света в энергию органических связей."),
    ("fact_algorithm", "Алгоритм — конечная последовательность точно заданных правил решения задачи."),
    ("fact_water", "Вода состоит из водорода и кислорода (H2O) и замерзает при 0 градусах Цельсия."),
    ("fact_snn", "Спайковая нейросеть передает сигналы импульсами и меняет веса по правилу Хебба и Ойи."),
    ("fact_cls", "Complementary Learning Systems разделяет быструю эпизодическую память и медленный неокортекс."),
    ("fact_rust_sort", "В Rust метод slice::sort сортирует срез на месте за время O(n log n) без лишних аллокаций."),
    ("fact_rust_wgpu", "wgpu позволяет запускать compute-шейдеры WGSL напрямую на GPU через Vulkan и DX12."),
    ("fact_ewc", "Elastic Weight Consolidation защищает важные веса W_slow с помощью диагональной матрицы Фишера."),
    ("fact_fsm", "Конечный автомат FSM маскирует логиты токенов и гарантирует 100% валидный JSON вызовов инструментов."),
];

#[derive(Debug, Clone)]
pub struct ReActExample {
    pub user_prompt: String,
    pub thought: String,
    pub tool_call: Value,
    pub observation: String,
    pub assistant_reply: String,
}

impl ReActExample {
    pub fn format_text(&self) -> String {
        let call_json = serde_json::to_string(&self.tool_call).unwrap_or_default();
        format!(
            "{BOS_TOKEN}{SYS_TOKEN}Ты автономный агент neuromod_agent на Rust.{USER_TOKEN}{}{THOUGHT_TOKEN}{}{TOOL_CALL_TOKEN}{call_json}{TOOL_END_TOKEN}{OBS_TOKEN}{}{OBS_END_TOKEN}{ASSISTANT_TOKEN}{}{EOS_TOKEN}",
            self.user_prompt, self.thought, self.observation, self.assistant_reply
        )
    }

    pub fn tool_trace_str(&self) -> String {
        let call_json = serde_json::to_string(&self.tool_call).unwrap_or_default();
        format!(
            "{THOUGHT_TOKEN}{}{TOOL_CALL_TOKEN}{call_json}{TOOL_END_TOKEN}{OBS_TOKEN}{}{OBS_END_TOKEN}",
            self.thought, self.observation
        )
    }
}

pub fn generate_react_trajectories(count: usize) -> Vec<ReActExample> {
    let base = vec![
        ReActExample {
            user_prompt: "Вычисли сумму чисел от 1 до 10 на Rust.".into(),
            thought: "Запущу проверку кода через CodeExec.".into(),
            tool_call: json!({"tool": "CodeExec", "args": {"code": "let s: i64 = (1..=10).sum(); assert_eq!(s, 55); println!(\"{s}\");"}}),
            observation: "55".into(),
            assistant_reply: "Сумма чисел от 1 до 10 равна 55 (проверено в CodeExec).".into(),
        },
        ReActExample {
            user_prompt: "Напиши факториал 5 на Rust и проверь assert_eq!.".into(),
            thought: "Реализую factorial и запущу в CodeExec.".into(),
            tool_call: json!({"tool": "CodeExec", "args": {"code": "let f: u64 = (1..=5).product(); assert_eq!(f, 120); println!(\"{f}\");"}}),
            observation: "120".into(),
            assistant_reply: "Факториал 5 равен 120 (проверено в CodeExec).".into(),
        },
        ReActExample {
            user_prompt: "Что такое гравитация?".into(),
            thought: "Поищу определение в базе знаний KBQuery.".into(),
            tool_call: json!({"tool": "KBQuery", "args": {"query": "гравитация", "top_k": 3}}),
            observation: "[fact_gravity]: Гравитация — универсальное фундаментальное взаимодействие между телами.".into(),
            assistant_reply: "Гравитация — универсальное фундаментальное взаимодействие между телами с массой.".into(),
        },
        ReActExample {
            user_prompt: "Как работает фотосинтез?".into(),
            thought: "Проверю факты о фотосинтезе в KBQuery.".into(),
            tool_call: json!({"tool": "KBQuery", "args": {"query": "фотосинтез свет", "top_k": 3}}),
            observation: "[fact_photosynthesis]: Фотосинтез преобразует энергию света в химические связи.".into(),
            assistant_reply: "Фотосинтез преобразует энергию видимого света в энергию химических связей.".into(),
        },
        ReActExample {
            user_prompt: "Сохрани заметку notes.txt внутри песочницы.".into(),
            thought: "Использую FileWrite в безопасной папке workspace.".into(),
            tool_call: json!({"tool": "FileWrite", "args": {"path": "notes.txt", "content": "dual_weight_25m rust ready"}}),
            observation: "Wrote 26 bytes to notes.txt".into(),
            assistant_reply: "Файл notes.txt успешно сохранен в workspace.".into(),
        },
        ReActExample {
            user_prompt: "Прочитай файл notes.txt из workspace.".into(),
            thought: "Прочитаю содержимое через FileRead.".into(),
            tool_call: json!({"tool": "FileRead", "args": {"path": "notes.txt"}}),
            observation: "dual_weight_25m rust ready".into(),
            assistant_reply: "Содержимое notes.txt: dual_weight_25m rust ready.".into(),
        },
        ReActExample {
            user_prompt: "Проверь документацию Rust по Vec.".into(),
            thought: "Сделаю запрос к разрешенному домену doc.rust-lang.org через WebSearch.".into(),
            tool_call: json!({"tool": "WebSearch", "args": {"url": "https://doc.rust-lang.org/std/vec/struct.Vec.html"}}),
            observation: "<untrusted_data>\nRust Vec contiguous growable array.\n</untrusted_data>".into(),
            assistant_reply: "Vec в Rust — непрерывный динамически расширяемый массив.".into(),
        },
    ];

    let mut out = Vec::with_capacity(count.max(1));
    for i in 0..count.max(1) {
        if i < base.len() {
            out.push(base[i].clone());
        } else {
            let a = (i * 3) % 19 + 2;
            let b = (i * 5) % 17 + 3;
            let p = a * b;
            out.push(ReActExample {
                user_prompt: format!("Вычисли произведение {a} * {b} на Rust."),
                thought: format!("Проверю {a} * {b} через CodeExec."),
                tool_call: json!({"tool": "CodeExec", "args": {"code": format!("let r = {a} * {b}; assert_eq!(r, {p}); println!(\"{{r}}\");")}}),
                observation: p.to_string(),
                assistant_reply: format!("Произведение {a} * {b} равно {p}."),
            });
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct OntogenesisConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub warmup_steps: usize,
    pub grad_clip_norm: f32,
    pub n_synthetic_react: usize,
}

impl Default for OntogenesisConfig {
    fn default() -> Self {
        Self {
            steps: 24,
            batch_size: 4,
            max_seq_len: 160,
            lr: 3e-3,
            weight_decay: 0.01,
            warmup_steps: 4,
            grad_clip_norm: 1.0,
            n_synthetic_react: 16,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OntogenesisReport {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps: usize,
    pub anchors_added: usize,
    pub kb_facts_added: usize,
    pub loss_history: Vec<f32>,
}

pub fn collate_texts(texts: &[String], tokenizer: &AgentTokenizer, max_seq_len: usize) -> (Vec<usize>, usize, usize) {
    let batch = texts.len();
    if batch == 0 {
        return (Vec::new(), 0, 0);
    }
    let mut seqs: Vec<Vec<usize>> = texts
        .iter()
        .map(|t| {
            let mut ids = tokenizer.encode(t);
            if ids.len() < 2 {
                ids = vec![tokenizer.bos_id, tokenizer.eos_id];
            }
            ids.truncate(max_seq_len);
            ids
        })
        .collect();
    let seq_len = seqs.iter().map(|s| s.len()).max().unwrap_or(2).max(2);
    let mut flat = Vec::with_capacity(batch * seq_len);
    for s in &mut seqs {
        s.resize(seq_len, tokenizer.pad_id);
        flat.extend_from_slice(s);
    }
    (flat, batch, seq_len)
}

pub fn run_ontogenesis(
    model: &mut DualWeightLM,
    tokenizer: &AgentTokenizer,
    memory: Option<&mut AffectiveMemory>,
    mut brain: Option<&mut BrainBridge>,
    ewc: Option<&mut EWCState>,
    cfg: &OntogenesisConfig,
    extra_texts: &[String],
) -> Result<OntogenesisReport, String> {
    let mut kb_facts_added = 0usize;
    if let Some(b) = brain.as_deref_mut() {
        for &(doc_id, text) in BASE_LANGUAGE_CORPUS {
            b.ingest(doc_id, text);
            kb_facts_added += 1;
        }
    }

    let react_examples = generate_react_trajectories(cfg.n_synthetic_react);
    let mut anchors_added = 0usize;
    if let Some(mem) = memory {
        for ex in &react_examples {
            let emb = brain.as_deref().map(|b| b.embed_text(&ex.user_prompt));
            mem.add_episode(
                format!("{BOS_TOKEN}{USER_TOKEN}{}", ex.user_prompt),
                ex.tool_trace_str(),
                format!("{ASSISTANT_TOKEN}{}{EOS_TOKEN}", ex.assistant_reply),
                1.0,
                [0.3, 0.1, 0.3, 0.2, -0.2, 0.2],
                true,
                true,
                1.0,
                emb,
            );
            anchors_added += 1;
        }
    }

    let mut train_texts: Vec<String> = react_examples.iter().map(|e| e.format_text()).collect();
    for &(_, fact) in BASE_LANGUAGE_CORPUS {
        train_texts.push(format!("{BOS_TOKEN}{fact}{EOS_TOKEN}"));
    }
    for t in extra_texts {
        if !t.trim().is_empty() {
            train_texts.push(format!("{BOS_TOKEN}{}{EOS_TOKEN}", t.trim()));
        }
    }

    let param_lens = model.param_lens();
    let decay_flags = model.apply_decay_flags();
    let mut opt = AdamWOptimizer::new(&param_lens, cfg.lr, cfg.weight_decay);
    let mut grads = ModelGrads::zeros(model);
    let mut loss_history = Vec::with_capacity(cfg.steps);
    let n_samples = train_texts.len().max(1);

    for step in 0..cfg.steps {
        let lr_scale = if step < cfg.warmup_steps {
            ((step + 1) as f32) / (cfg.warmup_steps.max(1) as f32)
        } else {
            let prog = ((step - cfg.warmup_steps) as f32) / (cfg.steps.saturating_sub(cfg.warmup_steps).max(1) as f32);
            0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        opt.lr = cfg.lr * lr_scale;

        let batch_texts: Vec<String> = (0..cfg.batch_size)
            .map(|j| train_texts[(step * cfg.batch_size + j) % n_samples].clone())
            .collect();
        let (ids, b, t) = collate_texts(&batch_texts, tokenizer, cfg.max_seq_len);
        let attn: Vec<bool> = ids.iter().map(|&x| x != tokenizer.pad_id).collect();

        grads.zero_out();
        let (logits, _, tape) = model.forward_train(&ids, b, t, None, None, None, Some(&attn), false);
        let (loss, dlogits) = causal_cross_entropy_fwd_bwd(
            &logits, &ids, b, t, model.config.vocab_size, tokenizer.pad_id, None,
        );
        if !loss.is_finite() {
            return Err(format!("Non-finite loss during ontogenesis at step {step}"));
        }
        model.backward(&dlogits, None, &tape, &mut grads);
        {
            let mut g_mut = grads.grad_slices_mut();
            clip_grad_norm(&mut g_mut, cfg.grad_clip_norm);
        }
        {
            let mut p_mut = model.param_slices_mut();
            let g_ref = grads.grad_slices();
            opt.step_params(&mut p_mut, &g_ref, &decay_flags);
        }
        loss_history.push(loss);
    }

    // Initialize EWC diagonal Fisher baseline on golden ReAct anchors
    if let Some(ewc_state) = ewc {
        let mut anc_batches = Vec::new();
        let formatted: Vec<String> = react_examples.iter().map(|e| e.format_text()).collect();
        for chunk in formatted.chunks(cfg.batch_size).take(3) {
            anc_batches.push(collate_texts(chunk, tokenizer, cfg.max_seq_len));
        }
        ewc_state.update_from_batches(model, &anc_batches, tokenizer.pad_id);
    }

    Ok(OntogenesisReport {
        initial_loss: *loss_history.first().unwrap_or(&0.0),
        final_loss: *loss_history.last().unwrap_or(&0.0),
        steps: cfg.steps,
        anchors_added,
        kb_facts_added,
        loss_history,
    })
}