//! Emotion-Driven Creative Imagination Engine (Bisociation -> K-Drafts -> Anti-Copy Critic -> Eureka!).
//! Generates genuinely novel ideas by colliding distant concepts from RustBrain's 297k-synapse graph
//! conditioned on SomaticAffectCore feelings, scoring drafts by Novelty x Coherence x Synthesis,
//! triggering dopamine Eureka feedback, and saving inventions back into RustBrain.

use crate::memory::{BrainBridge, SomaticAffectCore};
use crate::model::{
    AgentTokenizer, DualWeightLM, GenerateOptions, ASSISTANT_TOKEN, BOS_TOKEN, SYS_TOKEN,
    USER_TOKEN,
};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

pub const CREATIVE_SYS_PROMPT: &str =
    "Ты neuromod_agent — живой локальный ИИ на Rust с воображением. Соединяй неожиданные образы и рождай новые идеи от своих чувств.";

#[derive(Debug, Clone)]
pub struct DraftEvaluation {
    pub text: String,
    pub coherence: f32,
    pub novelty: f32,
    pub synthesis: f32,
    pub non_repetition: f32,
    pub total_score: f32,
}

#[derive(Debug, Clone)]
pub struct InventionResult {
    pub text: String,
    pub emotion: String,
    pub concepts: (String, String),
    pub candidates_tried: usize,
    pub novelty: f32,
    pub coherence: f32,
    pub synthesis: f32,
    pub total_score: f32,
    pub eureka_dopamine_delta: f32,
    pub saved_doc_id: String,
}

pub fn format_creative_prompt(emotion: &str, concept_a: &str, concept_b: &str, user_msg: &str) -> String {
    format!(
        "{BOS_TOKEN}{SYS_TOKEN}{CREATIVE_SYS_PROMPT}\nСинтез: эмоция={emotion} | идея={concept_a} + {concept_b}{USER_TOKEN}{user_msg}{ASSISTANT_TOKEN}"
    )
}

fn stem_prefix(w: &str) -> String {
    let lc = w.to_lowercase().replace('ё', "е");
    let chars: Vec<char> = lc.chars().collect();
    if chars.len() >= 6 {
        chars[..chars.len() - 2].iter().collect()
    } else if chars.len() >= 4 {
        chars[..chars.len() - 1].iter().collect()
    } else {
        lc
    }
}

fn compute_non_repetition(text: &str) -> f32 {
    let words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    if words.len() < 6 {
        return 0.25;
    }
    let mut bigrams = HashSet::new();
    let mut dup_bi = 0usize;
    for w in words.windows(2) {
        if !bigrams.insert((w[0].as_str(), w[1].as_str())) {
            dup_bi += 1;
        }
    }
    let ratio = 1.0 - (dup_bi as f32) / ((words.len() - 1).max(1) as f32);
    // Penalize stray code/junk glyphs inside Russian creative prose
    let junk = text.chars().filter(|&c| matches!(c, '{' | '}' | '\\' | '<' | '>' | '`')).count();
    let junk_pen = (junk as f32 * 0.15).min(0.6);
    (ratio - junk_pen).clamp(0.0, 1.0)
}

fn compute_lm_coherence(model: &mut DualWeightLM, full_ids: &[usize], prompt_len: usize) -> f32 {
    if full_ids.len() <= prompt_len + 3 {
        return 0.05;
    }
    let seq = full_ids.len().min(model.config.max_seq_len);
    let slice = &full_ids[..seq];
    let (logits, _) = model.forward_infer(slice, 1, seq, None, None, None, None, None, false, false);
    let v = model.config.vocab_size;
    let mut nll_sum = 0.0f64;
    let mut cnt = 0usize;
    let start = prompt_len.saturating_sub(1);
    for t in start..seq - 1 {
        let tgt = slice[t + 1];
        if tgt >= v {
            continue;
        }
        let row = &logits[t * v..(t + 1) * v];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for &val in row {
            s += (val - max_v).exp();
        }
        let nll = (max_v + s.max(1e-12).ln()) - row[tgt];
        if nll.is_finite() {
            nll_sum += nll as f64;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return 0.1;
    }
    let mean_nll = (nll_sum / cnt as f64) as f32;
    // Map mean NLL [0.5 .. 6.5] smoothly into coherence [1.0 .. 0.0]
    (1.0 - ((mean_nll - 0.6).max(0.0) / 5.5)).clamp(0.0, 1.0)
}

pub struct ImaginationEngine;

impl ImaginationEngine {
    /// Detect natural Russian creative/invention prompts automatically.
    pub fn is_creative_request(text: &str) -> bool {
        let lc = text.to_lowercase().replace('ё', "е");
        let triggers = [
            "/dream", "/invent", "придумай", "сочини", "изобрети", "вообрази",
            "пофантазируй", "напиши сказку", "напиши историю", "напиши стих",
            "дай метафору", "придумать", "сочинить", "изобрести", "новую идею",
        ];
        triggers.iter().any(|&t| lc.contains(t))
    }

    /// Run full emotion-driven invention loop:
    /// 1. Divergent 2-3 hop collision in RustBrain conditioned on SomaticAffectCore
    /// 2. Generate K=4 exploratory drafts on DualWeightLM
    /// 3. Anti-Copy Novelty x Coherence x Concept-Synthesis Critic
    /// 4. Dopamine "Эврика!" feedback + ingest new invention into RustBrain!
    pub fn invent(
        user_prompt: &str,
        model: &mut DualWeightLM,
        tokenizer: &AgentTokenizer,
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        seed: u64,
        num_drafts: usize,
    ) -> Result<InventionResult, String> {
        let cleaned_prompt = user_prompt
            .trim()
            .trim_start_matches("/dream")
            .trim_start_matches("/invent")
            .trim();
        let goal = if cleaned_prompt.is_empty() {
            "Придумай новую идею или образ из того, что сейчас чувствуешь."
        } else {
            cleaned_prompt
        };

        // 1. Update somatic feelings (preserving existing emotional inertia like grief/anger/fear!)
        let _ev = somatic.process_input(goal);
        let emo_name = somatic.dominant.as_ru().to_string();
        let drive = somatic.creative_drive();

        // 2. Divergent 2-3 hop concept collision in RustBrain's 297k-synapse graph
        let mut concepts = {
            let b = brain.lock().map_err(|_| "Brain lock poisoned")?;
            b.divergent_associations(goal, &emo_name, seed, 3)
        };
        // If agent is grieving a specific lost attachment, weave it naturally as Concept A!
        if let Some(loss) = &somatic.active_loss_subject {
            if !concepts.iter().any(|c| c == loss) {
                concepts.insert(0, loss.clone());
            }
        }
        let concept_a = concepts.first().cloned().unwrap_or_else(|| "память".to_string());
        let concept_b = concepts.get(1).cloned().unwrap_or_else(|| "свет".to_string());

        let prompt = format_creative_prompt(&emo_name, &concept_a, &concept_b, goal);
        let pids = tokenizer.encode(&prompt);
        let max_gen = 92usize.min(model.config.max_seq_len.saturating_sub(pids.len()).max(24));

        // 3. Multi-draft divergent generation + Anti-Copy Novelty x Coherence Critic
        let k = num_drafts.clamp(2, 6);
        let stem_a = stem_prefix(&concept_a);
        let stem_b = stem_prefix(&concept_b);
        let mut best: Option<DraftEvaluation> = None;

        for draft_idx in 0..k {
            // Escalate exploration slightly across drafts (diverse ideas!)
            let temp = (0.48 + 0.08 * (draft_idx as f32) + 0.14 * drive).clamp(0.45, 0.82);
            let opts = GenerateOptions {
                max_new_tokens: max_gen,
                temperature: temp,
                top_p: 0.90,
                top_k: 36,
                repetition_penalty: 1.18,
                somatic_fog: somatic.symptoms.cognitive_fog * 0.5,
                eos_token_id: Some(tokenizer.eos_id),
                use_fast_weights: false,
                record_hebbian: false,
                greedy: false,
                seed: seed.wrapping_add((draft_idx as u64 + 1) * 9973),
            };

            let gen = model.generate::<fn(&[usize], &mut [f32])>(&pids, &opts, None, None, None, None);
            let new_ids = &gen[pids.len().min(gen.len())..];
            let text = tokenizer.decode(new_ids, true).trim().to_string();
            if text.chars().count() < 24 {
                continue;
            }

            let coherence = compute_lm_coherence(model, &gen, pids.len());
            let max_sim = {
                let b = brain.lock().map_err(|_| "Brain lock poisoned")?;
                b.max_similarity(&text)
            };
            // Anti-Copy Novelty: strongly rewards genuinely new ideas distinct from memorized KB docs!
            let novelty = (1.0 - max_sim).clamp(0.0, 1.0);

            let text_lc = text.to_lowercase().replace('ё', "е");
            let has_a = stem_a.len() >= 3 && text_lc.contains(&stem_a);
            let has_b = stem_b.len() >= 3 && text_lc.contains(&stem_b);
            let synthesis = match (has_a, has_b) {
                (true, true) => 1.0,
                (true, false) | (false, true) => 0.65,
                (false, false) => 0.25,
            };
            let non_rep = compute_non_repetition(&text);
            let len_fit = if (55..=340).contains(&text.chars().count()) { 1.0 } else { 0.65 };

            let total_score =
                0.38 * coherence + 0.28 * novelty + 0.20 * synthesis + 0.10 * non_rep + 0.04 * len_fit;

            let eval = DraftEvaluation {
                text,
                coherence,
                novelty,
                synthesis,
                non_repetition: non_rep,
                total_score,
            };
            if best.as_ref().map(|b| eval.total_score > b.total_score).unwrap_or(true) {
                best = Some(eval);
            }
        }

        let winner = best.unwrap_or(DraftEvaluation {
            text: format!("Идея на стыке «{concept_a}» и «{concept_b}»: когда соединяешь их через {emo_name}, рождается новый способ видеть связь между памятью и действием."),
            coherence: 0.5,
            novelty: 0.7,
            synthesis: 0.8,
            non_repetition: 0.9,
            total_score: 0.65,
        });

        // 4. Dopamine "Эврика!" feedback + save new invention back into RustBrain (mind grows!)
        let d_dopa = somatic.apply_eureka(winner.novelty);
        let saved_doc_id = format!("invention_{seed}");
        if let Ok(mut b) = brain.lock() {
            b.ingest(
                &saved_doc_id,
                &format!("Изобретение ({emo_name}, {concept_a} + {concept_b}): {}", winner.text),
            );
        }

        Ok(InventionResult {
            text: winner.text,
            emotion: emo_name,
            concepts: (concept_a, concept_b),
            candidates_tried: k,
            novelty: winner.novelty,
            coherence: winner.coherence,
            synthesis: winner.synthesis,
            total_score: winner.total_score,
            eureka_dopamine_delta: d_dopa,
            saved_doc_id,
        })
    }
}