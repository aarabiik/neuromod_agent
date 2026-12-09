//! Russian corpus cleaner, Wikipedia Q&A/RAG miner, and masked SFT dataset builder.

use crate::memory::BrainBridge;
use crate::model::tokenizer_fsm::{AgentTokenizer, ASSISTANT_TOKEN, BOS_TOKEN, EOS_TOKEN, SYS_TOKEN, USER_TOKEN};
use crate::loop_engine::imagination::format_creative_prompt;
use crate::training::affective_dialogues_ru::SOMATIC_DIALOGUES;
use crate::training::creative_dialogues_ru::{build_combinatorial_blends, CREATIVE_EXAMPLES};
use crate::training::dialogues_ru::{CORE_DIALOGUES, MULTI_TURN_DIALOGUES, SYSTEM_CHAT_PROMPT};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct MinedQa {
    pub term: String,
    pub answer: String,
    pub passage: String,
}

#[derive(Debug, Clone)]
pub struct TokenizedSft {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<i32>,
}

pub fn default_raw_corpus_dir() -> Option<PathBuf> {
    for cand in [
        PathBuf::from("../event_driven_brain/data/raw/dict"),
        PathBuf::from(r"C:\Users\kamil\.gemini\antigravity\scratch\event_driven_brain\data\raw\dict"),
    ] {
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

/// Clean Wikipedia text: strip combining stress accents (U+0301), empty parens, citation brackets, extra spaces.
pub fn clean_ru_text(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for ch in raw.chars() {
        // Strip Unicode combining acute accent & soft hyphen & zero-width spaces
        if matches!(ch, '\u{0301}' | '\u{0300}' | '\u{00AD}' | '\u{200B}' | '\u{FEFF}' | '\r') {
            continue;
        }
        if ch == '\t' {
            s.push(' ');
        } else {
            s.push(ch);
        }
    }
    // Remove empty parentheses "( )" / "()" and normalize spacing around punctuation
    let mut cleaned = s
        .replace("( )", "")
        .replace("()", "")
        .replace("(, ", "(")
        .replace(" ,", ",")
        .replace(" .", ".")
        .replace(" ;", ";")
        .replace(" :", ":");
    while cleaned.contains("  ") {
        cleaned = cleaned.replace("  ", " ");
    }
    cleaned.trim().to_string()
}

fn is_cyrillic(c: char) -> bool {
    matches!(c, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё')
}

fn is_good_russian_paragraph(p: &str) -> bool {
    let n_chars = p.chars().count();
    if !(70..=1600).contains(&n_chars) {
        return false;
    }
    let cyr = p.chars().filter(|&c| is_cyrillic(c)).count();
    let alpha = p.chars().filter(|c| c.is_alphabetic()).count();
    if alpha < 40 || cyr * 100 < alpha * 75 {
        return false;
    }
    // Skip bibliography / noisy lists with too many pipes or brackets
    if p.contains("||") || p.contains("{{") || p.contains("http://") || p.contains("https://") {
        return false;
    }
    true
}

pub fn load_clean_wiki_paragraphs(raw_dir: &Path, max_paragraphs: usize) -> Vec<String> {
    let files = ["wiki_science_ru.txt", "wiki_ru.txt", "wiki_and_defs.txt", "wiki_extra_ru.txt"];
    let mut out = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for fname in files {
        let p = raw_dir.join(fname);
        let Ok(content) = fs::read_to_string(&p) else { continue };
        for line in content.lines() {
            let c = clean_ru_text(line);
            if !is_good_russian_paragraph(&c) {
                continue;
            }
            // Fast 64-bit dedup fingerprint on first 64 bytes
            let mut h = 1469598103934665603u64;
            for &b in c.as_bytes().iter().take(64) {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            if seen.insert(h) {
                out.push(c);
                if out.len() >= max_paragraphs {
                    return out;
                }
            }
        }
    }
    out
}

fn take_first_sentences(text: &str, max_chars: usize) -> String {
    let mut end_idx = 0usize;
    let mut sentences = 0usize;
    let bytes = text.as_bytes();
    for (idx, ch) in text.char_indices() {
        let next = idx + ch.len_utf8();
        if matches!(ch, '.' | '!' | '?') {
            let at_end = next >= bytes.len() || bytes[next] == b' ';
            // Avoid splitting on single-letter abbreviations like "т. д." or "М. В."
            let prev_short = idx >= 2 && text[..idx].ends_with(|c: char| c.is_uppercase()) && idx < 4;
            if at_end && !prev_short && next >= 45 {
                end_idx = next;
                sentences += 1;
                if sentences >= 2 || next >= max_chars {
                    break;
                }
            }
        }
        if next >= max_chars && end_idx > 0 {
            break;
        }
    }
    if end_idx >= 45 {
        text[..end_idx].trim().to_string()
    } else {
        let mut s: String = text.chars().take(max_chars).collect();
        if let Some(sp) = s.rfind(' ') {
            s.truncate(sp);
        }
        s = s.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '—' | '-')).to_string();
        if !s.ends_with('.') {
            s.push('.');
        }
        s
    }
}

/// Automatically mine clean `<Term> — <Definition>` Q&A pairs from Russian Wikipedia paragraphs.
pub fn mine_wiki_qa_pairs(paragraphs: &[String], max_pairs: usize) -> Vec<MinedQa> {
    let mut out = Vec::new();
    let mut seen_terms: HashSet<String> = HashSet::new();

    for para in paragraphs {
        // Look for Russian definition dash " — "
        let Some(dash_pos) = para.find(" — ") else { continue };
        if dash_pos < 3 || dash_pos > 110 {
            continue;
        }
        let raw_lhs = para[..dash_pos].trim();
        // Strip trailing parentheticals from term: "Физика (от др.-греч. ...)" -> "Физика"
        let term = raw_lhs
            .split('(')
            .next()
            .unwrap_or(raw_lhs)
            .split(',')
            .next()
            .unwrap_or(raw_lhs)
            .trim()
            .trim_matches(|c: char| matches!(c, '«' | '»' | '"' | '\''));
        let term_chars = term.chars().count();
        if !(3..=36).contains(&term_chars) {
            continue;
        }
        if !term.chars().next().map(|c| c.is_uppercase() && is_cyrillic(c)).unwrap_or(false) {
            continue;
        }
        // Reject years/dates/list fragments
        if term.chars().any(|c| c.is_ascii_digit()) || term.contains('.') || term.split_whitespace().count() > 4 {
            continue;
        }
        let rhs = para[dash_pos + " — ".len()..].trim();
        if rhs.chars().count() < 45 {
            continue;
        }
        let term_key = term.to_lowercase();
        if !seen_terms.insert(term_key) {
            continue;
        }

        let clean_def = format!("{term} — {rhs}");
        let answer = take_first_sentences(&clean_def, 210);
        let passage = take_first_sentences(&clean_def, 270);
        if answer.chars().count() < 40 {
            continue;
        }
        out.push(MinedQa { term: term.to_string(), answer, passage });
        if out.len() >= max_pairs {
            break;
        }
    }
    out
}

pub fn format_somatic_chat_prompt(
    somatic_tag: Option<&str>,
    memory_snippet: Option<&str>,
    history: &[(String, String)],
    user_msg: &str,
) -> String {
    let mut s = format!("{BOS_TOKEN}{SYS_TOKEN}{SYSTEM_CHAT_PROMPT}");
    if let Some(tag) = somatic_tag.map(str::trim).filter(|m| !m.is_empty()) {
        s.push_str("\nСостояние: ");
        s.push_str(tag);
    }
    if let Some(mem) = memory_snippet.map(str::trim).filter(|m| !m.is_empty()) {
        s.push_str("\nПамять: ");
        s.push_str(mem);
    }
    for (u, a) in history {
        s.push_str(USER_TOKEN);
        s.push_str(u);
        s.push_str(ASSISTANT_TOKEN);
        s.push_str(a);
        s.push_str(EOS_TOKEN);
    }
    s.push_str(USER_TOKEN);
    s.push_str(user_msg);
    s.push_str(ASSISTANT_TOKEN);
    s
}

pub fn format_chat_prompt(memory_snippet: Option<&str>, history: &[(String, String)], user_msg: &str) -> String {
    format_somatic_chat_prompt(None, memory_snippet, history, user_msg)
}

pub fn tokenize_masked_single_turn(
    tokenizer: &AgentTokenizer,
    prompt: &str,
    response: &str,
    max_seq_len: usize,
) -> Option<TokenizedSft> {
    let p_ids = tokenizer.encode(prompt);
    let mut r_ids = tokenizer.encode(response);
    r_ids.push(tokenizer.eos_id);

    if p_ids.len() + 2 >= max_seq_len || r_ids.len() < 2 {
        return None;
    }
    let mut full: Vec<usize> = Vec::with_capacity(p_ids.len() + r_ids.len());
    full.extend_from_slice(&p_ids);
    full.extend_from_slice(&r_ids);
    if full.len() > max_seq_len + 1 {
        full.truncate(max_seq_len + 1);
    }
    let prompt_len = p_ids.len();
    let seq = full.len() - 1;
    let mut input_ids = Vec::with_capacity(seq);
    let mut target_ids = Vec::with_capacity(seq);
    for t in 0..seq {
        input_ids.push(full[t] as u32);
        // Position t predicts token t+1; supervise ONLY tokens belonging to assistant response + EOS!
        if t + 1 >= prompt_len {
            target_ids.push(full[t + 1] as i32);
        } else {
            target_ids.push(-100);
        }
    }
    if target_ids.iter().all(|&t| t < 0) {
        return None;
    }
    Some(TokenizedSft { input_ids, target_ids })
}

pub fn tokenize_masked_multi_turn(
    tokenizer: &AgentTokenizer,
    turns: &[(&str, &str)],
    max_seq_len: usize,
) -> Option<TokenizedSft> {
    let mut full: Vec<usize> = Vec::new();
    let mut supervise: Vec<bool> = Vec::new();
    let head = tokenizer.encode(&format!("{BOS_TOKEN}{SYS_TOKEN}{SYSTEM_CHAT_PROMPT}"));
    supervise.resize(head.len(), false);
    full.extend(head);

    for &(u, a) in turns {
        let u_part = tokenizer.encode(&format!("{USER_TOKEN}{u}{ASSISTANT_TOKEN}"));
        supervise.resize(supervise.len() + u_part.len(), false);
        full.extend(u_part);

        let mut a_part = tokenizer.encode(a);
        a_part.push(tokenizer.eos_id);
        supervise.resize(supervise.len() + a_part.len(), true);
        full.extend(a_part);
    }
    if full.len() > max_seq_len + 1 {
        full.truncate(max_seq_len + 1);
        supervise.truncate(max_seq_len + 1);
    }
    if full.len() < 4 {
        return None;
    }
    let seq = full.len() - 1;
    let mut input_ids = Vec::with_capacity(seq);
    let mut target_ids = Vec::with_capacity(seq);
    for t in 0..seq {
        input_ids.push(full[t] as u32);
        target_ids.push(if supervise[t + 1] { full[t + 1] as i32 } else { -100 });
    }
    Some(TokenizedSft { input_ids, target_ids })
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

/// Build balanced SFT datasets:
/// - `chat_sft`: rich Russian conversational core + casing/punctuation variants + multi-turn + negative-RAG examples.
/// - `qa_sft`: context-grounded (75%) and parametric (25%) Q&A mined from 52 MB of local Russian Wikipedia.
pub fn build_sft_datasets(
    tokenizer: &AgentTokenizer,
    mined_qa: &[MinedQa],
    wiki_paragraphs: &[String],
    max_seq_len: usize,
    seed: u64,
) -> (Vec<TokenizedSft>, Vec<TokenizedSft>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut chat_sft = Vec::new();
    let mut qa_sft = Vec::new();

    // 1. Core dialogues + casing/punctuation variations + negative-RAG (ignore unrelated memory!)
    for d in CORE_DIALOGUES {
        let variants = [
            d.user.to_string(),
            capitalize_first(d.user),
            d.user.trim_end_matches(&['?', '!'][..]).to_string(),
            format!("{}?", capitalize_first(d.user.trim_end_matches(&['?', '!'][..]))),
        ];
        let mut uniq_v = HashSet::new();
        for v in variants {
            if uniq_v.insert(v.clone()) {
                let prompt = format_chat_prompt(None, &[], &v);
                if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt, d.assistant, max_seq_len) {
                    chat_sft.push(ex);
                }
            }
        }
        // Negative-RAG: pair casual turns with random unrelated wiki passage so model learns to ignore noise!
        if d.casual && !wiki_paragraphs.is_empty() {
            for _ in 0..1 {
                let distractor_raw = &wiki_paragraphs[rng.gen_range(0..wiki_paragraphs.len())];
                let distractor = take_first_sentences(distractor_raw, 180);
                let prompt = format_chat_prompt(Some(&distractor), &[], d.user);
                if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt, d.assistant, max_seq_len) {
                    chat_sft.push(ex);
                }
            }
        }
        // Positive-RAG for factual core topics (ИИ, Rust, физика, гравитация...)
        if !d.casual {
            let prompt = format_chat_prompt(Some(d.assistant), &[], d.user);
            if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt, d.assistant, max_seq_len) {
                chat_sft.push(ex);
            }
        }
    }

    // 1b. Embodied Somatic & Affective dialogues (grief, fog, motor freeze, tears, inertia, comfort, fear, anger, joy)
    // Repeated with casing/punctuation variants so DualWeight-RU deeply internalizes interoceptive state conditioning!
    for ex in SOMATIC_DIALOGUES {
        let variants = [
            ex.user.to_string(),
            capitalize_first(ex.user),
            ex.user.trim_end_matches(&['?', '!', '.'][..]).to_string(),
        ];
        let mut uniq = HashSet::new();
        for v in variants {
            if uniq.insert(v.clone()) {
                let prompt = format_somatic_chat_prompt(Some(ex.state_tag), None, &[], &v);
                if let Some(tok_ex) = tokenize_masked_single_turn(tokenizer, &prompt, ex.assistant, max_seq_len) {
                    // Strong weight (x4) so embodied emotions are sharp and authentic without losing casual/fact skills
                    for _ in 0..4 {
                        chat_sft.push(tok_ex.clone());
                    }
                }
            }
        }
    }

    // 1c. Emotion-driven Creative Synthesis & Conceptual Blending (A + B -> fresh invention!)
    for ce in CREATIVE_EXAMPLES {
        for q_var in [ce.user.to_string(), capitalize_first(ce.user)] {
            let prompt = format_creative_prompt(ce.emotion, ce.concept_a, ce.concept_b, &q_var);
            if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt, ce.assistant, max_seq_len) {
                for _ in 0..3 {
                    chat_sft.push(ex.clone());
                }
            }
        }
    }
    for (emo, ca, cb, uq, ans) in build_combinatorial_blends() {
        let prompt = format_creative_prompt(&emo, &ca, &cb, &uq);
        if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt, &ans, max_seq_len) {
            for _ in 0..2 {
                chat_sft.push(ex.clone());
            }
        }
    }

    // 2. Multi-turn conversations (repeated x3 for strong multi-turn continuity)
    for turns in MULTI_TURN_DIALOGUES {
        if let Some(ex) = tokenize_masked_multi_turn(tokenizer, turns, max_seq_len) {
            for _ in 0..3 {
                chat_sft.push(ex.clone());
            }
        }
    }

    // 3. Mined Wikipedia Q&A (75% memory-grounded RAG, 25% parametric)
    let q_templates = [
        "Что такое {t}?",
        "что такое {t}",
        "Объясни, что такое {t}.",
        "Расскажи про {t}.",
        "расскажи про {t}",
        "Что ты знаешь про {t}?",
        "Кратко объясни, что такое {t}?",
        "Что значит {t}?",
    ];
    for (idx, qa) in mined_qa.iter().enumerate() {
        let tmpl = q_templates[idx % q_templates.len()];
        let term_q = if idx % 3 == 0 { qa.term.to_lowercase() } else { qa.term.clone() };
        let user_q = tmpl.replace("{t}", &term_q);

        // Strictly memory-grounded RAG example (teaches sharp attention copying from "Память:" without guessing random nouns!)
        let prompt_rag = format_chat_prompt(Some(&qa.passage), &[], &user_q);
        if let Some(ex) = tokenize_masked_single_turn(tokenizer, &prompt_rag, &qa.answer, max_seq_len) {
            qa_sft.push(ex);
        }
    }

    chat_sft.shuffle(&mut rng);
    qa_sft.shuffle(&mut rng);
    (chat_sft, qa_sft)
}

/// Seed RustBrain with clean core facts + mined Wikipedia definitions (accent-free!).
pub fn seed_brain_for_chat(brain: &mut BrainBridge, mined_qa: &[MinedQa], max_wiki_facts: usize) -> usize {
    let mut added = 0usize;
    for d in CORE_DIALOGUES {
        if !d.casual {
            brain.ingest(&format!("core_{added}"), d.assistant);
            added += 1;
        }
    }
    for qa in mined_qa.iter().take(max_wiki_facts) {
        brain.ingest(&format!("wiki_{added}"), &qa.passage);
        added += 1;
    }
    added
}