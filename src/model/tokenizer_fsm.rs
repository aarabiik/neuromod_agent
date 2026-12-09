//! Pure-Rust Byte-Level BPE Tokenizer (32k) + 100% Valid Grammar-Constrained FSM Tool Decoder.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

pub const BOS_TOKEN: &str = "<|bos|>";
pub const EOS_TOKEN: &str = "<|eos|>";
pub const PAD_TOKEN: &str = "<|pad|>";
pub const SYS_TOKEN: &str = "<|sys|>";
pub const USER_TOKEN: &str = "<|user|>";
pub const THOUGHT_TOKEN: &str = "<|thought|>";
pub const TOOL_CALL_TOKEN: &str = "<|tool_call|>";
pub const TOOL_END_TOKEN: &str = "<|tool_end|>";
pub const OBS_TOKEN: &str = "<|obs|>";
pub const OBS_END_TOKEN: &str = "<|obs_end|>";
pub const ASSISTANT_TOKEN: &str = "<|assistant|>";

pub const SPECIAL_TOKENS: &[&str] = &[
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SYS_TOKEN,
    USER_TOKEN,
    THOUGHT_TOKEN,
    TOOL_CALL_TOKEN,
    TOOL_END_TOKEN,
    OBS_TOKEN,
    OBS_END_TOKEN,
    ASSISTANT_TOKEN,
];

const BOOTSTRAP_CORPUS: &[&str] = &[
    r#"{"tool": "FileRead", "args": {"path": "notes.txt"}}"#,
    r#"{"tool": "FileWrite", "args": {"path": "solution.rs", "content": "fn main() { println!(\"42\"); }"}}"#,
    r#"{"tool": "CodeExec", "args": {"code": "fn main() { assert_eq!(2 + 2, 4); println!(\"4\"); }"}}"#,
    r#"{"tool": "WebSearch", "args": {"url": "https://doc.rust-lang.org/std/"}}"#,
    r#"{"tool": "KBQuery", "args": {"query": "гравитация физика свет", "top_k": 4}}"#,
    "fn fibonacci(n: u64) -> u64 { if n <= 1 { n } else { fibonacci(n-1) + fibonacci(n-2) } }",
    "true false null 0 1 2 3 4 5 6 7 8 9 -1 0.5 100",
    "Гравитация — универсальное фундаментальное взаимодействие между телами с массой.",
    "Фотосинтез — химический процесс преобразования энергии света в энергию связей.",
    "Алгоритм — конечная последовательность точно заданных правил решения задачи.",
    "Спайковая нейросеть передает сигналы импульсами и обновляет синапсы по правилу Хебба и Ойи.",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTokenizer {
    pub target_vocab_size: usize,
    pub vocab: Vec<Vec<u8>>,             // token_id -> raw UTF-8 bytes
    pub merges: Vec<(usize, usize, usize)>, // (left, right, new_id)
    pub bos_id: usize,
    pub eos_id: usize,
    pub pad_id: usize,
    pub tool_call_id: usize,
    pub tool_end_id: usize,
    #[serde(skip)]
    merge_rank: HashMap<(usize, usize), (usize, usize)>, // (a, b) -> (rank, new_id)
}

/// GPT-2 / Llama-style lightweight pre-tokenizer: groups optional single leading space + word/number,
/// or punctuation / newline runs. Lossless: concatenating chunks reproduces `text` byte-for-byte.
fn split_pretokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let start = i;
        let ch = text[i..].chars().next().unwrap();
        if ch == ' ' {
            let next_i = i + 1;
            if next_i < n {
                let nch = text[next_i..].chars().next().unwrap();
                if nch.is_alphanumeric() || nch == '_' {
                    i = next_i;
                    while i < n {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphanumeric() || c == '_' {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    out.push(&text[start..i]);
                    continue;
                }
            }
            // Run of spaces capped at 4 so Python PEP-8 indents ("    ", "        ") share exact tokens
            while i < n && bytes[i] == b' ' && (i - start) < 4 {
                i += 1;
            }
            out.push(&text[start..i]);
        } else if ch.is_alphanumeric() || ch == '_' {
            while i < n {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphanumeric() || c == '_' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&text[start..i]);
        } else if ch == '\n' || ch == '\r' || ch == '\t' {
            i += ch.len_utf8();
            out.push(&text[start..i]);
        } else {
            // Preserve common 2-char Python / math / Rust operators as unified pretokens
            let rb = &bytes[i..];
            let two_op = rb.len() >= 2
                && matches!(
                    (rb[0], rb[1]),
                    (b'=', b'=') | (b'!', b'=') | (b'<', b'=') | (b'>', b'=')
                    | (b'/', b'/') | (b'*', b'*') | (b'-', b'>') | (b'+', b'=')
                    | (b'-', b'=') | (b'*', b'=') | (b'/', b'=') | (b':', b'=')
                    | (b'<', b'<') | (b'>', b'>')
                );
            if two_op {
                i += 2;
            } else {
                i += ch.len_utf8();
            }
            out.push(&text[start..i]);
        }
    }
    out
}

impl AgentTokenizer {
    pub fn train(vocab_size: usize, extra_texts: &[String]) -> Self {
        Self::train_bpe_corpus(vocab_size, extra_texts, 2048)
    }

    /// Fast inverted-index Russian + Code BPE trainer capable of training 6k-16k vocab on 50+ MB in seconds.
    pub fn train_bpe_corpus(vocab_size: usize, extra_texts: &[String], max_merges_cap: usize) -> Self {
        use std::collections::{BinaryHeap, HashSet};

        let mut vocab: Vec<Vec<u8>> = Vec::new();
        for &sp in SPECIAL_TOKENS {
            vocab.push(sp.as_bytes().to_vec());
        }
        // Guarantee all 256 raw byte tokens exist (IDs 11..266) -> 100% lossless UTF-8
        let byte_offset = SPECIAL_TOKENS.len();
        for b in 0u8..=255 {
            vocab.push(vec![b]);
        }

        let target_merges = vocab_size.saturating_sub(vocab.len()).min(max_merges_cap);

        // 1. Pre-tokenize corpus into weighted unique byte-chunks
        let mut word_freq: HashMap<Vec<u8>, usize> = HashMap::new();
        for &t in BOOTSTRAP_CORPUS {
            for ch in split_pretokens(t) {
                *word_freq.entry(ch.as_bytes().to_vec()).or_insert(0) += 20;
            }
        }
        for t in extra_texts {
            // Strip special tokens before pre-tokenizing
            let mut rest = t.as_str();
            while !rest.is_empty() {
                let mut earliest: Option<(usize, usize)> = None;
                for &sp in SPECIAL_TOKENS {
                    if let Some(pos) = rest.find(sp) {
                        if earliest.map(|e| pos < e.0).unwrap_or(true) {
                            earliest = Some((pos, sp.len()));
                        }
                    }
                }
                let (plain, next_rest) = match earliest {
                    Some((pos, len)) => (&rest[..pos], &rest[pos + len..]),
                    None => (rest, ""),
                };
                for ch in split_pretokens(plain) {
                    if ch.len() <= 48 {
                        *word_freq.entry(ch.as_bytes().to_vec()).or_insert(0) += 1;
                    }
                }
                rest = next_rest;
            }
        }

        // Keep top 60,000 chunks by frequency for blazing-fast exact BPE
        let mut entries: Vec<(Vec<u8>, usize)> = word_freq.into_iter().filter(|(b, _)| b.len() >= 2).collect();
        if entries.len() > 60_000 {
            entries.sort_unstable_by(|a, b| b.1.cmp(&a.1));
            entries.truncate(60_000);
        }

        let mut words: Vec<Vec<usize>> = Vec::with_capacity(entries.len());
        let mut freqs: Vec<usize> = Vec::with_capacity(entries.len());
        for (bytes, f) in entries {
            words.push(bytes.into_iter().map(|b| byte_offset + b as usize).collect());
            freqs.push(f);
        }

        // 2. Build inverted index: pair -> (count, set of word indices)
        let mut pair_counts: HashMap<(usize, usize), i64> = HashMap::new();
        let mut pair_words: HashMap<(usize, usize), HashSet<usize>> = HashMap::new();
        for (wid, w) in words.iter().enumerate() {
            let f = freqs[wid] as i64;
            for pair in w.windows(2) {
                let key = (pair[0], pair[1]);
                *pair_counts.entry(key).or_insert(0) += f;
                pair_words.entry(key).or_default().insert(wid);
            }
        }

        // Max-heap with lazy staleness validation
        let mut heap: BinaryHeap<(i64, std::cmp::Reverse<(usize, usize)>)> = BinaryHeap::new();
        for (&pair, &cnt) in &pair_counts {
            if cnt >= 2 {
                heap.push((cnt, std::cmp::Reverse(pair)));
            }
        }

        let mut merges: Vec<(usize, usize, usize)> = Vec::with_capacity(target_merges);
        for _ in 0..target_merges {
            let best_pair = loop {
                let Some((cnt, std::cmp::Reverse(pair))) = heap.pop() else {
                    break None;
                };
                let cur = *pair_counts.get(&pair).unwrap_or(&0);
                if cur == cnt && cur >= 2 {
                    break Some(pair);
                }
            };
            let Some((best_a, best_b)) = best_pair else { break };

            let new_id = vocab.len();
            let mut merged_bytes = vocab[best_a].clone();
            merged_bytes.extend_from_slice(&vocab[best_b]);
            vocab.push(merged_bytes);
            merges.push((best_a, best_b, new_id));

            let affected: Vec<usize> = pair_words
                .remove(&(best_a, best_b))
                .map(|s| s.into_iter().collect())
                .unwrap_or_default();
            pair_counts.insert((best_a, best_b), 0);

            let mut touched_pairs: HashSet<(usize, usize)> = HashSet::new();
            for wid in affected {
                let w = &words[wid];
                if w.len() < 2 {
                    continue;
                }
                let f = freqs[wid] as i64;
                // Subtract old pairs
                for pr in w.windows(2) {
                    let key = (pr[0], pr[1]);
                    if let Some(c) = pair_counts.get_mut(&key) {
                        *c -= f;
                    }
                    touched_pairs.insert(key);
                }
                // Merge in word
                let mut next = Vec::with_capacity(w.len());
                let mut i = 0;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == best_a && w[i + 1] == best_b {
                        next.push(new_id);
                        i += 2;
                    } else {
                        next.push(w[i]);
                        i += 1;
                    }
                }
                // Add new pairs
                for pr in next.windows(2) {
                    let key = (pr[0], pr[1]);
                    *pair_counts.entry(key).or_insert(0) += f;
                    pair_words.entry(key).or_default().insert(wid);
                    touched_pairs.insert(key);
                }
                words[wid] = next;
            }
            for tp in touched_pairs {
                let c = *pair_counts.get(&tp).unwrap_or(&0);
                if c >= 2 {
                    heap.push((c, std::cmp::Reverse(tp)));
                }
            }
        }

        let mut tok = Self {
            target_vocab_size: vocab_size.max(vocab.len()),
            vocab,
            merges,
            bos_id: 0,
            eos_id: 1,
            pad_id: 2,
            tool_call_id: 6,
            tool_end_id: 7,
            merge_rank: HashMap::new(),
        };
        tok.rebuild_index();
        tok
    }

    pub fn rebuild_index(&mut self) {
        self.merge_rank.clear();
        for (rank, &(a, b, new_id)) in self.merges.iter().enumerate() {
            self.merge_rank.insert((a, b), (rank, new_id));
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.target_vocab_size.max(self.vocab.len())
    }

    pub fn actual_vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        if let Some(par) = p.parent() {
            fs::create_dir_all(par).map_err(|e| e.to_string())?;
        }
        let s = serde_json::to_string(self).map_err(|e| e.to_string())?;
        fs::write(p, s).map_err(|e| e.to_string())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let s = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let mut tok: Self = serde_json::from_str(&s).map_err(|e| e.to_string())?;
        tok.rebuild_index();
        Ok(tok)
    }

    fn encode_word_bytes(&self, word: &[u8]) -> Vec<usize> {
        let byte_offset = SPECIAL_TOKENS.len();
        let mut ids: Vec<usize> = word.iter().map(|&b| byte_offset + b as usize).collect();
        if ids.len() < 2 || self.merge_rank.is_empty() {
            return ids;
        }
        loop {
            let mut best: Option<(usize, usize, usize)> = None;
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, new_id)) = self.merge_rank.get(&(ids[i], ids[i + 1])) {
                    if best.map(|b| rank < b.0).unwrap_or(true) {
                        best = Some((rank, i, new_id));
                    }
                }
            }
            let Some((_, pos, new_id)) = best else { break };
            let target_a = ids[pos];
            let target_b = ids[pos + 1];
            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == target_a && ids[i + 1] == target_b {
                    next.push(new_id);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
            if ids.len() < 2 {
                break;
            }
        }
        ids
    }

    fn encode_plain_cached<'a>(&self, chunk: &'a str, cache: &mut HashMap<&'a str, Vec<usize>>, out: &mut Vec<usize>) {
        for piece in split_pretokens(chunk) {
            if let Some(cached) = cache.get(piece) {
                out.extend_from_slice(cached);
            } else {
                let ids = self.encode_word_bytes(piece.as_bytes());
                out.extend_from_slice(&ids);
                if cache.len() < 120_000 {
                    cache.insert(piece, ids);
                }
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut cache: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, usize)> = None;
            for (sid, &sp) in SPECIAL_TOKENS.iter().enumerate() {
                if let Some(pos) = rest.find(sp) {
                    if earliest.map(|e| pos < e.0).unwrap_or(true) {
                        earliest = Some((pos, sid, sp.len()));
                    }
                }
            }
            match earliest {
                Some((pos, sid, len)) => {
                    if pos > 0 {
                        self.encode_plain_cached(&rest[..pos], &mut cache, &mut out);
                    }
                    out.push(sid);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain_cached(rest, &mut cache, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Encode a large list of strings in parallel using Rayon.
    pub fn encode_batch_u32(&self, texts: &[String]) -> Vec<Vec<u32>> {
        use rayon::prelude::*;
        texts
            .par_iter()
            .map(|t| self.encode(t).into_iter().map(|id| id as u32).collect())
            .collect()
    }
    pub fn decode(&self, ids: &[usize], skip_special_tokens: bool) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let n_sp = SPECIAL_TOKENS.len();
        for &tid in ids {
            if skip_special_tokens && tid < n_sp {
                continue;
            }
            if let Some(piece) = self.vocab.get(tid) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Return valid UTF-8 pieces for non-special tokens (ASCII/complete UTF-8 pieces used by FSM).
    pub fn utf8_token_pieces(&self) -> Vec<(usize, String)> {
        let n_sp = SPECIAL_TOKENS.len();
        let mut out = Vec::new();
        for (tid, bytes) in self.vocab.iter().enumerate().skip(n_sp) {
            if let Ok(s) = std::str::from_utf8(bytes) {
                if !s.is_empty() {
                    out.push((tid, s.to_string()));
                }
            }
        }
        out
    }
}

// =========================================================================
// Strict Deterministic JSON Tool-Call FSM (Hard Invariant #10)
// =========================================================================

#[derive(Debug, Clone)]
pub struct ArgSpec {
    pub name: String,
    pub arg_type: String, // "string", "integer", "number", "boolean"
}

fn is_safe_str_char(ch: char) -> bool {
    let code = ch as u32;
    if code < 0x20 || code == 0x7F || code == 0xFFFD {
        return false;
    }
    ch != '"' && ch != '\\'
}

#[derive(Debug)]
enum ParseState {
    Invalid,
    Complete,
    Literal(Vec<String>),
    StringVal { cur_len: usize, max_len: usize },
    IntVal { digits: usize, has_sign: bool, max_len: usize },
    BoolVal(Vec<String>),
}

fn parse_tool_prefix(buf: &str, schemas: &BTreeMap<String, Vec<ArgSpec>>, max_str_len: usize) -> ParseState {
    let prefix0 = r#"{"tool": ""#;
    if buf.len() < prefix0.len() {
        return if prefix0.starts_with(buf) {
            ParseState::Literal(vec![prefix0[buf.len()..].to_string()])
        } else {
            ParseState::Invalid
        };
    }
    if !buf.starts_with(prefix0) {
        return ParseState::Invalid;
    }
    let mut pos = prefix0.len();

    let mut matched_tool: Option<&String> = None;
    let mut partial_tools: Vec<String> = Vec::new();
    for tname in schemas.keys() {
        let full_tail = format!("{tname}\", \"args\": {{");
        let rem = &buf[pos..];
        if rem.starts_with(&full_tail) {
            matched_tool = Some(tname);
            pos += full_tail.len();
            break;
        }
        if full_tail.starts_with(rem) {
            partial_tools.push(full_tail[rem.len()..].to_string());
        }
    }
    let Some(tool_name) = matched_tool else {
        return if partial_tools.is_empty() {
            ParseState::Invalid
        } else {
            ParseState::Literal(partial_tools)
        };
    };

    let args = &schemas[tool_name];
    let bytes_len = buf.len();
    for (idx, arg) in args.iter().enumerate() {
        let sep = if idx > 0 { ", " } else { "" };
        let key_lit = format!("{sep}\"{}\": ", arg.name);
        let rem = &buf[pos..];
        if rem.len() < key_lit.len() {
            return if key_lit.starts_with(rem) {
                ParseState::Literal(vec![key_lit[rem.len()..].to_string()])
            } else {
                ParseState::Invalid
            };
        }
        if !rem.starts_with(&key_lit) {
            return ParseState::Invalid;
        }
        pos += key_lit.len();

        match arg.arg_type.as_str() {
            "string" => {
                if pos == bytes_len {
                    return ParseState::Literal(vec!["\"".to_string()]);
                }
                if !buf[pos..].starts_with('"') {
                    return ParseState::Invalid;
                }
                pos += 1;
                let mut str_len = 0usize;
                let mut closed = false;
                for (off, ch) in buf[pos..].char_indices() {
                    if ch == '"' {
                        pos += off + 1;
                        closed = true;
                        break;
                    }
                    if !is_safe_str_char(ch) {
                        return ParseState::Invalid;
                    }
                    str_len += 1;
                    if str_len > max_str_len {
                        return ParseState::Invalid;
                    }
                }
                if !closed {
                    return ParseState::StringVal { cur_len: str_len, max_len: max_str_len };
                }
            }
            "integer" | "number" => {
                let max_num = 8usize;
                if pos == bytes_len {
                    return ParseState::IntVal { digits: 0, has_sign: false, max_len: max_num };
                }
                let mut has_sign = false;
                if buf[pos..].starts_with('-') {
                    has_sign = true;
                    pos += 1;
                    if pos == bytes_len {
                        return ParseState::IntVal { digits: 0, has_sign: true, max_len: max_num };
                    }
                }
                let num_start = pos;
                let mut digits = 0usize;
                while pos < bytes_len && buf.as_bytes()[pos].is_ascii_digit() {
                    digits += 1;
                    if digits > max_num {
                        return ParseState::Invalid;
                    }
                    pos += 1;
                }
                if digits == 0 || (digits > 1 && buf.as_bytes()[num_start] == b'0') {
                    return ParseState::Invalid;
                }
                if pos == bytes_len {
                    return ParseState::IntVal { digits, has_sign, max_len: max_num };
                }
            }
            "boolean" => {
                let rem_b = &buf[pos..];
                let mut ok_b = false;
                let mut parts = Vec::new();
                for lit in ["true", "false"] {
                    if rem_b.starts_with(lit) {
                        pos += lit.len();
                        ok_b = true;
                        break;
                    }
                    if lit.starts_with(rem_b) {
                        parts.push(lit[rem_b.len()..].to_string());
                    }
                }
                if !ok_b {
                    return if parts.is_empty() { ParseState::Invalid } else { ParseState::BoolVal(parts) };
                }
            }
            _ => return ParseState::Invalid,
        }
    }

    let close_lit = "}}";
    let rem_end = &buf[pos..];
    if rem_end == close_lit {
        ParseState::Complete
    } else if close_lit.starts_with(rem_end) {
        ParseState::Literal(vec![close_lit[rem_end.len()..].to_string()])
    } else {
        ParseState::Invalid
    }
}

pub struct ToolCallFSMProcessor {
    pub tool_call_id: usize,
    pub tool_end_id: usize,
    pub schemas: BTreeMap<String, Vec<ArgSpec>>,
    pub max_str_len: usize,
    pub force_active: bool,
    pub max_new_tokens: Option<usize>,
    piece_map: HashMap<usize, String>,
    by_first_char: HashMap<char, Vec<(usize, String)>>,
    safe_str_tokens: Vec<(usize, String)>,
    digit_tokens: Vec<(usize, String)>,
}

impl ToolCallFSMProcessor {
    pub fn new(
        tokenizer: &AgentTokenizer,
        schemas: BTreeMap<String, Vec<ArgSpec>>,
        max_str_len: usize,
        force_active: bool,
        max_new_tokens: Option<usize>,
    ) -> Self {
        let mut piece_map = HashMap::new();
        let mut by_first_char: HashMap<char, Vec<(usize, String)>> = HashMap::new();
        let mut safe_str_tokens = Vec::new();
        let mut digit_tokens = Vec::new();

        for (tid, s) in tokenizer.utf8_token_pieces() {
            piece_map.insert(tid, s.clone());
            if let Some(first) = s.chars().next() {
                by_first_char.entry(first).or_default().push((tid, s.clone()));
            }
            if s.chars().count() <= 8 && s.chars().all(is_safe_str_char) {
                safe_str_tokens.push((tid, s.clone()));
            }
            if s.len() <= 4 && s.bytes().all(|b| b.is_ascii_digit()) {
                digit_tokens.push((tid, s));
            }
        }
        Self {
            tool_call_id: tokenizer.tool_call_id,
            tool_end_id: tokenizer.tool_end_id,
            schemas,
            max_str_len: max_str_len.max(1),
            force_active,
            max_new_tokens,
            piece_map,
            by_first_char,
            safe_str_tokens,
            digit_tokens,
        }
    }

    fn active_buffer(&self, generated: &[usize]) -> Option<String> {
        let mut last_tc: Option<usize> = None;
        let mut last_te: Option<usize> = None;
        for (i, &tid) in generated.iter().enumerate() {
            if tid == self.tool_call_id {
                last_tc = Some(i);
            } else if tid == self.tool_end_id {
                last_te = Some(i);
            }
        }
        let inner = match (last_tc, last_te) {
            (Some(tc), Some(te)) if tc > te => &generated[tc + 1..],
            (Some(tc), None) => &generated[tc + 1..],
            (None, None) if self.force_active => generated,
            _ => return None,
        };
        let mut buf = String::new();
        for &tid in inner {
            if let Some(s) = self.piece_map.get(&tid) {
                buf.push_str(s);
            }
        }
        Some(buf)
    }

    fn effective_max_str_len(&self, generated: &[usize]) -> usize {
        match self.max_new_tokens {
            None => self.max_str_len,
            Some(budget) => {
                let rem = budget.saturating_sub(generated.len());
                if rem <= 24 { 0 } else { self.max_str_len.min(rem - 24) }
            }
        }
    }

    pub fn mask_logits(&self, generated: &[usize], logits: &mut [f32]) {
        let Some(buf) = self.active_buffer(generated) else {
            if self.tool_end_id < logits.len() {
                logits[self.tool_end_id] = f32::NEG_INFINITY;
            }
            return;
        };

        let eff_str_len = self.effective_max_str_len(generated);
        let state = parse_tool_prefix(&buf, &self.schemas, self.max_str_len);
        let mut allowed: Vec<usize> = Vec::new();

        match state {
            ParseState::Invalid | ParseState::Complete => {
                allowed.push(self.tool_end_id);
            }
            ParseState::Literal(opts) | ParseState::BoolVal(opts) => {
                let mut seen_chars = Vec::new();
                for o in &opts {
                    if let Some(ch) = o.chars().next() {
                        if !seen_chars.contains(&ch) {
                            seen_chars.push(ch);
                        }
                    }
                }
                for ch in seen_chars {
                    if let Some(cands) = self.by_first_char.get(&ch) {
                        for (tid, s) in cands {
                            let mut next = buf.clone();
                            next.push_str(s);
                            if !matches!(parse_tool_prefix(&next, &self.schemas, self.max_str_len), ParseState::Invalid) {
                                allowed.push(*tid);
                            }
                        }
                    }
                }
            }
            ParseState::StringVal { cur_len, max_len } => {
                let budget_len = max_len.min(eff_str_len);
                if let Some(cands) = self.by_first_char.get(&'"') {
                    for (tid, s) in cands {
                        let mut next = buf.clone();
                        next.push_str(s);
                        if !matches!(parse_tool_prefix(&next, &self.schemas, self.max_str_len), ParseState::Invalid) {
                            allowed.push(*tid);
                        }
                    }
                }
                if cur_len < budget_len {
                    let room = budget_len - cur_len;
                    for (tid, s) in &self.safe_str_tokens {
                        if s.chars().count() <= room {
                            allowed.push(*tid);
                        }
                    }
                }
            }
            ParseState::IntVal { digits, has_sign, max_len } => {
                if digits == 0 && !has_sign {
                    if let Some(cands) = self.by_first_char.get(&'-') {
                        for (tid, s) in cands {
                            let mut next = buf.clone();
                            next.push_str(s);
                            if !matches!(parse_tool_prefix(&next, &self.schemas, self.max_str_len), ParseState::Invalid) {
                                allowed.push(*tid);
                            }
                        }
                    }
                }
                let tight = self.max_new_tokens.map(|b| b.saturating_sub(generated.len()) <= 16).unwrap_or(false);
                if digits < max_len && !(tight && digits > 0) {
                    let room = max_len - digits;
                    for (tid, s) in &self.digit_tokens {
                        if s.len() <= room {
                            let mut next = buf.clone();
                            next.push_str(s);
                            if !matches!(parse_tool_prefix(&next, &self.schemas, self.max_str_len), ParseState::Invalid) {
                                allowed.push(*tid);
                            }
                        }
                    }
                }
                if digits > 0 {
                    for ch in [',', '}'] {
                        if let Some(cands) = self.by_first_char.get(&ch) {
                            for (tid, s) in cands {
                                let mut next = buf.clone();
                                next.push_str(s);
                                if !matches!(parse_tool_prefix(&next, &self.schemas, self.max_str_len), ParseState::Invalid) {
                                    allowed.push(*tid);
                                }
                            }
                        }
                    }
                }
            }
        }

        if allowed.is_empty() {
            allowed.push(self.tool_end_id);
        }

        let mut keep = vec![false; logits.len()];
        for tid in allowed {
            if tid < keep.len() {
                keep[tid] = true;
            }
        }
        for (i, v) in logits.iter_mut().enumerate() {
            if !keep[i] {
                *v = f32::NEG_INFINITY;
            }
        }
    }
}

pub fn extract_tool_call_json(text: &str) -> Option<Value> {
    let start = text.find(TOOL_CALL_TOKEN)? + TOOL_CALL_TOKEN.len();
    let tail = &text[start..];
    let raw = match tail.find(TOOL_END_TOKEN) {
        Some(end) => tail[..end].trim(),
        None => tail.trim(),
    };
    if raw.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str(raw).ok()?;
    if val.is_object() && val.get("tool").is_some() && val.get("args").is_some() {
        Some(val)
    } else {
        None
    }
}