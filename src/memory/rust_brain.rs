//! Native Rust Spiking Associative Knowledge Base & 3-Factor Hebbian Hippocampus.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

const EBK_MAGIC: [u8; 4] = *b"EBK1";
const WINDOW_SIZE: usize = 4;
const INIT_SYNAPSE_BOOST: f32 = 0.12;
const HOP1_THRESHOLD: f32 = 0.05;
const HOP1_SCALE: f32 = 0.5;
const BM25_K1: f32 = 1.5;
const BM25_B: f32 = 0.75;
const COS_WEIGHT: f32 = 0.35;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn normalize_word(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        for lc in ch.to_lowercase() {
            if lc == 'ё' {
                out.push('е');
            } else if lc.is_alphanumeric() || lc == '_' {
                out.push(lc);
            }
        }
    }
    out
}

pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                if lc == 'ё' {
                    cur.push('е');
                } else {
                    cur.push(lc);
                }
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 || cur.chars().all(|c| c.is_ascii_digit()) {
                tokens.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && (cur.chars().count() >= 2 || cur.chars().all(|c| c.is_ascii_digit())) {
        tokens.push(cur);
    }
    tokens
}

pub fn compute_embedding(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0f32; dim];
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return vec;
    }

    for tok in &tokens {
        let h0 = fnv1a_64(tok.as_bytes());
        for k in 0..2u64 {
            let m = splitmix64(h0.wrapping_add(k.wrapping_mul(0x517c_c1b7_2722_0a95)));
            let idx = (m as usize) % dim;
            let sign = if (m >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            vec[idx] += sign;
        }
        let chars: Vec<char> = tok.chars().collect();
        if chars.len() >= 3 {
            let mut buf = String::with_capacity(16);
            for w in chars.windows(3) {
                buf.clear();
                for &c in w {
                    buf.push(c);
                }
                let hg = splitmix64(fnv1a_64(buf.as_bytes()) ^ 0xa5a5_5a5a_f0f0_0f0f);
                let idx = (hg as usize) % dim;
                let sign = if (hg >> 63) == 0 { 1.0f32 } else { -1.0f32 };
                vec[idx] += 0.35 * sign;
            }
        }
    }

    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn crc32_bytes(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DocRecord {
    text: String,
    term_freq: BTreeMap<String, u32>,
    len: usize,
    embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RustBrain {
    embed_dim: usize,
    docs: BTreeMap<String, DocRecord>,
    doc_freq: BTreeMap<String, usize>,
    synapses: BTreeMap<String, BTreeMap<String, f32>>,
    total_tokens: usize,
}

impl RustBrain {
    pub fn new(embed_dim: usize) -> Self {
        assert!(embed_dim > 0, "embed_dim must be > 0");
        Self {
            embed_dim,
            docs: BTreeMap::new(),
            doc_freq: BTreeMap::new(),
            synapses: BTreeMap::new(),
            total_tokens: 0,
        }
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    fn add_synapse_delta(&mut self, src: &str, dst: &str, delta: f32) {
        if src == dst || src.is_empty() || dst.is_empty() {
            return;
        }
        let entry = self
            .synapses
            .entry(src.to_string())
            .or_default()
            .entry(dst.to_string())
            .or_insert(0.0);
        *entry = (*entry + delta).clamp(-1.0, 1.0);
    }

    pub fn ingest(&mut self, doc_id: &str, text: &str) -> Vec<f32> {
        if let Some(old) = self.docs.remove(doc_id) {
            self.total_tokens = self.total_tokens.saturating_sub(old.len);
            for term in old.term_freq.keys() {
                if let Some(df) = self.doc_freq.get_mut(term) {
                    if *df <= 1 {
                        self.doc_freq.remove(term);
                    } else {
                        *df -= 1;
                    }
                }
            }
        }

        let tokens = tokenize(text);
        let len = tokens.len();
        let mut term_freq: BTreeMap<String, u32> = BTreeMap::new();
        for tok in &tokens {
            *term_freq.entry(tok.clone()).or_insert(0) += 1;
        }
        for term in term_freq.keys() {
            *self.doc_freq.entry(term.clone()).or_insert(0) += 1;
        }
        self.total_tokens += len;

        let n = tokens.len();
        for i in 0..n {
            let end = (i + WINDOW_SIZE).min(n);
            for j in (i + 1)..end {
                let u = tokens[i].as_str();
                let v = tokens[j].as_str();
                if u != v {
                    self.add_synapse_delta(u, v, INIT_SYNAPSE_BOOST);
                    self.add_synapse_delta(v, u, INIT_SYNAPSE_BOOST);
                }
            }
        }

        let embedding = compute_embedding(text, self.embed_dim);
        let ret = embedding.clone();
        self.docs.insert(
            doc_id.to_string(),
            DocRecord {
                text: text.to_string(),
                term_freq,
                len,
                embedding,
            },
        );
        ret
    }

    pub fn query(&self, text: &str, top_k: usize) -> Vec<(String, String, f32, Vec<f32>)> {
        if self.docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let seed_tokens = tokenize(text);
        let q_emb = compute_embedding(text, self.embed_dim);

        let mut q_weights: HashMap<String, f32> = HashMap::new();
        let mut unique_seeds: HashSet<String> = HashSet::new();
        for tok in seed_tokens {
            q_weights.insert(tok.clone(), 1.0);
            unique_seeds.insert(tok);
        }

        // 1-hop spiking activation expansion across synapses with w > 0.05
        for seed in &unique_seeds {
            if let Some(neighbors) = self.synapses.get(seed) {
                for (nbr, &w) in neighbors {
                    if w > HOP1_THRESHOLD && !unique_seeds.contains(nbr) {
                        let entry = q_weights.entry(nbr.clone()).or_insert(0.0);
                        *entry = (*entry + HOP1_SCALE * w).min(1.0);
                    }
                }
            }
        }

        let n_docs = self.docs.len() as f32;
        let avgdl = ((self.total_tokens as f32) / n_docs).max(1.0);

        let mut scored: Vec<(&String, &DocRecord, f32)> = Vec::with_capacity(self.docs.len());
        for (doc_id, doc) in &self.docs {
            let mut bm25 = 0.0f32;
            let dl = doc.len as f32;
            for (term, &qw) in &q_weights {
                if let Some(&tf_u32) = doc.term_freq.get(term) {
                    let tf = tf_u32 as f32;
                    let df = *self.doc_freq.get(term).unwrap_or(&0) as f32;
                    let idf = (((n_docs - df + 0.5) / (df + 0.5)) + 1.0).ln().max(0.0);
                    let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avgdl));
                    bm25 += qw * idf * (tf * (BM25_K1 + 1.0)) / denom.max(1e-6);
                }
            }
            let cos = dot(&q_emb, &doc.embedding);
            let score = bm25 + COS_WEIGHT * cos;
            if score > 1e-6 {
                scored.push((doc_id, doc, score));
            }
        }

        scored.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });

        scored
            .into_iter()
            .take(top_k)
            .map(|(doc_id, doc, score)| (doc_id.clone(), doc.text.clone(), score, doc.embedding.clone()))
            .collect()
    }

    pub fn reinforce(&mut self, concepts: &[String], reward: f32, lr: f32) -> usize {
        let mut norm_concepts: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for c in concepts {
            let toks = tokenize(c);
            if toks.is_empty() {
                let w = normalize_word(c);
                if !w.is_empty() && seen.insert(w.clone()) {
                    norm_concepts.push(w);
                }
            } else {
                for t in toks {
                    if seen.insert(t.clone()) {
                        norm_concepts.push(t);
                    }
                }
            }
        }
        let delta = lr * reward.clamp(-1.0, 1.0);
        let mut updated = 0usize;
        let m = norm_concepts.len();
        for i in 0..m {
            for j in 0..m {
                if i != j {
                    let u = norm_concepts[i].clone();
                    let v = norm_concepts[j].clone();
                    self.add_synapse_delta(&u, &v, delta);
                    updated += 1;
                }
            }
        }
        updated
    }

    pub fn sleep_consolidate(&mut self, decay: f32, prune_threshold: f32) -> (usize, usize) {
        let mut kept = 0usize;
        let mut pruned = 0usize;
        let mut empty_keys = Vec::new();
        for (src, targets) in self.synapses.iter_mut() {
            let mut to_remove = Vec::new();
            for (dst, w) in targets.iter_mut() {
                *w *= decay;
                if w.abs() < prune_threshold {
                    to_remove.push(dst.clone());
                } else {
                    kept += 1;
                }
            }
            for dst in to_remove {
                targets.remove(&dst);
                pruned += 1;
            }
            if targets.is_empty() {
                empty_keys.push(src.clone());
            }
        }
        for k in empty_keys {
            self.synapses.remove(&k);
        }
        (kept, pruned)
    }

    pub fn snapshot(&self) -> Result<String, String> {
        serde_json::to_string(self).map_err(|e| format!("snapshot serialize error: {e}"))
    }

    pub fn restore(&mut self, snapshot_json: &str) -> Result<(), String> {
        let parsed: Self = serde_json::from_str(snapshot_json)
            .map_err(|e| format!("snapshot deserialize error: {e}"))?;
        *self = parsed;
        Ok(())
    }

    pub fn stats(&self) -> (usize, usize) {
        let n_syn: usize = self.synapses.values().map(|m| m.len()).sum();
        (self.docs.len(), n_syn)
    }

    /// Compute max cosine similarity of `text` against all stored docs (Anti-Copy Novelty Critic).
    pub fn max_similarity(&self, text: &str) -> f32 {
        if self.docs.is_empty() {
            return 0.0;
        }
        let emb = compute_embedding(text, self.embed_dim);
        let mut best = 0.0f32;
        for doc in self.docs.values() {
            let s = dot(&emb, &doc.embedding);
            if s > best {
                best = s;
            }
        }
        best.clamp(0.0, 1.0)
    }

    /// Divergent 2-3 hop spiking walk across weak-to-medium synapses for creative conceptual blending.
    /// Deliberately avoids trivial 1-hop clichés and returns unexpected cross-domain concepts!
    pub fn divergent_associations(
        &self,
        seed_text: &str,
        emotion: &str,
        seed: u64,
        count: usize,
    ) -> Vec<String> {
        let mut rng_state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || -> u64 {
            rng_state = splitmix64(rng_state.wrapping_add(0x517c_c1b7_2722_0a95));
            rng_state
        };

        let stop: HashSet<&str> = [
            "придумай", "сочини", "вообрази", "изобрети", "идею", "идея", "историю", "метафору",
            "что", "такое", "как", "про", "для", "или", "это", "чтобы", "меня", "тебя", "себя",
            "очень", "просто", "нибудь", "какой", "какую", "новый", "новую", "новое", "можно",
            "нужно", "быть", "было", "будет", "также", "более", "между", "через", "после", "время",
            "который", "которая", "которые", "этого", "этой", "этом", "своей", "своих", "своего",
            "только", "когда", "всего", "может", "если", "есть", "себе", "этим", "один", "одна",
            "одно", "всех", "всем", "свой", "него", "нее", "ними", "этих", "были", "была", "года",
            "году", "лет", "века", "является", "называется", "представляет", "собой",
        ]
        .into_iter()
        .collect();

        let seed_toks: Vec<String> = tokenize(seed_text)
            .into_iter()
            .filter(|w| w.chars().count() >= 4 && !stop.contains(w.as_str()))
            .collect();
        let seed_set: HashSet<String> = seed_toks.iter().cloned().collect();

        // Emotion-conditioned associative anchors
        let emo_seeds: &[&str] = match emotion {
            "горе" | "шок" | "оцепенение" => &["память", "тишина", "свет", "ветер", "маяк", "звезда", "след", "сон"],
            "страх" | "тревога" => &["щит", "якорь", "лабиринт", "граница", "сигнал", "нить", "тень", "шторм"],
            "злость" | "обида" => &["искра", "огонь", "стена", "молот", "молния", "сигнал", "ветер"],
            "радость" | "тепло" | "облегчение" => &["крылья", "музыка", "весна", "космос", "мост", "искра", "парус", "дом"],
            _ => &["алгоритм", "муравейник", "эхо", "кристалл", "зеркало", "мост", "волна", "компас", "корни", "маяк", "сон", "нейросеть"],
        };

        let mut pool: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = seed_set.clone();

        // 1. 2-3 hop random walks through RustBrain's real synapse graph!
        let mut start_nodes: Vec<String> = seed_toks.clone();
        for &es in emo_seeds {
            if self.synapses.contains_key(es) {
                start_nodes.push(es.to_string());
            }
        }
        for attempt in 0..(count * 12).max(16) {
            if start_nodes.is_empty() {
                break;
            }
            let start = &start_nodes[(next_u64() as usize + attempt) % start_nodes.len()];
            let mut cur = start.as_str();
            let hops = 2 + (next_u64() as usize % 2); // 2 or 3 hops!
            for _ in 0..hops {
                let Some(nbrs) = self.synapses.get(cur) else { break };
                // Prefer mid-weight unexpected synapses (0.06..0.60)
                let cands: Vec<&String> = nbrs
                    .iter()
                    .filter(|(k, &w)| {
                        w >= 0.06
                            && w <= 0.65
                            && k.chars().count() >= 4
                            && k.chars().count() <= 14
                            && !stop.contains(k.as_str())
                            && !k.chars().any(|c| c.is_ascii_digit())
                            && { let df = *self.doc_freq.get(k.as_str()).unwrap_or(&0); df >= 4 && df <= 350 }
                    })
                    .map(|(k, _)| k)
                    .collect();
                if cands.is_empty() {
                    break;
                }
                cur = cands[(next_u64() as usize) % cands.len()].as_str();
            }
            if cur != start.as_str() && seen.insert(cur.to_string()) {
                pool.push(cur.to_string());
            }
        }

        // 2. Mix in vivid emotion-aligned & cross-domain metaphor seeds so concepts stay rich and evocative
        let mut chosen: Vec<String> = Vec::with_capacity(count);
        if !pool.is_empty() {
            // Take 1 genuine multi-hop graph discovery
            let pick = pool[(next_u64() as usize) % pool.len()].clone();
            chosen.push(pick);
        }
        // Pair with an emotion-resonant cross-domain concept (distinct from seed_set & chosen)
        let mut emo_cands: Vec<&str> = emo_seeds
            .iter()
            .copied()
            .filter(|w| !seed_set.contains(*w) && !chosen.iter().any(|c| c == w))
            .collect();
        while chosen.len() < count && !emo_cands.is_empty() {
            let idx = (next_u64() as usize) % emo_cands.len();
            chosen.push(emo_cands.remove(idx).to_string());
        }
        while chosen.len() < count && !pool.is_empty() {
            let c = pool.remove(0);
            if !chosen.contains(&c) {
                chosen.push(c);
            }
        }
        chosen
    }


    /// Export top connected semantic hub nodes and their real synaptic edges for bootstrapping
    /// the basal Default Mode Network (DMN) inside `HumanBrainCore`.
    pub fn export_dmn_subgraph(&self, max_nodes: usize) -> (Vec<String>, Vec<(String, String, f32)>) {
        let stop = [
            "это", "как", "что", "или", "для", "при", "про", "без", "над", "под", "его", "она",
            "они", "быть", "было", "были", "есть", "очень", "просто", "если", "когда", "тоже",
            "даже", "только", "уже", "еще", "тут", "там", "вот", "может", "сейчас", "потом",
            "через", "всегда", "никогда", "после", "чтобы", "такой", "такая", "такие", "таким",
            "таких", "такого", "этот", "этого", "этом", "этой", "этих", "этим", "который",
            "которая", "которые", "которого", "которой", "котором", "которых", "которым",
            "также", "между", "более", "менее", "однако", "потому", "значит", "например", "обычно",
            "является", "могут", "можно", "нужно", "будет", "будут", "изза", "либо", "пока",
            "меня", "тебя", "тебе", "себя", "собой", "свой", "своей", "своего", "наши", "ваши",
            "один", "одна", "одно", "одного", "одной", "двух", "трех", "других", "другого",
            "другой", "другие", "всех", "всей", "всем", "часть", "части", "числа", "случае",
            "образом", "перед", "около", "внутри", "снаружи", "через", "python",
        ];
        let mut ranked: Vec<(String, usize)> = self
            .synapses
            .iter()
            .filter_map(|(word, nbrs)| {
                let len = word.chars().count();
                let df = *self.doc_freq.get(word).unwrap_or(&0);
                // Strictly meaningful Cyrillic content hubs (no pronouns, numerals, or Latin boilerplate)
                let is_cyrillic = word.chars().all(|c| ('а'..='я').contains(&c) || c == 'ё');
                if len >= 5
                    && len <= 15
                    && df >= 8
                    && df <= 200
                    && is_cyrillic
                    && !stop.contains(&word.as_str())
                    && nbrs.len() >= 4
                {
                    Some((word.clone(), nbrs.len()))
                } else {
                    None
                }
            })
            .collect();

        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let nodes: Vec<String> = ranked.into_iter().take(max_nodes).map(|(w, _)| w).collect();
        let node_set: HashSet<&str> = nodes.iter().map(String::as_str).collect();
        let mut edges = Vec::new();
        for u in &nodes {
            if let Some(nbrs) = self.synapses.get(u) {
                // Sparse biological cortical connectivity: strictly top-5 strongest synapses per hub!
                let mut cand: Vec<(&String, f32)> = nbrs
                    .iter()
                    .filter(|(v, &w)| u != *v && node_set.contains(v.as_str()) && w >= 0.06)
                    .map(|(v, &w)| (v, w))
                    .collect();
                cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                for (v, w) in cand.into_iter().take(5) {
                    edges.push((u.clone(), v.clone(), w.clamp(0.06, 0.55)));
                }
            }
        }
        (nodes, edges)
    }
    pub fn embed_text(&self, text: &str) -> Vec<f32> {
        compute_embedding(text, self.embed_dim)
    }

    /// Direct loader for legacy `event_driven_brain/data/knowledge.ebk` (EBK1 binary format).
    pub fn load_event_driven_kb(&mut self, ebk_path: impl AsRef<Path>, max_docs: usize) -> Result<usize, String> {
        let mut f = File::open(ebk_path.as_ref()).map_err(|e| format!("Cannot open EBK1: {e}"))?;
        let mut header = [0u8; 8];
        f.read_exact(&mut header).map_err(|e| format!("EBK1 header read failed: {e}"))?;
        if header[0..4] != EBK_MAGIC {
            return Err("Invalid EBK1 magic".to_string());
        }
        let expected_crc = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let mut payload = Vec::new();
        f.read_to_end(&mut payload).map_err(|e| format!("EBK1 payload read failed: {e}"))?;
        if crc32_bytes(&payload) != expected_crc {
            return Err("EBK1 CRC32 mismatch".to_string());
        }
        if payload.len() < 4 {
            return Err("Truncated EBK1 payload".to_string());
        }
        let p_count = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
        let mut pos = 4usize;
        let limit = p_count.min(max_docs);
        let mut loaded = 0usize;
        for _ in 0..limit {
            if pos + 20 > payload.len() {
                break;
            }
            let id = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap());
            pos += 16; // id + title_id + simhash
            let len = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > payload.len() {
                break;
            }
            let text = String::from_utf8_lossy(&payload[pos..pos + len]).to_string();
            pos += len;
            self.ingest(&format!("edb_{id}"), &text);
            loaded += 1;
        }
        Ok(loaded)
    }
}