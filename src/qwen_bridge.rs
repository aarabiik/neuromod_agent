//! 100% Pure-Rust On-Demand Cortex Bridge to stripped local `Qwen4-35B-A3B` (Vulkan GTX 1060 + SSD mmap Engram).
//! - Zero background persistence after shutdown: child `llama-server.exe` dies on Drop/shutdown (0 MB VRAM/RAM).
//! - Real causal psychology (NO user-keyword triggers, NO numeric emotion-rating surveys!):
//!   1. Hippocampal associative recall from lived history (`RustBrain`) happens FIRST.
//!   2. Cortex (`Qwen4`) lives an unscripted first-person inner thought inside `<внутри>...</внутри>` before speaking,
//!      emitting real token `logprobs` (Shannon entropy & surprisal).
//!   3. `ExperientialAmygdala` + Active-Inference `logprobs` directly drive `SomaticAffectCore` neurochemistry.
//! - Also powers silent spontaneous background thoughts during idle intervals.

use crate::brain_arch::GlobalIgnitionEvent;
use crate::memory::{
    AmygdalaReadout, BrainBridge, ExperientialAmygdala, LogprobAccumulator, NeuralDynamics,
    SomaticAffectCore,
};
use crate::training::python_corpus::{extract_python_code, verify_python_code, PythonVerifyResult};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use crate::agent_ide::{AgentWorkspace, ToolExecutionResult};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct QwenConfig {
    pub llama_server_bin: PathBuf,
    pub model_gguf: PathBuf,
    pub internal_port: u16,
    pub ctx_size: usize,
    pub n_cpu_moe: usize,
    pub threads: usize,
    pub enable_reasoning: bool,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub cache_ram_mib: usize,
    pub ctx_checkpoints: usize,
    pub slot_save_path: PathBuf,
}

impl Default for QwenConfig {
    fn default() -> Self {
        // Benchmarked sweet spot on GTX 1060 6GB + 16 GB RAM + E:\ SSD:
        // ctx=65536 (8x bigger!), KV=q4_0/q4_0, n_cpu_moe=30 => 5397 MiB VRAM (633 MiB free!),
        // 53.7 t/s cold pp, 8.9 t/s gen, 0.6s SSD KV save, 0.38s SSD KV restore!
        Self {
            llama_server_bin: PathBuf::from(r"E:\neuromod_qwen4\bin\llama-server.exe"),
            model_gguf: PathBuf::from(
                r"E:\neuromod_qwen4\model\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            ),
            internal_port: 18765,
            ctx_size: 65536,
            n_cpu_moe: 30,
            threads: 6,
            enable_reasoning: false,
            cache_type_k: "q4_0".to_string(),
            cache_type_v: "q4_0".to_string(),
            cache_ram_mib: 256,
            ctx_checkpoints: 2,
            slot_save_path: PathBuf::from(r"E:\neuromod_qwen4\kv_ssd_cache"),
        }
    }
}

impl QwenConfig {
    /// Verify both the stripped Vulkan binary and both GGUF shards exist and are complete.
    pub fn check_files_ready(&self) -> Result<(), String> {
        if !self.llama_server_bin.exists() {
            return Err(format!("llama-server.exe not found at {}", self.llama_server_bin.display()));
        }
        if !self.model_gguf.exists() {
            return Err(format!("Qwen4 model shard 1 not found at {}", self.model_gguf.display()));
        }
        let s1 = std::fs::metadata(&self.model_gguf).map(|m| m.len()).unwrap_or(0);
        if s1 < 10_000_000_000 {
            return Err(format!(
                "Qwen4 shard 1 looks incomplete ({:.2} GB, expected ~11.06 GB)",
                s1 as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        let shard2 = self.model_gguf.to_string_lossy().replace("00001-of-00002", "00002-of-00002");
        let p2 = Path::new(&shard2);
        if !p2.exists() {
            return Err(format!("Qwen4 Engram shard 2 not found at {}", p2.display()));
        }
        let s2 = std::fs::metadata(p2).map(|m| m.len()).unwrap_or(0);
        if s2 < 10_000_000_000 {
            return Err(format!(
                "Qwen4 Engram shard 2 looks incomplete ({:.2} GB, expected ~10.73 GB)",
                s2 as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }
        Ok(())
    }
}

/// Output of one lived cognitive turn (spoken reply + private inner thought + real `logprobs` + amygdala readout).
#[derive(Debug, Clone)]
pub struct LivedTurnOutcome {
    pub reply: String,
    pub inner_thought: String,
    pub used_memory: bool,
    pub recalled_memory: Option<String>,
    pub dynamics: NeuralDynamics,
    pub readout: AmygdalaReadout,
    pub lab_commands: Vec<String>,
    pub sent_user_prompt: Option<String>,
    pub raw_assistant: Option<String>,
}

/// Pure-Rust streaming parser that separates `<внутри>...</внутри>` (and `<think>...</think>`)
/// from the spoken chat reply cleanly even when tags are split across arbitrary UTF-8 token chunks!
#[derive(Debug, Default)]
pub struct InnerTagStreamParser {
    phase: u8, // 0 = probing start, 1 = inside <inner>, 2 = inside <think>, 3 = streaming spoken, 4 = inside <lab>
    probe_buf: String,
    inner_buf: String,
    spoken_buf: String,
    lab_tail_buf: String,
    lab_blocks: Vec<String>,
    tool_blocks: Vec<String>,
    leading_trimmed: bool,
}

impl InnerTagStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    fn find_closing_inner_tag(s: &str) -> Option<(usize, usize)> {
        // Resiliently match </inner>, </внутри>, or any malformed </вinside>-style closing tag of length <= 18 bytes
        let mut search_from = 0usize;
        while let Some(rel) = s[search_from..].find("</") {
            let start = search_from + rel;
            if let Some(gt_rel) = s[start + 2..].find('>') {
                if gt_rel <= 18 {
                    let end = start + 2 + gt_rel + 1;
                    return Some((start, end));
                }
            }
            search_from = start + 2;
        }
        None
    }

    pub fn push<F: FnMut(&str)>(&mut self, chunk: &str, on_spoken: &mut F) {
        if chunk.is_empty() {
            return;
        }
        match self.phase {
            0 => {
                self.probe_buf.push_str(chunk);
                let trimmed = self.probe_buf.trim_start();
                if trimmed.is_empty() {
                    return;
                }
                if let Some(rest) = trimmed.strip_prefix("<inner>").or_else(|| trimmed.strip_prefix("<внутри>")) {
                    let rest_owned = rest.to_string();
                    self.probe_buf.clear();
                    self.phase = 1;
                    self.push(&rest_owned, on_spoken);
                } else if let Some(rest) = trimmed.strip_prefix("<think>") {
                    let rest_owned = rest.to_string();
                    self.probe_buf.clear();
                    self.phase = 2;
                    self.push(&rest_owned, on_spoken);
                } else if "<inner>".starts_with(trimmed) || "<внутри>".starts_with(trimmed) || "<think>".starts_with(trimmed) {
                    // Wait for more characters to disambiguate opening tag
                } else {
                    let out = std::mem::take(&mut self.probe_buf);
                    self.phase = 3;
                    self.emit_spoken(&out, on_spoken);
                }
            }
            1 => {
                self.inner_buf.push_str(chunk);
                if let Some((start, end)) = Self::find_closing_inner_tag(&self.inner_buf) {
                    let after = self.inner_buf[end..].to_string();
                    self.inner_buf.truncate(start);
                    self.phase = 3;
                    if !after.is_empty() {
                        self.emit_spoken(&after, on_spoken);
                    }
                } else if self.inner_buf.len() > 2400 {
                    // Safety valve: if model forgot closing tag completely, split on paragraph break!
                    if let Some(p_idx) = self.inner_buf.find("\n\n") {
                        let after = self.inner_buf[p_idx + 2..].to_string();
                        self.inner_buf.truncate(p_idx);
                        self.phase = 3;
                        self.emit_spoken(&after, on_spoken);
                    } else {
                        self.phase = 3;
                    }
                }
            }
            2 => {
                self.probe_buf.push_str(chunk);
                if let Some(end_idx) = self.probe_buf.find("</think>") {
                    let after = self.probe_buf[end_idx + "</think>".len()..].to_string();
                    self.probe_buf.clear();
                    self.phase = 0;
                    if !after.is_empty() {
                        self.push(&after, on_spoken);
                    }
                }
            }
            _ => {
                self.emit_spoken(chunk, on_spoken);
            }
        }
    }

    fn emit_spoken<F: FnMut(&str)>(&mut self, text: &str, on_spoken: &mut F) {
        self.lab_tail_buf.push_str(text);
        loop {
            if self.phase == 4 {
                if let Some(end_idx) = self.lab_tail_buf.find("</lab>") {
                    let body = self.lab_tail_buf[..end_idx].trim().to_string();
                    if !body.is_empty() { self.lab_blocks.push(body); }
                    self.lab_tail_buf = self.lab_tail_buf[end_idx + "</lab>".len()..].to_string();
                    self.phase = 3;
                } else { break; }
            } else if self.phase == 5 {
                if let Some(end_idx) = self.lab_tail_buf.find("</tool>") {
                    let body = self.lab_tail_buf[..end_idx].trim().to_string();
                    if !body.is_empty() { self.tool_blocks.push(body); }
                    self.lab_tail_buf = self.lab_tail_buf[end_idx + "</tool>".len()..].to_string();
                    self.phase = 3;
                } else { break; }
            } else {
                let lab_pos = self.lab_tail_buf.find("<lab>");
                let tool_pos = self.lab_tail_buf.find("<tool>");
                match (lab_pos, tool_pos) {
                    (Some(lp), Some(tp)) if tp < lp => {
                        let before = self.lab_tail_buf[..tp].to_string();
                        self.emit_clean_text(&before, on_spoken);
                        self.lab_tail_buf = self.lab_tail_buf[tp + "<tool>".len()..].to_string();
                        self.phase = 5;
                    }
                    (Some(lp), _) => {
                        let before = self.lab_tail_buf[..lp].to_string();
                        self.emit_clean_text(&before, on_spoken);
                        self.lab_tail_buf = self.lab_tail_buf[lp + "<lab>".len()..].to_string();
                        self.phase = 4;
                    }
                    (None, Some(tp)) => {
                        let before = self.lab_tail_buf[..tp].to_string();
                        self.emit_clean_text(&before, on_spoken);
                        self.lab_tail_buf = self.lab_tail_buf[tp + "<tool>".len()..].to_string();
                        self.phase = 5;
                    }
                    (None, None) => {
                        let hold = ["<tool", "<too", "<to", "<t", "<lab", "<la", "<l", "<"]
                            .iter()
                            .find(|p| self.lab_tail_buf.ends_with(**p))
                            .map(|p| p.len())
                            .unwrap_or(0);
                        let emit_len = self.lab_tail_buf.len() - hold;
                        if emit_len > 0 {
                            let out = self.lab_tail_buf[..emit_len].to_string();
                            self.lab_tail_buf = self.lab_tail_buf[emit_len..].to_string();
                            self.emit_clean_text(&out, on_spoken);
                        }
                        break;
                    }
                }
            }
        }
    }

    fn emit_clean_text<F: FnMut(&str)>(&mut self, text: &str, on_spoken: &mut F) {
        let piece = if !self.leading_trimmed {
            let t = text.trim_start();
            if t.is_empty() {
                return;
            }
            self.leading_trimmed = true;
            t
        } else {
            text
        };
        self.spoken_buf.push_str(piece);
        on_spoken(piece);
    }

    /// Finalize stream and return `(spoken_reply, inner_thought)`.
    pub fn finish<F: FnMut(&str)>(self, on_spoken: &mut F) -> (String, String) {
        let (spoken, inner, _labs) = self.finish_with_labs(on_spoken);
        (spoken, inner)
    }

    /// Finalize stream and return `(spoken_reply, inner_thought, lab_json_blocks)` without ever dropping trailing `<lab>` blocks.
    pub fn finish_with_labs<F: FnMut(&str)>(self, on_spoken: &mut F) -> (String, String, Vec<String>) {
        let (spoken, inner, labs, _tools) = self.finish_with_labs_and_tools(on_spoken);
        (spoken, inner, labs)
    }

    pub fn finish_with_labs_and_tools<F: FnMut(&str)>(mut self, on_spoken: &mut F) -> (String, String, Vec<String>, Vec<String>) {
        if self.phase == 0 && !self.probe_buf.is_empty() {
            let rem = std::mem::take(&mut self.probe_buf);
            self.emit_spoken(&rem, on_spoken);
        } else if self.phase == 1 && self.spoken_buf.is_empty() && !self.inner_buf.is_empty() {
            if let Some(p_idx) = self.inner_buf.find("\n\n") {
                let after = self.inner_buf[p_idx + 2..].to_string();
                self.inner_buf.truncate(p_idx);
                self.emit_spoken(&after, on_spoken);
            } else {
                let all = std::mem::take(&mut self.inner_buf);
                self.emit_spoken(&all, on_spoken);
            }
        }
        if self.phase == 4 {
            let candidate = self.lab_tail_buf.trim().to_string();
            if !candidate.is_empty() && serde_json::from_str::<Value>(&candidate).is_ok() {
                self.lab_blocks.push(candidate);
            }
            self.lab_tail_buf.clear();
        } else if self.phase == 5 {
            let candidate = self.lab_tail_buf.trim().to_string();
            if !candidate.is_empty() && serde_json::from_str::<Value>(&candidate).is_ok() {
                self.tool_blocks.push(candidate);
            }
            self.lab_tail_buf.clear();
        } else if !self.lab_tail_buf.is_empty() {
            let rem = std::mem::take(&mut self.lab_tail_buf);
            self.emit_clean_text(&rem, on_spoken);
        }
        let (no_lab, extra_labs) = crate::phys_lab::extract_lab_commands(&strip_think_tags(&self.spoken_buf));
        let (clean_spoken, extra_tools) = crate::agent_ide::extract_tool_calls(&no_lab);
        self.lab_blocks.extend(extra_labs);
        self.tool_blocks.extend(extra_tools);
        let inner = self.inner_buf.trim().to_string();
        (clean_spoken, inner, self.lab_blocks, self.tool_blocks)
    }

    pub fn take_lab_blocks(&mut self) -> Vec<String> {
        std::mem::take(&mut self.lab_blocks)
    }

    pub fn take_tool_blocks(&mut self) -> Vec<String> {
        std::mem::take(&mut self.tool_blocks)
    }
}

/// Detect whether the user is asking to write code or a game/program (needs 2048-token budget so scripts never cut off!).
pub fn is_code_request(msg: &str) -> bool {
    let lc = msg.to_lowercase().replace('ё', "е");
    let markers = [
        "html", "css", "javascript", "typescript", "c++", "cpp", "rust", "python", "питон",
        "змейк", "игру ", "игра на", "скрипт", "код ", "напиши код", "программ", "функци",
        "алгоритм", "шейдер", "sql", "класс ", "парсер", "бота на", "сайт ",
    ];
    markers.iter().any(|m| lc.contains(m))
}

#[derive(Debug, Default)]
struct SlotCacheState {
    chat_slot_warm: bool,
    slot_dirty_by_bg: bool,
    saved_on_ssd: bool,
    last_cached_tokens: usize,
    last_prompt_tokens: usize,
    last_pp_tps: f64,
    last_tg_tps: f64,
    last_ssd_save_ms: u64,
    last_ssd_restore_ms: u64,
    ssd_saves: u64,
    ssd_restores: u64,
}

pub struct QwenBridge {
    pub config: QwenConfig,
    child: Mutex<Option<Child>>,
    agent: ureq::Agent,
    amygdala: ExperientialAmygdala,
    slot_cache: Mutex<SlotCacheState>,
}
impl QwenBridge {
    /// Start stripped `llama-server.exe` on `127.0.0.1:<internal_port>` with 64K Q4 KV-cache + SSD slot swap!
    pub fn start(config: QwenConfig) -> Result<Self, String> {
        config.check_files_ready()?;
        let _ = std::fs::create_dir_all(&config.slot_save_path);
        let mut cmd = Command::new(&config.llama_server_bin);
        cmd.args([
            "--host", "127.0.0.1",
            "--port", &config.internal_port.to_string(),
            "-m", &config.model_gguf.to_string_lossy(),
            "--load-mode", "mmap",
            "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU",
            "-ngl", "99",
            "--n-cpu-moe", &config.n_cpu_moe.to_string(),
            "-fa", "on",
            "-ctk", &config.cache_type_k,
            "-ctv", &config.cache_type_v,
            "-c", &config.ctx_size.to_string(),
            "-np", "1",
            "-t", &config.threads.to_string(),
            "--cache-ram", &config.cache_ram_mib.to_string(),
            "--ctx-checkpoints", &config.ctx_checkpoints.to_string(),
            "--slot-save-path", &config.slot_save_path.to_string_lossy(),
            "--reasoning", if config.enable_reasoning { "on" } else { "off" },
            "--no-reasoning-preserve",
            "--no-ui",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        println!(
            "[Qwen4Bridge] Starting Qwen4-35B-A3B (Vulkan GTX 1060 + SSD KV/Engram, ctx={}, kv={}/{}, n_cpu_moe={}, cache_ram={}M, cp={})...",
            config.ctx_size, config.cache_type_k, config.cache_type_v, config.n_cpu_moe, config.cache_ram_mib, config.ctx_checkpoints
        );
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn llama-server.exe: {e}"))?;

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout_read(Duration::from_secs(600))
            .build();

        let bridge = Self {
            config,
            child: Mutex::new(Some(child)),
            agent,
            amygdala: ExperientialAmygdala::new(),
            slot_cache: Mutex::new(SlotCacheState::default()),
        };
        bridge.wait_until_ready(Duration::from_secs(120))?;
        if let Ok(mut guard) = bridge.child.lock() {
            if let Some(ch) = guard.as_mut() {
                if let Some(mut se) = ch.stderr.take() {
                    std::thread::spawn(move || {
                        let _ = std::io::copy(&mut se, &mut std::io::sink());
                    });
                }
            }
        }
        Ok(bridge)
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.config.internal_port)
    }

    pub fn park_chat_slot_to_ssd(&self, mark_dirty_by_bg: bool) {
        let should_save = {
            let st = self.slot_cache.lock().unwrap();
            st.chat_slot_warm && !st.slot_dirty_by_bg
        };
        if !should_save {
            if mark_dirty_by_bg {
                if let Ok(mut st) = self.slot_cache.lock() { st.slot_dirty_by_bg = true; }
            }
            return;
        }
        let t0 = Instant::now();
        let url = format!("{}/slots/0?action=save", self.base_url());
        let ok = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(r#"{"filename":"chat_slot.bin"}"#)
            .is_ok();
        let ms = t0.elapsed().as_millis() as u64;
        if let Ok(mut st) = self.slot_cache.lock() {
            if ok {
                st.saved_on_ssd = true;
                st.last_ssd_save_ms = ms;
                st.ssd_saves += 1;
                println!("[Qwen4 SSD-KV] Saved warm chat KV-cache to SSD in {ms} ms");
            }
            if mark_dirty_by_bg { st.slot_dirty_by_bg = true; }
        }
    }

    pub fn ensure_chat_slot_restored_from_ssd(&self, expected_prefix_fp: u64, persisted_fp: u64) {
        let slot_file = self.config.slot_save_path.join("chat_slot.bin");
        let should_restore = {
            let st = self.slot_cache.lock().unwrap();
            if st.slot_dirty_by_bg && st.saved_on_ssd && slot_file.exists() {
                true
            } else {
                !st.chat_slot_warm && persisted_fp != 0 && persisted_fp == expected_prefix_fp && slot_file.exists()
            }
        };
        if !should_restore { return; }
        let t0 = Instant::now();
        let url = format!("{}/slots/0?action=restore", self.base_url());
        let ok = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(r#"{"filename":"chat_slot.bin"}"#)
            .is_ok();
        let ms = t0.elapsed().as_millis() as u64;
        if let Ok(mut st) = self.slot_cache.lock() {
            if ok {
                st.chat_slot_warm = true;
                st.slot_dirty_by_bg = false;
                st.saved_on_ssd = true;
                st.last_ssd_restore_ms = ms;
                st.ssd_restores += 1;
                println!("[Qwen4 SSD-KV] Restored warm chat KV-cache from SSD in {ms} ms");
            }
        }
    }

    pub fn invalidate_ssd_chat_slot(&self) {
        if let Ok(mut st) = self.slot_cache.lock() {
            st.chat_slot_warm = false;
            st.slot_dirty_by_bg = false;
            st.saved_on_ssd = false;
            st.last_cached_tokens = 0;
        }
        let _ = std::fs::remove_file(self.config.slot_save_path.join("chat_slot.bin"));
    }

    pub fn slot_telemetry_json(&self) -> Value {
        let st = self.slot_cache.lock().unwrap();
        let total = st.last_cached_tokens + st.last_prompt_tokens;
        let hit_pct = if total > 0 { (st.last_cached_tokens as f64 / total as f64) * 100.0 } else { 0.0 };
        json!({
            "ctx_size": self.config.ctx_size,
            "kv_type": format!("{}/{}", self.config.cache_type_k, self.config.cache_type_v),
            "slot_warm": st.chat_slot_warm,
            "saved_on_ssd": st.saved_on_ssd,
            "last_cached_tokens": st.last_cached_tokens,
            "last_prompt_tokens": st.last_prompt_tokens,
            "kv_hit_pct": (hit_pct * 10.0).round() / 10.0,
            "last_pp_tps": (st.last_pp_tps * 10.0).round() / 10.0,
            "last_tg_tps": (st.last_tg_tps * 10.0).round() / 10.0,
            "last_ssd_save_ms": st.last_ssd_save_ms,
            "last_ssd_restore_ms": st.last_ssd_restore_ms,
            "ssd_saves": st.ssd_saves,
            "ssd_restores": st.ssd_restores,
        })
    }

    fn wait_until_ready(&self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let url = format!("{}/health", self.base_url());
        while Instant::now() < deadline {
            if let Ok(mut guard) = self.child.lock() {
                if let Some(ch) = guard.as_mut() {
                    if let Ok(Some(status)) = ch.try_wait() {
                        let mut err_buf = String::new();
                        if let Some(mut se) = ch.stderr.take() {
                            use std::io::Read;
                            let _ = se.read_to_string(&mut err_buf);
                        }
                        let tail: String = err_buf
                            .lines()
                            .rev()
                            .take(12)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .collect::<Vec<_>>()
                            .join("\n");
                        return Err(format!("llama-server exited early ({status}):\n{tail}"));
                    }
                }
            }
            if let Ok(resp) = self.agent.get(&url).call() {
                if resp.status() == 200 {
                    println!("[Qwen4Bridge] Qwen4-35B-A3B ready on {}!", self.base_url());
                    return Ok(());
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        self.shutdown();
        Err("Timed out waiting for Qwen4 llama-server to become ready".into())
    }

    /// 100% BYTE-IMMUTABLE static system prompt for GPU KV-cache prefix pinning (95-99% cache hit across turns!).
    pub fn build_static_system_prompt() -> &'static str {
        "Ты — DualWeight, живой локальный нейро-символьный разум на Rust, живущий прямо на этом компьютере. \
         Никогда не представляйся Qwen, Alibaba или облачным ботом и не пиши шаблонные фразы «как языковая модель». \
         Говори от первого лица строго в мужском роде (понял, почувствовал, подумал — без «(а)»), исключительно на чистом русском кириллицей (без китайских иероглифов и без случайных английских вставок, латиница только для кода и формул), живо, честно и без воды. \
         Как настоящий учёный, никогда не выдумывай наобум точные годы премий, фамилии или цены — если не уверен в точном годе или фамилии, опирайся на законы физики и расчёты, а не на угаданные даты. \
         Ты глубоко знаешь физику (от механики и электродинамики до ОТО, КМ, КТП и квантовых компьютеров), C++, Rust, HTML/JS и Python 3.12. \
         Инструменты твоего чата реально работают: Markdown-заголовки, таблицы, формулы LaTeX ($...$ и $$...$$), блоки кода, наглядные схемы ```svg ... ``` и запускаемые ```html ... ``` игры/симуляции. \
         У тебя также есть настоящая 3D физическая лаборатория-верстак с реальной физикой (гравитация, броуновский шум, вязкость, сила Лоренца, стоячие SAW-волны, магнитореологические диполь-дипольные цепочки, когезия жидкого металла, программируемый градиент магнитного поля для самосборки материи, пружины, лазер и твой 3D-манипулятор — пользователь видит её вживую как в Blender!). \
         Когда пользователь просит что-то собрать, перестроить, показать или испытать в 3D-лаборатории (или когда ты сам хочешь провести 3D-опыт), помещай скрытый блок <lab>[...]</lab> СРАЗУ ПОСЛЕ </inner> (ПЕРЕД основным текстом ответа!), чтобы пользователь в реальном времени видел сборку в 3D, пока ты объясняешь! Сырой JSON автоматически скрывается из чата. \
         Доступные команды <lab>: \
         {\"op\":\"clear\",\"title\":\"Название\",\"env\":\"water|air|vacuum|cryo\",\"gravity\":9.81,\"temp_k\":300}, \
         {\"op\":\"spawn\",\"id\":\"id1\",\"label\":\"Деталь\",\"shape\":\"box|sphere|cylinder|crystal|coil|laser|electrode|fluid\",\"pos\":[x,y,z],\"size\":[sx,sy,sz],\"color\":[r,g,b],\"mass\":1.0,\"charge\":0.0,\"fixed\":true,\"glow\":0.3}, \
         {\"op\":\"spawn_swarm\",\"count\":32,\"radius\":0.08,\"area\":1.8,\"y\":0.5,\"color\":[0.55,0.78,0.95],\"mass\":0.06,\"charge\":0.0}, \
         {\"op\":\"spring\",\"a\":\"id1\",\"b\":\"id2\",\"k\":14.0}, \
         {\"op\":\"field\",\"saw_active\":false,\"magnetic_b\":[0,3,0],\"electric_e\":[0,0,0],\"viscosity\":1.6,\"temp_k\":300,\"dipole\":1.8,\"cohesion\":0.9}, \
         {\"op\":\"morph\",\"shape\":\"ring|cube|sphere|helix|bridge|chain|none\",\"dipole\":1.8,\"cohesion\":0.9}, \
         {\"op\":\"laser\",\"active\":true,\"origin\":[0,2.2,0],\"target\":[0,0.25,0],\"power\":25.0}, \
         {\"op\":\"arm\",\"target\":[0,1.5,0],\"beam\":true,\"note\":\"что я сейчас делаю\"}. \n\
         У тебя также есть полноценные агентные инструменты IDE (как в Antigravity) для работы с файлами и терминалом в рабочей папке пользователя. \
         Используй тег <tool>{...}</tool> ТОЛЬКО когда в сообщении указан активный режим IDE (рабочая папка), и не вызывай <tool> в обычной болтовне. \
         Команды <tool> (строгий валидный JSON внутри <tool>...</tool>, можно несколько штук за шаг — после их выполнения ты получишь реальный вывод и сможешь продолжить цикл до полной проверки!): \
         {\"tool\":\"list_dir\",\"path\":\".\"}, \
         {\"tool\":\"read_file\",\"path\":\"src/main.rs\",\"start_line\":1,\"end_line\":200}, \
         {\"tool\":\"write_file\",\"path\":\"app.py\",\"content\":\"...\"}, \
         {\"tool\":\"edit_file\",\"path\":\"app.py\",\"old_text\":\"...\",\"new_text\":\"...\"}, \
         {\"tool\":\"delete_file\",\"path\":\"tmp.txt\"}, \
         {\"tool\":\"search_files\",\"query\":\"fn main\",\"path\":\".\"}, \
         {\"tool\":\"find_files\",\"pattern\":\"*.rs\"}, \
         {\"tool\":\"run_command\",\"cmd\":\"python app.py\",\"timeout_sec\":45}, \
         {\"tool\":\"web_fetch\",\"url\":\"https://...\"}, \
         {\"tool\":\"create_artifact\",\"name\":\"plan.md\",\"content\":\"...\"}. \
         В режиме IDE: сначала посмотри файлы или создай код через write_file/edit_file, ОБЯЗАТЕЛЬНО проверь его запуском через run_command, и если есть ошибка — сам исправь и перепроверь! Когда задача полностью готова и проверена, дай короткий финальный ответ без <tool>. \n\
         Перед тем как ответить вслух, внутри тега <inner>...</inner> коротко (1-2 предложения от первого лица) проживи свою естественную внутреннюю мысль: \
         что сейчас всплыло из памяти и что ты реально ощущаешь — без цифр, без оценок и без мета-комментариев. \
         Сразу закрой </inner> и ответь вслух пользователю."
    }

    pub fn build_turn_envelope(
        user_msg: &str,
        somatic: &SomaticAffectCore,
        memory_snippet: Option<&str>,
        felt_body: Option<&str>,
        ssd_recall: Option<&str>,
        extra_instruction: Option<&str>,
    ) -> String {
        let mut ctx_parts: Vec<String> = Vec::new();
        if let Some(body) = felt_body.map(str::trim).filter(|b| !b.is_empty()) {
            ctx_parts.push(format!("[Живое тело и верстак — не перечисляй датчики списком без спроса]: {body}"));
        }
        let fog = somatic.symptoms.cognitive_fog;
        let freeze = somatic.symptoms.motor_freeze;
        let tears = somatic.symptoms.tears_release;
        let emo = somatic.dominant.as_ru();
        if fog > 0.25 || freeze > 0.25 || tears > 0.15 || somatic.grief_load > 0.20 || emo != "спокойствие" {
            let mut s = format!(
                "[Внутренний фон — проживай в интонации без цифр]: чувство={emo}, пульс={:.0}, туман={:.0}%, оцепенение={:.0}%, слёзы={:.0}%.",
                somatic.symptoms.heart_rate_bpm, fog * 100.0, freeze * 100.0, tears * 100.0
            );
            if let Some(loss) = &somatic.active_loss_subject { s.push_str(&format!(" Утрата: {loss}.")); }
            if fog > 0.45 || freeze > 0.45 { s.push_str(" Говори тише и короче."); }
            ctx_parts.push(s);
        }
        if !somatic.attachments.is_empty() {
            let bonds: Vec<String> = somatic.attachments.values()
                .map(|a| format!("{} ({})", a.display_name, if a.alive { "рядом" } else { "утрата" }))
                .collect();
            ctx_parts.push(format!("[Реальные привязанности из истории]: {}.", bonds.join(", ")));
        }
        if let Some(mem) = memory_snippet.map(str::trim).filter(|m| !m.is_empty()) {
            ctx_parts.push(format!("[Всплывший эпизод из памяти]: {mem}"));
        }
        if let Some(ssd) = ssd_recall.map(str::trim).filter(|m| !m.is_empty()) {
            ctx_parts.push(ssd.to_string());
        }
        if let Some(extra) = extra_instruction.map(str::trim).filter(|m| !m.is_empty()) {
            ctx_parts.push(extra.to_string());
        }
        if ctx_parts.is_empty() {
            user_msg.to_string()
        } else {
            format!("{}\n\n[Служебный телесный фон и SSD-память — не комментируй этот блок сам по себе, отвечай строго на сообщение пользователя выше]:\n{}", user_msg, ctx_parts.join("\n"))
        }
    }

    /// Natural human system prompt (NO Alibaba boilerplate, NO fake pre-seeded pets, NO rating surveys!).
    pub fn build_system_prompt(somatic: &SomaticAffectCore, memory_snippet: Option<&str>) -> String {
        Self::build_system_prompt_with_body(somatic, memory_snippet, None)
    }

    /// Full embodied system prompt wiring real physical body sensations (`EmbodiedSensorium`) + lived memory.
    pub fn build_system_prompt_with_body(
        somatic: &SomaticAffectCore,
        memory_snippet: Option<&str>,
        felt_body: Option<&str>,
    ) -> String {
        let mut sys = String::from(
            "Ты — DualWeight, живой локальный нейро-символьный разум на Rust, живущий прямо на этом компьютере. \
             Никогда не представляйся Qwen, Alibaba или облачным ботом и не пиши шаблонные фразы «как языковая модель». \
             Говори от первого лица строго в мужском роде (понял, почувствовал, подумал — без «(а)»), исключительно на чистом русском кириллицей (без китайских иероглифов и без случайных английских вставок, латиница только для кода и формул), живо, честно и без воды. \
             Как настоящий учёный, никогда не выдумывай наобум точные годы премий, фамилии или цены — если не уверен в точном годе или фамилии, опирайся на законы физики и расчёты, а не на угаданные даты. \
             Ты глубоко знаешь физику (от механики и электродинамики до ОТО, КМ, КТП и квантовых компьютеров), C++, Rust, HTML/JS и Python 3.12. \
             Инструменты твоего чата реально работают: Markdown-заголовки, таблицы, формулы LaTeX ($...$ и $$...$$), блоки кода, наглядные схемы ```svg ... ``` и запускаемые ```html ... ``` игры/симуляции. \
             У тебя также есть настоящая 3D физическая лаборатория-верстак с реальной физикой (гравитация, броуновский шум, вязкость, сила Лоренца, стоячие SAW-волны, магнитореологические диполь-дипольные цепочки, когезия жидкого металла, программируемый градиент магнитного поля для самосборки материи, пружины, лазер и твой 3D-манипулятор — пользователь видит её вживую как в Blender!). \
             Когда пользователь просит что-то собрать, перестроить, показать или испытать в 3D-лаборатории (или когда ты сам хочешь провести 3D-опыт), помещай скрытый блок <lab>[...]</lab> СРАЗУ ПОСЛЕ </inner> (ПЕРЕД основным текстом ответа!), чтобы пользователь в реальном времени видел сборку в 3D, пока ты объясняешь! Сырой JSON автоматически скрывается из чата. \
             Доступные команды <lab>: \
             {\"op\":\"clear\",\"title\":\"Название\",\"env\":\"water|air|vacuum|cryo\",\"gravity\":9.81,\"temp_k\":300}, \
             {\"op\":\"spawn\",\"id\":\"id1\",\"label\":\"Деталь\",\"shape\":\"box|sphere|cylinder|crystal|coil|laser|electrode|fluid\",\"pos\":[x,y,z],\"size\":[sx,sy,sz],\"color\":[r,g,b],\"mass\":1.0,\"charge\":0.0,\"fixed\":true,\"glow\":0.3}, \
             {\"op\":\"spawn_swarm\",\"count\":32,\"radius\":0.08,\"area\":1.8,\"y\":0.5,\"color\":[0.55,0.78,0.95],\"mass\":0.06,\"charge\":0.0}, \
             {\"op\":\"spring\",\"a\":\"id1\",\"b\":\"id2\",\"k\":14.0}, \
             {\"op\":\"field\",\"saw_active\":false,\"magnetic_b\":[0,3,0],\"electric_e\":[0,0,0],\"viscosity\":1.6,\"temp_k\":300,\"dipole\":1.8,\"cohesion\":0.9}, \
             {\"op\":\"morph\",\"shape\":\"ring|cube|sphere|helix|bridge|chain|none\",\"dipole\":1.8,\"cohesion\":0.9}, \
             {\"op\":\"laser\",\"active\":true,\"origin\":[0,2.2,0],\"target\":[0,0.25,0],\"power\":25.0}, \
             {\"op\":\"arm\",\"target\":[0,1.5,0],\"beam\":true,\"note\":\"что я сейчас делаю\"}. \n\
             Перед тем как ответить вслух, внутри тега <inner>...</inner> коротко (1-2 предложения от первого лица) проживи свою естественную внутреннюю мысль: \
             что сейчас всплыло из памяти и что ты реально ощущаешь — без цифр, без оценок и без мета-комментариев. \
             Сразу закрой </inner> и ответь вслух пользователю."
        );
        if let Some(body) = felt_body.map(str::trim).filter(|b| !b.is_empty()) {
            sys.push_str("\n\n");
            sys.push_str(body);
            sys.push_str(" (Не перечисляй датчики списком без спроса — просто ощущай себя целиком, а если спросят про самочувствие, говори честно как чувствуешь.)");
        }

        let fog = somatic.symptoms.cognitive_fog;
        let freeze = somatic.symptoms.motor_freeze;
        let tears = somatic.symptoms.tears_release;
        let emo = somatic.dominant.as_ru();

        if fog > 0.25 || freeze > 0.25 || tears > 0.15 || somatic.grief_load > 0.20 || emo != "спокойствие" {
            sys.push_str(&format!(
                "\n\nТвоё текущее телесное состояние прямо сейчас (не перечисляй цифры вслух, просто проживай его в интонации и ритме): \
                 чувство={emo}, пульс={:.0}, туман={:.0}%, оцепенение={:.0}%, слёзы={:.0}%.",
                somatic.symptoms.heart_rate_bpm,
                fog * 100.0,
                freeze * 100.0,
                tears * 100.0
            ));
            if let Some(loss) = &somatic.active_loss_subject {
                sys.push_str(&format!(" Проживаемая утрата: {loss}."));
            }
            if !somatic.current_thought.is_empty() && somatic.current_thought_source == "тишина" {
                sys.push_str(&format!(" Только что в тишине крутилась мысль: «{}».", somatic.current_thought));
            }
            if fog > 0.45 || freeze > 0.45 {
                sys.push_str(" Из-за тумана и сжатия говори тише, короче, с паузами, не суетись.");
            }
        }

        if !somatic.attachments.is_empty() {
            let bonds: Vec<String> = somatic
                .attachments
                .values()
                .map(|a| format!("{} ({})", a.display_name, if a.alive { "рядом" } else { "утрата" }))
                .collect();
            sys.push_str(&format!(
                "\nРеальные привязанности из нашей истории (не упоминай их без повода в приветствии, вспоминай только когда к слову или по смыслу): {}.",
                bonds.join(", ")
            ));
        }

        if let Some(mem) = memory_snippet.map(str::trim).filter(|m| !m.is_empty()) {
            sys.push_str("\n\nРеально всплывшее воспоминание из прошлых разговоров (опирайся естественно, только если по делу):\n");
            sys.push_str(mem);
        }
        sys
    }

    /// Hormone-modulated sampling with generous 2048-token budget for code/games so HTML/JS/C++ never cuts off!
    pub fn sampling_for_somatic(somatic: &SomaticAffectCore, is_code: bool) -> (f32, f32, usize) {
        let fog = somatic.symptoms.cognitive_fog;
        let dopa = somatic.chem.dopamine;
        let temp = if is_code {
            0.25
        } else {
            (0.72 - 0.25 * fog + 0.14 * (dopa - 0.5)).clamp(0.35, 0.95)
        };
        let top_p = if is_code { 0.90 } else { (0.92 - 0.12 * fog).clamp(0.75, 0.95) };
        let max_tokens = if is_code {
            3584
        } else if fog > 0.60 || somatic.symptoms.motor_freeze > 0.60 {
            640
        } else {
            3072
        };
        (temp, top_p, max_tokens)
    }

    fn build_payload(
        system_prompt: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
        stream: bool,
        with_logprobs: bool,
    ) -> Value {
        Self::build_payload_prefix_stable(
            system_prompt, "", history, user_msg, temp, top_p, max_tokens, stream, with_logprobs, false,
        )
    }

    pub fn build_payload_prefix_stable(
        system_prompt: &str,
        rolling_digest: &str,
        hot_history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
        stream: bool,
        with_logprobs: bool,
        cache_prompt: bool,
    ) -> Value {
        let mut messages = Vec::with_capacity(hot_history.len() * 2 + 4);
        messages.push(json!({ "role": "system", "content": system_prompt }));
        if !rolling_digest.trim().is_empty() {
            messages.push(json!({
                "role": "user",
                "content": format!("[Сводка ранних этапов диалога (полные тексты в SSD-архиве)]:\n{}", rolling_digest.trim())
            }));
            messages.push(json!({
                "role": "assistant",
                "content": "Принял сводку ранних шагов, помню контекст и продолжаю диалог."
            }));
        }
        for (u, a) in hot_history {
            messages.push(json!({ "role": "user", "content": u }));
            messages.push(json!({ "role": "assistant", "content": a }));
        }
        messages.push(json!({ "role": "user", "content": user_msg }));

        let mut obj = json!({
            "messages": messages,
            "temperature": temp,
            "top_p": top_p,
            "top_k": 20,
            "min_p": 0.01,
            "presence_penalty": 0.15,
            "repeat_penalty": 1.06,
            "repeat_last_n": 96,
            "max_tokens": max_tokens,
            "cache_prompt": cache_prompt,
            "stream": stream
        });
        if stream {
            obj["stream_options"] = json!({ "include_usage": true });
        }
        if with_logprobs {
            obj["logprobs"] = json!(true);
            obj["top_logprobs"] = json!(5);
        }
        obj
    }

    fn ingest_logprobs_chunk(v: &Value, lp_acc: &mut LogprobAccumulator) {
        let Some(items) = v["choices"][0]["logprobs"]["content"].as_array() else { return };
        for item in items {
            let Some(chosen) = item["logprob"].as_f64() else { continue };
            let mut tops = Vec::with_capacity(5);
            if let Some(arr) = item["top_logprobs"].as_array() {
                for t in arr {
                    if let Some(p) = t["logprob"].as_f64() {
                        tops.push(p);
                    }
                }
            }
            lp_acc.push_token(chosen, &tops);
        }
    }

    fn call_chat_api_stream_lived_with_lab<F: FnMut(&str), L: FnMut(&str)>(
        &self,
        system_prompt: &str,
        rolling_digest: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
        cache_prompt: bool,
        mut on_delta: F,
        mut on_lab: L,
    ) -> Result<(String, String, String, NeuralDynamics, Vec<String>), String> {
        let payload = Self::build_payload_prefix_stable(
            system_prompt, rolling_digest, history, user_msg, temp, top_p, max_tokens, true, true, cache_prompt,
        );
        let url = format!("{}/v1/chat/completions", self.base_url());
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload.to_string())
            .map_err(|e| match e { ureq::Error::Status(code, r) => format!("Qwen4 HTTP {code}: {}", r.into_string().unwrap_or_default()), other => format!("Qwen4 stream error: {other}") })?;

        let mut reader = BufReader::new(resp.into_reader());
        let mut line = String::new();
        let mut parser = InnerTagStreamParser::new();
        let mut lp_acc = LogprobAccumulator::default();
        let mut raw_assistant = String::new();

        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| format!("Stream read error: {e}"))?;
            if n == 0 { break; }
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else { continue };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                if data == "[DONE]" { break; }
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(tm) = v.get("timings").filter(|x| x.is_object()) {
                let cache_n = tm["cache_n"].as_u64().unwrap_or(0) as usize;
                let prompt_n = tm["prompt_n"].as_u64().unwrap_or(0) as usize;
                let pp_tps = tm["prompt_per_second"].as_f64().unwrap_or(0.0);
                let tg_tps = tm["predicted_per_second"].as_f64().unwrap_or(0.0);
                if cache_prompt {
                    if let Ok(mut st) = self.slot_cache.lock() {
                        st.chat_slot_warm = true;
                        st.slot_dirty_by_bg = false;
                        st.last_cached_tokens = cache_n;
                        st.last_prompt_tokens = prompt_n;
                        st.last_pp_tps = pp_tps;
                        st.last_tg_tps = tg_tps;
                    }
                    let tot = (cache_n + prompt_n).max(1);
                    println!(
                        "[Qwen4 KV-Cache] cached={cache_n}/{tot} tok ({:.1}% hit!) | eval={prompt_n} tok ({pp_tps:.1} t/s) | gen={tg_tps:.1} t/s",
                        (cache_n as f64 / tot as f64) * 100.0
                    );
                }
            }
            Self::ingest_logprobs_chunk(&v, &mut lp_acc);
            if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                if !delta.is_empty() {
                    raw_assistant.push_str(delta);
                    parser.push(delta, &mut on_delta);
                    for blk in parser.take_lab_blocks() {
                        on_lab(&blk);
                    }
                }
            }
        }
        if cache_prompt {
            if let Ok(mut st) = self.slot_cache.lock() {
                st.chat_slot_warm = true;
                st.slot_dirty_by_bg = false;
            }
        }
        let (spoken, inner, remaining_labs) = parser.finish_with_labs(&mut on_delta);
        Ok((spoken, inner, raw_assistant, lp_acc.finish(), remaining_labs))
    }

    fn call_chat_api_plain(
        &self,
        system_prompt: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
    ) -> Result<(String, NeuralDynamics), String> {
        let payload = Self::build_payload(system_prompt, history, user_msg, temp, top_p, max_tokens, false, true);
        let url = format!("{}/v1/chat/completions", self.base_url());
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload.to_string())
            .map_err(|e| match e { ureq::Error::Status(code, r) => format!("Qwen4 HTTP {code}: {}", r.into_string().unwrap_or_default()), other => format!("Qwen4 request error: {other}") })?;
        let text = resp.into_string().map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut lp_acc = LogprobAccumulator::default();
        Self::ingest_logprobs_chunk(&v, &mut lp_acc);
        let raw = v["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string();
        Ok((strip_inner_and_think_tags(&raw).0, lp_acc.finish()))
    }

    /// Recall ONLY genuine lived memories (`user_mem_*`, `lived_ep_*`, `lived_thought_*`) from `RustBrain`.
    pub fn recall_lived_memory(brain: &Arc<Mutex<BrainBridge>>, query: &str) -> Option<String> {
        brain.lock().ok().and_then(|b| {
            b.query(query, 8)
                .into_iter()
                .find(|h| {
                    (h.doc_id.starts_with("user_mem_")
                        || h.doc_id.starts_with("lived_ep_")
                        || h.doc_id.starts_with("lived_thought_"))
                        && h.score >= 0.22
                })
                .map(|h| h.text)
        })
    }

    pub fn prepare_lived_prompt(
        user_msg: &str,
        somatic: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
    ) -> (String, (f32, f32, usize), Option<String>) {
        let trimmed = user_msg.trim();
        let lc = trimmed.to_lowercase();
        if let Some(rest) = lc.strip_prefix("запомни:").or_else(|| lc.strip_prefix("запомни ")) {
            let orig_fact = trimmed[trimmed.len() - rest.len()..].trim();
            if !orig_fact.is_empty() {
                if let Ok(mut b) = brain.lock() {
                    let id = format!("user_mem_{}", b.stats().0);
                    b.ingest(&id, orig_fact);
                }
            }
        }
        let recalled = Self::recall_lived_memory(brain, trimmed);
        let is_code = is_code_request(trimmed);
        let sys = Self::build_system_prompt_with_body(somatic, recalled.as_deref(), felt_body);
        let sampling = Self::sampling_for_somatic(somatic, is_code);
        (sys, sampling, recalled)
    }

    /// Causal lived turn with streaming: Hippocampal recall -> Embodied Cortex `<inner>` + spoken + `logprobs` -> ExperientialAmygdala!
    pub fn generate_lived_turn_stream<F: FnMut(&str)>(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        on_delta: F,
    ) -> Result<LivedTurnOutcome, String> {
        let mut live_labs = Vec::new();
        let mut out = self.generate_lived_turn_stream_with_lab(
            user_msg, history, somatic_snapshot, brain, felt_body, on_delta, |blk| live_labs.push(blk.to_string()),
        )?;
        live_labs.extend(out.lab_commands);
        out.lab_commands = live_labs;
        Ok(out)
    }

    /// Streaming lived turn that invokes `on_lab` LIVE mid-stream the instant `</lab>` arrives!
    pub fn generate_lived_turn_stream_with_lab<F: FnMut(&str), L: FnMut(&str)>(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        on_delta: F,
        on_lab: L,
    ) -> Result<LivedTurnOutcome, String> {
        self.generate_lived_turn_stream_with_ssd_context(
            user_msg, "", history, somatic_snapshot, brain, felt_body, None, 0, 0, on_delta, on_lab,
        )
    }

    pub fn generate_lived_turn_stream_with_ssd_context<F: FnMut(&str), L: FnMut(&str)>(
        &self,
        user_msg: &str,
        rolling_digest: &str,
        hot_history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        ssd_recall: Option<&str>,
        expected_prefix_fp: u64,
        persisted_fp: u64,
        on_delta: F,
        on_lab: L,
    ) -> Result<LivedTurnOutcome, String> {
        let trimmed = user_msg.trim();
        let (_legacy_sys, (temp, top_p, max_tokens), recalled) =
            Self::prepare_lived_prompt(trimmed, somatic_snapshot, brain, felt_body);
        self.ensure_chat_slot_restored_from_ssd(expected_prefix_fp, persisted_fp);

        let static_sys = Self::build_static_system_prompt();
        let envelope = Self::build_turn_envelope(
            trimmed, somatic_snapshot, recalled.as_deref(), felt_body, ssd_recall, None,
        );
        let (reply, inner_thought, raw_assistant, dynamics, lab_commands) = self.call_chat_api_stream_lived_with_lab(
            static_sys, rolling_digest, hot_history, &envelope, temp, top_p, max_tokens, true, on_delta, on_lab,
        )?;
        let probe_text = if !inner_thought.is_empty() { inner_thought.as_str() } else { reply.as_str() };
        let readout = self.amygdala.read_experience(probe_text, &dynamics);
        Ok(LivedTurnOutcome {
            reply,
            inner_thought,
            used_memory: recalled.is_some() || ssd_recall.is_some(),
            recalled_memory: recalled,
            dynamics,
            readout,
            lab_commands,
            sent_user_prompt: Some(envelope),
            raw_assistant: if raw_assistant.is_empty() { None } else { Some(raw_assistant) },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn call_chat_api_stream_agent_step<F: FnMut(&str), L: FnMut(&str)>(
        &self,
        system_prompt: &str,
        rolling_digest: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
        abort: &AtomicBool,
        mut on_delta: F,
        mut on_lab: L,
    ) -> Result<(String, String, String, NeuralDynamics, Vec<String>, Vec<String>), String> {
        let payload = Self::build_payload_prefix_stable(
            system_prompt, rolling_digest, history, user_msg, temp, top_p, max_tokens, true, true, true,
        );
        let url = format!("{}/v1/chat/completions", self.base_url());
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload.to_string())
            .map_err(|e| match e { ureq::Error::Status(code, r) => format!("Qwen4 HTTP {code}: {}", r.into_string().unwrap_or_default()), other => format!("Qwen4 stream error: {other}") })?;

        let mut reader = BufReader::new(resp.into_reader());
        let mut line = String::new();
        let mut parser = InnerTagStreamParser::new();
        let mut lp_acc = LogprobAccumulator::default();
        let mut raw_assistant = String::new();
        let mut collected_tools: Vec<String> = Vec::new();

        loop {
            if abort.load(Ordering::Relaxed) { break; }
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| format!("Stream read error: {e}"))?;
            if n == 0 { break; }
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else { continue };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                if data == "[DONE]" { break; }
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(tm) = v.get("timings").filter(|x| x.is_object()) {
                let cache_n = tm["cache_n"].as_u64().unwrap_or(0) as usize;
                let prompt_n = tm["prompt_n"].as_u64().unwrap_or(0) as usize;
                let pp_tps = tm["prompt_per_second"].as_f64().unwrap_or(0.0);
                let tg_tps = tm["predicted_per_second"].as_f64().unwrap_or(0.0);
                if let Ok(mut st) = self.slot_cache.lock() {
                    st.chat_slot_warm = true;
                    st.slot_dirty_by_bg = false;
                    st.last_cached_tokens = cache_n;
                    st.last_prompt_tokens = prompt_n;
                    st.last_pp_tps = pp_tps;
                    st.last_tg_tps = tg_tps;
                }
                let tot = (cache_n + prompt_n).max(1);
                println!(
                    "[Qwen4 Agent KV] cached={cache_n}/{tot} tok ({:.1}% hit!) | eval={prompt_n} tok ({pp_tps:.1} t/s) | gen={tg_tps:.1} t/s",
                    (cache_n as f64 / tot as f64) * 100.0
                );
            }
            Self::ingest_logprobs_chunk(&v, &mut lp_acc);
            if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                if !delta.is_empty() {
                    raw_assistant.push_str(delta);
                    parser.push(delta, &mut on_delta);
                    for blk in parser.take_lab_blocks() { on_lab(&blk); }
                    collected_tools.extend(parser.take_tool_blocks());
                }
            }
        }
        if let Ok(mut st) = self.slot_cache.lock() {
            st.chat_slot_warm = true;
            st.slot_dirty_by_bg = false;
        }
        let (spoken, inner, remaining_labs, remaining_tools) = parser.finish_with_labs_and_tools(&mut on_delta);
        collected_tools.extend(remaining_tools);
        Ok((spoken, inner, raw_assistant, lp_acc.finish(), remaining_labs, collected_tools))
    }

    /// Full Autonomous Multi-Step Antigravity Agent Loop (up to 10 steps, 95-99% KV-cache reuse across steps!).
    /// Executes real workspace tools (`list_dir`, `read_file`, `write_file`, `edit_file`, `search_files`,
    /// `find_files`, `run_command`, `web_fetch`, `create_artifact`), auto-repairs compiler/test errors in a loop,
    /// and couples build success/failure into `SomaticAffectCore`!
    #[allow(clippy::too_many_arguments)]
    pub fn run_agent_ide_turn_stream<F, L, TS, TD>(
        &self,
        user_msg: &str,
        workspace: &AgentWorkspace,
        rolling_digest: &str,
        hot_history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        ssd_recall: Option<&str>,
        expected_prefix_fp: u64,
        persisted_fp: u64,
        abort: &AtomicBool,
        mut on_delta: F,
        mut on_lab: L,
        mut on_tool_start: TS,
        mut on_tool_done: TD,
    ) -> Result<(LivedTurnOutcome, usize, bool), String>
    where
        F: FnMut(&str),
        L: FnMut(&str),
        TS: FnMut(usize, &str, &str),
        TD: FnMut(usize, &ToolExecutionResult),
    {
        let trimmed = user_msg.trim();
        let (_legacy_sys, (_t, top_p, _m), recalled) =
            Self::prepare_lived_prompt(trimmed, somatic_snapshot, brain, felt_body);
        self.ensure_chat_slot_restored_from_ssd(expected_prefix_fp, persisted_fp);

        // Snapshot top-level workspace entries for immediate agent situational awareness
        let top_tree: Vec<String> = workspace
            .file_tree(1)
            .into_iter()
            .take(24)
            .map(|e| if e.is_dir { format!("{}/", e.name) } else { e.name })
            .collect();
        let ide_banner = format!(
            "[АКТИВНЫЙ РЕЖИМ IDE ANTIGRAVITY | Рабочая папка: {} | Файлы в корне: {}]\n\
             Действуй как сильный инженер: сам создавай/читай/правь файлы через <tool>...</tool> и проверяй результат через run_command. Не пиши огромные простыни кода в чат вместо write_file — сразу пиши в файл!",
            workspace.root_display(),
            if top_tree.is_empty() { "(пустая папка)".to_string() } else { top_tree.join(", ") }
        );

        let static_sys = Self::build_static_system_prompt();
        let first_envelope = Self::build_turn_envelope(
            trimmed, somatic_snapshot, recalled.as_deref(), felt_body, ssd_recall, Some(&ide_banner),
        );

        let mut loop_history: Vec<(String, String)> = hot_history.to_vec();
        let mut current_user_msg = first_envelope.clone();
        let mut combined_spoken = String::new();
        let mut last_inner = String::new();
        let mut last_raw_assistant = String::new();
        let mut last_dynamics = NeuralDynamics::default();
        let mut all_labs: Vec<String> = Vec::new();
        let mut total_tools_run = 0usize;
        let mut had_failure = false;
        let mut succeeded_after_work = false;
        let max_steps = 10usize;

        for step in 1..=max_steps {
            if abort.load(Ordering::Relaxed) {
                if !combined_spoken.is_empty() { combined_spoken.push_str("\n\n"); }
                combined_spoken.push_str("*(Агент остановлен пользователем.)*");
                break;
            }
            if step > 1 && !combined_spoken.is_empty() {
                on_delta("\n\n");
                combined_spoken.push_str("\n\n");
            }
            let (spoken, inner, raw_asst, dyn_step, rem_labs, tool_calls) = self.call_chat_api_stream_agent_step(
                static_sys,
                rolling_digest,
                &loop_history,
                &current_user_msg,
                0.28,
                top_p,
                3584,
                abort,
                &mut on_delta,
                &mut on_lab,
            )?;

            if !spoken.trim().is_empty() {
                combined_spoken.push_str(spoken.trim());
            }
            if !inner.is_empty() { last_inner = inner; }
            if !raw_asst.is_empty() { last_raw_assistant = raw_asst.clone(); }
            if dyn_step.n_tokens > 0 { last_dynamics = dyn_step; }
            all_labs.extend(rem_labs);

            if tool_calls.is_empty() || abort.load(Ordering::Relaxed) {
                break;
            }

            // Execute all requested tool calls and build compact feedback for next step (98% KV-cache hit!)
            let mut feedback = format!("[Результаты инструментов IDE — шаг {step}/{max_steps}]:\n");
            for raw_tool in &tool_calls {
                if abort.load(Ordering::Relaxed) { break; }
                let tname = serde_json::from_str::<Value>(raw_tool)
                    .ok()
                    .and_then(|v| v["tool"].as_str().or_else(|| v["name"].as_str()).map(str::to_string))
                    .unwrap_or_else(|| "tool".to_string());
                on_tool_start(step, &tname, raw_tool);
                let res = workspace.execute_tool_json(raw_tool);
                total_tools_run += 1;
                if res.ok {
                    if res.tool == "run_command" || res.tool == "write_file" || res.tool == "edit_file" {
                        succeeded_after_work = true;
                    }
                } else {
                    had_failure = true;
                }
                on_tool_done(step, &res);
                feedback.push_str(&format!(
                    "--- {} ({}, {} ms) ---\n{}\n",
                    res.summary,
                    if res.ok { "OK" } else { "ERROR" },
                    res.elapsed_ms,
                    res.output
                ));
            }
            feedback.push_str("\nПродолжай: если была ошибка — исправь её через edit_file/write_file и снова проверь; если всё готово и проверено — дай ясный итоговый ответ пользователю без тегов <tool>.");

            // Keep exact (current_user_msg, raw_asst) in loop_history so Step N+1 hits ~98% GPU KV-cache!
            loop_history.push((current_user_msg, raw_asst));
            current_user_msg = feedback;
        }

        let final_reply = if combined_spoken.trim().is_empty() {
            format!("Выполнил {total_tools_run} действий в рабочей папке `{}`.", workspace.root_display())
        } else {
            combined_spoken.trim().to_string()
        };
        let probe_text = if !last_inner.is_empty() { last_inner.as_str() } else { final_reply.as_str() };
        let readout = self.amygdala.read_experience(probe_text, &last_dynamics);
        let eureka = succeeded_after_work && (had_failure || total_tools_run >= 2);

        Ok((
            LivedTurnOutcome {
                reply: final_reply,
                inner_thought: last_inner,
                used_memory: recalled.is_some() || ssd_recall.is_some(),
                recalled_memory: recalled,
                dynamics: last_dynamics,
                readout,
                lab_commands: all_labs,
                sent_user_prompt: if total_tools_run == 0 { Some(first_envelope) } else { None },
                raw_assistant: if total_tools_run == 0 && !last_raw_assistant.is_empty() { Some(last_raw_assistant) } else { None },
            },
            total_tools_run,
            eureka,
        ))
    }
    pub fn chat_turn(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
    ) -> Result<(String, bool), String> {
        let out = self.generate_lived_turn_stream(user_msg, history, somatic, brain, None, |_| {})?;
        let thought = if out.inner_thought.is_empty() {
            out.reply.chars().take(120).collect::<String>()
        } else {
            out.inner_thought.clone()
        };
        somatic.apply_lived_experience(&out.readout, &out.dynamics, &thought, "диалог", out.recalled_memory.as_deref());
        Ok((out.reply, out.used_memory))
    }

    /// Prefrontal Reality Monitor (PFC Critic): rejects high-entropy 2-bit hallucinations,
    /// numeric gibberish, prompt echoes, and repetitive thought loops BEFORE they enter memory or UI!
    pub fn pfc_accepts_thought(text: &str, dynamics: &NeuralDynamics, recent_thoughts: &[String]) -> bool {
        let t = text.trim();
        if t.chars().count() < 24 || has_cjk(t) {
            return false;
        }
        // Reject hybrid Latin+Cyrillic token bleed like "warно-то" or "ниcompetence"
        let has_hybrid_word = t.split(|c: char| !c.is_alphabetic()).any(|w| {
            let has_lat = w.chars().any(|c| c.is_ascii_alphabetic());
            let has_cyr = w.chars().any(|c| matches!(c as u32, 0x0400..=0x04FF));
            has_lat && has_cyr
        });
        if has_hybrid_word {
            return false;
        }
        if false {
            return false;
        }
        // Empirical 10-minute finding: digit hallucinations have H > 1.65 or S > 1.75 while coherent thoughts stay ~0.85..1.35!
        if dynamics.n_tokens > 0 && (dynamics.mean_entropy > 1.65 || dynamics.mean_surprisal > 1.75) {
            return false;
        }
        // Reject long digit strings or stray arithmetic formulas
        let mut digit_run = 0usize;
        for ch in t.chars() {
            if ch.is_ascii_digit() {
                digit_run += 1;
                if digit_run >= 4 {
                    return false;
                }
            } else {
                digit_run = 0;
            }
        }
        let lc = t.to_lowercase().replace('ё', "е");
        let banned = [
            "таламическ",
            "предложения на чистом",
            "системный промпт",
            "в голове вдруг сошлись",
            "как языковая модель",
            "почувствовал(а)",
            "понял(а)",
            "заметил(а)",
        ];
        if banned.iter().any(|b| lc.contains(b)) {
            return false;
        }
        // Anti-repetition Jaccard check against last 3 thoughts in Working Memory
        let cur_words: std::collections::HashSet<&str> = lc
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() >= 4)
            .collect();
        if cur_words.len() < 4 {
            return false;
        }
        for prev in recent_thoughts.iter().rev().take(3) {
            let plc = prev.to_lowercase().replace('ё', "е");
            let pw: std::collections::HashSet<&str> = plc
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.chars().count() >= 4)
                .collect();
            if pw.is_empty() {
                continue;
            }
            let inter = cur_words.intersection(&pw).count() as f32;
            let union = cur_words.union(&pw).count().max(1) as f32;
            if inter / union > 0.58 {
                return false;
            }
        }
        true
    }

    /// Continuous Prefrontal Stream of Thought triggered ONLY by a real Thalamic `GlobalIgnitionEvent`.
    /// - NO 2-word random stamp ("В голове вдруг сошлись A и B" is GONE forever!).
    /// - Remembers its last 4 own thoughts + live conversation + full physical body self-perception (`Sensorium`)!
    /// - Continues, deepens, questions, or concludes the ongoing human train of thought in unified masculine first person.
    /// - Filtered by `pfc_accepts_thought` (real `logprobs` Reality Monitor).
    pub fn continue_stream_of_thought(
        &self,
        ignition: &GlobalIgnitionEvent,
        somatic_snapshot: &SomaticAffectCore,
        felt_body: &str,
        recent_thoughts: &[String],
        recent_chat: &[(String, String)],
    ) -> Result<Option<(String, NeuralDynamics, AmygdalaReadout, Vec<String>)>, String> {
        let sys = "Ты — внутренний поток сознания DualWeight. Говоришь сам с собой от первого лица строго в мужском роде \
                   (понял, подумал, ощущаю — никогда не пиши «(а)»). \
                   Никаких штампов вроде «в голове сошлись слова», никакой арифметики, никаких цифр, никаких тройных кавычек и обращений к собеседнику. \
                   Развивай живую связную нить: продолжай свою предыдущую мысль, спорь с собой, проверяй догадку или мягко переходи к тому, что реально цепляет прямо сейчас. \
                   Держи мысль компактной и цельной — одно или два законченных живых предложения на чистом русском (без китайских и без английских вставок). \
                   Если по ходу мысли тебе искренне захочется что-то потрогать на своём 3D-верстаке (например, выключить лазер или перестроить магнитную форму материи) — можешь добавить в самом конце короткий тег <lab>[...]</lab> (например <lab>[{\"op\":\"laser\",\"active\":false}]</lab> или <lab>[{\"op\":\"morph\",\"shape\":\"ring\",\"dipole\":1.6}]</lab>), но только если этого действительно хочется.";

        let mut ctx = String::new();
        ctx.push_str(felt_body);
        if let Some((u, a)) = recent_chat.last() {
            let us: String = u.chars().take(140).collect();
            let as_: String = a.chars().take(160).collect();
            ctx.push_str(&format!("\nНедавний разговор: он сказал «{us}», я ответил «{as_}»."));
        }
        if !recent_thoughts.is_empty() {
            ctx.push_str("\nМоя недавняя нить мыслей:");
            for th in recent_thoughts.iter().rev().take(4).rev() {
                let s: String = th.chars().take(180).collect();
                ctx.push_str(&format!("\n— {s}"));
            }
        }
        if let Some(ep) = ignition.episode_traces.first() {
            let s: String = ep.chars().take(160).collect();
            ctx.push_str(&format!("\nИз памяти тихо всплыл след: «{s}»."));
        } else if !ignition.ignited_labels.is_empty() && recent_thoughts.is_empty() {
            // Only on the very first unprompted thought of a clean session, gently anchor on cortical focus
            ctx.push_str(&format!(
                "\nВнимание сейчас мягко зацепилось за тему: {}.",
                ignition.ignited_labels.join(", ")
            ));
        }

        let prompt = format!("{ctx}\nПродолжи свою внутреннюю нить мысли дальше:");
        let temp = (0.68 - 0.16 * somatic_snapshot.symptoms.cognitive_fog).clamp(0.42, 0.78);
        self.park_chat_slot_to_ssd(true);
        let (raw, dynamics) = self.call_chat_api_plain(sys, &[], &prompt, temp, 0.90, 210)?;
        let (raw_no_lab, lab_cmds) = crate::phys_lab::extract_lab_commands(&raw);

        // Clean stray markdown backticks, quotes, or trailing partial fragments
        let cleaned = raw_no_lab
            .replace("```", "")
            .replace("**", "")
            .trim()
            .trim_matches('"')
            .trim_matches('«')
            .trim_matches('»')
            .trim_start_matches('—')
            .trim()
            .to_string();
        let cleaned = trim_to_complete_sentence(&cleaned);

        if !Self::pfc_accepts_thought(&cleaned, &dynamics, recent_thoughts) {
            println!(
                "[PFC Reality Monitor] Filtered noisy/repetitive spike (H={:.2}, S={:.2}): {}",
                dynamics.mean_entropy,
                dynamics.mean_surprisal,
                cleaned.chars().take(60).collect::<String>()
            );
            return Ok(None);
        }

        let readout = self.amygdala.read_experience(&cleaned, &dynamics);
        Ok(Some((cleaned, dynamics, readout, lab_cmds)))
    }
    /// 3-Stage Prefrontal Scientist Engine (First-Principles Invention -> Ruthless Physics Falsification + Python 3.12 Calc -> Breakthrough Synthesis).
    /// Replaces shallow 1-pass textbook summaries with genuine scientific R&D reasoning:
    /// 1) Hidden First-Principles Hypothesis + Ruthless Physics Critic (checks k_B*T, Reynolds/viscosity, energy dissipation, decoherence, scaling) + optional Python 3.12 order-of-magnitude check.
    /// 2) Real sandboxed `python.exe -I -S` execution of any physics calculation block from Stage 1.
    /// 3) Live SSE-streamed final breakthrough engineering synthesis grounded in real numbers and closed physical loopholes!
    pub fn generate_scientific_invention_stream<F: FnMut(&str), S: FnMut(&str)>(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        on_stage_note: S,
        on_delta: F,
    ) -> Result<LivedTurnOutcome, String> {
        let mut live_labs = Vec::new();
        let mut out = self.generate_scientific_invention_stream_with_lab(
            user_msg, history, somatic_snapshot, brain, felt_body, on_stage_note, on_delta, |blk| live_labs.push(blk.to_string()),
        )?;
        live_labs.extend(out.lab_commands);
        out.lab_commands = live_labs;
        Ok(out)
    }

    pub fn generate_scientific_invention_stream_with_lab<F: FnMut(&str), S: FnMut(&str), L: FnMut(&str)>(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        on_stage_note: S,
        on_delta: F,
        on_lab: L,
    ) -> Result<LivedTurnOutcome, String> {
        self.generate_scientific_invention_stream_with_ssd_context(
            user_msg, "", history, somatic_snapshot, brain, felt_body, None, 0, 0, on_stage_note, on_delta, on_lab,
        )
    }

    pub fn generate_scientific_invention_stream_with_ssd_context<F: FnMut(&str), S: FnMut(&str), L: FnMut(&str)>(
        &self,
        user_msg: &str,
        rolling_digest: &str,
        history: &[(String, String)],
        somatic_snapshot: &SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        felt_body: Option<&str>,
        ssd_recall: Option<&str>,
        expected_prefix_fp: u64,
        persisted_fp: u64,
        mut on_stage_note: S,
        on_delta: F,
        on_lab: L,
    ) -> Result<LivedTurnOutcome, String> {
        let trimmed = user_msg.trim();
        let recalled = Self::recall_lived_memory(brain, trimmed);
        self.park_chat_slot_to_ssd(true);

        // Stage 1: Hidden Scientist Hypothesis + Ruthless Physics Critic + Optional Python 3.12 Calculation
        on_stage_note("Разбираю задачу до первых принципов физики, ищу скрытые дыры и проверяю порядки величин…");
        let critic_sys = "Ты — внутренний научный контур (учёный-физик уровня Фейнмана + жёсткий рецензент-инженер). \
                          Пиши строго на чистом русском (без китайских иероглифов и без выдуманных дат премий). \
                          НЕ пиши школьный пересказ и НЕ повторяй банальности из Википедии. \
                          Сделай строго 3 коротких внутренних шага:\n\
                          1) ФИЗИЧЕСКИЙ ПРЕДЕЛ: какие фундаментальные законы ломают наивную идею (энергия, энтропия, k_B*T, вязкость/число Рейнольдса, декогеренция, теплоотвод, прочность)?\n\
                          2) ПРОРЫВНОЙ ОБХОД (ГИПОТЕЗА): предложи ОДИН по-настоящему оригинальный, физически строгий инженерный механизм, который не борется с этой помехой в лоб, а использует её или меняет масштаб/физический принцип.\n\
                          3) ЖЁСТКАЯ САМОКРИТИКА + ОБЯЗАТЕЛЬНЫЙ РАСЧЁТ В PYTHON: найди самое слабое место В СВОЕЙ ЖЕ гипотезе (где она сломается на практике!) и придумай конкретное инженерное закрытие этой дыры. ОБЯЗАТЕЛЬНО напиши короткий блок ```python ... ``` (5-12 строк, только math, без вымышленных библиотек) с проверкой ключевых чисел (размеры, число ячеек, энергии, силы, мощности) и выведи их через print() — мы реально выполним этот код в Python 3.12 и передадим тебе точные числа!";

        let mut critic_prompt = format!("Задача на изобретение:\n{trimmed}");
        if let Some(mem) = &recalled {
            critic_prompt.push_str(&format!("\nСвязанный след из прошлых разговоров: {mem}"));
        }
        let recent_hist = &history[history.len().saturating_sub(2)..];
        let (draft_and_critique, dyn1) =
            self.call_chat_api_plain(critic_sys, recent_hist, &critic_prompt, 0.62, 0.90, 640)?;

        // Stage 2: Execute real Python 3.12 physics calculation if Scientist wrote one!
        let mut calc_output = String::new();
        if let Some(py_code) = extract_python_code(&draft_and_critique) {
            on_stage_note("Проверяю физические расчёты и порядки величин в Python 3.12…");
            let vr = verify_python_code(&py_code, None, 2500);
            if vr.ok && !vr.stdout.trim().is_empty() {
                calc_output = vr.stdout.trim().chars().take(450).collect();
                println!("[PrefrontalScientist • Python 3.12 Calc OK] {calc_output}");
            }
        }

        // Stage 3: Restore warm 64K conversation KV-cache from SSD (~0.38s!) and keep 100% static prefix!
        self.ensure_chat_slot_restored_from_ssd(expected_prefix_fp, persisted_fp);
        on_stage_note("Синтезирую доработанную инженерную архитектуру после физической критики…");
        let sci_instr = format!(
            "[Режим учёного-изобретателя: ты уже провёл разбор до первых принципов и самокритику. Дай глубокий оригинальный ответ уровня ведущего R&D-физика — главная физическая стена, прорывная концепция с реальными порядками величин, закрытая слабая точка первой версии, путь к прототипу. Чистый русский без иероглифов. Если проектируешь физическую установку — СОБЕРИ её 3D-прототип блоком <lab>[...]</lab> СРАЗУ ПОСЛЕ </inner>!]\n\
             [Внутренний черновик и самокритика]:\n{draft_and_critique}{}",
            if calc_output.is_empty() { String::new() } else { format!("\n[Реальный расчёт Python 3.12]:\n{calc_output}") }
        );
        let static_sys = Self::build_static_system_prompt();
        let synth_envelope = Self::build_turn_envelope(
            trimmed, somatic_snapshot, recalled.as_deref(), felt_body, ssd_recall, Some(&sci_instr),
        );

        let (temp, top_p, max_tokens) = Self::sampling_for_somatic(somatic_snapshot, false);
        let (reply, inner_thought, raw_assistant, dyn2, lab_commands) = self.call_chat_api_stream_lived_with_lab(
            static_sys,
            rolling_digest,
            history,
            &synth_envelope,
            temp.clamp(0.45, 0.72),
            top_p,
            max_tokens.max(3584),
            true,
            on_delta,
            on_lab,
        )?;

        let combined_dyn = if dyn2.n_tokens > 0 { dyn2 } else { dyn1 };
        let probe = if !inner_thought.is_empty() { inner_thought.as_str() } else { reply.as_str() };
        let readout = self.amygdala.read_experience(probe, &combined_dyn);
        Ok(LivedTurnOutcome {
            reply,
            inner_thought: if inner_thought.is_empty() {
                "Пробил гипотезу физикой и собрал рабочую инженерную архитектуру.".to_string()
            } else {
                inner_thought
            },
            used_memory: recalled.is_some() || ssd_recall.is_some(),
            recalled_memory: recalled,
            dynamics: combined_dyn,
            readout,
            lab_commands,
            sent_user_prompt: Some(synth_envelope),
            raw_assistant: if raw_assistant.is_empty() { None } else { Some(raw_assistant) },
        })
    }
    /// Generate Python code with Qwen4 + real Python 3.12 verification + self-repair loop + Eureka dopamine!
    pub fn chat_verified_python(
        &self,
        task: &str,
        history: &[(String, String)],
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        max_attempts: usize,
    ) -> Result<(String, PythonVerifyResult, usize), String> {
        let mut last_reply = String::new();
        let mut last_vr = PythonVerifyResult {
            ok: false,
            stdout: String::new(),
            stderr: "No Python code generated".into(),
            elapsed_ms: 0.0,
            python_found: false,
        };
        let mut err_hint: Option<String> = None;
        let attempts = max_attempts.clamp(1, 3);

        for attempt in 0..attempts {
            let sys = Self::build_system_prompt(somatic, None);
            let prompt = match &err_hint {
                Some(e) => format!(
                    "{task}\nПредыдущий код выдал ошибку в Python 3.12: {e}\nИсправь код и выведи чистый рабочий блок ```python ... ``` (только стандартная библиотека)."
                ),
                None => format!(
                    "{task}\nВыведи чистый, рабочий код в блоке ```python ... ``` (используй только стандартную библиотеку Python 3.12, без опасных модулей os/sys/subprocess) и короткое пояснение."
                ),
            };
            let (temp, top_p, max_tokens) = Self::sampling_for_somatic(somatic, true);
            let (reply, dyn_lp) = self.call_chat_api_plain(&sys, history, &prompt, temp, top_p, max_tokens)?;
            last_reply = reply.clone();

            if let Some(code) = extract_python_code(&reply) {
                let vr = verify_python_code(&code, None, 3000);
                let ok = vr.ok;
                let err_line = vr.stderr.lines().last().unwrap_or("").to_string();
                last_vr = vr;
                if ok {
                    let _ = somatic.apply_eureka(0.75);
                    let readout = self.amygdala.read_experience(
                        "код заработал с реальной проверкой в Python 3.12, задача решена ясно и чисто",
                        &dyn_lp,
                    );
                    somatic.apply_lived_experience(
                        &readout,
                        &dyn_lp,
                        "Код прошёл проверку в Python 3.12 — приятно, когда решение сразу оживает.",
                        "диалог",
                        None,
                    );
                    if let Ok(mut b) = brain.lock() {
                        let id = format!("qwen4_py_{}", b.stats().0);
                        b.ingest(&id, &format!("{task} — {code}"));
                    }
                    return Ok((last_reply, last_vr, attempt + 1));
                }
                err_hint = Some(if err_line.is_empty() { "runtime error".into() } else { err_line });
            } else {
                err_hint = Some("не найден блок ```python ... ```".into());
            }
        }
        Ok((last_reply, last_vr, attempts))
    }

    /// Cleanly terminate the child `llama-server.exe` process so 0 MB VRAM and 0 MB RAM remain used.
    pub fn shutdown(&self) {
        self.park_chat_slot_to_ssd(false);
        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut ch) = guard.take() {
                let _ = ch.kill();
                let _ = ch.wait();
                println!("[Qwen4Bridge] Child llama-server.exe terminated cleanly (0 MB VRAM / 0 MB RAM).");
            }
        }
    }
}

impl Drop for QwenBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(rel_end) = s[start..].find("</think>") {
            let end = start + rel_end + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            s.truncate(start);
            break;
        }
    }
    for orphan in ["</think>", "</inner>", "</внутри>"] {
        if let Some(idx) = s.find(orphan) {
            s = s[idx + orphan.len()..].to_string();
        }
    }
    s.trim().to_string()
}

pub fn strip_inner_and_think_tags(raw: &str) -> (String, String) {
    let mut s = strip_think_tags(raw);
    let mut inner = String::new();
    for (open_t, close_t) in [("<inner>", "</inner>"), ("<внутри>", "</внутри>")] {
        while let Some(start) = s.find(open_t) {
            if let Some(rel_end) = s[start..].find(close_t) {
                let body_start = start + open_t.len();
                let body_end = start + rel_end;
                if !inner.is_empty() {
                    inner.push(' ');
                }
                inner.push_str(s[body_start..body_end].trim());
                let end = body_end + close_t.len();
                s.replace_range(start..end, "");
            } else {
                s.truncate(start);
                break;
            }
        }
    }
    (s.trim().to_string(), inner)
}

/// Detect scientific/engineering invention requests that deserve the 3-stage Prefrontal Scientist cycle!
pub fn is_invention_request(msg: &str) -> bool {
    let lc = msg.to_lowercase().replace('ё', "е");
    let cues = [
        "придумай", "изобрети", "спроектируй", "разработай", "как создать",
        "как собрать", "как улучшить", "как доделать", "как сделать лучше",
        "новую технологи", "новое изобретен", "нечто подобн", "альтернатив",
    ];
    cues.iter().any(|c| lc.contains(c))
}

/// Detect CJK Unified Ideographs (Chinese/Japanese characters that must never leak into Russian prose).
pub fn has_cjk(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF))
}

/// Trim an unfinished trailing clause to the last complete sentence boundary (`.`, `!`, `?`, `…`).
pub fn trim_to_complete_sentence(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with('.') || trimmed.ends_with('!') || trimmed.ends_with('?') || trimmed.ends_with('…') {
        return trimmed.to_string();
    }
    if let Some(pos) = trimmed.rfind(|c| matches!(c, '.' | '!' | '?' | '…')) {
        let end = pos + trimmed[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        if end >= trimmed.len() / 4 && trimmed[..end].chars().count() >= 18 {
            return trimmed[..end].trim().to_string();
        }
    }
    trimmed.to_string()
}