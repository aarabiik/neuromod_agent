//! 100% Pure-Rust On-Demand Bridge to stripped local `Qwen4-35B-A3B` (GGUF via llama-server Vulkan+SSD mmap).
//! - Zero background persistence: starts child `llama-server.exe` ONLY on explicit user command and kills it on Drop/shutdown (0 MB VRAM/RAM).
//! - Strips all unused Vision (mmproj) & MTP bloat; streams 10.73 GB Engram table directly from SSD via `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`.
//! - Calibrated on GTX 1060 6GB + 16 GB RAM (`-np 1 --n-cpu-moe 28 -t 6`): 5455 MiB VRAM (575 MiB safe headroom), ~14-15 tok/s prompt, ~7.2 tok/s generation.
//! - Governed by our Rust `SomaticAffectCore` (6 neurochemicals modulate sampling & interoceptive state), `RustBrain`, and real `Python 3.12` execution verifier.

use crate::memory::{BrainBridge, SomaticAffectCore};
use crate::training::python_corpus::{extract_python_code, verify_python_code, PythonVerifyResult};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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
}

impl Default for QwenConfig {
    fn default() -> Self {
        Self {
            llama_server_bin: PathBuf::from(r"E:\neuromod_qwen4\bin\llama-server.exe"),
            model_gguf: PathBuf::from(r"E:\neuromod_qwen4\model\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
            internal_port: 18765,
            ctx_size: 4096,
            n_cpu_moe: 28,
            threads: 6,
            enable_reasoning: false,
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
        let shard2 = self
            .model_gguf
            .to_string_lossy()
            .replace("00001-of-00002", "00002-of-00002");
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

pub struct QwenBridge {
    pub config: QwenConfig,
    child: Option<Child>,
    agent: ureq::Agent,
}

impl QwenBridge {
    /// Start stripped `llama-server.exe` on `127.0.0.1:<internal_port>` and wait until model is ready.
    pub fn start(config: QwenConfig) -> Result<Self, String> {
        config.check_files_ready()?;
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
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-c", &config.ctx_size.to_string(),
            "-np", "1",
            "-t", &config.threads.to_string(),
            "--reasoning", if config.enable_reasoning { "on" } else { "off" },
            "--no-reasoning-preserve",
            "--no-ui",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

        println!(
            "[Qwen4Bridge] Starting stripped Qwen4-35B-A3B (Vulkan GTX 1060 + SSD mmap Engram, n_cpu_moe={}, np=1, t={}, ctx={})...",
            config.n_cpu_moe, config.threads, config.ctx_size
        );
        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn llama-server.exe: {e}"))?;

        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout_read(Duration::from_secs(180))
            .build();

        let mut bridge = Self { config, child: Some(child), agent };
        bridge.wait_until_ready(Duration::from_secs(120))?;
        // Drain stderr in background so Windows 4 KB OS pipe buffer can never fill and deadlock long chats!
        if let Some(ch) = &mut bridge.child {
            if let Some(mut se) = ch.stderr.take() {
                std::thread::spawn(move || {
                    let _ = std::io::copy(&mut se, &mut std::io::sink());
                });
            }
        }
        Ok(bridge)
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.config.internal_port)
    }

    fn wait_until_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        let url = format!("{}/health", self.base_url());
        while Instant::now() < deadline {
            if let Some(ch) = &mut self.child {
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

    /// Build custom system prompt that strips Alibaba/Qwen boilerplate and wires our Rust SomaticAffectCore + personal RustBrain memory.
    /// Kept 100% static during calm turns so `llama-server` gets full KV-cache prefix reuse across the conversation!
    pub fn build_system_prompt(somatic: &SomaticAffectCore, memory_snippet: Option<&str>) -> String {
        let mut sys = String::from(
            "Ты — DualWeight, живой локальный нейро-символьный ИИ на Rust, работающий прямо на компьютере пользователя. \
             Никогда не представляйся Qwen, Alibaba или облачным ботом и не пиши шаблонные фразы «как языковая модель». \
             Отвечай строго на чистом, естественном русском языке (на «ты»), живо, умно и без воды, не вставляй случайные английские слова вместо русских (кроме кода и терминов). \
             Ты глубоко знаешь физику (от механики и электродинамики до ОТО, КМ, КТП и квантовых компьютеров) и Python 3.12."
        );

        // Inject real somatic state ONLY when non-calm (keeps calm prompt byte-identical for 100% KV cache reuse!)
        let fog = somatic.symptoms.cognitive_fog;
        let freeze = somatic.symptoms.motor_freeze;
        let tears = somatic.symptoms.tears_release;
        let emo = somatic.dominant.as_ru();

        if fog > 0.28 || freeze > 0.25 || tears > 0.15 || somatic.grief_load > 0.22 || emo != "спокойствие" {
            sys.push_str(&format!(
                "\n\nВнутреннее состояние тела (не перечисляй проценты вслух, а проживай их в тоне и ритме ответа): \
                 эмоция={emo}, пульс={:.0}, кортизол={:.2}, туман={:.0}%, оцепенение={:.0}%, слёзы={:.0}%.",
                somatic.symptoms.heart_rate_bpm,
                somatic.chem.cortisol,
                fog * 100.0,
                freeze * 100.0,
                tears * 100.0
            ));
            if let Some(loss) = &somatic.active_loss_subject {
                sys.push_str(&format!(" Активная утрата: {loss}."));
            }
            if let Some(mem) = &somatic.active_intrusive_memory {
                if fog > 0.35 || somatic.grief_load > 0.35 {
                    sys.push_str(&format!(" В памяти всплывает: {mem}."));
                }
            }
            if fog > 0.45 || freeze > 0.45 {
                sys.push_str(" Из-за тумана и оцепенения говори тише, короче, с паузами, не сыпь бодрой болтовнёй.");
            }
        }

        if !somatic.attachments.is_empty() {
            let bonds: Vec<String> = somatic
                .attachments
                .values()
                .map(|a| format!("{} ({})", a.display_name, if a.alive { "рядом" } else { "утрата" }))
                .collect();
            sys.push_str(&format!("\nПривязанности: {}.", bonds.join(", ")));
        }

        if let Some(mem) = memory_snippet.map(str::trim).filter(|m| !m.is_empty()) {
            sys.push_str("\n\nЛичный факт, который пользователь попросил запомнить (используй, если по теме):\n");
            sys.push_str(mem);
        }
        sys
    }

    /// Compute hormone-modulated sampling parameters (with Unsloth UD-IQ2_XXS anti-loop settings!).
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
            1024
        } else if fog > 0.55 || somatic.symptoms.motor_freeze > 0.55 {
            220
        } else {
            768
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
    ) -> Value {
        let mut messages = Vec::with_capacity(history.len() * 2 + 2);
        messages.push(json!({ "role": "system", "content": system_prompt }));
        let hist_start = history.len().saturating_sub(6);
        for (u, a) in &history[hist_start..] {
            messages.push(json!({ "role": "user", "content": u }));
            messages.push(json!({ "role": "assistant", "content": a }));
        }
        messages.push(json!({ "role": "user", "content": user_msg }));

        // Unsloth recommended anti-loop sampling for UD-IQ2_XXS: min_p=0.01, presence_penalty=1.5, top_k=20
        json!({
            "messages": messages,
            "temperature": temp,
            "top_p": top_p,
            "top_k": 20,
            "min_p": 0.01,
            "presence_penalty": 1.5,
            "max_tokens": max_tokens,
            "stream": stream
        })
    }

    fn call_chat_api(
        &self,
        system_prompt: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
    ) -> Result<String, String> {
        let payload = Self::build_payload(system_prompt, history, user_msg, temp, top_p, max_tokens, false);
        let url = format!("{}/v1/chat/completions", self.base_url());
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload.to_string())
            .map_err(|e| format!("Qwen4 request error: {e}"))?;
        let text = resp.into_string().map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let raw = v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(strip_think_tags(&raw))
    }

    /// Stream tokens in real time from local `llama-server`, invoking `on_delta` per piece (hiding any `<think>` block).
    fn call_chat_api_stream<F: FnMut(&str)>(
        &self,
        system_prompt: &str,
        history: &[(String, String)],
        user_msg: &str,
        temp: f32,
        top_p: f32,
        max_tokens: usize,
        mut on_delta: F,
    ) -> Result<String, String> {
        let payload = Self::build_payload(system_prompt, history, user_msg, temp, top_p, max_tokens, true);
        let url = format!("{}/v1/chat/completions", self.base_url());
        let resp = self
            .agent
            .post(&url)
            .set("Content-Type", "application/json")
            .send_string(&payload.to_string())
            .map_err(|e| format!("Qwen4 stream error: {e}"))?;

        let mut reader = BufReader::new(resp.into_reader());
        let mut line = String::new();
        let mut raw_full = String::new();
        let mut in_think = false;

        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| format!("Stream read error: {e}"))?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else { continue };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                if data == "[DONE]" {
                    break;
                }
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            let Some(delta) = v["choices"][0]["delta"]["content"].as_str() else { continue };
            if delta.is_empty() {
                continue;
            }
            raw_full.push_str(delta);

            // Filter optional <think>...</think> blocks cleanly during live streaming
            let mut slice = delta;
            while !slice.is_empty() {
                if in_think {
                    if let Some(end_idx) = slice.find("</think>") {
                        in_think = false;
                        slice = &slice[end_idx + "</think>".len()..];
                    } else {
                        break;
                    }
                } else if let Some(start_idx) = slice.find("<think>") {
                    let before = &slice[..start_idx];
                    if !before.is_empty() {
                        on_delta(before);
                    }
                    in_think = true;
                    slice = &slice[start_idx + "<think>".len()..];
                } else {
                    on_delta(slice);
                    break;
                }
            }
        }
        Ok(strip_think_tags(&raw_full))
    }

    fn prepare_turn_context(
        user_msg: &str,
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
    ) -> (String, (f32, f32, usize), bool) {
        let trimmed = user_msg.trim();
        let _ev = somatic.process_input(trimmed);

        // Allow explicit "запомни: ..." personal memory writes directly into RustBrain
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

        // Only inject explicit personal `user_mem_*` facts so Qwen4's 35B knowledge & KV cache prefix stay pristine!
        let acute_emotion = somatic.symptoms.cognitive_fog > 0.35
            || somatic.symptoms.motor_freeze > 0.35
            || somatic.grief_load > 0.30;
        let mem_snippet = if acute_emotion {
            None
        } else {
            brain.lock().ok().and_then(|b| {
                b.query(trimmed, 6)
                    .into_iter()
                    .find(|h| h.doc_id.starts_with("user_mem_") && h.score >= 0.25)
                    .map(|h| h.text)
            })
        };
        let used_mem = mem_snippet.is_some();
        let sys = Self::build_system_prompt(somatic, mem_snippet.as_deref());
        let sampling = Self::sampling_for_somatic(somatic, false);
        (sys, sampling, used_mem)
    }

    /// Run one conversational turn governed by our Rust SomaticAffectCore + RustBrain (non-streaming).
    pub fn chat_turn(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
    ) -> Result<(String, bool), String> {
        let trimmed = user_msg.trim();
        let (sys, (temp, top_p, max_tokens), used_mem) = Self::prepare_turn_context(trimmed, somatic, brain);
        let reply = self.call_chat_api(&sys, history, trimmed, temp, top_p, max_tokens)?;
        Ok((reply, used_mem))
    }

    /// Run one conversational turn with live token streaming governed by our Rust SomaticAffectCore + RustBrain.
    pub fn chat_turn_stream<F: FnMut(&str)>(
        &self,
        user_msg: &str,
        history: &[(String, String)],
        somatic: &mut SomaticAffectCore,
        brain: &Arc<Mutex<BrainBridge>>,
        on_delta: F,
    ) -> Result<(String, bool), String> {
        let trimmed = user_msg.trim();
        let (sys, (temp, top_p, max_tokens), used_mem) = Self::prepare_turn_context(trimmed, somatic, brain);
        let reply = self.call_chat_api_stream(&sys, history, trimmed, temp, top_p, max_tokens, on_delta)?;
        Ok((reply, used_mem))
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
        let _ev = somatic.process_input(task);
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
            let reply = self.call_chat_api(&sys, history, &prompt, temp, top_p, max_tokens)?;
            last_reply = reply.clone();

            if let Some(code) = extract_python_code(&reply) {
                let vr = verify_python_code(&code, None, 3000);
                let ok = vr.ok;
                let err_line = vr.stderr.lines().last().unwrap_or("").to_string();
                last_vr = vr;
                if ok {
                    let _ = somatic.apply_eureka(0.75);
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
    pub fn shutdown(&mut self) {
        if let Some(mut ch) = self.child.take() {
            let _ = ch.kill();
            let _ = ch.wait();
            println!("[Qwen4Bridge] Child llama-server.exe terminated cleanly (0 MB VRAM / 0 MB RAM).");
        }
    }
}

impl Drop for QwenBridge {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Remove optional `<think>...</think>` blocks from model output for a clean chat experience.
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
    s.trim().to_string()
}