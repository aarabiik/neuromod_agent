//! 100% Pure-Rust Concurrent Localhost Antigravity Studio IDE + LivingMind Web Server (zero extra crates).
//! - Full Antigravity IDE Workspace (`list_dir`, `read_file`, `write_file`, `edit_file`, `delete_file`,
//!   `search_files`, `find_files`, `run_command`, `web_fetch`, `create_artifact` + Live Preview + Terminal).
//! - Multi-step Autonomous Agent Loop (`POST /api/chat-stream` SSE with live `tool_start`, `tool_done`, `fs_changed`, `terminal`, `lab_updated`).
//! - Real-time 1 Hz autonomic physiology (`GET /api/vitals-stream` SSE) + silent background inner thoughts (`LivingMind`).
//! - Strictly bound to `127.0.0.1`, started on-demand only, cleanly stops child `llama-server.exe` on `POST /api/shutdown`.

use crate::agent_ide::AgentWorkspace;
use crate::living_mind::LivingMind;
use crate::loop_engine::{AgentOrchestrator, ImaginationEngine};
use crate::nn::{set_compute_mode, ComputeMode};
use crate::qwen_bridge::QwenBridge;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const IDE_HTML: &str = include_str!("ui/ide.html");
const IDE_CSS: &str = include_str!("ui/ide.css");
const IDE_JS: &str = include_str!("ui/ide.js");
const WEBGL_LAB_JS: &str = include_str!("ui/webgl_lab.js");
const CLASSIC_CHAT_HTML: &str = include_str!("ui/chat.html");

struct UserWaitingGuard {
    mind: Arc<LivingMind>,
}
impl UserWaitingGuard {
    fn acquire(mind: &Arc<LivingMind>) -> Self {
        mind.user_waiting.store(true, Ordering::SeqCst);
        mind.touch_user_activity();
        Self { mind: Arc::clone(mind) }
    }
}
impl Drop for UserWaitingGuard {
    fn drop(&mut self) {
        self.mind.user_waiting.store(false, Ordering::SeqCst);
        self.mind.touch_user_activity();
    }
}

fn status_payload(mind: &LivingMind, model_params: usize) -> Value {
    let mut v = mind.vitals_json();
    v["params"] = json!(model_params);
    v
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, Vec<u8>)> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.split('?').next().unwrap_or("/").to_string();

    let mut content_len = 0usize;
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h).ok()?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0).min(4_194_304);
            }
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).ok()?;
    }
    Some((method, path, body))
}

fn write_http_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn begin_sse_response(stream: &mut TcpStream) -> bool {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    stream.write_all(header.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn write_sse_event(stream: &mut TcpStream, event: &str, data: &Value) -> bool {
    let chunk = format!("event: {event}\ndata: {}\n\n", data);
    stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_s) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_s, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn guess_mime_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase().as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "wasm" => "application/wasm",
        _ => "text/plain; charset=utf-8",
    }
}

fn workspace_json(ws: &AgentWorkspace) -> Value {
    let root = ws.root_display();
    let name = Path::new(&root)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| root.clone());
    json!({
        "ok": true,
        "root": root,
        "name": name,
        "tree": ws.file_tree(5),
    })
}

fn classify_chat_mode(raw_msg: &str, req_mode: &str) -> (&'static str, String) {
    let lc = raw_msg.to_lowercase().replace('ё', "е");
    let looks_like_io_spec = raw_msg.contains("->") && raw_msg.contains(',');
    let looks_like_coding = [
        "файл", "папк", "проект", "скрипт", "сайт", "игр", "html", "css", "js", "python", "питон",
        "rust", "c++", "код", "программ", "терминал", "запусти", "проверь", "почини", "исправь",
        "рефактор", "приложен", ".py", ".rs", ".html", ".js", ".ts", ".json", "cargo", "npm", "git",
    ].iter().any(|k| lc.contains(k));

    if let Some(rest) = raw_msg.strip_prefix("/py ") {
        ("py", rest.trim().to_string())
    } else if raw_msg.starts_with("/invent-py") || raw_msg.starts_with("/invent_py") || (req_mode != "agent" && req_mode != "auto" && looks_like_io_spec) {
        ("invent", raw_msg.to_string())
    } else if raw_msg.starts_with("/dream ") {
        ("dream", raw_msg.trim_start_matches("/dream ").trim().to_string())
    } else if req_mode == "py" {
        ("py", raw_msg.to_string())
    } else if req_mode == "invent" {
        ("invent", raw_msg.to_string())
    } else if req_mode == "dream" {
        ("dream", raw_msg.to_string())
    } else if !looks_like_coding && (ImaginationEngine::is_creative_request(raw_msg) || crate::qwen_bridge::is_invention_request(raw_msg)) {
        ("dream", raw_msg.to_string())
    } else {
        // Unified live DualWeight brain: answers casual chat ("привет") in 1 instant pass without <tool>,
        // and autonomously invokes <tool> / <lab> whenever files, code, terminal, or 3D lab are needed!
        ("agent", raw_msg.to_string())
    }
}

fn execute_non_streaming_chat(
    orch_arc: &Arc<Mutex<AgentOrchestrator>>,
    mind: &Arc<LivingMind>,
    workspace: &Arc<Mutex<AgentWorkspace>>,
    agent_abort: &Arc<AtomicBool>,
    turn_idx: u64,
    model_params: usize,
    raw_msg: String,
    eff_mode: &str,
    text: String,
) -> Value {
    let t0 = Instant::now();
    let _wait_guard = UserWaitingGuard::acquire(mind);

    match eff_mode {
        "agent" if mind.qwen.is_some() => {
            agent_abort.store(false, Ordering::SeqCst);
            let ws_snap = workspace.lock().unwrap().clone();
            let _llm_lock = mind.llm_gate.lock().unwrap();
            let (ctx_snap, ssd_recall, persisted_fp) = mind.prepare_turn_context(&text);
            let som_snap = mind.state.lock().unwrap().somatic.clone();
            let qb = mind.qwen.as_ref().unwrap();
            let felt = mind.felt_body_string();
            let mut tools_log: Vec<Value> = Vec::new();
            match qb.run_agent_ide_turn_stream(
                &text, &ws_snap, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp,
                agent_abort, |_| {}, |blk| { let _ = mind.apply_lab_commands(&[blk.to_string()]); },
                |_, _, _| {},
                |step, res| { tools_log.push(json!({ "step": step, "tool": res.tool, "ok": res.ok, "summary": res.summary, "elapsed_ms": res.elapsed_ms })); },
            ) {
                Ok((out, total_tools, eureka)) => {
                    let _ = mind.apply_lab_commands(&out.lab_commands);
                    if eureka {
                        if let Ok(mut st) = mind.state.lock() { let _ = st.somatic.apply_eureka(0.65); }
                    }
                    mind.commit_lived_turn(&raw_msg, &out, eureka);
                    json!({
                        "reply": out.reply,
                        "used_memory": out.used_memory,
                        "tools_run": total_tools,
                        "tools": tools_log,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка Qwen4 IDE: {e}"), "status": status_payload(mind, model_params) }),
            }
        }
        "py" if mind.qwen.is_some() => {
            let _llm_lock = mind.llm_gate.lock().unwrap();
            let hist = mind.recent_pairs(6);
            let mut som_snap = mind.state.lock().unwrap().somatic.clone();
            let qb = mind.qwen.as_ref().unwrap();
            match qb.chat_verified_python(&text, &hist, &mut som_snap, &mind.brain, 3) {
                Ok((reply, vr, attempts)) => {
                    let mut out = reply;
                    if !vr.ok && !vr.stderr.is_empty() {
                        let err_line = vr.stderr.lines().last().unwrap_or(&vr.stderr);
                        out.push_str(&format!("\n\nОшибка Python 3.12: `{err_line}`"));
                    }
                    {
                        let mut st = mind.state.lock().unwrap();
                        st.somatic = som_snap;
                        let emo = st.somatic.dominant.as_ru().to_string();
                        let thought = st.somatic.current_thought.clone();
                        st.chat_log.push(crate::living_mind::ChatTurnRecord {
                            ts: crate::living_mind::now_epoch_secs(),
                            user: raw_msg,
                            assistant: out.clone(),
                            inner_thought: thought,
                            emotion: emo,
                        });
                    }
                    mind.save_state();
                    json!({
                        "reply": out,
                        "tag": format!("py • попыток: {attempts}"),
                        "verified": vr.ok,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_payload(mind, model_params) }),
            }
        }
        "py" => {
            let mut orch = orch_arc.lock().unwrap();
            match orch.generate_verified_python(&text, 3, 15000 + turn_idx * 41) {
                Ok((reply, _code, vr, attempts)) => {
                    let mut out = reply;
                    if !vr.ok && !vr.stderr.is_empty() {
                        let err_line = vr.stderr.lines().last().unwrap_or(&vr.stderr);
                        out.push_str(&format!("\n\nОшибка Python 3.12: `{err_line}`"));
                    }
                    json!({
                        "reply": out,
                        "tag": format!("py • попыток: {attempts}"),
                        "verified": vr.ok,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка: {e}"), "tag": "error", "status": status_payload(mind, model_params) }),
            }
        }
        "invent" => {
            let mut orch = orch_arc.lock().unwrap();
            match orch.run_python_invention(&text, 12000 + turn_idx * 53) {
                Ok(rep) => {
                    let mut out = format!("```python\n{}\n```", rep.python_code);
                    if !rep.extrapolations.is_empty() {
                        let ex = rep.extrapolations.iter().map(|(c, r)| format!("`{c}` -> `{r}`")).collect::<Vec<_>>().join(" • ");
                        out.push_str(&format!("\n\nПроверка на новых входах: {ex}"));
                    }
                    if rep.solved && rep.verified_by_python {
                        if let Ok(mut st) = mind.state.lock() {
                            let _ = st.somatic.apply_eureka(0.80);
                        }
                    }
                    json!({
                        "reply": out,
                        "tag": "invent-py",
                        "verified": rep.solved && rep.verified_by_python,
                        "extra_badge": format!("поколений: {}, программ: {}", rep.generations, rep.candidates_evaluated),
                        "elapsed_ms": rep.elapsed_ms,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({
                    "reply": format!("Укажи примеры вида `1->1, 2->5, 3->14, 4->30`.\nДеталь: {e}"),
                    "tag": "invent-py",
                    "verified": false,
                    "status": status_payload(mind, model_params),
                }),
            }
        }
        "dream" if mind.qwen.is_some() => {
            let _llm_lock = mind.llm_gate.lock().unwrap();
            let prompt = text.clone();
            let (ctx_snap, ssd_recall, persisted_fp) = mind.prepare_turn_context(&prompt);
            let som_snap = mind.state.lock().unwrap().somatic.clone();
            let qb = mind.qwen.as_ref().unwrap();
            let felt = mind.felt_body_string();
            match qb.generate_scientific_invention_stream_with_ssd_context(
                &prompt, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp, |note| {
                if let Ok(mut st) = mind.state.lock() {
                    st.somatic.current_thought = note.to_string();
                    st.somatic.current_thought_source = "диалог".to_string();
                }
            }, |_| {}, |blk| { let _ = mind.apply_lab_commands(&[blk.to_string()]); }) {
                Ok(out) => {
                    let _ = mind.apply_lab_commands(&out.lab_commands); mind.commit_lived_turn(&raw_msg, &out, true);
                    json!({
                        "reply": out.reply,
                        "used_memory": out.used_memory,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_payload(mind, model_params) }),
            }
        }
        "dream" => {
            let mut orch = orch_arc.lock().unwrap();
            match orch.run_invention(&text, 9001 + turn_idx * 37) {
                Ok(inv) => json!({
                    "reply": inv.text,
                    "tag": format!("идея • {}", inv.emotion),
                    "extra_badge": format!("{} + {} • новизна {:.0}%", inv.concepts.0, inv.concepts.1, inv.novelty * 100.0),
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_payload(mind, model_params),
                }),
                Err(e) => json!({ "reply": format!("Ошибка воображения: {e}"), "tag": "error", "status": status_payload(mind, model_params) }),
            }
        }
        _ if mind.qwen.is_some() => {
            let _llm_lock = mind.llm_gate.lock().unwrap();
            let (ctx_snap, ssd_recall, persisted_fp) = mind.prepare_turn_context(&text);
            let som_snap = mind.state.lock().unwrap().somatic.clone();
            let qb = mind.qwen.as_ref().unwrap();
            let felt = mind.felt_body_string();
            match qb.generate_lived_turn_stream_with_ssd_context(
                &text, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp, |_| {}, |blk| { let _ = mind.apply_lab_commands(&[blk.to_string()]); },
            ) {
                Ok(out) => {
                    let _ = mind.apply_lab_commands(&out.lab_commands); mind.commit_lived_turn(&raw_msg, &out, false);
                    json!({
                        "reply": out.reply,
                        "used_memory": out.used_memory,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_payload(mind, model_params) }),
            }
        }
        _ => {
            let hist = mind.recent_pairs(6);
            let mut orch = orch_arc.lock().unwrap();
            match orch.run_chat_turn_streaming(&text, &hist, 777 + turn_idx * 17, |_| {}) {
                Ok((reply, used_mem, _should_sleep)) => {
                    if let Ok(mut st) = mind.state.lock() {
                        let emo = st.somatic.dominant.as_ru().to_string();
                        st.chat_log.push(crate::living_mind::ChatTurnRecord {
                            ts: crate::living_mind::now_epoch_secs(),
                            user: raw_msg,
                            assistant: reply.clone(),
                            inner_thought: String::new(),
                            emotion: emo,
                        });
                    }
                    json!({
                        "reply": reply,
                        "tag": if used_mem { "ai+mem" } else { "ai" },
                        "used_memory": used_mem,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_payload(mind, model_params),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка генерации: {e}"), "tag": "error", "status": status_payload(mind, model_params) }),
            }
        }
    }
}
fn handle_connection(
    mut stream: TcpStream,
    orch_arc: Arc<Mutex<AgentOrchestrator>>,
    mind: Arc<LivingMind>,
    workspace: Arc<Mutex<AgentWorkspace>>,
    agent_abort: Arc<AtomicBool>,
    turn_counter: Arc<AtomicU64>,
    model_params: usize,
) {
    let Some((method, path, body)) = read_http_request(&mut stream) else { return };

    // Live Preview route for workspace HTML/CSS/JS/SVG/assets: GET /api/preview/<relpath>
    if method == "GET" && path.starts_with("/api/preview/") {
        let raw_rel = path.trim_start_matches("/api/preview/");
        let decoded = percent_decode(raw_rel);
        let ws_snap = workspace.lock().unwrap().clone();
        match ws_snap.resolve_safe_path(&decoded) {
            Ok(p) if p.is_file() => match fs::read(&p) {
                Ok(bytes) => {
                    let mime = guess_mime_type(&p);
                    write_http_response(&mut stream, "200 OK", mime, &bytes);
                }
                Err(e) => {
                    let msg = format!("Ошибка чтения: {e}");
                    write_http_response(&mut stream, "500 Internal Server Error", "text/plain; charset=utf-8", msg.as_bytes());
                }
            },
            _ => {
                write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Preview file not found");
            }
        }
        return;
    }

    match (method.as_str(), path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", IDE_HTML.as_bytes());
        }
        ("GET", "/ide.css") => {
            write_http_response(&mut stream, "200 OK", "text/css; charset=utf-8", IDE_CSS.as_bytes());
        }
        ("GET", "/ide.js") => {
            write_http_response(&mut stream, "200 OK", "application/javascript; charset=utf-8", IDE_JS.as_bytes());
        }
        ("GET", "/webgl_lab.js") => {
            write_http_response(&mut stream, "200 OK", "application/javascript; charset=utf-8", WEBGL_LAB_JS.as_bytes());
        }
        ("GET", "/classic") => {
            write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", CLASSIC_CHAT_HTML.as_bytes());
        }

        // ==================== Antigravity IDE Workspace, FS, Search, Terminal & Abort ====================
        ("GET", "/api/workspace") => {
            let ws = workspace.lock().unwrap();
            let payload = workspace_json(&ws).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/workspace") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let target_path = if let Some(new_proj) = v.get("new_project").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
                let clean: String = new_proj.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-').collect();
                if clean.is_empty() {
                    let payload = json!({ "ok": false, "error": "Недопустимое имя проекта." }).to_string();
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                    return;
                }
                let base = AgentWorkspace::default_workspace_dir()
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                base.join(clean)
            } else if let Some(p) = v.get("path").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
                PathBuf::from(p)
            } else {
                let payload = json!({ "ok": false, "error": "Укажи path или new_project." }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                return;
            };
            match AgentWorkspace::open_or_create(&target_path) {
                Ok(new_ws) => {
                    let payload = workspace_json(&new_ws).to_string();
                    *workspace.lock().unwrap() = new_ws;
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                }
                Err(e) => {
                    let payload = json!({ "ok": false, "error": e }).to_string();
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                }
            }
        }
        ("GET", "/api/fs/tree") => {
            let ws = workspace.lock().unwrap();
            let payload = json!({ "ok": true, "tree": ws.file_tree(5) }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/fs/read") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let rel = v.get("path").and_then(|x| x.as_str()).unwrap_or("").trim();
            let ws = workspace.lock().unwrap().clone();
            let resp = match ws.resolve_safe_path(rel) {
                Ok(p) if p.is_file() => match fs::read(&p) {
                    Ok(bytes) if bytes.len() <= 2_500_000 => {
                        let text = String::from_utf8_lossy(&bytes).to_string();
                        json!({ "ok": true, "path": ws.rel_string(&p), "content": text })
                    }
                    Ok(bytes) => json!({ "ok": false, "error": format!("Файл слишком большой ({} байт)", bytes.len()) }),
                    Err(e) => json!({ "ok": false, "error": format!("Ошибка чтения: {e}") }),
                },
                Ok(_) => json!({ "ok": false, "error": format!("Файл не найден: {rel}") }),
                Err(e) => json!({ "ok": false, "error": e }),
            };
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", resp.to_string().as_bytes());
        }
        ("POST", "/api/fs/write") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let rel = v.get("path").and_then(|x| x.as_str()).unwrap_or("").trim();
            let content = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let ws = workspace.lock().unwrap().clone();
            let cmd = json!({ "tool": "write_file", "path": rel, "content": content }).to_string();
            let res = ws.execute_tool_json(&cmd);
            let payload = json!({ "ok": res.ok, "path": res.changed_path, "summary": res.summary, "error": if res.ok { Value::Null } else { json!(res.output) } }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/fs/mkdir") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let rel = v.get("path").and_then(|x| x.as_str()).unwrap_or("").trim();
            let ws = workspace.lock().unwrap().clone();
            let resp = if rel.is_empty() {
                json!({ "ok": false, "error": "Пустой путь" })
            } else {
                match ws.resolve_safe_path(rel) {
                    Ok(p) => match fs::create_dir_all(&p) {
                        Ok(()) => json!({ "ok": true, "path": ws.rel_string(&p) }),
                        Err(e) => json!({ "ok": false, "error": format!("Не удалось создать папку: {e}") }),
                    },
                    Err(e) => json!({ "ok": false, "error": e }),
                }
            };
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", resp.to_string().as_bytes());
        }
        ("POST", "/api/fs/delete") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let rel = v.get("path").and_then(|x| x.as_str()).unwrap_or("").trim();
            let ws = workspace.lock().unwrap().clone();
            let cmd = json!({ "tool": "delete_file", "path": rel }).to_string();
            let res = ws.execute_tool_json(&cmd);
            let payload = json!({ "ok": res.ok, "summary": res.summary, "output": res.output }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/fs/search") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let query = v.get("query").and_then(|x| x.as_str()).unwrap_or("").trim();
            let ws = workspace.lock().unwrap().clone();
            let cmd = json!({ "tool": "search_files", "query": query, "path": "." }).to_string();
            let res = ws.execute_tool_json(&cmd);
            let mut hits = Vec::new();
            if res.ok && !res.output.starts_with("Совпадений для") {
                for line in res.output.lines() {
                    let mut p = line.splitn(3, ':');
                    if let (Some(file), Some(lno), Some(txt)) = (p.next(), p.next(), p.next()) {
                        if let Ok(n) = lno.trim().parse::<usize>() {
                            hits.push(json!({ "file": file.trim(), "line": n, "text": txt.trim() }));
                        }
                    }
                }
            }
            let payload = json!({ "ok": res.ok, "hits": hits }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/terminal/run") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let cmd = v.get("cmd").or_else(|| v.get("command")).and_then(|x| x.as_str()).unwrap_or("");
            let timeout = v.get("timeout_sec").and_then(|x| x.as_u64()).unwrap_or(45);
            let ws = workspace.lock().unwrap().clone();
            let res = ws.run_shell_command(cmd, timeout);
            let payload = serde_json::to_string(&res).unwrap_or_else(|_| "{}".into());
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/agent/stop") => {
            agent_abort.store(true, Ordering::SeqCst);
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", b"{\"ok\":true}");
        }
        // ==================== LivingMind, Brain, Context & 3D Lab ====================
        ("GET", "/api/status") => {
            let payload = status_payload(&mind, model_params).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("GET", "/api/history") => {
            let payload = mind.history_json().to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("GET", "/api/brain") => {
            let payload = mind.brain_telemetry_json().to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("GET", "/api/context") => {
            let payload = mind.context_telemetry_json().to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("GET", "/api/lab") => {
            let payload = mind.lab_frame_json().to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("GET", "/api/lab-stream") => {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
            if !begin_sse_response(&mut stream) {
                return;
            }
            while !mind.shutdown.load(Ordering::Relaxed) {
                let frame = mind.lab_frame_json();
                if !write_sse_event(&mut stream, "lab", &frame) {
                    break;
                }
                thread::sleep(Duration::from_millis(55));
            }
        }
        ("POST", "/api/lab/cmd") => {
            let raw = String::from_utf8_lossy(&body).to_string();
            let reps = mind.apply_lab_commands(&[raw]);
            let payload = json!({ "ok": !reps.is_empty(), "reports": reps, "lab": mind.lab_frame_json() }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/sense") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let present = v.get("present").and_then(|x| x.as_bool()).unwrap_or(true);
            let typing = v.get("typing").and_then(|x| x.as_bool()).unwrap_or(false);
            let cps = v.get("cps").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
            let backspaces = v.get("backspaces").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
            mind.on_tactile_sense(present, typing, cps, backspaces);
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", b"{\"ok\":true}");
        }
        ("GET", "/api/vitals-stream") => {
            let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
            if !begin_sse_response(&mut stream) {
                return;
            }
            while !mind.shutdown.load(Ordering::Relaxed) {
                let st = status_payload(&mind, model_params);
                if !write_sse_event(&mut stream, "vitals", &st) {
                    break;
                }
                for _ in 0..5 {
                    if mind.shutdown.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(200));
                }
            }
        }
        ("POST", "/api/clear") => {
            mind.clear_active_chat();
            let payload = json!({ "ok": true, "status": status_payload(&mind, model_params) }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/sleep") => {
            let t0 = Instant::now();
            if let Ok(mut st) = mind.state.lock() {
                st.somatic.apply_sleep_recovery();
            }
            mind.save_state();
            let reply = {
                let mut orch = orch_arc.lock().unwrap();
                match orch.run_sleep_eval_cycle(42, 0, None) {
                    Ok(l) => format!("Сон и консолидация завершены: {}", l.decision.reason),
                    Err(e) => format!("Отдых завершён ({e})."),
                }
            };
            let payload = json!({
                "reply": reply,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                "status": status_payload(&mind, model_params),
            })
            .to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/bond") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("").trim();
            let mem = v.get("memory").and_then(|x| x.as_str()).map(str::trim).filter(|s| !s.is_empty());
            let reply = if name.is_empty() {
                "Укажи имя для привязанности.".to_string()
            } else {
                mind.state.lock().unwrap().somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                mind.save_state();
                format!("Привязанность запомнена: '{name}'.")
            };
            let payload = json!({ "reply": reply, "status": status_payload(&mind, model_params) }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
        }
        ("POST", "/api/chat") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let raw_msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            let req_mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("chat");
            if raw_msg.is_empty() {
                let payload = json!({ "reply": "", "status": status_payload(&mind, model_params) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                return;
            }
            if raw_msg == "/sleep" {
                mind.state.lock().unwrap().somatic.apply_sleep_recovery();
                mind.save_state();
                let payload = json!({ "reply": "Отдохнул и восстановил силы.", "status": status_payload(&mind, model_params) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                return;
            }
            if let Some(rest) = raw_msg.strip_prefix("/bond ") {
                let mut p = rest.trim().splitn(2, ' ');
                let name = p.next().unwrap_or("").trim();
                let mem = p.next().map(str::trim).filter(|s| !s.is_empty());
                if !name.is_empty() {
                    mind.state.lock().unwrap().somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                    mind.save_state();
                }
                let payload = json!({ "reply": format!("Запомнил привязанность: {name}."), "status": status_payload(&mind, model_params) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                return;
            }

            let tid = turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
            let resp_val = execute_non_streaming_chat(&orch_arc, &mind, &workspace, &agent_abort, tid, model_params, raw_msg, eff_mode, text);
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", resp_val.to_string().as_bytes());
        }
        ("POST", "/api/chat-stream") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let raw_msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
            let req_mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("chat");
            if !begin_sse_response(&mut stream) {
                return;
            }
            if raw_msg.is_empty() {
                let _ = write_sse_event(&mut stream, "done", &json!({ "reply": "", "status": status_payload(&mind, model_params) }));
                return;
            }
            if raw_msg == "/sleep" {
                mind.state.lock().unwrap().somatic.apply_sleep_recovery();
                mind.save_state();
                let _ = write_sse_event(&mut stream, "done", &json!({ "reply": "Отдохнул и восстановил силы.", "status": status_payload(&mind, model_params) }));
                return;
            }
            if let Some(rest) = raw_msg.strip_prefix("/bond ") {
                let mut p = rest.trim().splitn(2, ' ');
                let name = p.next().unwrap_or("").trim();
                let mem = p.next().map(str::trim).filter(|s| !s.is_empty());
                if !name.is_empty() {
                    mind.state.lock().unwrap().somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                    mind.save_state();
                }
                let _ = write_sse_event(&mut stream, "done", &json!({ "reply": format!("Запомнил привязанность: {name}."), "status": status_payload(&mind, model_params) }));
                return;
            }

            let tid = turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
            let t0 = Instant::now();

            mind.sense_user_input(&raw_msg);
            if mind.qwen.is_some() && eff_mode == "agent" {
                agent_abort.store(false, Ordering::SeqCst);
                let _wait_guard = UserWaitingGuard::acquire(&mind);
                let ws_snap = workspace.lock().unwrap().clone();
                let _llm_lock = mind.llm_gate.lock().unwrap();
                let (ctx_snap, ssd_recall, persisted_fp) = mind.prepare_turn_context(&text);
                let som_snap = mind.state.lock().unwrap().somatic.clone();
                let qb = mind.qwen.as_ref().unwrap();
                let felt = mind.felt_body_string();
                let mut live_lab_reports: Vec<String> = Vec::new();
                let last_cmd_cell = std::cell::RefCell::new(String::new());
                let res = {
                    let stream_cell = std::cell::RefCell::new(&mut stream);
                    qb.run_agent_ide_turn_stream(
                        &text, &ws_snap, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                        Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp, &agent_abort,
                        |delta| { let _ = write_sse_event(&mut stream_cell.borrow_mut(), "delta", &json!({ "t": delta })); },
                        |lab_blk| {
                            let reps = mind.apply_lab_commands(&[lab_blk.to_string()]);
                            if !reps.is_empty() {
                                live_lab_reports.extend(reps.clone());
                                let _ = write_sse_event(&mut stream_cell.borrow_mut(), "lab_updated", &json!({ "reports": reps }));
                            }
                        },
                        |step, tname, raw_json| {
                            if tname == "run_command" {
                                if let Ok(jv) = serde_json::from_str::<Value>(raw_json) {
                                    let c = jv["cmd"].as_str().or_else(|| jv["command"].as_str()).unwrap_or("").to_string();
                                    *last_cmd_cell.borrow_mut() = c;
                                }
                            }
                            let _ = write_sse_event(&mut stream_cell.borrow_mut(), "tool_start", &json!({ "step": step, "tool": tname, "raw": raw_json }));
                        },
                        |step, tr| {
                            let mut s = stream_cell.borrow_mut();
                            let _ = write_sse_event(&mut s, "tool_done", &json!({
                                "step": step, "tool": tr.tool, "ok": tr.ok, "summary": tr.summary,
                                "output": tr.output, "elapsed_ms": tr.elapsed_ms, "changed_path": tr.changed_path, "exit_code": tr.exit_code,
                            }));
                            if tr.fs_changed {
                                let _ = write_sse_event(&mut s, "fs_changed", &json!({ "tool": tr.tool, "path": tr.changed_path }));
                            }
                            if tr.tool == "run_command" {
                                let cmd_str = last_cmd_cell.borrow().clone();
                                let _ = write_sse_event(&mut s, "terminal", &json!({ "cmd": cmd_str, "output": tr.output, "exit_code": tr.exit_code, "elapsed_ms": tr.elapsed_ms }));
                            }
                        },
                    )
                };
                match res {
                    Ok((out, total_tools, eureka)) => {
                        let tail_reports = mind.apply_lab_commands(&out.lab_commands);
                        live_lab_reports.extend(tail_reports);
                        if eureka { if let Ok(mut st) = mind.state.lock() { let _ = st.somatic.apply_eureka(0.65); } }
                        mind.commit_lived_turn(&raw_msg, &out, eureka);
                        let _ = write_sse_event(&mut stream, "done", &json!({
                            "reply": out.reply, "used_memory": out.used_memory, "tools_run": total_tools,
                            "lab_updated": !live_lab_reports.is_empty(), "lab_reports": live_lab_reports,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0, "status": status_payload(&mind, model_params),
                        }));
                    }
                    Err(e) => {
                        let _ = write_sse_event(&mut stream, "done", &json!({ "reply": format!("Ошибка Qwen4 IDE: {e}"), "status": status_payload(&mind, model_params) }));
                    }
                }
            } else if mind.qwen.is_some() && (eff_mode == "chat" || eff_mode == "dream") {
                let _wait_guard = UserWaitingGuard::acquire(&mind);
                let _llm_lock = mind.llm_gate.lock().unwrap();
                let prompt = text.clone();
                let (ctx_snap, ssd_recall, persisted_fp) = mind.prepare_turn_context(&prompt);
                let som_snap = mind.state.lock().unwrap().somatic.clone();
                let qb = mind.qwen.as_ref().unwrap();
                let felt = mind.felt_body_string();
                let mut live_lab_reports: Vec<String> = Vec::new();
                let res = {
                    let stream_cell = std::cell::RefCell::new(&mut stream);
                    if eff_mode == "dream" {
                        qb.generate_scientific_invention_stream_with_ssd_context(
                            &prompt, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                            Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp,
                            |note| { if let Ok(mut st) = mind.state.lock() { st.somatic.current_thought = note.to_string(); st.somatic.current_thought_source = "диалог".to_string(); } },
                            |delta| { let _ = write_sse_event(&mut stream_cell.borrow_mut(), "delta", &json!({ "t": delta })); },
                            |lab_blk| {
                                let reps = mind.apply_lab_commands(&[lab_blk.to_string()]);
                                if !reps.is_empty() { live_lab_reports.extend(reps.clone()); let _ = write_sse_event(&mut stream_cell.borrow_mut(), "lab_updated", &json!({ "reports": reps })); }
                            },
                        )
                    } else {
                        qb.generate_lived_turn_stream_with_ssd_context(
                            &prompt, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                            Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp,
                            |delta| { let _ = write_sse_event(&mut stream_cell.borrow_mut(), "delta", &json!({ "t": delta })); },
                            |lab_blk| {
                                let reps = mind.apply_lab_commands(&[lab_blk.to_string()]);
                                if !reps.is_empty() { live_lab_reports.extend(reps.clone()); let _ = write_sse_event(&mut stream_cell.borrow_mut(), "lab_updated", &json!({ "reports": reps })); }
                            },
                        )
                    }
                };
                match res {
                    Ok(out) => {
                        let tail_reports = mind.apply_lab_commands(&out.lab_commands);
                        live_lab_reports.extend(tail_reports);
                        mind.commit_lived_turn(&raw_msg, &out, eff_mode == "dream");
                        let _ = write_sse_event(&mut stream, "done", &json!({
                            "reply": out.reply, "used_memory": out.used_memory,
                            "lab_updated": !live_lab_reports.is_empty(), "lab_reports": live_lab_reports,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0, "status": status_payload(&mind, model_params),
                        }));
                    }
                    Err(e) => { let _ = write_sse_event(&mut stream, "done", &json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_payload(&mind, model_params) })); }
                }
            } else {
                let resp_val = execute_non_streaming_chat(&orch_arc, &mind, &workspace, &agent_abort, tid, model_params, raw_msg, eff_mode, text);
                let _ = write_sse_event(&mut stream, "done", &resp_val);
            }
        }
        ("POST", "/api/shutdown") => {
            agent_abort.store(true, Ordering::SeqCst);
            let payload = json!({ "ok": true, "message": "shutting down" }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
            mind.request_shutdown();
            println!("[DualWeight Antigravity IDE] Clean shutdown requested via UI. State saved, exiting.");
        }
        _ => {
            write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Not Found");
        }
    }
}

/// Bind and serve DualWeight Antigravity Studio IDE on `127.0.0.1:<port>`.
pub fn run_web_server(orch: AgentOrchestrator, port: u16, qwen: Option<QwenBridge>) -> Result<(), String> {
    set_compute_mode(ComputeMode::Cpu);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    if qwen.is_some() {
        println!("[DualWeight Antigravity Studio] Running on http://{addr} (Full IDE Tools + 64K SSD KV + LivingMind + 3D Lab)");
    } else {
        println!("[DualWeight Antigravity Studio] Running on http://{addr} (CPU-only, 0 MB GPU VRAM)");
    }
    println!("[DualWeight Antigravity Studio] Press Ctrl+C or click 'Выключить' to stop cleanly.");
    serve_on_listener_with_qwen(listener, orch, qwen)
}

/// Serve HTTP requests on an already-bound `TcpListener` until `POST /api/shutdown` (native DualWeight).
pub fn serve_on_listener(listener: TcpListener, orch: AgentOrchestrator) -> Result<(), String> {
    serve_on_listener_with_qwen(listener, orch, None)
}

/// Serve concurrent HTTP + Antigravity IDE + real-time 1 Hz SSE vitals + silent autonomous background thinking.
pub fn serve_on_listener_with_qwen(
    listener: TcpListener,
    orch: AgentOrchestrator,
    qwen: Option<QwenBridge>,
) -> Result<(), String> {
    let engine_name = if qwen.is_some() { "DualWeight × Qwen4" } else { "DualWeight" };
    let model_params = orch.model.trainable_param_count();
    let brain = Arc::clone(&orch.brain);
    let state_dir = orch.checkpoints.checkpoint_dir.parent().unwrap_or(&orch.checkpoints.checkpoint_dir).to_path_buf();
    let qwen_arc = qwen.map(Arc::new);
    let mind = LivingMind::open(&state_dir, brain, qwen_arc, engine_name);
    let bg_handles = mind.spawn_living_loops();
    let orch_arc = Arc::new(Mutex::new(orch));
    let turn_counter = Arc::new(AtomicU64::new(0));
    let ws_init = AgentWorkspace::open_or_create(&AgentWorkspace::default_workspace_dir())
        .unwrap_or_else(|_| AgentWorkspace { root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")) });
    let workspace = Arc::new(Mutex::new(ws_init));
    let agent_abort = Arc::new(AtomicBool::new(false));

    listener.set_nonblocking(true).map_err(|e| format!("Failed to set nonblocking listener: {e}"))?;
    while !mind.shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let o = Arc::clone(&orch_arc);
                let m = Arc::clone(&mind);
                let w = Arc::clone(&workspace);
                let ab = Arc::clone(&agent_abort);
                let tc = Arc::clone(&turn_counter);
                thread::spawn(move || handle_connection(stream, o, m, w, ab, tc, model_params));
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => { thread::sleep(Duration::from_millis(35)); }
            Err(_) => { thread::sleep(Duration::from_millis(50)); }
        }
    }
    agent_abort.store(true, Ordering::SeqCst);
    mind.request_shutdown();
    for h in bg_handles { let _ = h.join(); }
    Ok(())
}