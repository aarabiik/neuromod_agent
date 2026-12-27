//! Minimalist 100% Pure-Rust Concurrent Localhost ChatGPT-style Web Server (zero extra crates).
//! - Real-time 1 Hz autonomic physiology (`GET /api/vitals-stream` SSE) + silent background inner thoughts (`LivingMind`).
//! - Live token streaming (`POST /api/chat-stream` SSE) with `<внутри>...</внутри>` inner experience + `logprobs`.
//! - Persistent lived memory & dialogue log (`GET /api/history` + `living_state.json`).
//! - Strictly bound to `127.0.0.1`, started on-demand only, cleanly stops child `llama-server.exe` on `POST /api/shutdown`.

use crate::living_mind::LivingMind;
use crate::loop_engine::{AgentOrchestrator, ImaginationEngine};
use crate::nn::{set_compute_mode, ComputeMode};
use crate::qwen_bridge::QwenBridge;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const CHAT_HTML: &str = include_str!("ui/chat.html");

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
                content_len = v.trim().parse().unwrap_or(0).min(1_048_576);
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

fn classify_chat_mode(raw_msg: &str, req_mode: &str) -> (&'static str, String) {
    let lc_msg = raw_msg.to_lowercase().replace('ё', "е");
    let looks_like_io_spec = raw_msg.contains("->") && raw_msg.contains(',');
    let looks_like_py_task = lc_msg.contains("напиши на python")
        || lc_msg.contains("напиши на питоне")
        || lc_msg.contains("код на python")
        || lc_msg.contains("функцию на python")
        || lc_msg.contains("на python функцию")
        || lc_msg.contains("на python расч");

    if let Some(rest) = raw_msg.strip_prefix("/py ") {
        ("py", rest.trim().to_string())
    } else if raw_msg.starts_with("/invent-py") || raw_msg.starts_with("/invent_py") || looks_like_io_spec {
        ("invent", raw_msg.to_string())
    } else if raw_msg.starts_with("/dream ") || (req_mode == "chat" && (ImaginationEngine::is_creative_request(raw_msg) || crate::qwen_bridge::is_invention_request(raw_msg))) {
        ("dream", raw_msg.to_string())
    } else if req_mode == "chat" && looks_like_py_task {
        ("py", raw_msg.to_string())
    } else if req_mode == "py" {
        ("py", raw_msg.to_string())
    } else if req_mode == "invent" {
        ("invent", raw_msg.to_string())
    } else if req_mode == "dream" {
        ("dream", raw_msg.to_string())
    } else {
        ("chat", raw_msg.to_string())
    }
}

fn execute_non_streaming_chat(
    orch_arc: &Arc<Mutex<AgentOrchestrator>>,
    mind: &Arc<LivingMind>,
    turn_idx: u64,
    model_params: usize,
    raw_msg: String,
    eff_mode: &str,
    text: String,
) -> Value {
    let t0 = Instant::now();
    let _wait_guard = UserWaitingGuard::acquire(mind);

    match eff_mode {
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
    turn_counter: Arc<AtomicU64>,
    model_params: usize,
) {
    let Some((method, path, body)) = read_http_request(&mut stream) else { return };

    match (method.as_str(), path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", CHAT_HTML.as_bytes());
        }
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
                let payload = json!({ "reply": "Отдохнула и восстановила силы.", "status": status_payload(&mind, model_params) }).to_string();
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
                let payload = json!({ "reply": format!("Запомнила привязанность: {name}."), "status": status_payload(&mind, model_params) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                return;
            }

            let tid = turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
            let resp_val = execute_non_streaming_chat(&orch_arc, &mind, tid, model_params, raw_msg, eff_mode, text);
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
                let _ = write_sse_event(&mut stream, "done", &json!({ "reply": "Отдохнула и восстановила силы.", "status": status_payload(&mind, model_params) }));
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
                let _ = write_sse_event(&mut stream, "done", &json!({ "reply": format!("Запомнила привязанность: {name}."), "status": status_payload(&mind, model_params) }));
                return;
            }

            let tid = turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
            let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
            let t0 = Instant::now();

            mind.sense_user_input(&raw_msg);
            if mind.qwen.is_some() && (eff_mode == "chat" || eff_mode == "dream") {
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
                            |note| {
                                if let Ok(mut st) = mind.state.lock() {
                                    st.somatic.current_thought = note.to_string();
                                    st.somatic.current_thought_source = "диалог".to_string();
                                }
                            },
                            |delta| {
                                let _ = write_sse_event(&mut stream_cell.borrow_mut(), "delta", &json!({ "t": delta }));
                            },
                            |lab_blk| {
                                let reps = mind.apply_lab_commands(&[lab_blk.to_string()]);
                                if !reps.is_empty() {
                                    live_lab_reports.extend(reps.clone());
                                    let _ = write_sse_event(&mut stream_cell.borrow_mut(), "lab_updated", &json!({ "reports": reps }));
                                }
                            },
                        )
                    } else {
                        qb.generate_lived_turn_stream_with_ssd_context(
                            &prompt, &ctx_snap.rolling_digest, &ctx_snap.hot_pairs, &som_snap, &mind.brain,
                            Some(&felt), ssd_recall.as_deref(), ctx_snap.prefix_fingerprint, persisted_fp,
                            |delta| {
                                let _ = write_sse_event(&mut stream_cell.borrow_mut(), "delta", &json!({ "t": delta }));
                            },
                            |lab_blk| {
                                let reps = mind.apply_lab_commands(&[lab_blk.to_string()]);
                                if !reps.is_empty() {
                                    live_lab_reports.extend(reps.clone());
                                    let _ = write_sse_event(&mut stream_cell.borrow_mut(), "lab_updated", &json!({ "reports": reps }));
                                }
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
                            "reply": out.reply,
                            "used_memory": out.used_memory,
                            "lab_updated": !live_lab_reports.is_empty(),
                            "lab_reports": live_lab_reports,
                            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                            "status": status_payload(&mind, model_params),
                        }));
                    }
                    Err(e) => {
                        let _ = write_sse_event(&mut stream, "done", &json!({
                            "reply": format!("Ошибка Qwen4: {e}"),
                            "status": status_payload(&mind, model_params),
                        }));
                    }
                }
            } else {
                let resp_val = execute_non_streaming_chat(&orch_arc, &mind, tid, model_params, raw_msg, eff_mode, text);
                let _ = write_sse_event(&mut stream, "done", &resp_val);
            }
        }
        ("POST", "/api/shutdown") => {
            let payload = json!({ "ok": true, "message": "shutting down" }).to_string();
            write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
            mind.request_shutdown();
            println!("[DualWeight UI] Clean shutdown requested via UI. State saved, exiting.");
        }
        _ => {
            write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Not Found");
        }
    }
}

/// Bind and serve the minimalist living ChatGPT-style UI on `127.0.0.1:<port>`.
pub fn run_web_server(orch: AgentOrchestrator, port: u16, qwen: Option<QwenBridge>) -> Result<(), String> {
    set_compute_mode(ComputeMode::Cpu);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    if qwen.is_some() {
        println!("[DualWeight x Qwen4 LivingMind] Running on http://{addr} (1Hz Autonomic Body + Background Mind + Qwen4 Vulkan+SSD)");
    } else {
        println!("[DualWeight UI] Running on http://{addr} (CPU-only, 0 MB GPU VRAM)");
    }
    println!("[DualWeight UI] Press Ctrl+C or click 'Выключить' in the sidebar to stop cleanly.");
    serve_on_listener_with_qwen(listener, orch, qwen)
}

/// Serve HTTP requests on an already-bound `TcpListener` until `POST /api/shutdown` (native DualWeight).
pub fn serve_on_listener(listener: TcpListener, orch: AgentOrchestrator) -> Result<(), String> {
    serve_on_listener_with_qwen(listener, orch, None)
}

/// Serve concurrent HTTP + real-time 1 Hz SSE vitals + silent autonomous background thinking.
pub fn serve_on_listener_with_qwen(
    listener: TcpListener,
    orch: AgentOrchestrator,
    qwen: Option<QwenBridge>,
) -> Result<(), String> {
    let engine_name = if qwen.is_some() { "DualWeight × Qwen4" } else { "DualWeight" };
    let model_params = orch.model.trainable_param_count();
    let brain = Arc::clone(&orch.brain);
    let state_dir = orch
        .checkpoints
        .checkpoint_dir
        .parent()
        .unwrap_or(&orch.checkpoints.checkpoint_dir)
        .to_path_buf();
    let qwen_arc = qwen.map(Arc::new);
    let mind = LivingMind::open(&state_dir, brain, qwen_arc, engine_name);
    let bg_handles = mind.spawn_living_loops();
    let orch_arc = Arc::new(Mutex::new(orch));
    let turn_counter = Arc::new(AtomicU64::new(0));

    listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to set nonblocking listener: {e}"))?;

    while !mind.shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let o = Arc::clone(&orch_arc);
                let m = Arc::clone(&mind);
                let tc = Arc::clone(&turn_counter);
                thread::spawn(move || handle_connection(stream, o, m, tc, model_params));
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(35));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(50));
            }
        }
    }

    mind.request_shutdown();
    for h in bg_handles {
        let _ = h.join();
    }
    Ok(())
}