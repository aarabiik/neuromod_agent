//! Minimalist 100% Pure-Rust Localhost ChatGPT-style Web Server (zero extra crates).
//! Strictly bound to `127.0.0.1`, started on-demand only, and cleanly stops on `POST /api/shutdown` or Ctrl+C.
//! Supports real-time SSE token streaming (`POST /api/chat-stream`) and classic JSON (`POST /api/chat`).

use crate::loop_engine::{AgentOrchestrator, ImaginationEngine};
use crate::nn::{set_compute_mode, ComputeMode};
use crate::qwen_bridge::QwenBridge;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

const CHAT_HTML: &str = include_str!("ui/chat.html");

fn status_json(orch: &AgentOrchestrator, engine_name: &str) -> Value {
    let (kb_docs, kb_synapses) = orch.brain.lock().map(|b| b.stats()).unwrap_or((0, 0));
    let mem_stats = orch.memory.count_stats();
    json!({
        "engine": engine_name,
        "params": orch.model.trainable_param_count(),
        "d_model": orch.model.config.d_model,
        "n_layers": orch.model.config.n_layers,
        "vocab": orch.model.config.vocab_size,
        "kb_docs": kb_docs,
        "kb_synapses": kb_synapses,
        "episodes": mem_stats.total,
        "somatic": {
            "emotion": orch.somatic.dominant.as_ru(),
            "heart_rate": orch.somatic.symptoms.heart_rate_bpm,
            "fog": orch.somatic.symptoms.cognitive_fog,
            "freeze": orch.somatic.symptoms.motor_freeze,
            "tears": orch.somatic.symptoms.tears_release,
            "cortisol": orch.somatic.chem.cortisol,
            "dopamine": orch.somatic.chem.dopamine,
        }
    })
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

fn begin_sse_response(stream: &mut TcpStream) {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-store\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.flush();
}

fn write_sse_event(stream: &mut TcpStream, event: &str, data: &Value) {
    let chunk = format!("event: {event}\ndata: {}\n\n", data);
    let _ = stream.write_all(chunk.as_bytes());
    let _ = stream.flush();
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
    } else if raw_msg.starts_with("/dream ") || (req_mode == "chat" && ImaginationEngine::is_creative_request(raw_msg)) {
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

fn build_qwen_dream_prompt(orch: &AgentOrchestrator, text: &str, turn_idx: u64) -> String {
    let emo = orch.somatic.dominant.as_ru().to_string();
    let concepts = orch
        .brain
        .lock()
        .map(|b| b.divergent_associations(text, &emo, 9001 + turn_idx * 37, 2))
        .unwrap_or_default();
    if concepts.len() >= 2 {
        format!(
            "{text}\n(При желании можешь вдохновиться нестандартной связкой из памяти: {} + {}, но главное — дай глубокую, физически осмысленную и оригинальную идею.)",
            concepts[0], concepts[1]
        )
    } else {
        text.to_string()
    }
}

/// Bind and serve the minimalist ChatGPT-style UI on `127.0.0.1:<port>`.
pub fn run_web_server(orch: AgentOrchestrator, port: u16, qwen: Option<QwenBridge>) -> Result<(), String> {
    set_compute_mode(ComputeMode::Cpu);
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("Failed to bind {addr}: {e}"))?;
    if qwen.is_some() {
        println!("[DualWeight x Qwen4 UI] Running on http://{addr} (Qwen4-35B-A3B Vulkan+SSD + Rust SomaticAffectCore)");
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

#[allow(clippy::too_many_arguments)]
fn execute_non_streaming_chat(
    orch: &mut AgentOrchestrator,
    qwen: &Option<QwenBridge>,
    history: &mut Vec<(String, String)>,
    turn_idx: u64,
    engine_name: &str,
    raw_msg: String,
    eff_mode: &str,
    text: String,
) -> Value {
    let t0 = Instant::now();
    match eff_mode {
        "py" if qwen.is_some() => match qwen.as_ref().unwrap().chat_verified_python(&text, history, &mut orch.somatic, &orch.brain, 3) {
            Ok((reply, vr, attempts)) => {
                orch.endocrine.state = orch.somatic.to_emotion_6d();
                let mut out = reply;
                if !vr.ok && !vr.stderr.is_empty() {
                    let err_line = vr.stderr.lines().last().unwrap_or(&vr.stderr);
                    out.push_str(&format!("\n\nОшибка Python 3.12: `{err_line}`"));
                }
                history.push((raw_msg, out.clone()));
                if history.len() > 8 { history.drain(..history.len() - 8); }
                json!({
                    "reply": out,
                    "tag": format!("py • попыток: {attempts}"),
                    "verified": vr.ok,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_json(orch, engine_name) }),
        },
        "py" => match orch.generate_verified_python(&text, 3, 15000 + turn_idx * 41) {
            Ok((reply, _code, vr, attempts)) => {
                let mut out = reply;
                if !vr.ok && !vr.stderr.is_empty() {
                    let err_line = vr.stderr.lines().last().unwrap_or(&vr.stderr);
                    out.push_str(&format!("\n\nОшибка Python 3.12: `{err_line}`"));
                }
                history.push((raw_msg, out.clone()));
                if history.len() > 6 { history.drain(..history.len() - 6); }
                json!({
                    "reply": out,
                    "tag": format!("py • попыток: {attempts}"),
                    "verified": vr.ok,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({ "reply": format!("Ошибка: {e}"), "tag": "error", "status": status_json(orch, engine_name) }),
        },
        "invent" => match orch.run_python_invention(&text, 12000 + turn_idx * 53) {
            Ok(rep) => {
                let mut out = format!("```python\n{}\n```", rep.python_code);
                if !rep.extrapolations.is_empty() {
                    let ex = rep.extrapolations.iter().map(|(c, r)| format!("`{c}` -> `{r}`")).collect::<Vec<_>>().join(" • ");
                    out.push_str(&format!("\n\nПроверка на новых входах: {ex}"));
                }
                json!({
                    "reply": out,
                    "tag": "invent-py",
                    "verified": rep.solved && rep.verified_by_python,
                    "extra_badge": format!("поколений: {}, программ: {}", rep.generations, rep.candidates_evaluated),
                    "elapsed_ms": rep.elapsed_ms,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({
                "reply": format!("Укажи примеры вида `1->1, 2->5, 3->14, 4->30`.\nДеталь: {e}"),
                "tag": "invent-py",
                "verified": false,
                "status": status_json(orch, engine_name),
            }),
        },
        "dream" if qwen.is_some() => {
            let hint = build_qwen_dream_prompt(orch, &text, turn_idx);
            match qwen.as_ref().unwrap().chat_turn(&hint, history, &mut orch.somatic, &orch.brain) {
                Ok((reply, used_mem)) => {
                    let _ = orch.somatic.apply_eureka(0.65);
                    orch.endocrine.state = orch.somatic.to_emotion_6d();
                    history.push((raw_msg, reply.clone()));
                    if history.len() > 8 { history.drain(..history.len() - 8); }
                    json!({
                        "reply": reply,
                        "used_memory": used_mem,
                        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                        "status": status_json(orch, engine_name),
                    })
                }
                Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_json(orch, engine_name) }),
            }
        }
        "dream" => match orch.run_invention(&text, 9001 + turn_idx * 37) {
            Ok(inv) => {
                history.push((raw_msg, inv.text.clone()));
                if history.len() > 6 { history.drain(..history.len() - 6); }
                json!({
                    "reply": inv.text,
                    "tag": format!("идея • {}", inv.emotion),
                    "extra_badge": format!("{} + {} • новизна {:.0}%", inv.concepts.0, inv.concepts.1, inv.novelty * 100.0),
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({ "reply": format!("Ошибка воображения: {e}"), "tag": "error", "status": status_json(orch, engine_name) }),
        },
        _ if qwen.is_some() => match qwen.as_ref().unwrap().chat_turn(&text, history, &mut orch.somatic, &orch.brain) {
            Ok((reply, used_mem)) => {
                orch.endocrine.state = orch.somatic.to_emotion_6d();
                history.push((raw_msg, reply.clone()));
                if history.len() > 8 { history.drain(..history.len() - 8); }
                json!({
                    "reply": reply,
                    "used_memory": used_mem,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({ "reply": format!("Ошибка Qwen4: {e}"), "status": status_json(orch, engine_name) }),
        },
        _ => match orch.run_chat_turn_streaming(&text, history, 777 + turn_idx * 17, |_| {}) {
            Ok((reply, used_mem, _should_sleep)) => {
                history.push((raw_msg, reply.clone()));
                if history.len() > 6 { history.drain(..history.len() - 6); }
                json!({
                    "reply": reply,
                    "tag": if used_mem { "ai+mem" } else { "ai" },
                    "used_memory": used_mem,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(orch, engine_name),
                })
            }
            Err(e) => json!({ "reply": format!("Ошибка генерации: {e}"), "tag": "error", "status": status_json(orch, engine_name) }),
        },
    }
}

/// Serve HTTP requests using optional Qwen4Bridge governed by Rust SomaticAffectCore + RustBrain.
pub fn serve_on_listener_with_qwen(listener: TcpListener, mut orch: AgentOrchestrator, mut qwen: Option<QwenBridge>) -> Result<(), String> {
    let engine_name = if qwen.is_some() { "DualWeight × Qwen4" } else { "DualWeight" };
    let mut history: Vec<(String, String)> = Vec::new();
    let mut turn_idx = 0u64;

    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        let Some((method, path, body)) = read_http_request(&mut stream) else { continue };

        match (method.as_str(), path.as_str()) {
            ("GET", "/") | ("GET", "/index.html") => {
                write_http_response(&mut stream, "200 OK", "text/html; charset=utf-8", CHAT_HTML.as_bytes());
            }
            ("GET", "/api/status") => {
                let payload = status_json(&orch, engine_name).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
            }
            ("POST", "/api/clear") => {
                history.clear();
                let payload = json!({ "ok": true, "status": status_json(&orch, engine_name) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
            }
            ("POST", "/api/sleep") => {
                let t0 = Instant::now();
                let reply = match orch.run_sleep_eval_cycle(42, 0, None) {
                    Ok(l) => format!("Сон и консолидация завершены: {}\n{}", l.decision.reason, orch.somatic.status_line()),
                    Err(e) => format!("Ошибка сна: {e}"),
                };
                let payload = json!({
                    "reply": reply,
                    "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                    "status": status_json(&orch, engine_name),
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
                    orch.somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                    format!("Привязанность сформирована: '{name}' (связь=100%).")
                };
                let payload = json!({ "reply": reply, "status": status_json(&orch, engine_name) }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
            }
            ("POST", "/api/chat") => {
                let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let raw_msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                let req_mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("chat");
                if raw_msg.is_empty() {
                    let payload = json!({ "reply": "", "status": status_json(&orch, engine_name) }).to_string();
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                    continue;
                }
                if raw_msg == "/sleep" {
                    let reply = match orch.run_sleep_eval_cycle(42, 0, None) {
                        Ok(l) => format!("Отдохнул и закрепил память ({}).", l.decision.reason),
                        Err(e) => format!("Ошибка сна: {e}"),
                    };
                    let payload = json!({ "reply": reply, "status": status_json(&orch, engine_name) }).to_string();
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                    continue;
                }
                if let Some(rest) = raw_msg.strip_prefix("/bond ") {
                    let mut p = rest.trim().splitn(2, ' ');
                    let name = p.next().unwrap_or("").trim();
                    let mem = p.next().map(str::trim).filter(|s| !s.is_empty());
                    if !name.is_empty() {
                        orch.somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                    }
                    let payload = json!({ "reply": format!("Запомнил привязанность: {name}."), "status": status_json(&orch, engine_name) }).to_string();
                    write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                    continue;
                }

                turn_idx += 1;
                let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
                let resp_val = execute_non_streaming_chat(&mut orch, &qwen, &mut history, turn_idx, engine_name, raw_msg, eff_mode, text);
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", resp_val.to_string().as_bytes());
            }
            ("POST", "/api/chat-stream") => {
                let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let raw_msg = v.get("message").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                let req_mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("chat");
                begin_sse_response(&mut stream);

                if raw_msg.is_empty() {
                    write_sse_event(&mut stream, "done", &json!({ "reply": "", "status": status_json(&orch, engine_name) }));
                    continue;
                }
                if raw_msg == "/sleep" {
                    let reply = match orch.run_sleep_eval_cycle(42, 0, None) {
                        Ok(l) => format!("Отдохнул и закрепил память ({}).", l.decision.reason),
                        Err(e) => format!("Ошибка сна: {e}"),
                    };
                    write_sse_event(&mut stream, "done", &json!({ "reply": reply, "status": status_json(&orch, engine_name) }));
                    continue;
                }
                if let Some(rest) = raw_msg.strip_prefix("/bond ") {
                    let mut p = rest.trim().splitn(2, ' ');
                    let name = p.next().unwrap_or("").trim();
                    let mem = p.next().map(str::trim).filter(|s| !s.is_empty());
                    if !name.is_empty() {
                        orch.somatic.add_or_strengthen_bond(name, name, "близкое", 0.92, mem);
                    }
                    write_sse_event(&mut stream, "done", &json!({ "reply": format!("Запомнил привязанность: {name}."), "status": status_json(&orch, engine_name) }));
                    continue;
                }

                turn_idx += 1;
                let (eff_mode, text) = classify_chat_mode(&raw_msg, req_mode);
                let t0 = Instant::now();

                if qwen.is_some() && (eff_mode == "chat" || eff_mode == "dream") {
                    let prompt = if eff_mode == "dream" {
                        build_qwen_dream_prompt(&orch, &text, turn_idx)
                    } else {
                        text.clone()
                    };
                    let qb = qwen.as_ref().unwrap();
                    let res = qb.chat_turn_stream(&prompt, &history, &mut orch.somatic, &orch.brain, |delta| {
                        write_sse_event(&mut stream, "delta", &json!({ "t": delta }));
                    });
                    match res {
                        Ok((reply, used_mem)) => {
                            if eff_mode == "dream" {
                                let _ = orch.somatic.apply_eureka(0.65);
                            }
                            orch.endocrine.state = orch.somatic.to_emotion_6d();
                            history.push((raw_msg, reply.clone()));
                            if history.len() > 8 { history.drain(..history.len() - 8); }
                            write_sse_event(&mut stream, "done", &json!({
                                "reply": reply,
                                "used_memory": used_mem,
                                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
                                "status": status_json(&orch, engine_name),
                            }));
                        }
                        Err(e) => {
                            write_sse_event(&mut stream, "done", &json!({
                                "reply": format!("Ошибка Qwen4: {e}"),
                                "status": status_json(&orch, engine_name),
                            }));
                        }
                    }
                } else {
                    let resp_val = execute_non_streaming_chat(&mut orch, &qwen, &mut history, turn_idx, engine_name, raw_msg, eff_mode, text);
                    write_sse_event(&mut stream, "done", &resp_val);
                }
            }
            ("POST", "/api/shutdown") => {
                let payload = json!({ "ok": true, "message": "shutting down" }).to_string();
                write_http_response(&mut stream, "200 OK", "application/json; charset=utf-8", payload.as_bytes());
                if let Some(ref mut qb) = qwen { qb.shutdown(); }
                println!("[DualWeight UI] Clean shutdown requested via UI. Exiting.");
                break;
            }
            _ => {
                write_http_response(&mut stream, "404 Not Found", "text/plain; charset=utf-8", b"Not Found");
            }
        }
    }
    if let Some(ref mut qb) = qwen { qb.shutdown(); }
    Ok(())
}