//! 100% Pure-Rust Antigravity-Class IDE Tool Engine (`AgentWorkspace`).
//! Gives DualWeight real, workspace-jailed coding & engineering tools:
//! - `list_dir`, `read_file`, `write_file`, `edit_file`, `delete_file`
//! - `search_files` (recursive grep), `find_files` (glob/name finder)
//! - `run_command` (PowerShell/CLI with real stdout/stderr, exit code & timeout tree-kill)
//! - `web_fetch` (public HTTP GET with private-IP/SSRF block)
//! - `create_artifact` (structured Markdown reports/plans in `.dualweight/artifacts/`)

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecutionResult {
    pub tool: String,
    pub ok: bool,
    pub summary: String,
    pub output: String,
    pub elapsed_ms: u64,
    pub fs_changed: bool,
    pub changed_path: Option<String>,
    pub exit_code: Option<i32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TreeEntry {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
    pub size: u64,
    pub children: Vec<TreeEntry>,
}

#[derive(Debug, Clone)]
pub struct AgentWorkspace {
    pub root: PathBuf,
}

impl AgentWorkspace {
    pub fn open_or_create(root: &Path) -> Result<Self, String> {
        fs::create_dir_all(root).map_err(|e| format!("Не удалось создать рабочую папку {}: {e}", root.display()))?;
        let canon = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        Ok(Self { root: canon })
    }

    pub fn default_workspace_dir() -> PathBuf {
        PathBuf::from(r"C:\Users\kamil\.gemini\antigravity\scratch\dualweight_workspace")
    }

    pub fn root_display(&self) -> String {
        strip_win_verbatim(&self.root)
    }

    /// Resolve a relative (or inside-root absolute) path strictly inside `self.root` (blocks `..` escape!).
    pub fn resolve_safe_path(&self, rel: &str) -> Result<PathBuf, String> {
        let cleaned = rel.trim().replace('\\', "/");
        if cleaned.is_empty() || cleaned == "." || cleaned == "./" {
            return Ok(self.root.clone());
        }
        let candidate = Path::new(&cleaned);
        if candidate.is_absolute() {
            let canon_root = fs::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone());
            let target = if candidate.exists() {
                fs::canonicalize(candidate).map_err(|e| format!("Ошибка пути: {e}"))?
            } else {
                normalize_lexical(candidate)
            };
            let target_s = strip_win_verbatim(&target).to_lowercase();
            let root_s = strip_win_verbatim(&canon_root).to_lowercase();
            if target_s == root_s || target_s.starts_with(&format!("{root_s}\\")) || target_s.starts_with(&format!("{root_s}/")) {
                return Ok(target);
            }
            return Err(format!("Доступ запрещён за пределами рабочей папки: {rel}"));
        }

        let mut acc = self.root.clone();
        for comp in candidate.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(seg) => acc.push(seg),
                Component::ParentDir => {
                    if acc == self.root {
                        return Err(format!("Выход за пределы рабочей папки запрещён: {rel}"));
                    }
                    acc.pop();
                }
                _ => return Err(format!("Некорректный путь: {rel}")),
            }
        }
        if acc.exists() {
            let c_acc = fs::canonicalize(&acc).unwrap_or_else(|_| acc.clone());
            let c_root = fs::canonicalize(&self.root).unwrap_or_else(|_| self.root.clone());
            if !c_acc.starts_with(&c_root) {
                return Err(format!("Симлинк ведёт за пределы рабочей папки: {rel}"));
            }
            return Ok(c_acc);
        }
        Ok(acc)
    }

    pub fn rel_string(&self, abs: &Path) -> String {
        let a = strip_win_verbatim(abs);
        let r = strip_win_verbatim(&self.root);
        let trimmed = a.strip_prefix(&r).unwrap_or(&a).trim_start_matches(['\\', '/']).replace('\\', "/");
        if trimmed.is_empty() { ".".to_string() } else { trimmed }
    }

    pub fn file_tree(&self, max_depth: usize) -> Vec<TreeEntry> {
        let mut count = 0usize;
        self.build_tree(&self.root, 0, max_depth, &mut count, 400)
    }

    fn build_tree(&self, dir: &Path, depth: usize, max_depth: usize, count: &mut usize, cap: usize) -> Vec<TreeEntry> {
        if depth > max_depth || *count >= cap { return Vec::new(); }
        let Ok(rd) = fs::read_dir(dir) else { return Vec::new() };
        let mut items: Vec<(bool, String, PathBuf, u64)> = Vec::new();
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if is_ignored_dir_name(&name) { continue; }
            let p = entry.path();
            let meta = entry.metadata().ok();
            let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
            let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            items.push((is_dir, name, p, size));
        }
        items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase())));

        let mut out = Vec::new();
        for (is_dir, name, p, size) in items {
            if *count >= cap { break; }
            *count += 1;
            let rel = self.rel_string(&p);
            let children = if is_dir { self.build_tree(&p, depth + 1, max_depth, count, cap) } else { Vec::new() };
            out.push(TreeEntry { name, path: rel, is_dir, size, children });
        }
        out
    }

    pub fn execute_tool_json(&self, raw_json: &str) -> ToolExecutionResult {
        let t0 = Instant::now();
        let val: Value = match serde_json::from_str(raw_json.trim()) {
            Ok(v) => v,
            Err(e) => {
                return ToolExecutionResult {
                    tool: "parse_error".into(),
                    ok: false,
                    summary: "Невалидный JSON команды инструмента".into(),
                    output: format!("Ошибка парсинга JSON внутри <tool>: {e}\nПроверь экранирование кавычек и переносов строк (\\n)."),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    fs_changed: false,
                    changed_path: None,
                    exit_code: None,
                };
            }
        };
        let tool = val["tool"]
            .as_str()
            .or_else(|| val["name"].as_str())
            .or_else(|| val["op"].as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        match tool.as_str() {
            "list_dir" => self.tool_list_dir(&val, t0),
            "read_file" => self.tool_read_file(&val, t0),
            "write_file" => self.tool_write_file(&val, t0),
            "edit_file" => self.tool_edit_file(&val, t0),
            "delete_file" => self.tool_delete_file(&val, t0),
            "search_files" | "grep" => self.tool_search_files(&val, t0),
            "find_files" => self.tool_find_files(&val, t0),
            "run_command" => self.tool_run_command(&val, t0),
            "web_fetch" => self.tool_web_fetch(&val, t0),
            "create_artifact" => self.tool_create_artifact(&val, t0),
            _ => ToolExecutionResult {
                tool: if tool.is_empty() { "unknown".into() } else { tool.clone() },
                ok: false,
                summary: format!("Неизвестный инструмент: {tool}"),
                output: "Доступные инструменты: list_dir, read_file, write_file, edit_file, delete_file, search_files, find_files, run_command, web_fetch, create_artifact.".into(),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                fs_changed: false,
                changed_path: None,
                exit_code: None,
            },
        }
    }

    fn tool_list_dir(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let rel = val["path"].as_str().unwrap_or(".");
        match self.resolve_safe_path(rel) {
            Ok(dir) => {
                if !dir.is_dir() { return err_res("list_dir", format!("Не папка: {rel}"), t0); }
                let mut rows = Vec::new();
                if let Ok(rd) = fs::read_dir(&dir) {
                    let mut entries: Vec<(bool, String, u64)> = rd.flatten().filter_map(|e| {
                        let n = e.file_name().to_string_lossy().to_string();
                        if is_ignored_dir_name(&n) { return None; }
                        let m = e.metadata().ok()?;
                        Some((m.is_dir(), n, m.len()))
                    }).collect();
                    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for (is_d, n, sz) in entries.into_iter().take(120) {
                        if is_d { rows.push(format!("[DIR]  {n}/")); } else { rows.push(format!("[FILE] {n} ({sz} B)")); }
                    }
                }
                let cnt = rows.len();
                let out = if rows.is_empty() { "(пустая папка)".into() } else { rows.join("\n") };
                ToolExecutionResult {
                    tool: "list_dir".into(), ok: true, summary: format!("list_dir `{rel}` — {cnt} элементов"),
                    output: out, elapsed_ms: t0.elapsed().as_millis() as u64,
                    fs_changed: false, changed_path: None, exit_code: None,
                }
            }
            Err(e) => err_res("list_dir", e, t0),
        }
    }

    fn tool_read_file(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let rel = val["path"].as_str().unwrap_or("");
        if rel.is_empty() { return err_res("read_file", "Не указан path".into(), t0); }
        match self.resolve_safe_path(rel) {
            Ok(p) => {
                if !p.is_file() { return err_res("read_file", format!("Файл не найден: {rel}"), t0); }
                let raw = match fs::read(&p) {
                    Ok(b) => b,
                    Err(e) => return err_res("read_file", format!("Ошибка чтения {rel}: {e}"), t0),
                };
                if raw.len() > 2_000_000 { return err_res("read_file", format!("Файл слишком большой ({} байт)", raw.len()), t0); }
                let text = String::from_utf8_lossy(&raw);
                let lines: Vec<&str> = text.lines().collect();
                let total = lines.len();
                let start = val["start_line"].as_u64().unwrap_or(1).max(1) as usize;
                let end = val["end_line"].as_u64().map(|v| v as usize).unwrap_or((start + 249).min(total.max(1)));
                let s_idx = (start - 1).min(total);
                let e_idx = end.min(total);
                let mut out = format!("Файл `{rel}` (строки {start}..{e_idx} из {total}):\n");
                for (i, line) in lines[s_idx..e_idx].iter().enumerate() {
                    out.push_str(&format!("{}: {}\n", s_idx + i + 1, line));
                    if out.len() > 14000 {
                        out.push_str("... [обрезано по лимиту 14 КБ, читай дальше через start_line/end_line]\n");
                        break;
                    }
                }
                ToolExecutionResult {
                    tool: "read_file".into(), ok: true, summary: format!("read_file `{rel}` ({total} строк)"),
                    output: out, elapsed_ms: t0.elapsed().as_millis() as u64,
                    fs_changed: false, changed_path: None, exit_code: None,
                }
            }
            Err(e) => err_res("read_file", e, t0),
        }
    }

    fn tool_write_file(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let rel = val["path"].as_str().unwrap_or("");
        let Some(content) = val["content"].as_str() else { return err_res("write_file", "Не указано поле content".into(), t0); };
        if rel.is_empty() { return err_res("write_file", "Не указан path".into(), t0); }
        match self.resolve_safe_path(rel) {
            Ok(p) => {
                if let Some(parent) = p.parent() {
                    if let Err(e) = fs::create_dir_all(parent) { return err_res("write_file", format!("Не удалось создать папку: {e}"), t0); }
                }
                if let Err(e) = fs::write(&p, content.as_bytes()) { return err_res("write_file", format!("Ошибка записи {rel}: {e}"), t0); }
                let n_lines = content.lines().count();
                let rel_clean = self.rel_string(&p);
                ToolExecutionResult {
                    tool: "write_file".into(), ok: true, summary: format!("write_file `{rel_clean}` (+{n_lines} строк, {} Б)", content.len()),
                    output: format!("Файл `{rel_clean}` успешно записан ({n_lines} строк, {} байт).", content.len()),
                    elapsed_ms: t0.elapsed().as_millis() as u64, fs_changed: true, changed_path: Some(rel_clean), exit_code: None,
                }
            }
            Err(e) => err_res("write_file", e, t0),
        }
    }
    fn tool_edit_file(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let rel = val["path"].as_str().unwrap_or("");
        let Some(old_text) = val["old_text"].as_str() else { return err_res("edit_file", "Не указано поле old_text".into(), t0); };
        let Some(new_text) = val["new_text"].as_str() else { return err_res("edit_file", "Не указано поле new_text".into(), t0); };
        if rel.is_empty() || old_text.is_empty() { return err_res("edit_file", "path и old_text обязательны".into(), t0); }
        match self.resolve_safe_path(rel) {
            Ok(p) => {
                let current = match fs::read_to_string(&p) {
                    Ok(s) => s,
                    Err(e) => return err_res("edit_file", format!("Не удалось прочитать {rel}: {e}"), t0),
                };
                let norm_cur = current.replace("\r\n", "\n");
                let norm_old = old_text.replace("\r\n", "\n");
                let norm_new = new_text.replace("\r\n", "\n");
                let matches = norm_cur.matches(&norm_old).count();
                if matches == 0 {
                    return err_res("edit_file", format!("Фрагмент old_text не найден в `{rel}`. Сначала прочитай файл через read_file."), t0);
                }
                let updated = norm_cur.replacen(&norm_old, &norm_new, 1);
                if let Err(e) = fs::write(&p, updated.as_bytes()) { return err_res("edit_file", format!("Ошибка сохранения {rel}: {e}"), t0); }
                let old_l = norm_old.lines().count();
                let new_l = norm_new.lines().count();
                let rel_clean = self.rel_string(&p);
                ToolExecutionResult {
                    tool: "edit_file".into(), ok: true, summary: format!("edit_file `{rel_clean}` (-{old_l} / +{new_l} строк)"),
                    output: format!("Правка в `{rel_clean}` применена (заменено 1 из {matches}: -{old_l} / +{new_l} строк)."),
                    elapsed_ms: t0.elapsed().as_millis() as u64, fs_changed: true, changed_path: Some(rel_clean), exit_code: None,
                }
            }
            Err(e) => err_res("edit_file", e, t0),
        }
    }

    fn tool_delete_file(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let rel = val["path"].as_str().unwrap_or("");
        if rel.is_empty() || rel == "." { return err_res("delete_file", "Нельзя удалить корень рабочей папки".into(), t0); }
        match self.resolve_safe_path(rel) {
            Ok(p) => {
                if p == self.root { return err_res("delete_file", "Нельзя удалить корень рабочей папки".into(), t0); }
                let res = if p.is_dir() { fs::remove_dir_all(&p) } else { fs::remove_file(&p) };
                match res {
                    Ok(()) => {
                        let rel_clean = self.rel_string(&p);
                        ToolExecutionResult {
                            tool: "delete_file".into(), ok: true, summary: format!("delete_file `{rel_clean}`"),
                            output: format!("Удалено: `{rel_clean}`."), elapsed_ms: t0.elapsed().as_millis() as u64,
                            fs_changed: true, changed_path: Some(rel_clean), exit_code: None,
                        }
                    }
                    Err(e) => err_res("delete_file", format!("Ошибка удаления {rel}: {e}"), t0),
                }
            }
            Err(e) => err_res("delete_file", e, t0),
        }
    }

    fn tool_search_files(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let query = val["query"].as_str().unwrap_or("").trim();
        let rel = val["path"].as_str().unwrap_or(".");
        if query.is_empty() { return err_res("search_files", "Не указан query".into(), t0); }
        let dir = match self.resolve_safe_path(rel) {
            Ok(d) => d,
            Err(e) => return err_res("search_files", e, t0),
        };
        let q_lc = query.to_lowercase();
        let mut hits = Vec::new();
        self.grep_recursive(&dir, &q_lc, &mut hits, 45);
        let cnt = hits.len();
        ToolExecutionResult {
            tool: "search_files".into(), ok: true, summary: format!("search_files `{query}` — {cnt} совпадений"),
            output: if hits.is_empty() { format!("Совпадений для `{query}` не найдено.") } else { hits.join("\n") },
            elapsed_ms: t0.elapsed().as_millis() as u64, fs_changed: false, changed_path: None, exit_code: None,
        }
    }

    fn grep_recursive(&self, dir: &Path, q_lc: &str, hits: &mut Vec<String>, limit: usize) {
        if hits.len() >= limit { return; }
        let entries = if dir.is_file() {
            vec![dir.to_path_buf()]
        } else {
            let Ok(rd) = fs::read_dir(dir) else { return };
            rd.flatten().map(|e| e.path()).collect()
        };
        for p in entries {
            if hits.len() >= limit { break; }
            let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            if is_ignored_dir_name(&name) { continue; }
            if p.is_dir() {
                self.grep_recursive(&p, q_lc, hits, limit);
            } else if p.is_file() {
                if fs::metadata(&p).map(|m| m.len()).unwrap_or(0) > 600_000 { continue; }
                let Ok(bytes) = fs::read(&p) else { continue };
                if bytes.iter().take(512).any(|&b| b == 0) { continue; }
                let text = String::from_utf8_lossy(&bytes);
                let rel = self.rel_string(&p);
                for (idx, line) in text.lines().enumerate() {
                    if line.to_lowercase().contains(q_lc) {
                        let snip: String = line.trim().chars().take(140).collect();
                        hits.push(format!("{rel}:{}: {snip}", idx + 1));
                        if hits.len() >= limit { break; }
                    }
                }
            }
        }
    }

    fn tool_find_files(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let pattern = val["pattern"].as_str().unwrap_or("").trim().to_lowercase();
        let clean_pat = pattern.trim_matches('*');
        let mut found = Vec::new();
        self.find_recursive(&self.root, clean_pat, &mut found, 80);
        let cnt = found.len();
        ToolExecutionResult {
            tool: "find_files".into(), ok: true, summary: format!("find_files `{pattern}` — {cnt} файлов"),
            output: if found.is_empty() { "Файлы не найдены.".into() } else { found.join("\n") },
            elapsed_ms: t0.elapsed().as_millis() as u64, fs_changed: false, changed_path: None, exit_code: None,
        }
    }

    fn find_recursive(&self, dir: &Path, pat: &str, out: &mut Vec<String>, limit: usize) {
        if out.len() >= limit { return; }
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            if out.len() >= limit { break; }
            let n = e.file_name().to_string_lossy().to_string();
            if is_ignored_dir_name(&n) { continue; }
            let p = e.path();
            if p.is_dir() {
                self.find_recursive(&p, pat, out, limit);
            } else if pat.is_empty() || n.to_lowercase().contains(pat) {
                out.push(self.rel_string(&p));
            }
        }
    }

    /// Execute a real shell command inside `self.root` with destructive-command guard and hard timeout tree-kill.
    pub fn run_shell_command(&self, cmd_str: &str, timeout_secs: u64) -> ToolExecutionResult {
        let t0 = Instant::now();
        let trimmed = cmd_str.trim();
        if trimmed.is_empty() { return err_res("run_command", "Пустая команда".into(), t0); }
        if let Some(reason) = check_dangerous_command(trimmed) {
            return err_res("run_command", format!("Команда заблокирована защитой: {reason}"), t0);
        }

        let timeout = Duration::from_secs(timeout_secs.clamp(3, 120));
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("powershell");
            c.args(["-NoProfile", "-NonInteractive", "-Command", trimmed]);
            c.creation_flags(0x0800_0000);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = Command::new("sh");
            c.args(["-c", trimmed]);
            c
        };

        cmd.current_dir(&self.root).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = match cmd.spawn() {
            Ok(ch) => ch,
            Err(e) => return err_res("run_command", format!("Не удалось запустить команду: {e}"), t0),
        };

        let out_handle = child.stdout.take().map(|s| std::thread::spawn(move || {
            let mut buf = Vec::new(); let _ = s.take(262_144).read_to_end(&mut buf); buf
        }));
        let err_handle = child.stderr.take().map(|s| std::thread::spawn(move || {
            let mut buf = Vec::new(); let _ = s.take(262_144).read_to_end(&mut buf); buf
        }));

        let deadline = Instant::now() + timeout;
        let mut timed_out = false;
        let exit_code = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.code().unwrap_or(-1),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        kill_process_tree(child.id());
                        let _ = child.kill();
                        let _ = child.wait();
                        break -1;
                    }
                    std::thread::sleep(Duration::from_millis(40));
                }
                Err(_) => break -1,
            }
        };

        let stdout_bytes = out_handle.and_then(|h| h.join().ok()).unwrap_or_default();
        let stderr_bytes = err_handle.and_then(|h| h.join().ok()).unwrap_or_default();
        let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();

        let mut combined = String::new();
        if timed_out { combined.push_str(&format!("[TIMEOUT после {} с]\n", timeout.as_secs())); }
        if !stdout.is_empty() { combined.push_str(&stdout); }
        if !stderr.is_empty() {
            if !combined.is_empty() { combined.push_str("\n--- stderr ---\n"); }
            combined.push_str(&stderr);
        }
        if combined.is_empty() { combined = "(нет вывода)".to_string(); }
        if combined.chars().count() > 7500 {
            let head: String = combined.chars().take(3500).collect();
            let tail: String = combined.chars().rev().take(3500).collect::<Vec<_>>().into_iter().rev().collect();
            combined = format!("{head}\n... [вывод сокращён] ...\n{tail}");
        }

        let ok = !timed_out && exit_code == 0;
        let short_cmd: String = trimmed.chars().take(60).collect();
        ToolExecutionResult {
            tool: "run_command".into(), ok, summary: format!("run_command `{short_cmd}` -> exit {exit_code}"),
            output: combined, elapsed_ms: t0.elapsed().as_millis() as u64,
            fs_changed: true, changed_path: None, exit_code: Some(exit_code),
        }
    }

    fn tool_run_command(&self, val: &Value, _t0: Instant) -> ToolExecutionResult {
        let cmd_str = val["cmd"].as_str().or_else(|| val["command"].as_str()).unwrap_or("");
        let timeout = val["timeout_sec"].as_u64().unwrap_or(45);
        self.run_shell_command(cmd_str, timeout)
    }

    fn tool_web_fetch(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let url = val["url"].as_str().unwrap_or("").trim();
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return err_res("web_fetch", "URL должен начинаться с http:// или https://".into(), t0);
        }
        let lc = url.to_lowercase();
        if lc.contains("127.0.0.1") || lc.contains("localhost") || lc.contains("169.254.")
            || lc.contains("://10.") || lc.contains("://192.168.") || lc.contains("[::1]")
        {
            return err_res("web_fetch", "Запросы к локальным/приватным адресам запрещены.".into(), t0);
        }
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(6))
            .timeout_read(Duration::from_secs(12))
            .build();
        match agent.get(url).set("User-Agent", "DualWeight-IDE/1.0").call() {
            Ok(resp) => {
                let mut s = String::new();
                let _ = resp.into_reader().take(120_000).read_to_string(&mut s);
                let plain = strip_html_tags(&s);
                let clipped: String = plain.chars().take(5500).collect();
                ToolExecutionResult {
                    tool: "web_fetch".into(), ok: true, summary: format!("web_fetch `{url}` ({} симв.)", clipped.chars().count()),
                    output: clipped, elapsed_ms: t0.elapsed().as_millis() as u64,
                    fs_changed: false, changed_path: None, exit_code: None,
                }
            }
            Err(e) => err_res("web_fetch", format!("Ошибка загрузки {url}: {e}"), t0),
        }
    }

    fn tool_create_artifact(&self, val: &Value, t0: Instant) -> ToolExecutionResult {
        let raw_name = val["name"].as_str().unwrap_or("report.md").trim();
        let safe_name: String = raw_name.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-' || *c == '.').collect();
        let name = if safe_name.is_empty() { "report.md".to_string() } else { safe_name };
        let content = val["content"].as_str().unwrap_or("");
        let rel = format!(".dualweight/artifacts/{name}");
        let v = json!({ "path": rel, "content": content });
        let mut r = self.tool_write_file(&v, t0);
        r.tool = "create_artifact".into();
        if r.ok { r.summary = format!("Артефакт `{name}` создан"); }
        r
    }
}

/// Extract optional `<tool>...</tool>` JSON blocks from text, returning `(clean_text, Vec<json_blocks>)`.
pub fn extract_tool_calls(raw: &str) -> (String, Vec<String>) {
    let mut s = raw.to_string();
    let mut tools = Vec::new();
    while let Some(start) = s.find("<tool>") {
        if let Some(rel_end) = s[start..].find("</tool>") {
            let body_start = start + "<tool>".len();
            let body_end = start + rel_end;
            let body = s[body_start..body_end].trim().to_string();
            if !body.is_empty() { tools.push(body); }
            s.replace_range(start..(body_end + "</tool>".len()), "");
        } else {
            let candidate = s[start + "<tool>".len()..].trim().to_string();
            if serde_json::from_str::<Value>(&candidate).is_ok() { tools.push(candidate); }
            s.truncate(start);
            break;
        }
    }
    (s.trim().to_string(), tools)
}

fn err_res(tool: &str, msg: String, t0: Instant) -> ToolExecutionResult {
    ToolExecutionResult {
        tool: tool.into(), ok: false, summary: format!("{tool}: ошибка"), output: msg,
        elapsed_ms: t0.elapsed().as_millis() as u64, fs_changed: false, changed_path: None, exit_code: None,
    }
}

fn is_ignored_dir_name(name: &str) -> bool {
    matches!(name, ".git" | "node_modules" | "target" | "__pycache__" | ".venv" | "venv" | ".next" | "dist")
}

fn strip_win_verbatim(p: &Path) -> String {
    let s = p.to_string_lossy().to_string();
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => { out.pop(); }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn check_dangerous_command(cmd: &str) -> Option<&'static str> {
    let lc = cmd.to_lowercase();
    for pat in [
        "format ", "diskpart", "shutdown ", "restart-computer", "stop-computer",
        "rm -rf /", "del /s /q c:\\", "rd /s /q c:\\", "remove-item -recurse -force c:\\",
        "reg delete", "bcdedit", "cipher /w",
    ] {
        if lc.contains(pat) { return Some("потенциально разрушительная системная команда"); }
    }
    None
}

fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let mut c = Command::new("taskkill");
        c.args(["/F", "/T", "/PID", &pid.to_string()]).stdout(Stdio::null()).stderr(Stdio::null()).creation_flags(0x0800_0000);
        let _ = c.status();
    }
    #[cfg(not(windows))]
    { let _ = pid; }
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut in_tag = false;
    let mut in_script = false;
    let lower = html.to_lowercase();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !in_tag && (lower[i..].starts_with("<script") || lower[i..].starts_with("<style")) {
            in_script = true; in_tag = true;
        } else if in_script && (lower[i..].starts_with("</script>") || lower[i..].starts_with("</style>")) {
            in_script = false; in_tag = true;
        } else if bytes[i] == b'<' {
            in_tag = true;
        } else if bytes[i] == b'>' {
            in_tag = false; out.push(' ');
        } else if !in_tag && !in_script {
            if let Some(ch) = html[i..].chars().next() {
                out.push(ch); i += ch.len_utf8(); continue;
            }
        }
        i += 1;
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}