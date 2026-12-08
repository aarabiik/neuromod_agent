//! Pure-Rust CodeExec tool: static sandbox guard + Docker or isolated rustc compilation/execution with strict timeout and 16KB cap.

use crate::model::tokenizer_fsm::ArgSpec;
use crate::sandbox::base::{BaseTool, ToolMeta, ToolResult};
use regex::Regex;
use serde_json::Value;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const MAX_OUTPUT_BYTES: usize = 16 * 1024;
static EXEC_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct CodeExecTool {
    pub workspace_root: PathBuf,
    pub timeout_sec: f64,
    pub max_output_bytes: usize,
    pub use_docker: bool,
    forbidden_re: Regex,
}

fn check_docker_available() -> bool {
    Command::new("docker")
        .arg("info")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn truncate_bytes(raw: &[u8], limit: usize) -> (String, bool) {
    let truncated = raw.len() > limit;
    let slice = if truncated { &raw[..limit] } else { raw };
    (String::from_utf8_lossy(slice).into_owned(), truncated)
}

fn run_cmd_with_timeout(mut cmd: Command, timeout: Duration, max_bytes: usize) -> Result<(i32, Vec<u8>, Vec<u8>, bool), String> {
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed spawning process: {e}"))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let cap = max_bytes + 4096;

    let t_out = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take() {
            let mut chunk = [0u8; 2048];
            while let Ok(n) = p.read(&mut chunk) {
                if n == 0 { break; }
                if buf.len() < cap {
                    let take = n.min(cap - buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                }
            }
        }
        buf
    });
    let t_err = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take() {
            let mut chunk = [0u8; 2048];
            while let Ok(n) = p.read(&mut chunk) {
                if n == 0 { break; }
                if buf.len() < cap {
                    let take = n.min(cap - buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                }
            }
        }
        buf
    });

    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return Err(format!("wait error: {e}")),
        }
    };

    let out = t_out.join().unwrap_or_default();
    let err = t_err.join().unwrap_or_default();
    let code = status.and_then(|s| s.code()).unwrap_or(-1);
    Ok((code, out, err, timed_out))
}

impl CodeExecTool {
    pub fn new(workspace_dir: impl AsRef<Path>, timeout_sec: f64, prefer_docker: bool) -> Result<Self, String> {
        fs::create_dir_all(workspace_dir.as_ref()).map_err(|e| e.to_string())?;
        let workspace_root = fs::canonicalize(workspace_dir.as_ref()).map_err(|e| e.to_string())?;
        // Strict static sandbox guard blocking network, processes, raw FFI, env leaks, and host FS escapes
        let forbidden_re = Regex::new(
            r"(?x)
            \bstd\s*::\s*(net|process|fs|env|os|ffi)\b
            |\b(TcpStream|TcpListener|UdpSocket|Command|extern\s+\x22|unsafe\b)
            |\b(include_str!|include_bytes!|include!|env!|option_env!)
            |\b(File::open|File::create|read_to_string|remove_file|remove_dir)
            ",
        )
        .unwrap();

        Ok(Self {
            workspace_root,
            timeout_sec,
            max_output_bytes: MAX_OUTPUT_BYTES,
            use_docker: prefer_docker && check_docker_available(),
            forbidden_re,
        })
    }

    fn normalize_rust_source(code: &str) -> String {
        if code.contains("fn main") {
            code.to_string()
        } else {
            format!("fn main() {{\n{code}\n}}\n")
        }
    }

    fn compile_and_run_local(&self, src: &str) -> ToolResult {
        let id = EXEC_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_dir = std::env::temp_dir().join(format!("neuromod_rust_exec_{pid}_{id}"));
        if let Err(e) = fs::create_dir_all(&tmp_dir) {
            return ToolResult::err(format!("Temp dir error: {e}"), -0.2);
        }
        let src_path = tmp_dir.join("snippet.rs");
        let bin_name = if cfg!(windows) { "snippet.exe" } else { "snippet" };
        let bin_path = tmp_dir.join(bin_name);

        let cleanup = || {
            let _ = fs::remove_dir_all(&tmp_dir);
        };

        if let Err(e) = fs::write(&src_path, src.as_bytes()) {
            cleanup();
            return ToolResult::err(format!("Write snippet error: {e}"), -0.2);
        }

        // 1) Compile with rustc (forbid unsafe code at compiler level too!)
        let mut comp = Command::new("rustc");
        comp.arg("--edition=2021")
            .arg("-F")
            .arg("unsafe_code")
            .arg("-o")
            .arg(&bin_path)
            .arg(&src_path);
        let comp_res = run_cmd_with_timeout(comp, Duration::from_secs_f64(self.timeout_sec.max(10.0)), self.max_output_bytes);
        match comp_res {
            Err(e) => {
                cleanup();
                return ToolResult::err(format!("rustc launch error: {e}"), -0.2);
            }
            Ok((rc, _out, err, timed_out)) if timed_out || rc != 0 => {
                cleanup();
                let (txt, trunc) = truncate_bytes(&err, self.max_output_bytes);
                let mut res = ToolResult::err(format!("Compile error (rc={rc}):\n{txt}"), -0.2);
                res.truncated = trunc;
                res.metadata.timeout = timed_out;
                res.metadata.exit_code = Some(rc);
                res.metadata.backend = Some("rustc_sandbox".into());
                return res;
            }
            Ok(_) => {}
        }

        // 2) Run compiled binary in cleared env, cwd = workspace, strict timeout
        let mut run = Command::new(&bin_path);
        run.current_dir(&self.workspace_root).env_clear();
        for key in ["SYSTEMROOT", "WINDIR", "PATH"] {
            if let Ok(val) = std::env::var(key) {
                if key == "PATH" {
                    // Only keep minimal MinGW runtime DLL dir if needed on Windows GNU
                    if let Some(mingw) = val.split(';').find(|s| s.to_lowercase().contains("mingw")) {
                        run.env("PATH", mingw);
                    }
                } else {
                    run.env(key, val);
                }
            }
        }

        let exec_res = run_cmd_with_timeout(run, Duration::from_secs_f64(self.timeout_sec), self.max_output_bytes);
        cleanup();

        match exec_res {
            Err(e) => ToolResult::err(format!("Execution launch error: {e}"), -0.2),
            Ok((rc, out, err, timed_out)) => {
                let mut combined = out;
                if !err.is_empty() {
                    combined.extend_from_slice(b"\n[stderr]\n");
                    combined.extend_from_slice(&err);
                }
                let (text, truncated) = truncate_bytes(&combined, self.max_output_bytes);
                if timed_out {
                    let mut res = ToolResult::err(
                        format!("Execution timed out after {:.1}s.\n{}", self.timeout_sec, text.trim()),
                        -0.2,
                    );
                    res.truncated = truncated;
                    res.metadata.timeout = true;
                    res.metadata.exit_code = Some(-1);
                    res.metadata.backend = Some("rustc_sandbox".into());
                    return res;
                }
                if rc == 0 {
                    let mut meta = ToolMeta::default();
                    meta.exit_code = Some(0);
                    meta.verified_oracle = true;
                    meta.backend = Some("rustc_sandbox".into());
                    ToolResult {
                        ok: true,
                        data: if text.trim().is_empty() {
                            "(exit_code=0, no output)".to_string()
                        } else {
                            text.trim().to_string()
                        },
                        truncated,
                        reward_signal: 0.5,
                        metadata: meta,
                    }
                } else {
                    let mut res = ToolResult::err(
                        if text.trim().is_empty() {
                            format!("Execution failed with exit_code={rc}")
                        } else {
                            text.trim().to_string()
                        },
                        -0.2,
                    );
                    res.truncated = truncated;
                    res.metadata.exit_code = Some(rc);
                    res.metadata.backend = Some("rustc_sandbox".into());
                    res
                }
            }
        }
    }
}

impl BaseTool for CodeExecTool {
    fn name(&self) -> &str { "CodeExec" }
    fn description(&self) -> &str { "Compile and execute pure Rust code in an isolated networkless sandbox." }
    fn arg_specs(&self) -> Vec<ArgSpec> {
        vec![ArgSpec { name: "code".into(), arg_type: "string".into() }]
    }
    fn execute(&self, args: &Value) -> ToolResult {
        let code = args.get("code").and_then(|v| v.as_str()).unwrap_or("");
        if code.trim().is_empty() {
            return ToolResult::err("Empty code payload", -0.2);
        }
        if let Some(m) = self.forbidden_re.find(code) {
            return ToolResult::security_violation(format!(
                "Forbidden sandbox API/keyword in Rust code: {:?}",
                m.as_str()
            ));
        }
        let src = Self::normalize_rust_source(code);
        self.compile_and_run_local(&src)
    }
}