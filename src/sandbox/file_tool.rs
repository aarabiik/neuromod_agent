//! FileRead / FileWrite tools strictly jailed inside /sandbox/workspace.

use crate::model::tokenizer_fsm::ArgSpec;
use crate::sandbox::base::{BaseTool, ToolResult};
use serde_json::Value;
use std::fs;
use std::path::{Component, Path, PathBuf};

pub const MAX_FILE_BYTES: usize = 5 * 1024 * 1024;
pub const MAX_WORKSPACE_BYTES: usize = 500 * 1024 * 1024;
pub const MAX_READ_CHARS: usize = 32_768;

#[derive(Debug, Clone)]
pub struct WorkspaceJail {
    pub real_root: PathBuf,
    pub max_file_bytes: usize,
    pub max_workspace_bytes: usize,
}

fn has_bad_filename_chars(rel_path: &str) -> bool {
    let bad = ['<', '>', ':', '"', '|', '?', '*'];
    for comp in Path::new(rel_path).components() {
        if let Component::Normal(os) = comp {
            let s = os.to_string_lossy();
            if s.chars().any(|c| bad.contains(&c) || (c as u32) < 32) {
                return true;
            }
        }
    }
    false
}

fn canonicalize_best_effort(p: &Path) -> PathBuf {
    if let Ok(c) = fs::canonicalize(p) {
        return c;
    }
    let mut missing = Vec::new();
    let mut cur = p.to_path_buf();
    loop {
        if let Ok(c) = fs::canonicalize(&cur) {
            let mut out = c;
            for part in missing.into_iter().rev() {
                out.push(part);
            }
            return out;
        }
        if let Some(name) = cur.file_name().map(|s| s.to_os_string()) {
            missing.push(name);
            if !cur.pop() {
                return p.to_path_buf();
            }
        } else {
            return p.to_path_buf();
        }
    }
}

impl WorkspaceJail {
    pub fn new(workspace_dir: impl AsRef<Path>, max_file_bytes: usize, max_workspace_bytes: usize) -> Result<Self, String> {
        fs::create_dir_all(workspace_dir.as_ref()).map_err(|e| e.to_string())?;
        let real_root = fs::canonicalize(workspace_dir.as_ref()).map_err(|e| e.to_string())?;
        Ok(Self {
            real_root,
            max_file_bytes,
            max_workspace_bytes,
        })
    }

    pub fn default_limits(workspace_dir: impl AsRef<Path>) -> Result<Self, String> {
        Self::new(workspace_dir, MAX_FILE_BYTES, MAX_WORKSPACE_BYTES)
    }

    pub fn resolve_safe_path(&self, rel_path: &str) -> Result<PathBuf, String> {
        let trimmed = rel_path.trim();
        if trimmed.is_empty() {
            return Err("Empty relative path".to_string());
        }
        if trimmed.contains('\0') {
            return Err("Null byte in path".to_string());
        }
        if trimmed.starts_with('/') || trimmed.starts_with('\\') {
            return Err(format!("Absolute path forbidden inside jail: {rel_path:?}"));
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            return Err(format!("Absolute path forbidden inside jail: {rel_path:?}"));
        }
        for comp in p.components() {
            match comp {
                Component::ParentDir => {
                    return Err(format!("Parent traversal '..' forbidden inside jail: {rel_path:?}"));
                }
                Component::Prefix(_) | Component::RootDir => {
                    return Err(format!("Drive/root prefix forbidden inside jail: {rel_path:?}"));
                }
                _ => {}
            }
        }

        // Check every segment for symlinks escaping workspace
        let mut cur = self.real_root.clone();
        for comp in p.components() {
            if let Component::Normal(part) = comp {
                cur.push(part);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        let target = canonicalize_best_effort(&cur);
                        if !target.starts_with(&self.real_root) {
                            return Err(format!("Symlink escape blocked: {rel_path:?}"));
                        }
                    }
                }
            }
        }

        let resolved = canonicalize_best_effort(&self.real_root.join(p));
        if !resolved.starts_with(&self.real_root) {
            return Err(format!("Resolved path escapes workspace jail: {rel_path:?}"));
        }
        Ok(resolved)
    }

    pub fn total_workspace_bytes(&self) -> usize {
        fn walk(dir: &Path, acc: &mut usize) {
            if let Ok(entries) = fs::read_dir(dir) {
                for e in entries.flatten() {
                    let p = e.path();
                    if let Ok(meta) = fs::symlink_metadata(&p) {
                        if meta.file_type().is_symlink() {
                            continue;
                        }
                        if meta.is_dir() {
                            walk(&p, acc);
                        } else if meta.is_file() {
                            *acc += meta.len() as usize;
                        }
                    }
                }
            }
        }
        let mut total = 0;
        walk(&self.real_root, &mut total);
        total
    }
}

pub struct FileReadTool {
    jail: WorkspaceJail,
    max_read_chars: usize,
}

impl FileReadTool {
    pub fn new(jail: WorkspaceJail) -> Self {
        Self { jail, max_read_chars: MAX_READ_CHARS }
    }
}

impl BaseTool for FileReadTool {
    fn name(&self) -> &str { "FileRead" }
    fn description(&self) -> &str { "Read a UTF-8 text file strictly inside /sandbox/workspace." }
    fn arg_specs(&self) -> Vec<ArgSpec> {
        vec![ArgSpec { name: "path".into(), arg_type: "string".into() }]
    }
    fn execute(&self, args: &Value) -> ToolResult {
        let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let target = match self.jail.resolve_safe_path(rel) {
            Ok(p) => p,
            Err(msg) => return ToolResult::security_violation(msg),
        };
        if has_bad_filename_chars(rel) {
            return ToolResult::err(format!("Invalid filename characters: {rel:?}"), -0.1);
        }
        let meta = match fs::metadata(&target) {
            Ok(m) if m.is_file() => m,
            _ => return ToolResult::err(format!("File not found: {rel}"), -0.1),
        };
        if meta.len() as usize > self.jail.max_file_bytes {
            return ToolResult::err(format!("File exceeds limit ({} bytes)", meta.len()), -0.1);
        }
        let raw = match fs::read(&target) {
            Ok(b) => b,
            Err(e) => return ToolResult::err(format!("IO_ERROR: {e}"), -0.1),
        };
        let text = String::from_utf8_lossy(&raw);
        let chars: Vec<char> = text.chars().collect();
        let truncated = chars.len() > self.max_read_chars;
        let data: String = if truncated {
            chars[..self.max_read_chars].iter().collect()
        } else {
            text.into_owned()
        };
        let mut res = ToolResult::ok(data, 0.15);
        res.truncated = truncated;
        res
    }
}

pub struct FileWriteTool {
    jail: WorkspaceJail,
}

impl FileWriteTool {
    pub fn new(jail: WorkspaceJail) -> Self { Self { jail } }
}

impl BaseTool for FileWriteTool {
    fn name(&self) -> &str { "FileWrite" }
    fn description(&self) -> &str { "Write a UTF-8 text file strictly inside /sandbox/workspace." }
    fn arg_specs(&self) -> Vec<ArgSpec> {
        vec![
            ArgSpec { name: "path".into(), arg_type: "string".into() },
            ArgSpec { name: "content".into(), arg_type: "string".into() },
        ]
    }
    fn execute(&self, args: &Value) -> ToolResult {
        let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let target = match self.jail.resolve_safe_path(rel) {
            Ok(p) => p,
            Err(msg) => return ToolResult::security_violation(msg),
        };
        if has_bad_filename_chars(rel) {
            return ToolResult::err(format!("Invalid filename characters: {rel:?}"), -0.1);
        }
        let bytes = content.as_bytes();
        if bytes.len() > self.jail.max_file_bytes {
            return ToolResult::err(format!("Content exceeds {} byte limit", self.jail.max_file_bytes), -0.2);
        }
        let existing = fs::metadata(&target).map(|m| m.len() as usize).unwrap_or(0);
        let projected = self.jail.total_workspace_bytes().saturating_sub(existing) + bytes.len();
        if projected > self.jail.max_workspace_bytes {
            return ToolResult::err("Workspace quota exceeded", -0.2);
        }
        if let Some(par) = target.parent() {
            if let Err(e) = fs::create_dir_all(par) {
                return ToolResult::err(format!("IO_ERROR: {e}"), -0.1);
            }
            let par_real = canonicalize_best_effort(par);
            if !par_real.starts_with(&self.jail.real_root) {
                return ToolResult::security_violation("Parent escaped workspace");
            }
        }
        if let Err(e) = fs::write(&target, bytes) {
            return ToolResult::err(format!("IO_ERROR: {e}"), -0.1);
        }
        ToolResult::ok(format!("Wrote {} bytes to {rel}", bytes.len()), 0.2)
    }
}