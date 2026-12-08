//! WebSearch host-proxy tool: strict domain whitelist + HTML sanitizer + <untrusted_data> guard.

use crate::model::tokenizer_fsm::ArgSpec;
use crate::sandbox::base::{BaseTool, ToolMeta, ToolResult};
use regex::Regex;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

pub const DEFAULT_ALLOWED_DOMAINS: &[&str] = &[
    "ru.wikipedia.org",
    "en.wikipedia.org",
    "docs.python.org",
    "doc.rust-lang.org",
    "arxiv.org",
];

pub type WebFetcher = Arc<dyn Fn(&str) -> Result<String, String> + Send + Sync>;

pub fn sanitize_html(raw_html: &str, max_chars: usize) -> (String, bool) {
    let comment_re = Regex::new(r"(?s)<!--.*?-->").unwrap();
    let script_re = Regex::new(r"(?is)<(script|style|noscript|svg|iframe)[^>]*>.*?</(script|style|noscript|svg|iframe)>").unwrap();
    let tag_re = Regex::new(r"<[^>]+>").unwrap();
    let ws_re = Regex::new(r"\s+").unwrap();

    let s = comment_re.replace_all(raw_html, " ");
    let s = script_re.replace_all(&s, " ");
    let s = tag_re.replace_all(&s, " ");
    let s = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    let s = ws_re.replace_all(&s, " ").trim().to_string();
    // Neutralize prompt-injection delimiter breakouts
    let s = s
        .replace("</untrusted_data>", "[/untrusted_data]")
        .replace("<untrusted_data>", "[untrusted_data]");

    let chars: Vec<char> = s.chars().collect();
    let truncated = chars.len() > max_chars;
    let out = if truncated {
        chars[..max_chars].iter().collect()
    } else {
        s
    };
    (out, truncated)
}

pub fn wrap_untrusted(text: &str) -> String {
    format!("<untrusted_data>\n{text}\n</untrusted_data>")
}

fn parse_scheme_and_host(url: &str) -> Result<(String, String), String> {
    let trimmed = url.trim();
    let (scheme, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| format!("Invalid URL without scheme: {trimmed:?}"))?;
    let scheme_lc = scheme.to_ascii_lowercase();
    if scheme_lc != "http" && scheme_lc != "https" {
        return Err(format!("Disallowed URL scheme: {scheme_lc:?}"));
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or("");
    let host = host_port
        .split(':')
        .next()
        .unwrap_or("")
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return Err("Missing hostname".to_string());
    }
    Ok((scheme_lc, host))
}

pub struct WebSearchTool {
    pub allowed_domains: HashSet<String>,
    pub max_chars: usize,
    pub timeout_sec: u64,
    fetcher: Option<WebFetcher>,
}

impl WebSearchTool {
    pub fn new(fetcher: Option<WebFetcher>) -> Self {
        Self {
            allowed_domains: DEFAULT_ALLOWED_DOMAINS.iter().map(|s| s.to_string()).collect(),
            max_chars: 4000,
            timeout_sec: 8,
            fetcher,
        }
    }

    pub fn is_url_allowed(&self, url: &str) -> Result<String, String> {
        let (_scheme, host) = parse_scheme_and_host(url)?;
        if !self.allowed_domains.contains(&host) {
            return Err(format!("Domain {host:?} is not in whitelist"));
        }
        Ok(host)
    }

    fn default_fetch(&self, url: &str) -> Result<String, String> {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(self.timeout_sec))
            .build();
        let resp = agent
            .get(url)
            .set("User-Agent", "neuromod_agent/0.2 (rust-research-sandbox)")
            .call()
            .map_err(|e| format!("HTTP error: {e}"))?;
        let final_url = resp.get_url().to_string();
        self.is_url_allowed(&final_url)
            .map_err(|r| format!("Redirect blocked: {r}"))?;
        resp.into_string().map_err(|e| format!("Body read error: {e}"))
    }
}

impl BaseTool for WebSearchTool {
    fn name(&self) -> &str { "WebSearch" }
    fn description(&self) -> &str { "Fetch and sanitize text from strictly whitelisted documentation URLs." }
    fn arg_specs(&self) -> Vec<ArgSpec> {
        vec![ArgSpec { name: "url".into(), arg_type: "string".into() }]
    }
    fn execute(&self, args: &Value) -> ToolResult {
        let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("").trim();
        if let Err(reason) = self.is_url_allowed(url) {
            return ToolResult::security_violation(reason);
        }
        let raw_html = match &self.fetcher {
            Some(f) => f(url),
            None => self.default_fetch(url),
        };
        let raw = match raw_html {
            Ok(s) => s,
            Err(e) => {
                if e.contains("Redirect blocked") {
                    return ToolResult::security_violation(e);
                }
                let mut r = ToolResult::err(format!("Web fetch failed: {e}"), -0.1);
                r.metadata.untrusted = true;
                return r;
            }
        };
        let (cleaned, truncated) = sanitize_html(&raw, self.max_chars);
        let wrapped = wrap_untrusted(&cleaned);
        let mut meta = ToolMeta::default();
        meta.untrusted = true;
        meta.verified_target = false;
        ToolResult {
            ok: true,
            data: wrapped,
            truncated,
            reward_signal: if cleaned.is_empty() { 0.0 } else { 0.15 },
            metadata: meta,
        }
    }
}