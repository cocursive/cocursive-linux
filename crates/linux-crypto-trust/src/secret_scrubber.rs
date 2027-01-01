// /crates/linux-crypto-trust/src/secret_scrubber.rs
#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Masks sensitive `ccw_...` / `ccs_...` / bearer tokens for logs, UI, and `--json` status outputs.
pub fn mask_bearer_token(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = t.chars().collect();
    for prefix in ["ccw_", "ccs_", "ccm_"] {
        if t.starts_with(prefix) {
            return if chars.len() > 8 {
                let tail: String = chars[chars.len() - 4..].iter().collect();
                format!("{prefix}****{tail}")
            } else {
                format!("{prefix}****")
            };
        }
    }
    if chars.len() > 8 {
        let head: String = chars[..3].iter().collect();
        let tail: String = chars[chars.len() - 3..].iter().collect();
        format!("{head}****{tail}")
    } else {
        "****".to_string()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedSecretFinding {
    pub category: String,
    pub preview_redacted: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecretScanVerdict {
    pub clean: bool,
    pub findings: Vec<DetectedSecretFinding>,
}

fn has_prefixed_alnum_token(text: &str, prefix: &str, min_tail_len: usize) -> Option<String> {
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find(prefix) {
        let start = search_from + rel;
        let prev_ok = start == 0
            || !text[..start]
                .chars()
                .next_back()
                .map(|c| c.is_ascii_alphanumeric() || c == '_')
                .unwrap_or(false);
        let after = start + prefix.len();
        let tail: String = text[after..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if prev_ok && tail.len() >= min_tail_len {
            let tail_end: String = tail
                .chars()
                .rev()
                .take(3)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            return Some(format!("{prefix}***{tail_end}"));
        }
        search_from = after;
    }
    None
}

fn detect_aws_access_key(text: &str) -> Option<String> {
    for prefix in ["AKIA", "ASIA"] {
        let mut from = 0usize;
        while let Some(rel) = text[from..].find(prefix) {
            let start = from + rel;
            let after = start + prefix.len();
            let tail: String = text[after..]
                .chars()
                .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                .collect();
            if tail.len() == 16 {
                return Some(format!("{prefix}************{}", &tail[12..]));
            }
            from = after;
        }
    }
    None
}

fn detect_env_secret_assignment(text: &str) -> Option<String> {
    const SENSITIVE_KEYS: &[&str] = &[
        "API_KEY",
        "SECRET_KEY",
        "PRIVATE_KEY",
        "ACCESS_TOKEN",
        "AUTH_TOKEN",
        "WORKER_TOKEN",
        "DB_PASSWORD",
        "POSTGRES_PASSWORD",
        "JWT_SECRET",
    ];
    for line in text.lines() {
        let trimmed = line.trim().trim_start_matches("export ").trim();
        if trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        let key_upper = lhs.trim().to_ascii_uppercase();
        let val = rhs.trim().trim_matches('"').trim_matches('\'').trim();
        if val.len() >= 10
            && !val.starts_with('$')
            && !val.eq_ignore_ascii_case("changeme")
            && !val.eq_ignore_ascii_case("your_key_here")
            && SENSITIVE_KEYS.iter().any(|k| key_upper.ends_with(k))
        {
            return Some(format!("{key_upper}=[REDACTED]"));
        }
    }
    None
}

/// Client-Side Privacy Guard: scans outgoing prompts before public split-mesh transmission
/// so users do not accidentally leak PEM private keys, cloud API tokens, or `.env` credentials.
pub fn scan_prompt_for_secrets(prompt: &str) -> SecretScanVerdict {
    let mut findings = Vec::new();

    if prompt.contains("-----BEGIN ") && prompt.contains("PRIVATE KEY-----") {
        findings.push(DetectedSecretFinding {
            category: "PEM_PRIVATE_KEY".to_string(),
            preview_redacted: "-----BEGIN *** PRIVATE KEY-----".to_string(),
        });
    }

    for (prefix, min_tail, cat) in [
        ("ccw_", 12usize, "COCURSIVE_WORKER_TOKEN"),
        ("ccs_", 12, "COCURSIVE_SESSION_TOKEN"),
        ("ccm_", 12, "COCURSIVE_MAGIC_TOKEN"),
        ("sk-ant-", 8, "ANTHROPIC_API_KEY"),
        ("sk-proj-", 8, "OPENAI_PROJECT_KEY"),
        ("sk-live-", 8, "STRIPE_LIVE_SECRET"),
        ("sk_live_", 8, "STRIPE_LIVE_SECRET"),
        ("ghp_", 12, "GITHUB_PAT"),
        ("github_pat_", 12, "GITHUB_FINE_GRAINED_PAT"),
        ("AIza", 16, "GOOGLE_API_KEY"),
        ("xoxb-", 10, "SLACK_TOKEN"),
        ("xoxa-", 10, "SLACK_TOKEN"),
        ("xoxp-", 10, "SLACK_TOKEN"),
        ("xoxr-", 10, "SLACK_TOKEN"),
        ("xoxs-", 10, "SLACK_TOKEN"),
    ] {
        if let Some(preview) = has_prefixed_alnum_token(prompt, prefix, min_tail) {
            findings.push(DetectedSecretFinding {
                category: cat.to_string(),
                preview_redacted: preview,
            });
        }
    }

    if let Some(aws_prev) = detect_aws_access_key(prompt) {
        findings.push(DetectedSecretFinding {
            category: "AWS_ACCESS_KEY_ID".to_string(),
            preview_redacted: aws_prev,
        });
    }

    if let Some(env_prev) = detect_env_secret_assignment(prompt) {
        findings.push(DetectedSecretFinding {
            category: "DOTENV_SECRET_ASSIGNMENT".to_string(),
            preview_redacted: env_prev,
        });
    }

    SecretScanVerdict {
        clean: findings.is_empty(),
        findings,
    }
}
