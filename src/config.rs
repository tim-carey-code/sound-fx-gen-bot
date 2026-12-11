use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct FileConfig {
    bot_token: Option<String>,
    allowed_chat_ids: Option<Vec<i64>>,
    model_repo: Option<String>,
    worker_python: Option<PathBuf>,
    worker_script: Option<PathBuf>,
    worker_timeout_secs: Option<u64>,
    load_timeout_secs: Option<u64>,
    queue_capacity: Option<usize>,
    max_seconds: Option<f64>,
    default_seconds: Option<f64>,
    model_half: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub bot_token: String,
    pub allowed_chat_ids: Vec<teloxide::types::ChatId>,
    pub model_repo: String,
    pub worker_python: PathBuf,
    pub worker_script: PathBuf,
    /// Max time for one generation round-trip with the worker.
    pub worker_timeout_secs: u64,
    /// Max time to wait for the worker to load the model (first start can be slow).
    pub load_timeout_secs: u64,
    pub queue_capacity: usize,
    pub max_seconds: f64,
    pub default_seconds: f64,
    pub model_half: bool,
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_parse<T: std::str::FromStr>(name: &str) -> Option<T> {
    env_str(name).and_then(|v| v.trim().parse().ok())
}

impl Config {
    /// Load configuration from `config.toml` (if present), then apply env overrides.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let path = path
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("config.toml"));

        let file: FileConfig = match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text)
                .with_context(|| format!("failed to parse {}", path.display()))?,
            Err(_) if path == Path::new("config.toml") => FileConfig::default(),
            Err(e) => return Err(e).with_context(|| format!("failed to read {}", path.display())),
        };

        let bot_token = env_str("BOT_TOKEN")
            .or(file.bot_token)
            .context("no bot token: set BOT_TOKEN in .env / environment, or bot_token in config.toml")?;

        // Comma-separated list, e.g. "-1001234567890,123456789" (group + your DM).
        let allowed_chat_ids: Vec<i64> = match env_str("SFX_ALLOWED_CHAT_ID") {
            Some(v) => v
                .split(',')
                .map(|s| s.trim().parse::<i64>())
                .collect::<Result<_, _>>()
                .context("SFX_ALLOWED_CHAT_ID must be comma-separated integers")?,
            None => file.allowed_chat_ids.unwrap_or_default(),
        };
        if allowed_chat_ids.is_empty() {
            anyhow::bail!("no allowed chats: set SFX_ALLOWED_CHAT_ID (comma-separated; groups are negative)");
        }

        let model_half = env_parse::<u8>("SFX_MODEL_HALF")
            .map(|v| v != 0)
            .or(file.model_half)
            .unwrap_or(true);

        let default_seconds = env_parse::<f64>("SFX_DEFAULT_SECONDS")
            .or(file.default_seconds)
            .unwrap_or(5.0);

        let max_seconds = env_parse::<f64>("SFX_MAX_SECONDS")
            .or(file.max_seconds)
            .unwrap_or(11.0);

        Ok(Self {
            bot_token,
            allowed_chat_ids: allowed_chat_ids
                .into_iter()
                .map(teloxide::types::ChatId)
                .collect(),
            model_repo: env_str("SFX_MODEL_REPO")
                .or(file.model_repo)
                .unwrap_or_else(|| "stabilityai/stable-audio-open-small".to_string()),
            worker_python: file.worker_python.unwrap_or_else(|| {
                PathBuf::from(env_str("SFX_WORKER_PYTHON").unwrap_or_else(|| {
                    "worker/.venv/bin/python".to_string()
                }))
            }),
            worker_script: file
                .worker_script
                .unwrap_or_else(|| PathBuf::from("worker/worker.py")),
            worker_timeout_secs: env_parse("SFX_WORKER_TIMEOUT_SECS")
                .or(file.worker_timeout_secs)
                .unwrap_or(240),
            load_timeout_secs: env_parse("SFX_LOAD_TIMEOUT_SECS")
                .or(file.load_timeout_secs)
                .unwrap_or(900),
            queue_capacity: env_parse("SFX_QUEUE_CAPACITY")
                .or(file.queue_capacity)
                .unwrap_or(3),
            max_seconds: max_seconds.clamp(1.0, 11.0),
            default_seconds: default_seconds.clamp(1.0, 11.0),
            model_half,
        })
    }
}
