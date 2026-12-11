use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::time::{timeout, Instant};

use crate::config::Config;

#[derive(Serialize)]
struct GenRequest<'a> {
    id: &'a str,
    prompt: &'a str,
    seconds: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u32>,
    out_path: &'a Path,
}

#[derive(Debug, Clone)]
pub struct GenResult {
    #[allow(dead_code)]
    pub wav_path: PathBuf,
    pub seed: u32,
    pub gen_ms: u64,
    #[allow(dead_code)]
    pub sample_rate: u32,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum WorkerMessage {
    Result {
        id: String,
        ok: bool,
        #[serde(default)]
        wav: Option<String>,
        #[serde(default)]
        seed: Option<u64>,
        #[serde(default)]
        gen_ms: Option<u64>,
        #[serde(default)]
        sample_rate: Option<u64>,
        #[serde(default)]
        error: Option<String>,
    },
    Event {
        event: String,
        #[serde(default)]
        msg: Option<String>,
        #[serde(default)]
        device: Option<String>,
    },
}

/// Owns the python inference process. One request at a time; respawns on death.
pub struct WorkerHandle {
    cfg: Config,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
}

impl WorkerHandle {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            child: None,
            stdin: None,
            stdout: None,
        }
    }

    /// Make sure the worker process is alive and has finished loading the model.
    pub async fn ensure_ready(&mut self) -> Result<()> {
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(None) => return Ok(()), // still running
                Ok(Some(status)) => {
                    tracing::warn!("worker exited prematurely (status: {status}); restarting");
                }
                Err(e) => tracing::warn!("failed to poll worker: {e}; restarting"),
            }
        }
        self.kill();
        self.spawn().await
    }

    async fn spawn(&mut self) -> Result<()> {
        let mut cmd = Command::new(&self.cfg.worker_python);
        cmd.arg(&self.cfg.worker_script)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("SFX_MODEL_REPO", &self.cfg.model_repo);
        cmd.env("SFX_MODEL_HALF", if self.cfg.model_half { "1" } else { "0" });
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");

        let mut child = cmd
            .spawn()
            .context(format!(
                "failed to spawn worker {} {}",
                self.cfg.worker_python.display(),
                self.cfg.worker_script.display()
            ))?;

        let stdin = child.stdin.take().context("no worker stdin")?;
        let stdout = child.stdout.take().context("no worker stdout")?;
        let stderr = child.stderr.take().context("no worker stderr")?;

        // Forward worker stderr (torch / model-load chatter) into our logs.
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!(target: "worker", "{line}");
            }
        });

        self.child = Some(child);
        self.stdin = Some(stdin);
        self.stdout = Some(BufReader::new(stdout));

        let load_timeout = Duration::from_secs(self.cfg.load_timeout_secs);
        let load_result = {
            let mut wait = Box::pin(async {
                loop {
                    match self.read_message().await? {
                        WorkerMessage::Event { event, msg, device } => {
                            tracing::info!(target: "worker", "event={event} msg={msg:?} device={device:?}");
                            if event == "ready" {
                                return Ok::<(), anyhow::Error>(());
                            }
                        }
                        WorkerMessage::Result { .. } => {}
                    }
                }
            });
            timeout(load_timeout, &mut wait).await
        };
        match load_result {
            Ok(res) => res?,
            Err(_) => {
                self.kill();
                return Err(anyhow!(
                    "worker did not become ready within {}s (first-time model download may still be running — see `worker/download_model.py`)",
                    load_timeout.as_secs()
                ));
            }
        }

        tracing::info!("worker ready");
        Ok(())
    }

    async fn read_message(&mut self) -> Result<WorkerMessage> {
        let stdout = self.stdout.as_mut().ok_or_else(|| anyhow!("worker not running"))?;
        loop {
            let mut line = String::new();
            let n = stdout.read_line(&mut line).await?;
            if n == 0 {
                return Err(anyhow!("worker stdout closed (process died?)"));
            }
            let line = line.trim();
            // Ignore stray non-protocol output (library prints etc.).
            if !line.starts_with('{') {
                if !line.is_empty() {
                    tracing::debug!(target: "worker", "stdout noise: {line}");
                }
                continue;
            }
            return serde_json::from_str(line)
                .map_err(|e| anyhow!("bad json from worker: {e}: {line}"));
        }
    }

    /// Send a generation request and wait for its result, respawning a dead worker if needed.
    pub async fn generate(
        &mut self,
        req_id: &str,
        prompt: &str,
        seconds: f64,
        seed: Option<u32>,
        out_path: &Path,
    ) -> Result<GenResult> {
        self.ensure_ready().await?;

        let request = GenRequest {
            id: req_id,
            prompt,
            seconds,
            seed,
            out_path,
        };
        {
            let stdin = self.stdin.as_mut().ok_or_else(|| anyhow!("worker stdin missing"))?;
            stdin
                .write_all(serde_json::to_string(&request)?.as_bytes())
                .await?;
            stdin.write_all(b"\n").await?;
            stdin.flush().await?;
        }

        let deadline = Instant::now() + Duration::from_secs(self.cfg.worker_timeout_secs);
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or_else(|| anyhow!("generation timed out"))?;
            let message = match timeout(remaining, self.read_message()).await {
                Ok(Ok(m)) => m,
                Ok(Err(e)) => {
                    // Worker died or spoke garbage: kill it so the next job gets a fresh process.
                    self.kill();
                    return Err(e.context("worker failed"));
                }
                Err(_) => {
                    self.kill();
                    return Err(anyhow!(
                        "worker timed out after {}s",
                        self.cfg.worker_timeout_secs
                    ));
                }
            };

            match message {
                WorkerMessage::Result { id, ok, wav, seed, gen_ms, sample_rate, error } if id == req_id => {
                    if !ok {
                        return Err(anyhow!(error.unwrap_or_else(|| "unknown worker error".into())));
                    }
                    let wav_path = wav.ok_or_else(|| anyhow!("worker returned no output path"))?;
                    return Ok(GenResult {
                        wav_path: PathBuf::from(wav_path),
                        seed: seed.unwrap_or(0) as u32,
                        gen_ms: gen_ms.unwrap_or(0),
                        sample_rate: sample_rate.unwrap_or(44100) as u32,
                    });
                }
                // Stale result from a previously killed request, or a mid-flight event: ignore.
                WorkerMessage::Result { .. } => {}
                WorkerMessage::Event { event, msg, .. } => {
                    tracing::debug!(target: "worker", "event={event} msg={msg:?}");
                }
            }
        }
    }

    pub fn kill(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.start_kill();
        }
        self.stdin = None;
        self.stdout = None;
    }
}
