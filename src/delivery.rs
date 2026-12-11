use std::path::Path;

use anyhow::{anyhow, Context, Result};
use tokio::process::Command;

/// Encode a WAV file to MP3 (192 kbps) using ffmpeg.
pub async fn wav_to_mp3(wav: &Path, mp3: &Path) -> Result<()> {
    let output = Command::new("ffmpeg")
        .arg("-y")
        .arg("-loglevel")
        .arg("error")
        .arg("-i")
        .arg(wav)
        .arg("-codec:a")
        .arg("libmp3lame")
        .arg("-b:a")
        .arg("192k")
        .arg(mp3)
        .output()
        .await
        .context("failed to run ffmpeg (is it installed?)")?;

    if !output.status.success() {
        return Err(anyhow!(
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

/// Turn a prompt into a short, filesystem/Telegram-friendly file stem.
pub fn slug(prompt: &str) -> String {
    let words: Vec<String> = prompt
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .take(6)
        .collect();
    let mut s = words.join("-").chars().take(48).collect::<String>();
    if s.is_empty() {
        s = "sfx".to_string();
    }
    s
}
