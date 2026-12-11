use crate::config::Config;

pub const USAGE: &str = "Usage:\n/sfx <description of the sound> [--seconds 5] [--seed 123] [--wav]\n\nExamples:\n/sfx a rusty door creaks open, then slams shut\n/sfx --seconds 8 --wav rain hitting a metal roof";

pub struct SfxRequest {
    pub prompt: String,
    pub seconds: f64,
    pub seed: Option<u32>,
    pub as_wav: bool,
}

/// Cheap pre-filter before parsing: does the message start with a `/sfx` command?
/// Accepts a bare `/sfx` or `/sfx@<this bot's username>`; rejects `/sfx@OtherBot`.
pub fn looks_like_sfx(text: &str, bot_username: &str) -> bool {
    let Some(first) = text.split_whitespace().next() else {
        return false;
    };
    let first = first.to_ascii_lowercase();
    match first.strip_prefix("/sfx") {
        Some("") => true,
        Some(rest) => rest
            .strip_prefix('@')
            .map(|name| name == bot_username.to_ascii_lowercase())
            .unwrap_or(false),
        None => false,
    }
}

/// Parse `/sfx@SomeBot --seconds 7 --seed 42 --wav thunder crack over a field`.
/// Flags may also be written inline: `--seconds=7`, `--seed=42`.
pub fn parse(text: &str, cfg: &Config) -> Result<SfxRequest, String> {
    let mut iter = text.split_whitespace().peekable();
    let _command = iter.next(); // /sfx or /sfx@botname — already checked by looks_like_sfx

    let mut seconds: Option<f64> = None;
    let mut seed: Option<u32> = None;
    let mut as_wav = false;
    let mut prompt_parts: Vec<&str> = Vec::new();

    while let Some(tok) = iter.peek().copied() {
        let lower = tok.to_ascii_lowercase();

        if lower == "--wav" {
            as_wav = true;
            iter.next();
            continue;
        }

        let (flag, inline_value) = match lower.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (lower.as_str(), None),
        };

        let kind = match flag {
            "--seconds" | "--secs" | "--duration" | "--dur" | "--len" => "seconds",
            "--seed" => "seed",
            _ => {
                prompt_parts.push(tok);
                iter.next();
                continue;
            }
        };

        iter.next(); // consume the flag token
        let value = match inline_value {
            Some(v) => v.to_string(),
            None => iter
                .next()
                .ok_or_else(|| format!("missing value for {flag} ({USAGE})"))?
                .to_string(),
        };

        match kind {
            "seconds" => {
                seconds = Some(value.parse::<f64>().map_err(|_| format!("bad --seconds value: {value:?} ({USAGE})"))?);
            }
            "seed" => {
                seed = Some(value.parse::<u32>().map_err(|_| format!("bad --seed value: {value:?} (0..=4294967295)"))?);
            }
            _ => unreachable!(),
        }
    }

    let seconds = seconds.unwrap_or(cfg.default_seconds);
    if !(1.0..=cfg.max_seconds).contains(&seconds) {
        return Err(format!(
            "--seconds must be between 1 and {} (got {seconds})",
            cfg.max_seconds
        ));
    }

    let prompt = prompt_parts.join(" ");
    if prompt.trim().is_empty() {
        return Err(format!("no prompt given ({USAGE})"));
    }

    Ok(SfxRequest { prompt, seconds, seed, as_wav })
}
