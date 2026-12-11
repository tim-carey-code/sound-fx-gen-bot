# sound-fx-bot

A Telegram bot for a private group that generates sound effects **locally** with
[Stable Audio Open Small](https://huggingface.co/stabilityai/stable-audio-open-small)
on an RTX 2070. The bot itself is Rust ([teloxide](https://github.com/teloxide/teloxide));
a small Python worker keeps the model warm on the GPU.

```
/sfx@YourBot a rusty door creaks open, then slams shut
/sfx@YourBot --seconds 8 --seed 42 rain hitting a metal roof
/sfx@YourBot --wav glass shattering
```

## Architecture

```
Telegram ⇄ long polling ⇄ sound-fx-bot (Rust)
                             │  queue (1 GPU job at a time, max 3 waiting,
                             │  one in-flight request per member)
                             ▼
                     worker/.venv/bin/python worker.py
                     Stable Audio Open Small, CUDA, kept warm
                             │  JSON lines over stdin/stdout
                             ▼
                     out.wav → ffmpeg → .mp3 → uploaded to Telegram
```

- Only `/sfx` commands in the configured group are answered; everything else is ignored.
- The worker runs as a child process; if it dies or times out, the bot kills it,
  replies with the error, and respawns for the next job.
- Temp WAV/MP3 files live in a per-request temp dir and are deleted after upload.

## Setup

### 1. BotFather

Create the bot with @BotFather (`/newbot`). Privacy mode can stay **enabled** —
`/sfx` is a command, so the bot still receives it in groups.

### 2. Group chat id

Add the bot to your private group. Then grab the chat id (negative number):

```sh
# after someone posts in the group once:
curl -s "https://api.telegram.org/bot$BOT_TOKEN/getUpdates" | grep -o '"chat":{"id":[-0-9]*'
```

### 3. Model access (one-time, gated)

Accept the license at <https://huggingface.co/stabilityai/stable-audio-open-small>,
create a token at <https://huggingface.co/settings/tokens>, and put it in `.env`.

```sh
cp .env.example .env   # then edit: BOT_TOKEN, SFX_ALLOWED_CHAT_ID, HF_TOKEN
cd worker
uv sync                # creates .venv with Python 3.10 + torch 2.7.1 (CUDA) — big download (~3 GB)
uv run python download_model.py   # downloads ~1.4 GB of weights into the HF cache
```

### 4. Build & run

```sh
cargo build --release
cargo run --release    # run in foreground first, from the project directory
```

The bot automatically loads `.env` from the current directory at startup. Existing
environment variables take precedence, and `.env` is optional if configuration
is provided another way.

First start loads the model into VRAM (fp16 by default, roughly 2–3 GB) and runs
a short warmup; `worker ready` in the logs means the bot is usable.

### 5. systemd (optional)

```sh
sudo cp systemd/sound-fx-bot.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sound-fx-bot
journalctl -u sound-fx-bot -f
```

## Usage

```
/sfx <prompt> [--seconds N] [--seed N] [--wav]
```

| Flag | Meaning |
|---|---|
| `--seconds` / `--secs` | clip length, 1–11 s (default 5) |
| `--seed` | reproduce a sound (the seed is in every caption / ✅ message) |
| `--wav` | lossless WAV attachment instead of MP3 |

Behavior:

- One generation runs at a time; up to 3 requests queue (you get a position message).
- Each member may have one request in flight.
- A queued job can take ~5–30 s on an RTX 2070 depending on desktop load.

## Configuration

`config.toml` (optional) or environment variables — env wins:

| Env | Default | Meaning |
|---|---|---|
| `BOT_TOKEN` | — | required, from @BotFather |
| `SFX_ALLOWED_CHAT_ID` | — | required, only this chat is served |
| `SFX_MODEL_REPO` | `stabilityai/stable-audio-open-small` | HF repo |
| `SFX_MODEL_HALF` | `1` | fp16 weights (set `0` if you see NaN/garbled audio) |
| `SFX_MAX_SECONDS` | `11` | max clip length |
| `SFX_DEFAULT_SECONDS` | `5` | length when `--seconds` is omitted |
| `SFX_QUEUE_CAPACITY` | `3` | max waiting jobs |
| `SFX_WORKER_TIMEOUT_SECS` | `240` | per-request timeout before the worker is killed |
| `SFX_LOAD_TIMEOUT_SECS` | `900` | timeout for model load/respawn |

## Troubleshooting

- **`CUDA out of memory`** — free VRAM (close browser windows etc.) or set
  `SFX_MODEL_HALF=1` (it is the default; `0` roughly doubles weights footprint).
- **Garbled / silent audio** — try `SFX_MODEL_HALF=0`.
- **`worker stdout closed` / repeated failures** — check the worker's stderr in
  the log; it is forwarded at debug level (`RUST_LOG=debug`).
- **Slow first start** — the worker downloads T5 (google-t5/t5-base) on first
  load; everything is cached afterwards and generation then works offline.

## License notes

Stable Audio Open Small is released under the
[Stability AI Community License](https://huggingface.co/stabilityai/stable-audio-open-small/blob/main/LICENSE.md)
— non-commercial use is free; display "Powered by Stability AI" if you build on it.
