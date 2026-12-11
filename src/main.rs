mod config;
mod delivery;
mod parse;
mod queue;
mod worker;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use teloxide::prelude::*;
use teloxide::types::{ChatAction, InputFile, ReplyParameters};
use teloxide::update_listeners::AsUpdateStream;
use tokio::sync::Mutex;

use crate::config::Config;
use crate::queue::{EnqueueError, Job, Queue};
use crate::worker::{GenResult, WorkerHandle};

struct App {
    bot: Bot,
    cfg: Config,
    queue: Queue,
    worker: Mutex<WorkerHandle>,
    /// This bot's @username, lowercase, without the '@'.
    username: String,
}

fn main() -> anyhow::Result<()> {
    match dotenvy::from_path(".env") {
        Ok(_) => {}
        Err(dotenvy::Error::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    run()
}

#[tokio::main]
async fn run() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                "sound_fx_bot=info,worker=info,teloxide=warn".into()
            }),
        )
        .init();

    let cfg = Config::load(None)?;
    tracing::info!(
        chats = ?cfg.allowed_chat_ids.iter().map(|c| c.0).collect::<Vec<_>>(),
        model = %cfg.model_repo,
        half = cfg.model_half,
        queue = cfg.queue_capacity,
        "starting sound-fx-bot"
    );

    let bot_client = Bot::new(cfg.bot_token.clone());
    let username = bot_client
        .get_me()
        .await?
        .username
        .clone()
        .unwrap_or_default()
        .to_lowercase();

    let app = Arc::new(App {
        username,
        bot: bot_client,
        queue: Queue::new(cfg.queue_capacity),
        worker: Mutex::new(WorkerHandle::new(cfg.clone())),
        cfg,
    });

    tokio::spawn(worker_loop(app.clone()));

    let bot = app.bot.clone();

    // Long polling: process every incoming Message update concurrently.
    let mut listener = teloxide::update_listeners::polling_default(bot.clone()).await;
    use futures::StreamExt;
    let stream = listener.as_stream();

    tokio::select! {
        _ = stream.for_each(|update| {
            let app = app.clone();
            let bot = bot.clone();
            async move {
                match update {
                    Ok(update) => {
                        if let teloxide::types::UpdateKind::Message(message) = update.kind {
                            tokio::spawn(async move {
                                handle_message(&bot, &message, &app).await;
                            });
                        }
                    }
                    Err(e) => tracing::warn!("telegram polling error: {e:#}"),
                }
            }
        }) => {},
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("shutting down");
        },
    }
    Ok(())
}

const HELP_TEXT: &str = "👋 Hi, I'm a sound FX generation bot.\n\nUse me with /sfx and describe the exact sound effect you want.\n\nExample:\n/sfx a rusty door creaks open, then slams shut\n\nOptions: --seconds 8 (1-11), --seed 42, --wav";

/// In DMs, answer anything that isn't /sfx. In groups, only answer when the
/// message is clearly aimed at this bot (so we don't spam normal chatter or
/// other bots' commands).
fn should_show_help(msg: &Message, text: &str, app: &App) -> bool {
    if msg.chat.is_private() {
        return true;
    }
    let me = app.username.as_str();
    if me.is_empty() {
        return false;
    }
    let lower = text.to_lowercase();
    if lower.contains(&format!("@{me}")) {
        return true;
    }
    msg.reply_to_message()
        .and_then(|m| m.from.as_ref())
        .and_then(|u| u.username.as_deref())
        .map(|u| u.eq_ignore_ascii_case(me))
        .unwrap_or(false)
}

async fn handle_message(bot: &Bot, msg: &Message, app: &App) {
    if !app.cfg.allowed_chat_ids.contains(&msg.chat.id) {
        tracing::debug!(chat = %msg.chat.id.0, "ignoring message from non-allowed chat");
        return;
    }
    let Some(text) = msg.text() else { return };
    if !parse::looks_like_sfx(text, &app.username) {
        // Another bot's command (e.g. /sfx@OtherBot or /code@OtherBot): stay quiet.
        let is_other_bots_command = text.starts_with('/') && text.split_whitespace().next().map_or(false, |c| c.contains('@') && !c.to_lowercase().ends_with(&format!("@{}", app.username)));
        if !is_other_bots_command && should_show_help(msg, text, app) {
            let _ = bot
                .send_message(msg.chat.id, HELP_TEXT)
                .reply_parameters(ReplyParameters::new(msg.id))
                .await;
        }
        return;
    }
    let Some(user) = msg.from.as_ref() else { return };

    let req = match parse::parse(text, &app.cfg) {
        Ok(req) => req,
        Err(e) => {
            let _ = bot.send_message(msg.chat.id, format!("❌ {e}")).await;
            return;
        }
    };

    // Placeholder message we keep updated while the job runs.
    let ack = match bot
        .send_message(msg.chat.id, format!("⏳ Queued — “{}”", req.prompt))
        .await
    {
        Ok(m) => m,
        Err(e) => {
            tracing::warn!("failed to send ack message: {e:#}");
            return;
        }
    };

    let job = Job {
        id: uuid::Uuid::new_v4().to_string(),
        prompt: req.prompt.clone(),
        seconds: req.seconds,
        seed: req.seed,
        as_wav: req.as_wav,
        chat_id: msg.chat.id,
        user_id: user.id,
        reply_to: msg.id,
        ack_message: ack.id,
        enqueued_at: Instant::now(),
    };

    match app.queue.try_push(job).await {
        Ok(position) => {
            tracing::info!(user = %user.id.0, position, "queued: {}", req.prompt);
            if position > 1 {
                let _ = bot
                    .edit_message_text(
                        msg.chat.id,
                        ack.id,
                        format!("⏳ Queued (position {position}) — “{}”", req.prompt),
                    )
                    .await;
            }
        }
        Err(EnqueueError::UserBusy) => {
            let _ = bot
                .edit_message_text(
                    msg.chat.id,
                    ack.id,
                    "❌ You already have a sound in flight — wait for it to finish first.".to_string(),
                )
                .await;
        }
        Err(EnqueueError::Full) => {
            let _ = bot
                .edit_message_text(
                    msg.chat.id,
                    ack.id,
                    format!("❌ Queue is full (max {}) — try again in a minute.", app.cfg.queue_capacity),
                )
                .await;
        }
    }
}

async fn worker_loop(app: Arc<App>) {
    loop {
        let job = app.queue.pop().await;
        process_job(&app, job).await;
    }
}

async fn process_job(app: &App, job: Job) {
    let started = Instant::now();
    let result = run_job(app, &job).await;
    let total_ms = started.elapsed().as_millis() as u64;

    let prompt = truncate(&job.prompt, 60);
    let ack = job.ack_message;
    let chat = job.chat_id;

    match result {
        Ok((gen, as_wav)) => {
            tracing::info!(
                "done in {}ms (gen {}ms): {}",
                total_ms,
                gen.gen_ms,
                job.prompt
            );
            let wav_note = if as_wav { " (wav)" } else { "" };
            let _ = bot_edit(app, chat, ack, format!("✅ “{prompt}” — {:.1}s, seed {}{wav_note} (total {total_ms}ms)", job.seconds, gen.seed)).await;
        }
        Err(e) => {
            tracing::error!("generation failed: {e:#}");
            let _ = bot_edit(app, chat, ack, format!("❌ “{prompt}” failed: {e:#}")).await;
        }
    }

    app.queue.mark_done(job.user_id).await;
}

type RunOutcome = (GenResult, bool); // (result, was_wav)

async fn run_job(app: &App, job: &Job) -> anyhow::Result<RunOutcome> {
    let tmp = tempfile::tempdir()?;
    let wav_path = tmp.path().join("out.wav");

    // "sending audio..." chat action while we work.
    let stop = Arc::new(AtomicBool::new(false));
    let ticker_bot = app.bot.clone();
    let (ticker_chat, ticker_stop) = (job.chat_id, stop.clone());
    let ticker = tokio::spawn(async move {
        while !ticker_stop.load(Ordering::Relaxed) {
            let _ = ticker_bot
                .send_chat_action(ticker_chat, ChatAction::UploadDocument)
                .await;
            tokio::time::sleep(Duration::from_secs(4)).await;
        }
    });

    let generation = {
        let mut worker = app.worker.lock().await;
        worker
            .generate(&job.id, &job.prompt, job.seconds, job.seed, &wav_path)
            .await
    };

    stop.store(true, Ordering::Relaxed);
    ticker.abort();

    let gen = generation?;

    let was_wav = job.as_wav;
    if was_wav {
        send_document(app, job, &wav_path, &gen).await?;
    } else {
        let mp3_path = tmp.path().join(format!("{}.mp3", delivery::slug(&job.prompt)));
        delivery::wav_to_mp3(&wav_path, &mp3_path).await?;
        send_audio(app, job, &mp3_path, &gen).await?;
    }

    // `tmp` (and the wav) is deleted when this function returns.
    Ok((gen, was_wav))
}

async fn send_audio(app: &App, job: &Job, path: &std::path::Path, gen: &GenResult) -> anyhow::Result<()> {
    let file = InputFile::file(path).file_name(format!("{}.mp3", delivery::slug(&job.prompt)));
    app.bot
        .send_audio(job.chat_id, file)
        .title(truncate(&job.prompt, 60))
        .performer("Stable Audio Open Small")
        .caption(format!("seed {}", gen.seed))
        .reply_parameters(ReplyParameters::new(job.reply_to))
        .await?;
    Ok(())
}

async fn send_document(app: &App, job: &Job, path: &std::path::Path, gen: &GenResult) -> anyhow::Result<()> {
    let file = InputFile::file(path).file_name(format!("{}.wav", delivery::slug(&job.prompt)));
    app.bot
        .send_document(job.chat_id, file)
        .caption(format!(
            "{} — {:.1}s, seed {}",
            truncate(&job.prompt, 60),
            job.seconds,
            gen.seed
        ))
        .reply_parameters(ReplyParameters::new(job.reply_to))
        .await?;
    Ok(())
}

async fn bot_edit(app: &App, chat: teloxide::types::ChatId, message: teloxide::types::MessageId, text: String) -> Result<(), teloxide::RequestError> {
    app.bot.edit_message_text(chat, message, text).await.map(|_| ())
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(n).collect();
        t.push('…');
        t
    }
}
