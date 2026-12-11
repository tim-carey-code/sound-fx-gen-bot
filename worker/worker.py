#!/usr/bin/env python3
"""Inference worker for sound-fx-bot.

Keeps Stable Audio Open Small warm on the GPU and processes one request at a
time. Reads JSON lines on stdin, writes JSON lines (events + results) on
stdout. Everything noisy (torch/huggingface progress bars) goes to stderr and
is forwarded to the bot's logs by the Rust side.

Request:   {"id": "...", "prompt": "...", "seconds": 5.0, "seed": 123|null,
            "out_path": "/abs/path/out.wav"}
Response:  {"id": "...", "ok": true, "wav": "...", "seed": 123,
            "gen_ms": 4211, "sample_rate": 44100}
        or {"id": "...", "ok": false, "error": "..."}
Events:    {"event": "loading"|"loaded"|"ready", ...}
"""
import json
import os
import sys
import time

import numpy as np


# Keep the real stdout for the JSON protocol only; library chatter that uses
# print() (e.g. "No module named 'flash_attn'") goes to stderr instead.
_proto = sys.stdout
sys.stdout = sys.stderr


def emit(obj):
    _proto.write(json.dumps(obj, default=str) + "\n")
    _proto.flush()


def warmup(model, model_config, device, sample_rate):
    """Throwaway generation so the first real request isn't paying init costs."""
    import torch
    from einops import rearrange
    from stable_audio_tools.inference.generation import generate_diffusion_cond

    with torch.inference_mode():
        audio = generate_diffusion_cond(
            model,
            steps=8,
            cfg_scale=1.0,
            conditioning=[{"prompt": "click", "seconds_total": 1}],
            sample_size=int(model_config["sample_size"]),
            batch_size=1,
            sampler_type="pingpong",
            seed=0,
            device=device,
        )
        _ = rearrange(audio, "b d n -> d (b n)")
    if device == "cuda":
        torch.cuda.empty_cache()


def handle_request(req, model, model_config, device, sample_rate):
    import torch
    from einops import rearrange
    from stable_audio_tools.inference.generation import generate_diffusion_cond

    prompt = str(req["prompt"]).strip()
    seconds = float(req.get("seconds", 5.0))
    seconds = min(seconds, int(model_config["sample_size"]) / sample_rate)
    seed = req.get("seed")
    seed = int(seed) if seed is not None else int(np.random.randint(0, 2**32 - 1))
    out_path = str(req["out_path"])

    t0 = time.time()
    with torch.inference_mode():
        audio = generate_diffusion_cond(
            model,
            steps=8,
            cfg_scale=1.0,
            conditioning=[{"prompt": prompt, "seconds_total": seconds}],
            sample_size=int(model_config["sample_size"]),
            batch_size=1,
            sampler_type="pingpong",
            seed=seed,
            device=device,
        )
        audio = rearrange(audio, "b d n -> d (b n)").to(torch.float32)

        # The model renders its full context length; trim to the requested duration.
        n = int(round(seconds * sample_rate))
        if 0 < n < audio.shape[-1]:
            audio = audio[:, :n]

        peak = audio.abs().max().clamp(min=1e-9)
        audio = audio.div(peak).clamp(-1, 1).mul(32767).to(torch.int16).cpu().numpy()

    import soundfile as sf

    sf.write(out_path, audio.T, sample_rate, subtype="PCM_16")
    return {
        "ok": True,
        "wav": out_path,
        "seed": seed,
        "gen_ms": int((time.time() - t0) * 1000),
        "sample_rate": sample_rate,
        "seconds": seconds,
    }


def main():
    import torch
    from stable_audio_tools import get_pretrained_model

    repo = os.environ.get("SFX_MODEL_REPO", "stabilityai/stable-audio-open-small")
    half = os.environ.get("SFX_MODEL_HALF", "1") == "1"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    emit({"event": "loading", "msg": f"loading {repo} on {device} (half={half})"})
    model, model_config = get_pretrained_model(repo)
    model.to(device).eval().requires_grad_(False)
    if half and device == "cuda":
        model.to(torch.float16)

    sample_rate = int(model_config["sample_rate"])
    max_seconds = int(model_config["sample_size"]) / sample_rate

    emit({"event": "loaded", "msg": "warming up"})
    warmup(model, model_config, device, sample_rate)
    vram_mb = int(torch.cuda.memory_allocated() // (1024 * 1024)) if device == "cuda" else 0
    emit({
        "event": "ready",
        "device": device,
        "sample_rate": sample_rate,
        "max_seconds": max_seconds,
        "vram_mb": vram_mb,
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            emit({"id": None, "ok": False, "error": f"bad request json: {e}"})
            continue

        rid = req.get("id")
        try:
            result = handle_request(req, model, model_config, device, sample_rate)
            result["id"] = rid
            emit(result)
        except Exception as e:  # noqa: BLE001 - report any failure back to the bot
            emit({"id": rid, "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
