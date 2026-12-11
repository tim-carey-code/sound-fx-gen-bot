#!/usr/bin/env python3
"""Download the gated Stable Audio Open Small weights into the HF cache.

Requires HF_TOKEN in the environment and one-time acceptance of the model
license at https://huggingface.co/stabilityai/stable-audio-open-small
"""
import os

from huggingface_hub import hf_hub_download

repo = os.environ.get("SFX_MODEL_REPO", "stabilityai/stable-audio-open-small")

for filename in ["model_config.json", "model.safetensors"]:
    print(f"downloading {repo}:{filename} ...")
    path = hf_hub_download(repo, filename=filename, repo_type="model")
    print(f"cached: {path}")

print("done — model is cached; the worker can now run offline")
