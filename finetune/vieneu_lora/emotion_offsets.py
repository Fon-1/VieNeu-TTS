"""Trainable emotion-conditioned offsets in speaker-embedding space.

The v3 Turbo architecture adds ``xvec_proj(speaker_embedding)`` to every prompt and
generation row. A small additive offset therefore gives emotion tags a global
conditioning path without changing the exported backbone graphs: inference applies the
same offset before the existing speaker projection.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

WEIGHTS = "emotion_speaker_offsets.safetensors"
CONFIG = "emotion_speaker_offsets.json"


def attach_emotion_speaker_offsets(model, init=None):
    param = getattr(model, "emotion_speaker_offsets", None)
    if param is not None:
        return param
    dim = int(getattr(model.config, "speaker_embedding_dim", 192))
    rows = int(getattr(model.config, "emotion_7_token_id", 15)) + 1
    device = getattr(model, "device", None) or next(model.parameters()).device
    param = torch.nn.Parameter(torch.zeros(rows, dim, device=device))
    if init:
        with torch.no_grad():
            for token_id, value in init.items():
                param[int(token_id)].copy_(torch.as_tensor(value, dtype=param.dtype, device=param.device))
    model.emotion_speaker_offsets = param
    return param


def save_emotion_speaker_offsets(model, out):
    param = getattr(model, "emotion_speaker_offsets", None)
    if param is None:
        return
    from safetensors.torch import save_file
    out = Path(out)
    save_file({"offsets": param.detach().cpu().contiguous()}, str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps({
        "version": 1,
        "speaker_embedding_dim": int(getattr(model.config, "speaker_embedding_dim", 192)),
        "rows": int(param.shape[0]),
    }, indent=2) + "\n", encoding="utf-8")


def load_emotion_speaker_offsets(model, out):
    out = Path(out)
    if not (out / WEIGHTS).exists():
        return
    from safetensors.torch import load_file
    param = attach_emotion_speaker_offsets(model)
    saved = load_file(str(out / WEIGHTS))["offsets"]
    if tuple(saved.shape) != tuple(param.shape):
        raise ValueError(f"Emotion speaker offset shape {tuple(saved.shape)} != {tuple(param.shape)}")
    with torch.no_grad():
        param.copy_(saved.to(param))
    param.requires_grad_(False)
