"""Trainable emotion-conditioned offsets in projected speaker-anchor space.

Unlike raw x-vector offsets, these are added after ``xvec_proj``/LayerNorm, directly
to the vector broadcast onto every prompt and generation row. This is the strongest
global emotion-conditioning path in the current v3 Turbo architecture.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

WEIGHTS = "emotion_anchor_offsets.safetensors"
CONFIG = "emotion_anchor_offsets.json"


def attach_emotion_anchor_offsets(model):
    param = getattr(model, "emotion_anchor_offsets", None)
    if param is not None:
        return param
    dim = int(model.config.hidden_size)
    rows = int(getattr(model.config, "emotion_7_token_id", 15)) + 1
    device = getattr(model, "device", None) or next(model.parameters()).device
    param = torch.nn.Parameter(torch.zeros(rows, dim, device=device))
    model.emotion_anchor_offsets = param
    return param


def save_emotion_anchor_offsets(model, out):
    param = getattr(model, "emotion_anchor_offsets", None)
    if param is None:
        return
    from safetensors.torch import save_file
    out = Path(out)
    save_file({"offsets": param.detach().cpu().contiguous()}, str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps({"version": 1, "hidden_size": int(param.shape[1]), "rows": int(param.shape[0])}, indent=2) + "\n", encoding="utf-8")


def load_emotion_anchor_offsets(model, out):
    out = Path(out)
    if not (out / WEIGHTS).exists():
        return
    from safetensors.torch import load_file
    param = attach_emotion_anchor_offsets(model)
    saved = load_file(str(out / WEIGHTS))["offsets"]
    if tuple(saved.shape) != tuple(param.shape):
        raise ValueError(f"Emotion anchor offset shape {tuple(saved.shape)} != {tuple(param.shape)}")
    with torch.no_grad():
        param.copy_(saved.to(param))
    param.requires_grad_(False)
