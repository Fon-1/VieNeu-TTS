"""Per-frame pitch/energy contour conditioning.

A tiny projection maps per-frame contour features ``(logf0_norm, loge_norm, voiced)``
into the model hidden size; the result is added to the backbone input embedding of the
row that predicts that frame. In training the contour is the target clip's true contour
(teacher conditioning); at inference a desired contour is supplied — per-frame guide
rails instead of a single prompt token, which is what generation-time neutral
self-reinforcement otherwise overwhelms.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

WEIGHTS = "contour_proj.safetensors"
CONFIG = "contour_proj.json"
N_FEATURES = 3


def attach_contour_proj(model):
    proj = getattr(model, "contour_proj", None)
    if proj is not None:
        return proj
    hidden = int(model.config.hidden_size)
    device = next(model.parameters()).device
    proj = torch.nn.Linear(N_FEATURES, hidden, bias=True).to(device)
    with torch.no_grad():
        proj.weight.zero_()
        proj.bias.zero_()
    model.contour_proj = proj
    return proj


def save_contour_proj(model, out):
    proj = getattr(model, "contour_proj", None)
    if proj is None:
        return
    from safetensors.torch import save_file
    out = Path(out)
    save_file({k: v.detach().cpu().contiguous() for k, v in proj.state_dict().items()},
              str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps({
        "version": 1, "hidden_size": int(proj.weight.shape[0]), "n_features": N_FEATURES,
    }, indent=2) + "\n", encoding="utf-8")


def load_contour_proj(model, out):
    out = Path(out)
    if not (out / WEIGHTS).exists():
        return
    from safetensors.torch import load_file
    proj = attach_contour_proj(model)
    sd = load_file(str(out / WEIGHTS))
    proj.load_state_dict(sd)
    return proj
