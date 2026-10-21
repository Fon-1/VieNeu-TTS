"""Train selected tied text-embedding rows without updating the frozen vocabulary.

A small delta parameter is shared by the input embedding and tied output head.
AdamW sees only the delta, so weight decay cannot move any unselected base row.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn.utils import parametrize

WEIGHTS = "token_rows.safetensors"
CONFIG = "token_rows.json"


class TokenRowDelta(torch.nn.Module):
    def __init__(self, weight, token_ids):
        super().__init__()
        self.register_buffer("token_ids", torch.tensor(token_ids, dtype=torch.long, device=weight.device))
        self.delta = torch.nn.Parameter(weight.new_zeros((len(token_ids), weight.shape[1])))

    def forward(self, weight):
        return weight.index_add(0, self.token_ids, self.delta.to(weight.dtype))


def attach_token_rows(model, token_ids):
    ids = list(token_ids)
    emb, head = model.text_embeddings, model.text_lm_head
    if (not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
            or min(ids) < 0 or max(ids) >= emb.num_embeddings):
        raise ValueError("train_token_ids must be distinct valid text vocabulary IDs")
    if parametrize.is_parametrized(emb, "weight") or parametrize.is_parametrized(head, "weight"):
        raise ValueError("Text weights already parametrized")
    if emb.weight is not head.weight or model.semantic_backbone.embed_tokens is not emb:
        raise ValueError("Expected shared text_embeddings, backbone embedding and text_lm_head")
    if emb.weight.requires_grad:
        raise ValueError("Do not combine train_token_ids with unfrozen text embedding/head weights")
    delta = TokenRowDelta(emb.weight, ids)
    parametrize.register_parametrization(emb, "weight", delta)
    parametrize.register_parametrization(head, "weight", delta)
    return delta


def token_rows(model):
    emb = model.text_embeddings
    if not parametrize.is_parametrized(emb, "weight"):
        return None
    row = emb.parametrizations.weight[0]
    return row if isinstance(row, TokenRowDelta) else None


def save_token_rows(model, out):
    row = token_rows(model)
    out = Path(out)
    if row is None:
        if (out / CONFIG).exists() or (out / WEIGHTS).exists():
            raise ValueError("Existing token-row checkpoint in a non-token-row adapter directory")
        return
    from safetensors.torch import save_file
    save_file({"delta": row.delta.detach().cpu().contiguous()}, str(out / WEIGHTS))
    (out / CONFIG).write_text(json.dumps({
        "version": 1, "token_ids": row.token_ids.tolist(),
        "embedding_shape": list(model.text_embeddings.weight.shape),
        "tied_text_head": True,
    }, indent=2) + "\n", encoding="utf-8")


def load_token_rows(model, out):
    out = Path(out)
    if not (out / CONFIG).exists():
        if (out / WEIGHTS).exists():
            raise ValueError("Token-row weights are missing their config")
        return
    from safetensors.torch import load_file
    cfg = json.loads((out / CONFIG).read_text(encoding="utf-8"))
    if (cfg["version"] != 1 or cfg["embedding_shape"] != list(model.text_embeddings.weight.shape)
            or cfg["tied_text_head"] is not True):
        raise ValueError("Token-row checkpoint incompatible with base model")
    saved = load_file(str(out / WEIGHTS))
    expected_shape = (len(cfg["token_ids"]), model.text_embeddings.embedding_dim)
    if set(saved) != {"delta"} or tuple(saved["delta"].shape) != expected_shape:
        raise ValueError("Invalid token-row delta shape/keys")
    if not torch.isfinite(saved["delta"]).all():
        raise ValueError("Non-finite token-row delta")
    row = attach_token_rows(model, cfg["token_ids"])
    with torch.no_grad():
        row.delta.copy_(saved["delta"].to(row.delta))
    row.delta.requires_grad_(False)  # load_adapter is for inference / merge, not training resume


def merge_token_rows(model):
    if token_rows(model) is None:
        return model
    # Both parametrizations share the original parameter. Remove the head WITHOUT
    # materializing first; otherwise a second materialization would add delta twice.
    parametrize.remove_parametrizations(model.text_lm_head, "weight", leave_parametrized=False)
    parametrize.remove_parametrizations(model.text_embeddings, "weight", leave_parametrized=True)
    model.text_lm_head.weight = model.text_embeddings.weight
    model.semantic_backbone.embed_tokens = model.text_embeddings
    return model
