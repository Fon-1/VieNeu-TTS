"""Torch-free helpers for leading continuous-emotion tokens.

Kept separate from prompt_v3_turbo so the torch-free ONNX runtime can import
them without pulling in torch.
"""
from __future__ import annotations


def _config_value(config, name: str, default: int) -> int:
    if isinstance(config, dict):
        return int(config.get(name, default))
    return int(getattr(config, name, default))


def split_leading_emotion(phone_ids, config, style_token_id: int):
    """Move a leading continuous-emotion token into the prompt's style slot."""
    ids = list(phone_ids)
    emotion_ids = {
        _config_value(config, f"emotion_{i}_token_id", 8 + i)
        for i in range(4, 8)
    }
    if ids and ids[0] in emotion_ids:
        return ids.pop(0), ids
    return int(style_token_id), ids
