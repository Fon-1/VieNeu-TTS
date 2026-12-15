from __future__ import annotations
from typing import Optional
import torch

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


def build_prompt_2d(phonemes: str, ref_codes: Optional[torch.LongTensor], tokenizer, config, style_token_id: int=16, ref_phonemes: str='') -> torch.LongTensor:
    """Build the (T, n_vq+1) prompt: a style token, the phonemes, then optional ref rows.

    A leading ``<|emotion_N|>`` tag for N=4..7 is moved into the style slot so it
    uses the same global-conditioning position as the pretrained style token.
    ``ref_phonemes`` is unused.
    """
    tps = config.text_prompt_start_token_id
    tpe = config.text_prompt_end_token_id
    ref_slot = config.audio_ref_slot_token_id
    audio_pad = config.audio_pad_token_id
    n_vq = config.n_vq
    phone_ids = tokenizer.encode(phonemes, add_special_tokens=False)
    style_token_id, phone_ids = split_leading_emotion(phone_ids, config, style_token_id)
    text_token_ids = [style_token_id, tps] + phone_ids + [tpe]
    T_text = len(text_token_ids)
    text_rows = torch.full((T_text, n_vq + 1), audio_pad, dtype=torch.long)
    text_rows[:, 0] = torch.tensor(text_token_ids, dtype=torch.long)
    if ref_codes is None:
        return text_rows
    T_ref = int(ref_codes.shape[0])
    ref_rows = torch.full((T_ref, n_vq + 1), audio_pad, dtype=torch.long)
    ref_rows[:, 0] = ref_slot
    ref_rows[:, 1:] = ref_codes
    return torch.cat([text_rows, ref_rows], dim=0)
