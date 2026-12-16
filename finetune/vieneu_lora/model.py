"""Teacher-forcing forward pass and loss for VieNeu-TTS v3 Turbo.

The SDK ships the network for inference only (``VieNeuV3TurboForTTS``); this module adds
the training-time path on top of its public sub-modules:

    backbone  (``semantic_backbone``)  reads the whole 2-D sequence,
    acoustic decoder                    turns each backbone state into the next frame's
                                        text token + n_vq audio codes, one codebook at a time.

Position ``t`` of the backbone predicts row ``t+1``: the acoustic decoder is fed row
``t+1``'s own tokens as teacher input (text token, then codebooks 0..n_vq-2) and its
outputs are scored against that same row (codebooks 0..n_vq-1 and the text token,
which is where the model learns to emit EOS).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

IGNORE = -100


def corrupt_audio_context(
    input_ids: torch.LongTensor,
    prompt_len: torch.Tensor,
    audio_pad_token_id: int,
    dropout: float = 0.0,
    mode: str = "suffix",
    attention_mask: torch.Tensor | None = None,
) -> torch.LongTensor:
    """Hide generated-audio teacher context without changing labels.

    Emotion conditioning otherwise has a shortcut: after the first generated
    frames, the target codec prefix already carries the emotion, so the model
    can ignore the control token. ``suffix`` removes acoustic channels from a
    random generated cutoff onward for a random subset of rows; ``frame`` drops
    independent generated frames. Labels remain the clean target.
    """
    p = float(dropout)
    if p <= 0.0:
        return input_ids
    if not 0.0 <= p <= 1.0:
        raise ValueError("audio_context_dropout must be in [0, 1]")
    if mode not in {"suffix", "frame", "mixed"}:
        raise ValueError("audio_context_mode must be suffix, frame, or mixed")
    out = input_ids.clone()
    B, T = input_ids.shape[:2]
    pad = int(audio_pad_token_id)
    for b in range(B):
        start = max(0, int(prompt_len[b]))
        valid_len = int(attention_mask[b].sum()) if attention_mask is not None else T
        # The last valid row is EOS and already carries no audio. Choose corruptions
        # only across real generated codec frames, never in right-padding.
        end = min(valid_len - 1, T)
        if start >= end:
            continue
        do_suffix = mode == "suffix" or (mode == "mixed" and bool(torch.rand((), device=input_ids.device) < 0.5))
        if do_suffix:
            if torch.rand((), device=input_ids.device) < p:
                cutoff = int(torch.randint(start, end, (1,), device=input_ids.device).item())
                out[b, cutoff:end, 1:] = pad
        else:
            # Per-row rate uniform in [0, p]: rows span fully-clean (learn continuity
            # and quality) to fully-hidden (the token is the only emotion source, which
            # is exactly the generation-time condition). A single high fixed rate instead
            # leaves a copy shortcut in every row; a single low one never forces the token.
            rate = p * float(torch.rand((), device=input_ids.device).item())
            keep_prob = 1.0 - (rate if mode == "frame" else 0.5 * rate)
            drop = torch.rand((end - start,), device=input_ids.device) >= keep_prob
            if drop.any():
                idx = torch.nonzero(drop, as_tuple=False).flatten() + start
                out[b, idx, 1:] = pad
    return out


def forward_train(
    model,
    input_ids: torch.LongTensor,          # (B, T, n_vq+1) rows 0..T-1
    attention_mask: torch.Tensor,         # (B, T) bool
    text_labels: torch.LongTensor,        # (B, T) text token of row t+1  (IGNORE where masked)
    audio_labels: torch.LongTensor,       # (B, T, n_vq) audio codes of row t+1 (IGNORE where masked)
    speaker_emb: torch.Tensor,            # (B, 192)
    speaker_anchor_offset: Optional[torch.Tensor] = None,  # (B, H)
    contour: Optional[torch.Tensor] = None,   # (B, T, 3) per-row contour features
) -> Tuple[torch.Tensor, list]:
    """Return ``(text_logits (B*T, V_text), [audio_logits_ch (B*T, V_audio)] * n_vq)``."""
    cfg = model.config
    n_vq, H = int(cfg.n_vq), int(cfg.hidden_size)

    embeds = model._build_inputs_embeds(input_ids, speaker_emb=speaker_emb, speaker_anchor_offset=speaker_anchor_offset)
    proj = getattr(model, "contour_proj", None)
    if contour is not None and proj is not None:
        embeds = embeds + proj(contour.to(embeds.dtype))
    hidden = model.semantic_backbone(inputs_embeds=embeds, attention_mask=attention_mask,
                                     use_cache=False, return_dict=True).last_hidden_state
    B, T, _ = hidden.shape
    N = B * T
    ldtype = next(model.acoustic_decoder.parameters()).dtype

    # Acoustic decoder input: slot 0 = backbone state, slot 1 = next row's text token,
    # slots 2.. = next row's codebooks 0..n_vq-2 (teacher forcing).
    local_in = torch.zeros(N, n_vq + 1, H, dtype=ldtype, device=hidden.device)
    local_in[:, 0] = hidden.reshape(N, H).to(ldtype)
    txt = text_labels.reshape(N)
    local_in[:, 1] = model.text_embeddings(txt.masked_fill(txt < 0, int(cfg.pad_token_id))).to(ldtype)
    for ch in range(n_vq - 1):
        ids = audio_labels[:, :, ch].reshape(N)
        ok = (ids >= 0) & (ids < int(cfg.audio_vocab_size))
        emb = model.audio_embeddings[ch](ids.masked_fill(~ok, 0)).to(ldtype)
        local_in[:, ch + 2] = emb * ok.unsqueeze(-1)

    out = model.acoustic_decoder(local_in)                     # (N, n_vq+1, H)
    text_logits = model.text_lm_head(out[:, 0])
    audio_logits = [model.audio_lm_heads[ch](out[:, ch + 1]) for ch in range(n_vq)]
    return text_logits, audio_logits


def make_labels(batch: Dict[str, torch.Tensor], cfg) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Shift the sequence by one row and mask prompt / padding / non-audio rows."""
    ids, mask, plen = batch["input_ids"], batch["attention_mask"], batch["prompt_len"]
    text_labels = ids[:, 1:, 0].clone()
    audio_labels = ids[:, 1:, 1:].clone()
    for b in range(ids.shape[0]):
        keep_from = max(0, int(plen[b]) - 1)                 # first supervised row = first gen row
        text_labels[b, :keep_from] = IGNORE
        audio_labels[b, :keep_from] = IGNORE
    m = mask[:, 1:]
    text_labels = text_labels.masked_fill(~m, IGNORE)
    audio_labels = audio_labels.masked_fill(~m.unsqueeze(-1), IGNORE)
    audio_labels = audio_labels.masked_fill(audio_labels >= int(cfg.audio_vocab_size), IGNORE)  # EOS/pad rows
    return text_labels, audio_labels


def _conditioned_speaker_anchor(model, batch: Dict[str, torch.Tensor]):
    speaker_emb = batch["speaker_emb"]
    emotion_offsets = getattr(model, "emotion_speaker_offsets", None)
    if emotion_offsets is not None and "emotion_id" in batch:
        emotion_ids = batch["emotion_id"].clamp_min(0)
        selected = emotion_offsets[emotion_ids]
        speaker_emb = speaker_emb + selected * (emotion_ids > 0).to(selected.dtype).unsqueeze(-1)
    anchor_offset = None
    anchor_offsets = getattr(model, "emotion_anchor_offsets", None)
    if anchor_offsets is not None and "emotion_id" in batch:
        emotion_ids = batch["emotion_id"].clamp_min(0)
        selected_anchor = anchor_offsets[emotion_ids]
        anchor_offset = selected_anchor * (emotion_ids > 0).to(selected_anchor.dtype).unsqueeze(-1)
    return speaker_emb, anchor_offset


def _audio_loss_per_row(
    audio_logits,
    audio_labels: torch.LongTensor,
    batch: Dict[str, torch.Tensor],
    frame_count: int = 0,
) -> torch.Tensor:
    """Mean audio CE per batch row, optionally restricted to the first generated frames."""
    rows = []
    for ch, logits in enumerate(audio_logits):
        labels_ch = audio_labels[:, :, ch]
        per = F.cross_entropy(logits.float(), labels_ch.reshape(-1), ignore_index=IGNORE,
                              reduction="none").reshape(labels_ch.shape)
        valid = labels_ch != IGNORE
        if frame_count > 0:
            frame_valid = torch.zeros_like(valid)
            for b in range(labels_ch.shape[0]):
                keep_from = max(0, int(batch["prompt_len"][b]) - 1)
                end = min(labels_ch.shape[1], keep_from + int(frame_count))
                frame_valid[b, keep_from:end] = True
            valid = valid & frame_valid
        validf = valid.to(per.dtype)
        rows.append((per * validf).sum(dim=1) / validf.sum(dim=1).clamp_min(1.0))
    return torch.stack(rows).mean(dim=0)


def compute_loss(
    model,
    batch: Dict[str, torch.Tensor],
    text_loss_weight: float = 1.0,
    audio_loss_weight: float = 8.0,
    initial_frame_count: int = 0,
    initial_frame_boost: float = 1.0,
    cb0_loss_weight: float = 1.0,
    audio_context_dropout: float = 0.0,
    audio_context_mode: str = "suffix",
    contour_dropout: float = 0.0,
    emotion_contrastive_weight: float = 0.0,
    emotion_contrastive_margin: float = 0.25,
    emotion_contrastive_frame_count: int = 12,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weighted cross-entropy over the text channel and the n_vq audio codebooks.

    Returns ``(loss, metrics)`` where metrics holds the un-weighted text / audio losses
    and the top-1 accuracy of codebook 0 (a quick sanity signal: it should be well
    above chance from the very first step on a correct pipeline).
    """
    cfg = model.config
    text_labels, audio_labels = make_labels(batch, cfg)
    speaker_emb, anchor_offset = _conditioned_speaker_anchor(model, batch)
    train_input_ids = corrupt_audio_context(
        batch["input_ids"], batch["prompt_len"], int(cfg.audio_pad_token_id),
        audio_context_dropout, audio_context_mode, batch["attention_mask"],
    )
    contour = batch.get("contour")
    if contour is not None:
        contour = contour[:, :-1]
        if model.training:
            active_rows = torch.ones(contour.shape[0], dtype=torch.bool, device=contour.device)
            if contour_dropout > 0:
                drop_rows = torch.rand(contour.shape[0], device=contour.device) < contour_dropout
                contour = contour.masked_fill(drop_rows.unsqueeze(-1).unsqueeze(-1), 0.0)
                active_rows = ~drop_rows
            # Anticorrelated hiding: on contour-active rows the generated target context is
            # fully hidden, so pitch/energy prosody is ONLY available through the contour
            # pathway. Visible context would carry the same prosody in richer form, making
            # the contour redundant — the v9/v10 failure, where the projection shrank to zero.
            pad = int(cfg.audio_pad_token_id)
            for b in torch.nonzero(active_rows).flatten().tolist():
                start = int(batch["prompt_len"][b])
                valid_len = int(batch["attention_mask"][b].sum())
                end = min(valid_len - 1, train_input_ids.shape[1])
                if start < end:
                    train_input_ids[b, start:end, 1:] = pad
    text_logits, audio_logits = forward_train(
        model, train_input_ids[:, :-1], batch["attention_mask"][:, :-1],
        text_labels, audio_labels, speaker_emb, anchor_offset, contour,
    )
    N = text_labels.numel()
    text_loss = F.cross_entropy(text_logits.float(), text_labels.reshape(N), ignore_index=IGNORE)
    audio_losses = []
    audio_losses_weighted = []
    for ch, logits in enumerate(audio_logits):
        labels_ch = audio_labels[:, :, ch]
        audio_losses.append(F.cross_entropy(logits.float(), labels_ch.reshape(N), ignore_index=IGNORE))
        if initial_frame_count > 0 and initial_frame_boost != 1.0:
            per_pos = F.cross_entropy(logits.float(), labels_ch.reshape(N), ignore_index=IGNORE, reduction="none").reshape(labels_ch.shape)
            valid = (labels_ch != IGNORE).float()
            weights = valid.clone()
            for b in range(labels_ch.shape[0]):
                keep_from = max(0, int(batch["prompt_len"][b]) - 1)
                end = min(labels_ch.shape[1], keep_from + initial_frame_count)
                weights[b, keep_from:end] *= float(initial_frame_boost)
            denom = weights.sum().clamp_min(1.0)
            audio_losses_weighted.append((per_pos * weights).sum() / denom)
        else:
            audio_losses_weighted.append(audio_losses[-1])
    audio_loss = torch.stack(audio_losses).mean()
    channel_weights = torch.ones(len(audio_losses_weighted), device=audio_loss.device, dtype=audio_loss.dtype)
    channel_weights[0] = float(cb0_loss_weight)
    audio_loss_for_obj = (torch.stack(audio_losses_weighted) * channel_weights).sum() / channel_weights.sum()
    loss = (text_loss_weight * text_loss + audio_loss_weight * audio_loss_for_obj) / (text_loss_weight + audio_loss_weight)

    contrastive_loss = loss.new_zeros(())
    contrastive_gap = loss.new_zeros(())
    if emotion_contrastive_weight > 0 and "emotion_id" in batch:
        candidates = torch.tensor([
            int(getattr(cfg, "emotion_4_token_id")),
            int(getattr(cfg, "emotion_5_token_id")),
            int(getattr(cfg, "emotion_6_token_id")),
        ], device=loss.device)
        emotion_ids = batch["emotion_id"]
        emotional = torch.nonzero(torch.isin(emotion_ids, candidates), as_tuple=False).flatten()
        if emotional.numel():
            correct_per_row = _audio_loss_per_row(
                audio_logits, audio_labels, batch, emotion_contrastive_frame_count,
            )[emotional]
            correct_ids = emotion_ids[emotional]
            wrong_input_all = train_input_ids[emotional].clone()
            matches = wrong_input_all[:, :, 0].eq(correct_ids.unsqueeze(-1))
            token_positions = matches.to(torch.int64).argmax(dim=1)
            has_control = matches.any(dim=1)
            candidate_positions = correct_ids.unsqueeze(-1).eq(candidates.unsqueeze(0)).to(torch.int64).argmax(dim=1)
            in_candidates = correct_ids.unsqueeze(-1).eq(candidates.unsqueeze(0)).any(dim=1)
            usable = torch.nonzero(has_control & in_candidates, as_tuple=False).flatten()
            if usable.numel():
                offsets = torch.randint(1, len(candidates), (usable.numel(),), device=loss.device)
                wrong_ids = candidates[(candidate_positions[usable] + offsets) % len(candidates)]
                wrong_input = wrong_input_all[usable].clone()
                rows = torch.arange(usable.numel(), device=loss.device)
                wrong_input[rows, token_positions[usable], 0] = wrong_ids
                wrong_batch = {
                    k: v[emotional[usable]].clone()
                    for k, v in batch.items() if torch.is_tensor(v)
                }
                wrong_batch["input_ids"] = wrong_input
                wrong_batch["emotion_id"] = wrong_ids
                wrong_speaker, wrong_anchor = _conditioned_speaker_anchor(model, wrong_batch)
                wrong_contour = wrong_batch.get("contour")
                if wrong_contour is not None:
                    wrong_contour = wrong_contour[:, :-1]
                _, wrong_audio_logits = forward_train(
                    model, wrong_input[:, :-1], wrong_batch["attention_mask"][:, :-1],
                    text_labels[emotional[usable]], audio_labels[emotional[usable]],
                    wrong_speaker, wrong_anchor, wrong_contour,
                )
                wrong_per_row = _audio_loss_per_row(
                    wrong_audio_logits, audio_labels[emotional[usable]], wrong_batch,
                    emotion_contrastive_frame_count,
                )
                correct_rows = correct_per_row[usable]
                gap = wrong_per_row - correct_rows
                contrastive_gap = gap.mean()
                contrastive_loss = torch.relu(float(emotion_contrastive_margin) - gap).mean()
                loss = loss + float(emotion_contrastive_weight) * contrastive_loss

    with torch.no_grad():
        lab0 = audio_labels[:, :, 0].reshape(N)
        ok = lab0 != IGNORE
        acc0 = (audio_logits[0].argmax(-1)[ok] == lab0[ok]).float().mean().item() if ok.any() else 0.0
    return loss, {"text_loss": text_loss.item(), "audio_loss": audio_loss.item(),
                  "audio_loss_weighted": audio_loss_for_obj.item(), "acc_cb0": acc0,
                  "contrastive_loss": contrastive_loss.item(), "contrastive_gap": contrastive_gap.item()}
