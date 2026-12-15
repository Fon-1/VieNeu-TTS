"""Teacher-forced emotion-tag sensitivity probe on neutral-reference rows.

For each happy/sad/angry target clip, substitute every continuous emotion tag and
measure audio teacher-forcing loss. Correct tags should rank ahead of incorrect tags;
this is a conditioning diagnostic, not perceptual acceptance.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "finetune")]

EMOTION_TOKEN = {"happy": 4, "sad": 5, "angry": 6}


def phone_emotion(phones: str):
    match = re.search(r"<\|emotion_([456])\|>", phones or "")
    return {v: k for k, v in EMOTION_TOKEN.items()}.get(int(match.group(1))) if match else None


def replace_emotion(phones: str, emotion: str) -> str:
    return re.sub(r"<\|emotion_[456]\|>", f"<|emotion_{EMOTION_TOKEN[emotion]}|>", phones, count=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--per-emotion", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    from vieneu_lora import V3TurboLoraDataset, compute_loss
    from vieneu_lora.model import forward_train, make_labels
    from vieneu_lora.lora import load_adapter

    rows = pq.read_table(args.train).to_pylist()
    rows = [r for r in rows if not r.get("ref_codes") and phone_emotion(r["phones"]) in EMOTION_TOKEN]
    chosen = []
    for emotion in EMOTION_TOKEN:
        chosen.extend([r for r in rows if phone_emotion(r["phones"]) == emotion][:args.per_emotion])
    if not chosen:
        raise SystemExit("No no-reference happy/sad/angry rows found")

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model = load_v3_turbo_checkpoint(args.base, subfolder="update").to(device).eval()
    load_adapter(model, args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(args.base, subfolder="update", trust_remote_code=True)
    results = collections.defaultdict(list)
    with torch.inference_mode():
        for row in chosen:
            source = phone_emotion(row["phones"])
            for tag in EMOTION_TOKEN:
                variant = dict(row)
                variant["phones"] = replace_emotion(row["phones"], tag)
                ds = V3TurboLoraDataset([variant], tokenizer, model.config, max_length=512)
                batch = ds.collate([ds[0]])
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    _, metrics = compute_loss(model, batch, initial_frame_count=12, initial_frame_boost=5, cb0_loss_weight=8)
                    text_labels, audio_labels = make_labels(batch, model.config)
                    speaker_emb = batch["speaker_emb"]
                    offsets = getattr(model, "emotion_speaker_offsets", None)
                    if offsets is not None:
                        eids = batch["emotion_id"].clamp_min(0)
                        speaker_emb = speaker_emb + offsets[eids] * (eids > 0).to(speaker_emb.dtype).unsqueeze(-1)
                    anchor_offset = None
                    anchor_offsets = getattr(model, "emotion_anchor_offsets", None)
                    if anchor_offsets is not None:
                        eids = batch["emotion_id"].clamp_min(0)
                        selected_anchor = anchor_offsets[eids]
                        anchor_offset = selected_anchor * (eids > 0).to(selected_anchor.dtype).unsqueeze(-1)
                    _, audio_logits = forward_train(model, batch["input_ids"][:, :-1], batch["attention_mask"][:, :-1],
                                                    text_labels, audio_labels, speaker_emb, anchor_offset)
                    keep = max(0, int(batch["prompt_len"][0]) - 1)
                    end = min(audio_labels.shape[1], keep + 12)
                    lab0 = audio_labels[0, keep:end, 0]
                    logits0 = audio_logits[0].reshape(1, -1, audio_logits[0].shape[-1])[0, keep:end]
                    first_loss = torch.nn.functional.cross_entropy(logits0.float(), lab0, ignore_index=-100).item()
                    first_acc = (logits0.argmax(-1) == lab0).float().mean().item()
                results[source].append((tag, float(metrics["audio_loss"]), float(first_loss), float(first_acc)))

    summary = {}
    for source, vals in results.items():
        means = {tag: sum(v[1] for v in vals if v[0] == tag) / sum(v[0] == tag for v in vals) for tag in EMOTION_TOKEN}
        first_means = {tag: sum(v[2] for v in vals if v[0] == tag) / sum(v[0] == tag for v in vals) for tag in EMOTION_TOKEN}
        first_acc = {tag: sum(v[3] for v in vals if v[0] == tag) / sum(v[0] == tag for v in vals) for tag in EMOTION_TOKEN}
        correct_first = sum(min(vals[i:i + len(EMOTION_TOKEN)], key=lambda x: x[1])[0] == source
                            for i in range(0, len(vals), len(EMOTION_TOKEN)))
        correct_first12 = sum(min(vals[i:i + len(EMOTION_TOKEN)], key=lambda x: x[2])[0] == source
                              for i in range(0, len(vals), len(EMOTION_TOKEN)))
        n = len(vals) // len(EMOTION_TOKEN)
        summary[source] = {"rows": n, "mean_audio_loss": means, "mean_first12_cb0_loss": first_means,
                           "mean_first12_cb0_acc": first_acc,
                           "correct_best": correct_first, "correct_best_rate": correct_first / max(1, n),
                           "correct_first12_best": correct_first12, "correct_first12_best_rate": correct_first12 / max(1, n),
                           "correct_minus_best_wrong": means[source] - min(v for k, v in means.items() if k != source),
                           "first12_correct_minus_best_wrong": first_means[source] - min(v for k, v in first_means.items() if k != source)}
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
