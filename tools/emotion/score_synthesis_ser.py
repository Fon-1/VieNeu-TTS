"""Score paired tagged/untagged synthesis with a speech-emotion recognizer.

The key metric is causal within-pair delta: tagged target-emotion probability minus
untagged probability for the same voice/text/seed. Absolute labels are noisy across
Vietnamese TTS, so deltas matter more than raw predictions.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

LABELS = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad"}


def emotion_from_name(name: str):
    for emotion in ("happy", "sad", "angry", "neutral", "whisper"):
        if f"_{emotion}_" in name:
            return emotion
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tagged-dir", type=Path, required=True)
    ap.add_argument("--untagged-dir", type=Path, required=True)
    ap.add_argument("--model", default="superb/hubert-large-superb-er")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    import torch
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    extractor = AutoFeatureExtractor.from_pretrained(args.model)
    model = AutoModelForAudioClassification.from_pretrained(args.model).to(device).eval()
    id2label = {i: LABELS.get(model.config.id2label[i], model.config.id2label[i]) for i in sorted(model.config.id2label)}

    def load16(path):
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != 16000:
            wav = resample_poly(wav, 16000, sr).astype(np.float32)
        return wav

    def score(paths):
        waves = [load16(p) for p in paths]
        inputs = extractor(waves, sampling_rate=16000, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            probs = model(**inputs).logits.float().softmax(-1).cpu().numpy()
        return [{id2label[i]: float(prob[i]) for i in range(len(prob))} for prob in probs]

    rows = []
    for path in sorted(args.tagged_dir.glob("*.wav")):
        control = args.untagged_dir / path.name
        emotion = emotion_from_name(path.name)
        if not control.is_file() or emotion not in {"happy", "sad", "angry"}:
            continue
        tagged, untagged = score([path, control])
        row = {"file": path.name, "emotion": emotion,
               "tagged_scores": tagged, "untagged_scores": untagged,
               "target_delta": tagged[emotion] - untagged[emotion],
               "target_pred": max(tagged, key=tagged.get) == emotion,
               "untagged_target": untagged[emotion], "tagged_target": tagged[emotion]}
        rows.append(row)
    summary = {"pairs": len(rows), "emotions": {}}
    for emotion in ("happy", "sad", "angry"):
        vals = [r["target_delta"] for r in rows if r["emotion"] == emotion]
        if vals:
            summary["emotions"][emotion] = {
                "pairs": len(vals), "mean_delta": float(np.mean(vals)), "median_delta": float(np.median(vals)),
                "positive_rate": float(np.mean(np.asarray(vals) > 0)),
                "target_pred_rate": float(np.mean([r["target_pred"] for r in rows if r["emotion"] == emotion])),
            }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
