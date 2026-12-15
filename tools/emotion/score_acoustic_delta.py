"""Compare paired tagged/untagged synthesis on simple acoustic prosody features.

Reports within-pair deltas of duration, mean F0 (voiced), F0 range and RMS energy.
These complement the SER delta: they show the emotion token causally changes
prosody even when a SER classifier trained on acted English speech is unsure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def features(path: Path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    dur = len(wav) / sr
    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-12)
    # crude autocorrelation F0 per 40ms frame, 50% hop
    frame = int(0.04 * sr)
    hop = frame // 2
    f0s = []
    for start in range(0, len(wav) - frame, hop):
        seg = wav[start:start + frame]
        if np.sqrt(np.mean(seg ** 2)) < 0.02:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[frame - 1:]
        if ac[0] <= 1e-9:
            continue
        lo, hi = int(sr / 400), int(sr / 60)  # 60..400 Hz
        if hi >= len(ac):
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.3:
            f0s.append(sr / lag)
    f0s = np.asarray(f0s)
    return {
        "dur": dur,
        "rms": rms,
        "f0_mean": float(f0s.mean()) if len(f0s) else 0.0,
        "f0_p90": float(np.quantile(f0s, 0.9)) if len(f0s) else 0.0,
        "f0_p10": float(np.quantile(f0s, 0.1)) if len(f0s) else 0.0,
    }


def emotion_from_name(name: str):
    for emotion in ("happy", "sad", "angry", "whisper"):
        if f"_{emotion}_" in name:
            return emotion
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tagged-dir", type=Path, required=True)
    ap.add_argument("--untagged-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    rows = []
    for path in sorted(args.tagged_dir.glob("*.wav")):
        control = args.untagged_dir / path.name
        emotion = emotion_from_name(path.name)
        if not control.exists() or emotion is None:
            continue
        ft, fu = features(path), features(control)
        rows.append({"file": path.name, "emotion": emotion,
                     "d_dur": ft["dur"] - fu["dur"],
                     "d_rms": ft["rms"] - fu["rms"],
                     "d_f0_mean": ft["f0_mean"] - fu["f0_mean"],
                     "d_f0_range": (ft["f0_p90"] - ft["f0_p10"]) - (fu["f0_p90"] - fu["f0_p10"]),
                     "tagged": ft, "untagged": fu})

    summary = {"pairs": len(rows), "emotions": {}}
    for emotion in sorted({r["emotion"] for r in rows}):
        er = [r for r in rows if r["emotion"] == emotion]
        summary["emotions"][emotion] = {
            "pairs": len(er),
            "mean_d_dur": float(np.mean([r["d_dur"] for r in er])),
            "mean_d_rms": float(np.mean([r["d_rms"] for r in er])),
            "mean_d_f0_mean": float(np.mean([r["d_f0_mean"] for r in er])),
            "mean_d_f0_range": float(np.mean([r["d_f0_range"] for r in er])),
        }
    out = {"summary": summary, "rows": rows}
    text = json.dumps(out, ensure_ascii=False, indent=1) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
