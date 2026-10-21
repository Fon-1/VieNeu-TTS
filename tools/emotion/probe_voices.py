"""Probe ElevenLabs premade voices on Vietnamese emotional lines; keep the clean ones."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import asr_check  # noqa: E402
import el_client  # noqa: E402
from bench.m2_metrics import score  # noqa: E402


def cer(ref, hyp):
    c = score(ref, hyp)["characters"]
    return c["errors"] / max(c["reference_length"], 1)

VOICES = {
    "21m00Tcm4TlvDq8ikWAM": ("Rachel", "F"), "EXAVITQu4vr4xnSdxMaR": ("Sarah", "F"),
    "FGY2WhTYpPnrIDTdsKH5": ("Laura", "F"), "Xb7hH8MSUJpSbSDYk0k2": ("Alice", "F"),
    "XrExE9yKIg1WjnnlVkGX": ("Matilda", "F"), "cgSgspJ2msm6clMCkdW9": ("Jessica", "F"),
    "pFZP5JQG7iQjIQuC4Bku": ("Lily", "F"), "SAz9YHcvj6GT2YYXdXww": ("River", "N"),
    "JBFqnCBsd6RMkjVDRZzb": ("George", "M"), "pNInz6obpgDQGcFmaJgB": ("Adam", "M"),
    "IKne3meq5aSn9XLyUdCD": ("Charlie", "M"), "N2lVS1w4EtoT3dr4eOWO": ("Callum", "M"),
    "TX3LPaxmHKxFdv7VOQHJ": ("Liam", "M"), "bIHbv24MWmeRgasZH58o": ("Will", "M"),
    "cjVigY5qzO86Huf0OWal": ("Eric", "M"), "iP95p4xoKVk53GoZ742B": ("Chris", "M"),
    "nPczCjzI2devNBz1zQrb": ("Brian", "M"), "onwK4e9ZLuTAKqWW03F9": ("Daniel", "M"),
    "pqHfZKP75CvOlQylNhV4": ("Bill", "M"), "CwhRBWXzGAHq8TQ4Fs17": ("Roger", "M"),
}
LINES = [
    ("sad", "[sad] Mẹ ơi, con xin lỗi vì đã không về kịp để nhìn mẹ lần cuối."),
    ("angry", "[angry] Ngươi dám phản bội ta sau tất cả những gì ta đã làm cho ngươi sao?"),
]


def main():
    out = el_client.ROOT / "emotion_data" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    model = asr_check.load()
    rows, total = [], 0
    for vid, (name, g) in VOICES.items():
        for emo, line in LINES:
            try:
                audio, cost = el_client.synthesize(line, vid)
            except el_client.ElevenLabsError as e:
                print(name, emo, "ERROR", e); continue
            total += cost
            sf.write(out / f"{name}_{emo}.wav", audio, el_client.SAMPLE_RATE)
            hyp = asr_check.transcribe(model, soxr.resample(audio, el_client.SAMPLE_RATE, 16000))
            ref = line.split("] ", 1)[1]
            r = {"voice": name, "id": vid, "gender": g, "emotion": emo, "sec": round(len(audio) / 48000, 2),
                 "cer": round(cer(ref, hyp), 4), "hyp": hyp, "cost": cost}
            rows.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    (out / "probe.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total character cost", total)


if __name__ == "__main__":
    main()
