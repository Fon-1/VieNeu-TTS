"""Trim E1 edges, score saved WAVs with Whisper, and build a multi-speaker dataset.

No synthesis and no paid requests. Acceptance is duration 3..15s after trimming,
CER <=10%, or <=20% for whisper. Original WAVs are never changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from bench.m2_metrics import score
from tools.emotion import asr_check
from tools.emotion.e1_common import (
    OUT, TAGS, TOKENS, VOICES, atomic_json, checked_records, digest, load, plan, write_jsonl,
)


def trim_edges(audio, sr=48000):
    """Relative 10ms RMS, -40dB from peak, 100ms padding. Preserve quiet whispers."""
    hop = max(1, sr // 100)
    starts = np.arange(0, len(audio), hop)
    if not len(starts):
        return audio, 0, 0
    rms = np.sqrt(np.add.reduceat(audio.astype(np.float64) ** 2, starts)
                  / np.minimum(hop, len(audio) - starts))
    threshold = max(float(rms.max()) * 0.01, 1e-5)
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        return audio[:0], 0, len(audio)
    start = max(0, int(starts[active[0]]) - sr // 10)
    end = min(len(audio), int(starts[active[-1]]) + hop + sr // 10)
    return audio[start:end], start, len(audio) - end


def accepted_result(sec, cer, emotion):
    threshold = 0.20 if emotion == "whisper" else 0.10
    reasons = []
    if not 3 <= sec <= 15:
        reasons.append("duration")
    if cer is None or not np.isfinite(cer) or cer > threshold:
        reasons.append("cer")
    return not reasons, reasons, threshold


def aggregate(rows):
    def group(items):
        scored = [r for r in items if r["score"] is not None]
        errors = sum(r["score"]["characters"]["errors"] for r in scored)
        chars = sum(r["score"]["characters"]["reference_length"] for r in scored)
        accepted = [r for r in items if r["accepted"]]
        acc_errors = sum(r["score"]["characters"]["errors"] for r in accepted)
        acc_chars = sum(r["score"]["characters"]["reference_length"] for r in accepted)
        return {"total": len(items), "accepted": len(accepted), "rejected": len(items) - len(accepted),
                "scored": len(scored), "cer": errors / chars if chars else None,
                "accepted_cer": acc_errors / acc_chars if acc_chars else None,
                "accepted_seconds": sum(r["sec"] for r in accepted),
                "reasons": dict(Counter(reason for r in items for reason in r["reasons"]))}
    return {"overall": group(rows),
            "by_emotion": {e: group([r for r in rows if r["emotion"] == e]) for e in TAGS},
            "by_emotion_voice": [
                {"emotion": e, "voice": v[0], **group([r for r in rows if r["emotion"] == e and r["voice"] == v[0]])}
                for e in TAGS for v in VOICES]}


def build_dataset(out, accepted):
    dataset = out / "dataset"
    audio_dir = dataset / "raw_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in accepted:
        name = r["id"] + ".wav"
        src, dest = out / "trimmed" / name, audio_dir / name
        if digest(src) != r["trimmed_sha256"]:
            raise RuntimeError(f"Accepted WAV changed: {r['id']}")
        if dest.exists() and digest(dest) != r["trimmed_sha256"]:
            raise RuntimeError(f"Dataset WAV changed: {r['id']}")
        if not dest.exists():
            shutil.copyfile(src, dest)
        token = TOKENS.get(r["emotion"])
        text = (f"<|emotion_{token}|> " if token is not None else "") + r["text"]
        rows.append([name, text])
    tmp = dataset / "metadata.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|", lineterminator="\n")
        writer.writerow(["file_name", "text"])
        writer.writerows(rows)
    dest = dataset / "metadata.csv"
    if dest.exists() and digest(dest) != digest(tmp):
        raise RuntimeError("Existing dataset metadata differs; inspect before replacing")
    tmp.replace(dest)
    write_jsonl(dataset / "provenance.jsonl", accepted)
    return len(rows)


def verify(out, device="auto", make_dataset=False):
    jobs, _ = plan()
    records = checked_records(out, jobs)
    if len(records) != len(jobs):
        raise RuntimeError(f"Generation incomplete: {len(records)}/{len(jobs)}")
    identity = {
        "manifest_sha256": digest(out / "manifest.jsonl"),
        "normalizer_sha256": digest(ROOT / "src/vieneu_utils/normalize_vi.py"),
        "metrics_sha256": digest(ROOT / "bench/m2_metrics.py"),
        "edit_metrics_sha256": digest(ROOT / "bench/metrics.py"),
        "asr_helper_sha256": digest(Path(asr_check.__file__)),
        "verifier_sha256": digest(Path(__file__)),
        "asr": "Whisper large-v3; beam=1; vi; no VAD; no previous-text context",
        "model_revision": asr_check.MODEL.name, "requested_device": device,
        "trim": "10ms RMS; relative -40dB; floor 1e-5; padding 100ms",
        "duration": [3, 15], "cer": 0.10, "whisper_cer": 0.20,
    }
    dest = out / "verification_protocol.json"
    if dest.exists() and load(dest) != identity:
        raise RuntimeError("Verification identity changed; do not mix cached ASR scores")
    if not dest.exists():
        atomic_json(dest, identity)
    model, results = None, []
    for rec in records:
        cached = out / "checks" / f"{rec['id']}.json"
        trimmed = out / "trimmed" / f"{rec['id']}.wav"
        if cached.exists():
            r = load(cached)
            if (any(r.get(k) != v for k, v in rec.items() if k != "sec")
                    or r["raw_sec"] != rec["sec"]
                    or (r["trimmed_sha256"] is not None and digest(trimmed) != r["trimmed_sha256"])):
                raise RuntimeError(f"Stale verification: {rec['id']}")
            results.append(r)
            continue
        audio, sr = sf.read(out / "wav" / f"{rec['id']}.wav", dtype="float32")
        if sr != 48000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid WAV header/samples: {rec['id']}")
        clip, lead, tail = trim_edges(audio, sr)
        sec = len(clip) / sr
        trimmed_hash = None
        if len(clip):
            trimmed.parent.mkdir(parents=True, exist_ok=True)
            sf.write(trimmed, clip, sr, subtype="PCM_16")
            trimmed_hash = digest(trimmed)
        scored, prediction, actual = None, "", None
        if 3 <= sec <= 15:
            if model is None:
                model = asr_check.load(device)
                print(f"ASR device={model.model.device} compute_type={model.model.compute_type}", flush=True)
            actual = {"device": model.model.device, "compute_type": model.model.compute_type}
            prediction = asr_check.transcribe(model, soxr.resample(clip, sr, 16000))
            scored = score(rec["text"], prediction)
        cer = scored["characters"]["rate"] if scored else None
        ok, reasons, threshold = accepted_result(sec, cer, rec["emotion"])
        # A duration rejection has no ASR evidence, not an observed CER failure.
        if scored is None:
            reasons = ["duration"]
        r = {**rec, "raw_sec": rec["sec"], "sec": sec, "trim_start_samples": lead,
             "trim_end_samples": tail, "trimmed_sha256": trimmed_hash,
             "prediction": prediction, "score": scored, "cer": cer,
             "accepted": ok, "reasons": reasons, "cer_threshold": threshold, "asr_actual": actual}
        atomic_json(cached, r)
        results.append(r)
        print(f"CHECK {len(results)}/{len(records)} {rec['id']} seconds={sec:.2f} "
              f"CER={cer} accepted={ok}", flush=True)
    accepted = [r for r in results if r["accepted"]]
    write_jsonl(out / "accepted.jsonl", accepted)
    write_jsonl(out / "rejected.jsonl", [r for r in results if not r["accepted"]])
    summary = aggregate(results)
    summary["actual_asr"] = [dict(device=d, compute_type=c) for d, c in sorted({
        (r["asr_actual"]["device"], r["asr_actual"]["compute_type"]) for r in results if r["asr_actual"]})]
    summary["verified_wav_hashes"] = len(records)
    summary["actual_credit"] = sum(r["cost"] for r in records)
    if make_dataset:
        summary["dataset_rows"] = build_dataset(out, accepted)
    atomic_json(out / "verification_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--build-dataset", action="store_true")
    args = ap.parse_args()
    verify(args.out, args.device, args.build_dataset)


if __name__ == "__main__":
    main()
