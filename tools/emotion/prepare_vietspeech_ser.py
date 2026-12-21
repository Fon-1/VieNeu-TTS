"""Extract human-verified VietSpeech-SER gold clips for emotion training.

Source: https://huggingface.co/datasets/trungnq1999/VietSpeech-SER
Labels are CC-BY-NC-SA-4.0 (non-commercial/share-alike); audio/transcripts are
VietSpeech Apache-2.0. This extractor keeps provenance and quality flags explicit.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import random
from pathlib import Path

EMOTION_TAGS = {"happy": "<|emotion_4|>", "sad": "<|emotion_5|>", "angry": "<|emotion_6|>", "neutral": ""}


def csv_line(file_name: str, text: str) -> str:
    import io
    buf = io.StringIO()
    csv.writer(buf, delimiter="|", lineterminator="").writerow([file_name, text])
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, nargs="+", required=True, help="gold parquet files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-agreement", type=float, default=2 / 3)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--neutral-cap", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    import pyarrow.parquet as pq
    rows = []
    for path in args.gold:
        rows.extend(pq.read_table(path).to_pylist())

    def usable(row):
        return (row.get("emotion") in EMOTION_TAGS and not row.get("is_tts") and not row.get("not_vietnamese")
                and not row.get("no_speech") and row.get("audio_quality") == "good"
                and float(row.get("emotion_agreement") or 0) >= args.min_agreement
                and args.min_sec <= float(row.get("duration") or 0) <= args.max_sec
                and (row.get("transcript_gold") or "").strip())

    candidates = [r for r in rows if usable(r)]
    emotional = [r for r in candidates if r["emotion"] != "neutral"]
    neutral = [r for r in candidates if r["emotion"] == "neutral"]
    random.Random(args.seed).shuffle(neutral)
    neutral = neutral[:args.neutral_cap]
    selected = sorted(emotional + neutral, key=lambda r: (r["emotion"], r["id"]))
    if not emotional:
        raise SystemExit("No emotional rows pass the quality gates")

    raw = args.out / "raw_audio"
    if raw.exists():
        raise SystemExit(f"{args.out} already exists")
    raw.mkdir(parents=True)
    records = []
    for n, row in enumerate(selected, 1):
        audio = row["audio"]["bytes"]
        ext = Path(row["audio"].get("path") or "clip.flac").suffix or ".flac"
        file_name = f"{row['emotion']}_{n:04d}{ext}"
        (raw / file_name).write_bytes(audio)
        records.append({
            "id": row["id"], "emotion": row["emotion"], "duration": row["duration"],
            "file_name": file_name, "sha256": hashlib.sha256(audio).hexdigest(),
            "text": row["transcript_gold"].strip(), "speaker_gender": row.get("speaker_gender"),
            "speaker_age": row.get("speaker_age"), "dialect": row.get("dialect"),
            "speaking_style": row.get("speaking_style"), "emotion_agreement": row.get("emotion_agreement"),
            "confidence_mean": row.get("confidence_mean"), "valence_mean": row.get("valence_mean"),
            "arousal_mean": row.get("arousal_mean"), "audio_quality": row.get("audio_quality"),
            "transcript_status": row.get("transcript_status"), "stratum": row.get("stratum"),
        })

    with (args.out / "selection.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (args.out / "transcripts.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (args.out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("file_name|text\n")
        for rec in records:
            tag = EMOTION_TAGS[rec["emotion"]]
            text = f"{tag} {rec['text']}" if tag else rec["text"]
            f.write(csv_line(rec["file_name"], text) + "\n")
    counts = collections.Counter(r["emotion"] for r in records)
    summary = {
        "source": "https://huggingface.co/datasets/trungnq1999/VietSpeech-SER",
        "license": "labels CC-BY-NC-SA-4.0; audio/transcripts VietSpeech Apache-2.0",
        "rows": len(records), "emotions": dict(counts),
        "seconds": sum(float(r["duration"]) for r in records),
        "min_agreement": args.min_agreement, "min_sec": args.min_sec, "max_sec": args.max_sec,
        "neutral_cap": args.neutral_cap, "seed": args.seed,
    }
    (args.out / "selection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
