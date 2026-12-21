"""Select and extract balanced ViSEC clips for emotion LoRA data preparation.

Source: https://huggingface.co/datasets/Dennis290/ViSEC (declared CC-BY-4.0).
ViSEC has emotion/audio metadata but no transcripts; run transcribe_emotion_audio.py
next, then manually review rejects before training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from io import BytesIO
from pathlib import Path

EMOTION_TAGS = {
    "happy": "<|emotion_4|>",
    "sad": "<|emotion_5|>",
    "angry": "<|emotion_6|>",
    "neutral": "",
}


def load_rows(parquet_path: Path, min_sec: float, max_sec: float):
    import pyarrow.parquet as pq
    table = pq.read_table(parquet_path)
    rows = []
    for row in table.to_pylist():
        duration = float(row.get("duration") or 0)
        if row.get("emotion") not in EMOTION_TAGS or not (min_sec <= duration <= max_sec):
            continue
        source_name = row["path"].get("path") or ""
        clip_id = Path(source_name).stem
        rows.append({"id": clip_id, "source_name": source_name, "emotion": row["emotion"],
                     "duration": duration, "speaker_id": row.get("speaker_id"),
                     "accent": row.get("accent"), "gender": row.get("gender"),
                     "audio": row["path"]["bytes"]})
    return rows


def select_balanced(rows, per_class: int, seed: int, speaker_cap: int):
    selected, stats = [], {}
    for emotion in sorted(EMOTION_TAGS):
        xs = [r for r in rows if r["emotion"] == emotion]
        random.Random(seed + sum(map(ord, emotion))).shuffle(xs)
        counts, chosen = {}, []
        for row in xs:
            speaker = row.get("speaker_id")
            if speaker_cap and counts.get(speaker, 0) >= speaker_cap:
                continue
            counts[speaker] = counts.get(speaker, 0) + 1
            chosen.append(row)
            if len(chosen) >= per_class:
                break
        stats[emotion] = {"available": len(xs), "selected": len(chosen),
                          "speakers": len({r.get("speaker_id") for r in chosen}),
                          "seconds": sum(r["duration"] for r in chosen)}
        selected.extend(chosen)
    selected.sort(key=lambda r: (r["emotion"], r["id"]))
    return selected, stats


def write_selection(rows, out: Path, overwrite: bool):
    import shutil
    import soundfile as sf
    raw = out / "raw_audio"
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"{out} is not empty; pass --overwrite")
    if overwrite:
        shutil.rmtree(raw, ignore_errors=True)
        for name in ["selection.jsonl", "selection_summary.json", "transcripts.jsonl",
                     "rejected.jsonl", "metadata.csv", "transcription_summary.json"]:
            (out / name).unlink(missing_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.perf_counter()
    for n, row in enumerate(rows, 1):
        audio = row.pop("audio")
        wav, sr = sf.read(BytesIO(audio), dtype="float32", always_2d=True)
        duration = len(wav) / sr
        if abs(duration - row["duration"]) > 0.25:
            raise ValueError(f"Duration mismatch for {row['id']}: metadata {row['duration']}, wav {duration:.2f}")
        file_name = f"{row['emotion']}_{row['id']}.wav"
        (raw / file_name).write_bytes(audio)
        records.append({**row, "file_name": file_name, "sha256": hashlib.sha256(audio).hexdigest(),
                        "wav_seconds": duration, "sample_rate": sr})
        if n % 100 == 0 or n == len(rows):
            print(f"  extracted {n}/{len(rows)} ({time.perf_counter() - t0:.0f}s)")
    with (out / "selection.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--speaker-cap", type=int, default=5)
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    rows = load_rows(args.parquet, args.min_sec, args.max_sec)
    selected, stats = select_balanced(rows, args.per_class, args.seed, args.speaker_cap)
    print(json.dumps(stats, indent=1))
    records = write_selection(selected, args.out, args.overwrite)
    summary = {"source": "https://huggingface.co/datasets/Dennis290/ViSEC",
               "license": "CC-BY-4.0 (declared in dataset metadata)",
               "attribution": "ViSEC dataset / HUSTEP authors; see source dataset card",
               "rows": len(records), "seconds": sum(r["duration"] for r in records),
               "stats": stats, "per_class": args.per_class, "speaker_cap": args.speaker_cap,
               "seed": args.seed, "tags": EMOTION_TAGS}
    (args.out / "selection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                                     encoding="utf-8")
    print(f"wrote {len(records)} clips, {summary['seconds']/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
