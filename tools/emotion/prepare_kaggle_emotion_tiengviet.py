"""Select Kaggle Emotion_TiengViet clips for emotion LoRA data preparation.

Source: https://www.kaggle.com/datasets/phamgiang102/emotion-tiengviet (declared Apache-2.0).
The dataset has folder emotion labels but no transcripts; run transcribe_emotion_audio.py next.
File names appear to be segmented online videos, so ``--group-cap`` limits dominance by one source video.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import soundfile as sf

EMOTION_TAGS = {
    "happy": "<|emotion_4|>",
    "angry": "<|emotion_6|>",
    "neutral": "",
}


def scan_rows(source: Path, min_sec: float, max_sec: float):
    rows = []
    for emotion in sorted(EMOTION_TAGS):
        for path in sorted((source / emotion).glob("*.wav")):
            info = sf.SoundFile(str(path))
            duration = len(info) / info.samplerate
            if not (min_sec <= duration <= max_sec):
                continue
            group = path.name.rsplit("_seg_", 1)[0]
            rows.append({"id": path.stem, "source_path": str(path), "emotion": emotion,
                         "duration": duration, "source_group": group,
                         "sample_rate": info.samplerate, "channels": info.channels})
    return rows


def select_balanced(rows, per_class: int, seed: int, group_cap: int):
    selected, stats = [], {}
    for emotion in sorted(EMOTION_TAGS):
        xs = [r for r in rows if r["emotion"] == emotion]
        random.Random(seed + sum(map(ord, emotion))).shuffle(xs)
        counts, chosen = {}, []
        for row in xs:
            group = row["source_group"]
            if group_cap and counts.get(group, 0) >= group_cap:
                continue
            counts[group] = counts.get(group, 0) + 1
            chosen.append(row)
            if len(chosen) >= per_class:
                break
        stats[emotion] = {"available": len(xs), "selected": len(chosen),
                          "source_groups": len({r["source_group"] for r in chosen}),
                          "seconds": sum(r["duration"] for r in chosen)}
        selected.extend(chosen)
    selected.sort(key=lambda r: (r["emotion"], r["id"]))
    return selected, stats


def write_selection(rows, out: Path, overwrite: bool):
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
        src = Path(row["source_path"])
        audio = src.read_bytes()
        file_name = f"{row['emotion']}_{n:04d}_{row['id'][-20:]}.wav"
        (raw / file_name).write_bytes(audio)
        records.append({k: v for k, v in row.items() if k != "source_path"} |
                       {"file_name": file_name, "sha256": hashlib.sha256(audio).hexdigest(),
                        "wav_seconds": row["duration"], "original_relpath": src.name})
        if n % 100 == 0 or n == len(rows):
            print(f"  copied {n}/{len(rows)} ({time.perf_counter() - t0:.0f}s)")
    with (out / "selection.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True, help="extracted SER_TiengViet directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-class", type=int, default=70)
    ap.add_argument("--group-cap", type=int, default=8)
    ap.add_argument("--min-sec", type=float, default=3.0)
    ap.add_argument("--max-sec", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    rows = scan_rows(args.source, args.min_sec, args.max_sec)
    selected, stats = select_balanced(rows, args.per_class, args.seed, args.group_cap)
    print(json.dumps(stats, indent=1))
    records = write_selection(selected, args.out, args.overwrite)
    summary = {"source": "https://www.kaggle.com/datasets/phamgiang102/emotion-tiengviet",
               "license": "Apache-2.0 (declared on dataset page)",
               "provenance_warning": "file names suggest segmented online videos; verify redistribution/training rights before release",
               "rows": len(records), "seconds": sum(r["duration"] for r in records),
               "stats": stats, "per_class": args.per_class, "group_cap": args.group_cap,
               "seed": args.seed, "tags": EMOTION_TAGS}
    (args.out / "selection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                                     encoding="utf-8")
    print(f"wrote {len(records)} clips, {summary['seconds']/60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
