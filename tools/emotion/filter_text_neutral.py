"""Combine encoded emotion corpora while removing semantically emotional transcripts.

Rationale: if angry audio is paired with explicitly angry words, the model can learn
text semantics instead of the explicit emotion token. Keeping rows whose target text
emotion probability is low reduces that confounding. Scores are measurement artifacts,
not ground truth; inspect samples before relying on them.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

TARGET_TEXT_LABEL = {"happy": "Enjoyment", "sad": "Sadness", "angry": "Anger"}


def parse_pair(spec: str):
    if "=" not in spec:
        raise ValueError(f"expected name=path, got {spec}")
    return spec.split("=", 1)


def emotion_of(row) -> str:
    text = row.get("phones") or row.get("text") or row.get("file_name") or ""
    m = re.search(r"<\|emotion_([4567])\|>", text)
    return {None: "neutral", "4": "happy", "5": "sad", "6": "angry", "7": "whisper"}.get(
        m.group(1) if m else None, "neutral")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", action="append", required=True, help="name=encoded train.parquet; repeatable")
    ap.add_argument("--scores", action="append", required=True, help="name=text_emotion_scores.jsonl; repeatable")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-max", type=float, default=0.2)
    ap.add_argument("--other-min", type=float, default=0.4)
    ap.add_argument("--neutral-cap-per-source", type=int, default=100)
    ap.add_argument("--oversample", action="append", default=[], help="emotion=factor, repeatable")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    scores = {}
    for spec in args.scores:
        name, path = parse_pair(spec)
        scores[name] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                scores[name][row["file_name"]] = row

    oversample = {}
    for spec in args.oversample:
        emo, factor = parse_pair(spec)
        factor = float(factor)
        if factor < 1:
            raise ValueError("oversample factors must be >= 1")
        oversample[emo] = factor

    import pyarrow.parquet as pq
    out_rows, report = [], {}
    for spec in args.dataset:
        name, path = parse_pair(spec)
        rows = pq.read_table(path).to_pylist()
        neutral = [r for r in rows if emotion_of(r) == "neutral"]
        emotional = [r for r in rows if emotion_of(r) != "neutral"]
        random.Random(args.seed + sum(map(ord, name))).shuffle(neutral)
        if args.neutral_cap_per_source:
            neutral = neutral[:args.neutral_cap_per_source]

        kept, dropped = [], collections.Counter()
        missing = 0
        for row in emotional:
            emotion = emotion_of(row)
            if emotion not in TARGET_TEXT_LABEL:
                continue
            score_row = scores.get(name, {}).get(row.get("file_name", ""))
            if score_row is None:
                missing += 1
                dropped[f"{emotion}_missing_score"] += 1
                continue
            sc = score_row["scores"]
            label = TARGET_TEXT_LABEL[emotion]
            if float(sc.get(label, 1.0)) <= args.target_max and float(sc.get("Other", 0.0)) >= args.other_min:
                factor = oversample.get(emotion, 1.0)
                copies = int(factor)
                fractional = factor - copies
                if fractional and random.Random(args.seed + len(out_rows)).random() < fractional:
                    copies += 1
                for copy_idx in range(max(1, copies)):
                    copied = dict(row)
                    copied["source_dataset"] = name
                    copied["source_file_name"] = row.get("file_name")
                    copied["text_target_score"] = float(sc.get(label, 0.0))
                    copied["text_other_score"] = float(sc.get("Other", 0.0))
                    if copy_idx:
                        copied["file_name"] = f"{row.get('file_name')}#copy{copy_idx + 1}"
                    kept.append(copied)
            else:
                dropped[f"{emotion}_semantically_confounded"] += 1

        for row in neutral:
            row = dict(row)
            row["source_dataset"] = name
            row["source_file_name"] = row.get("file_name")
            kept.append(row)
        counts = collections.Counter(emotion_of(r) for r in kept)
        report[name] = {"input_rows": len(rows), "kept_rows": len(kept), "emotions": dict(counts),
                        "dropped": dict(dropped), "missing_scores": missing,
                        "seconds": sum(float(r.get("duration") or 0) for r in kept)}
        out_rows.extend(kept)

    if not out_rows:
        raise SystemExit("No rows selected")
    import pyarrow as pa
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out_rows), str(args.out))
    summary = {"rows": len(out_rows), "seconds": sum(float(r.get("duration") or 0) for r in out_rows),
               "target_max": args.target_max, "other_min": args.other_min,
               "neutral_cap_per_source": args.neutral_cap_per_source,
               "oversample": oversample, "sources": report}
    out_summary = args.out.with_suffix(".summary.json")
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
