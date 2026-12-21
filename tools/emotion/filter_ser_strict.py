"""Filter ViSEC-style emotion rows by within-speaker SER agreement.

Keeps every neutral row. Keeps happy/sad/angry rows only when the target SER
probability is both high in absolute terms and above the same speaker's neutral
mean for that emotion. This is a noisy-data filter, not a perceptual label proof.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

TARGETS = {"happy", "sad", "angry"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--ser-scores", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--relative-threshold", type=float, default=0.2)
    ap.add_argument("--absolute-threshold", type=float, default=0.5)
    args = ap.parse_args(argv)

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    selection = {r["file_name"]: r for r in map(json.loads, args.selection.read_text(encoding="utf-8").splitlines()) if r}
    scores = []
    for line in args.ser_scores.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["file_name"] not in selection:
            continue
        row["speaker_id"] = selection[row["file_name"]].get("speaker_id")
        scores.append(row)

    by_speaker = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in scores:
        by_speaker[row["speaker_id"]][row["label"]].append(row)

    keep, dropped = set(), collections.Counter()
    for row in scores:
        emotion = row["label"]
        if emotion == "neutral":
            keep.add(row["file_name"])
            continue
        if emotion not in TARGETS or not by_speaker[row["speaker_id"]].get("neutral"):
            dropped[emotion] += 1
            continue
        neutral_mean = float(np.mean([x["ser_scores"][emotion] for x in by_speaker[row["speaker_id"]]["neutral"]]))
        target = float(row["ser_scores"][emotion])
        if target - neutral_mean > args.relative_threshold and target > args.absolute_threshold:
            keep.add(row["file_name"])
        else:
            dropped[emotion] += 1

    table = pq.read_table(args.train)
    rows = table.to_pylist()
    filtered = table.filter([row["file_name"] in keep for row in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(filtered, str(args.out), compression="zstd")
    out_rows = filtered.to_pylist()
    counts = collections.Counter(selection[row["file_name"]].get("emotion") for row in out_rows)
    summary = {
        "rows": len(out_rows), "input_rows": len(rows), "emotions": dict(counts), "dropped_targets": dict(dropped),
        "seconds": sum(float(row["duration"]) for row in out_rows),
        "relative_threshold": args.relative_threshold, "absolute_threshold": args.absolute_threshold,
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
