"""Score transcript semantic emotion with a Vietnamese text classifier.

The scores are used to reduce text/prosody confounding in emotion training data.
They are classifier measurements, not ground truth; keep the original acoustic labels
and inspect samples after filtering.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "tunakite03/visobert-emotion-vietnamese-v2"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--transcripts", type=Path, required=True, help="jsonl with file_name/emotion/text fields")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=int, default=0, help="CUDA device index; use -1 for CPU")
    ap.add_argument("--emotions", default="happy,sad,angry", help="comma-separated rows to score")
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in args.transcripts.read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = set(args.emotions.split(","))
    rows = [r for r in rows if r.get("emotion") in wanted and (r.get("text") or "").strip()]
    if not rows:
        raise SystemExit("No rows to score")
    from transformers import pipeline
    clf = pipeline("text-classification", model=args.model, device=args.device, top_k=None,
                   batch_size=args.batch_size)
    outputs = clf([r["text"] for r in rows])
    with args.out.open("w", encoding="utf-8") as f:
        for row, output in zip(rows, outputs):
            scores = {x["label"]: float(x["score"]) for x in output}
            rec = {"file_name": row["file_name"], "emotion": row["emotion"], "text": row["text"],
                   "scores": scores, "classifier": args.model}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
