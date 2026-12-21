"""Merge prepared emotion dataset directories into one prepare_dataset.py input.

Each input must contain metadata.csv and raw_audio/. Files are copied with a source
prefix so same-named clips cannot collide. Input-specific license/provenance summaries
remain in their source directories; do not mix sources whose terms you cannot satisfy.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "finetune"))

from prepare_dataset import read_metadata  # noqa: E402


def csv_line(file_name: str, text: str) -> str:
    buf = StringIO()
    csv.writer(buf, delimiter="|", lineterminator="").writerow([file_name, text])
    return buf.getvalue()


def safe_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
    if not name:
        raise ValueError("empty source name")
    return name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", action="append", required=True, help="name=dataset_dir; repeatable")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{args.out} is not empty; pass --overwrite")
    raw = args.out / "raw_audio"
    if args.overwrite:
        shutil.rmtree(raw, ignore_errors=True)
        for name in ["metadata.csv", "merge_manifest.jsonl", "merge_summary.json"]:
            (args.out / name).unlink(missing_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    merged, sources = [], []
    for spec in args.input:
        if "=" not in spec:
            raise SystemExit(f"Expected name=path for --input, got {spec}")
        name, path_text = spec.split("=", 1)
        name = safe_name(name)
        ds = Path(path_text)
        rows = read_metadata(ds / "metadata.csv")
        count = 0
        for row in rows:
            src = ds / "raw_audio" / row["file_name"]
            if not src.is_file():
                print(f"  skip missing {src}", file=sys.stderr)
                continue
            file_name = f"{name}_{row['file_name']}"
            shutil.copy2(src, raw / file_name)
            merged.append({"source": name, "file_name": file_name, "text": row["text"]})
            count += 1
        sources.append({"name": name, "path": str(ds), "rows": count})
        print(f"{name}: copied {count} clips")

    with (args.out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("file_name|text\n")
        for row in merged:
            f.write(csv_line(row["file_name"], row["text"]) + "\n")
    with (args.out / "merge_manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"rows": len(merged), "sources": sources}
    (args.out / "merge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                                 encoding="utf-8")
    print(f"wrote {len(merged)} rows -> {args.out}")


if __name__ == "__main__":
    main()
