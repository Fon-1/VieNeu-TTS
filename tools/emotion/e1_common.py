"""Frozen E1 assignment, local checkpoints and budget calculation. No API calls."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORPUS = Path(__file__).with_name("corpus_e1.jsonl")
OUT = ROOT / "emotion_data/e1"
TAGS = {"happy": "[happy]", "sad": "[sad]", "angry": "[angry]",
        "whisper": "[whispers]", "neutral": ""}
TOKENS = {"happy": 4, "sad": 5, "angry": 6, "whisper": 7}
VOICES = [
    ("Laura", "FGY2WhTYpPnrIDTdsKH5", "F"),
    ("George", "JBFqnCBsd6RMkjVDRZzb", "M"),
    ("Alice", "Xb7hH8MSUJpSbSDYk0k2", "F"),
    ("Adam", "pNInz6obpgDQGcFmaJgB", "M"),
    ("Matilda", "XrExE9yKIg1WjnnlVkGX", "F"),
    ("Charlie", "IKne3meq5aSn9XLyUdCD", "M"),
    ("Jessica", "cgSgspJ2msm6clMCkdW9", "F"),
    ("Callum", "N2lVS1w4EtoT3dr4eOWO", "M"),
]
BUDGET = 15_000
RATE = 0.45


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
                   encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def plan(corpus=CORPUS):
    rows = read_jsonl(corpus)
    seen, texts, counts, jobs = set(), set(), Counter(), []
    for row in rows:
        ident, emotion, text = row["id"], row["emotion"], row["text"]
        if (not re.fullmatch(r"[a-z]+_\d{3}", ident) or ident in seen
                or emotion not in TAGS or not ident.startswith(emotion + "_")
                or not 50 <= len(text) <= 160 or text in texts
                or any(ch in text for ch in "\n\r|[]<>")):
            raise ValueError(f"Invalid or duplicate corpus row: {ident}")
        offset = list(TAGS).index(emotion) * 2
        voice, voice_id, gender = VOICES[(counts[emotion] + offset) % len(VOICES)]
        el_text = (TAGS[emotion] + " " + text).strip()
        jobs.append({**row, "voice": voice, "voice_id": voice_id, "gender": gender,
                     "el_text": el_text, "estimated_cost": math.ceil(len(el_text) * RATE)})
        counts[emotion] += 1
        seen.add(ident)
        texts.add(text)
    chars = sum(len(r["text"]) for r in rows)
    request_chars = sum(len(r["el_text"]) for r in jobs)
    estimate = sum(r["estimated_cost"] for r in jobs)
    if not jobs or chars > 30_000 or estimate > BUDGET:
        raise ValueError(f"Budget gate: text_chars={chars}, estimated_credit={estimate}; ask Lead")
    return jobs, {"clips": len(jobs), "counts": dict(counts), "text_characters": chars,
                  "request_characters_including_tags": request_chars,
                  "estimated_credit": estimate, "credit_per_character": RATE, "budget": BUDGET,
                  "voices": [list(v) for v in VOICES], "corpus_sha256": digest(corpus)}


def checked_records(out, jobs):
    """Resume only complete, matching checkpoints; never regenerate an orphan WAV."""
    records = []
    for job in jobs:
        rec_path = out / "records" / f"{job['id']}.json"
        wav = out / "wav" / f"{job['id']}.wav"
        if not rec_path.exists():
            if wav.exists():
                raise RuntimeError(f"Orphan WAV {job['id']}; inspect before any paid retry")
            continue
        rec = load(rec_path)
        if any(rec.get(k) != v for k, v in job.items()) or digest(wav) != rec["audio_sha256"]:
            raise RuntimeError(f"Checkpoint identity/hash mismatch: {job['id']}")
        records.append(rec)
    return records
