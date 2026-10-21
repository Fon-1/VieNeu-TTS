"""Estimate E1 by default; --execute authorizes sequential paid synthesis, resumable by WAV hash."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.emotion import el_client
from tools.emotion.e1_common import (
    BUDGET, CORPUS, OUT, atomic_json, checked_records, digest, load, plan, write_jsonl,
)


def generate(out, jobs, estimate):
    import numpy as np
    import soundfile as sf

    out.mkdir(parents=True, exist_ok=True)
    # An exclusive local lock prevents a second process from charging the same corpus.
    lock = out / "generation.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    try:
        protocol = {**estimate, "model": "eleven_v4", "language": "vi", "sample_rate": 48000,
                    "assignments": jobs, "seed": 20261022}
        protocol_path = out / "generation_protocol.json"
        if protocol_path.exists() and load(protocol_path) != protocol:
            raise RuntimeError("Generation protocol changed; do not mix paid runs")
        if not protocol_path.exists():
            atomic_json(protocol_path, protocol)
        records = checked_records(out, jobs)
        completed = {r["id"] for r in records}
        write_jsonl(out / "manifest.jsonl", records)
        if any(r["cost"] < 0 for r in records):
            raise RuntimeError("Unknown charge in saved clip; ask Lead before spending more")
        total = sum(r["cost"] for r in records)
        for index, job in enumerate(jobs):
            if job["id"] in completed:
                continue
            remaining = sum(j["estimated_cost"] for j in jobs if j["id"] not in completed)
            if total + remaining > BUDGET:
                raise RuntimeError(f"Budget gate: spent={total}, remaining_estimate={remaining}; ask Lead")
            request = out / "requests" / f"{job['id']}.json"
            if request.exists() and load(request)["status"] in ("started", "uncertain"):
                raise RuntimeError(f"Uncertain paid request {job['id']}; no automatic retry")
            atomic_json(request, {"id": job["id"], "status": "started"})
            try:
                audio, cost = el_client.synthesize(job["el_text"], job["voice_id"], seed=20261022 + index)
            except el_client.ElevenLabsError as exc:
                atomic_json(request, {"id": job["id"],
                                     "status": "uncertain" if exc.status >= 500 else "error",
                                     "http_status": exc.status, "reason": exc.reason})
                atomic_json(out / "halt.json", {"id": job["id"], "http_status": exc.status,
                                              "reason": exc.reason, "saved_credit": total})
                raise SystemExit(f"STOP {job['id']}: {exc}; saved credit={total}") from None
            except Exception as exc:
                # No exception body: a transport exception may carry request/credential data.
                atomic_json(request, {"id": job["id"], "status": "uncertain",
                                     "error_type": type(exc).__name__})
                raise SystemExit(f"STOP {job['id']}: uncertain request ({type(exc).__name__}); "
                                 f"saved credit={total}; ask Lead before retry") from None
            if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
                raise RuntimeError(f"Invalid paid audio {job['id']}; request left pending")
            wav = out / "wav" / f"{job['id']}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            tmp = wav.with_suffix(".tmp")
            sf.write(tmp, audio, 48000, format="WAV", subtype="PCM_16")
            tmp.replace(wav)
            rec = {**job, "sec": len(audio) / 48000, "cost": cost,
                   "sample_rate": 48000, "audio_sha256": digest(wav),
                   "model": "eleven_v4", "seed": 20261022 + index}
            atomic_json(out / "records" / f"{job['id']}.json", rec)
            records.append(rec)
            completed.add(job["id"])
            write_jsonl(out / "manifest.jsonl", records)
            atomic_json(request, {"id": job["id"], "status": "completed", "cost": cost})
            total += max(cost, 0)
            print(f"{len(completed)}/{len(jobs)} {job['id']} {job['voice']} "
                  f"seconds={rec['sec']:.2f} credit={cost} total_credit={total}", flush=True)
            if cost < 0 or total > BUDGET:
                raise RuntimeError("Unknown charge or budget exceeded; stop and ask Lead")
        atomic_json(out / "generation_summary.json",
                    {**estimate, "completed": len(records), "actual_credit": total,
                     "manifest_sha256": digest(out / "manifest.jsonl")})
        print(f"E1 generation complete: {len(records)} clips; total credit={total}", flush=True)
    finally:
        lock.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    jobs, estimate = plan(args.corpus)
    print(json.dumps(estimate, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        generate(args.out, jobs, estimate)


if __name__ == "__main__":
    main()
