"""Finish M2 with an isolated, fixed-membership CUDA ASR batch run."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import m2, m2_resume
from bench.asr_ct2 import fingerprint
from bench.metrics import atomic_json, digest

ORIGINAL_PROTOCOL = m2_resume.protocol
ORIGINAL_ASR_IDENTITY = m2_resume.asr_identity
BATCH_SIZE = 4


def batch_protocol():
    base = ORIGINAL_PROTOCOL()
    base.update(
        version="m2-cpu-tts-cuda-asr-batched-1", batch_size=BATCH_SIZE,
        batch_runner_sha256=digest(Path(__file__)),
        batch_decoder_sha256=digest(Path(__file__).with_name("m2_batch_decode.py")),
        batching="per run; windows sorted by (sample count, case id, part index); fixed groups on resume",
        order="reuse completed CPU TTS; validate; batched CUDA ASR only; report",
        supersedes="sequential ASR identity only; no previous ASR scores imported; no TTS changes",
    )
    return base


def batch_identity():
    return {**ORIGINAL_ASR_IDENTITY(), "batch_size": BATCH_SIZE,
            "implementation": "m2_batch_decode.BatchDecoder; greedy CT2 with original no-speech rule",
            "batching": batch_protocol()["batching"]}


def bind(batch_size):
    global BATCH_SIZE
    BATCH_SIZE = batch_size
    m2_resume.OUT = ROOT / f"bench/results/m2_asr_cuda_batch{batch_size}"
    m2_resume.protocol = batch_protocol
    m2_resume.asr_identity = batch_identity


def transcribe():
    from bench.m2_batch_decode import BatchDecoder, windows
    from bench.m2_metrics import score
    handles = m2_resume.asr_environment()
    identity = batch_identity()
    m2.locked(m2_resume.OUT / "asr_config.json", identity)
    manifest = m2_resume.verify_tts()
    m2.locked(m2_resume.OUT / "tts_records.json", manifest)
    cache = m2_resume.OUT / "transcript_cache" / fingerprint(identity)
    m2.locked(cache / "config.json", identity)
    decoder = None
    completed = 0
    for slug, _ in m2.VOICES:
        for mode in ("turbo", "nano"):
            run = m2.run_path(mode, slug)
            entries, jobs = {}, []
            for case_id in m2.load(run / "config.json")["case_ids"]:
                rec = m2.load(run / f"{case_id}.json")
                key = m2_resume.input_key(rec, manifest[f"{run.name}/{case_id}"], identity)
                dest = m2_resume.OUT / run.name / f"{case_id}.json"
                if dest.exists() and any(m2.load(dest).get(k) != v for k, v in key.items()):
                    raise RuntimeError(f"ASR input changed: {dest}")
                parts = windows(run / "audio" / f"{case_id}.wav") if rec["status"] == "ok" else []
                entries[case_id] = {"record": rec, "key": key, "dest": dest, "parts": [None] * len(parts)}
                for i, audio in enumerate(parts):
                    path = cache / "windows" / run.name / f"{case_id}_{i}.json"
                    part_key = {**key, "part": i, "samples": len(audio)}
                    if path.exists():
                        old = m2.load(path)
                        if any(old.get(k) != v for k, v in part_key.items()):
                            raise RuntimeError(f"ASR window identity changed: {path}")
                        entries[case_id]["parts"][i] = old["prediction"]
                    jobs.append((len(audio), case_id, i, audio, path, part_key))
            jobs.sort(key=lambda job: job[:3])
            for start in range(0, len(jobs), BATCH_SIZE):
                group = jobs[start:start + BATCH_SIZE]
                if all(entries[j[1]]["parts"][j[2]] is not None for j in group):
                    continue
                if decoder is None:
                    decoder = BatchDecoder(m2_resume.asr_model())
                began = time.perf_counter()
                predictions = decoder.decode([j[3] for j in group])
                elapsed = time.perf_counter() - began
                for job, prediction in zip(group, predictions):
                    _, case_id, part, _, path, key = job
                    if entries[case_id]["parts"][part] is None:
                        # Allocated batch wall-time, not an individual-file latency.
                        prediction["allocated_decode_seconds"] = elapsed / len(group)
                        atomic_json(path, {**key, "prediction": prediction,
                                          "batch_start": start, "batch_size_actual": len(group)})
                        entries[case_id]["parts"][part] = prediction
                print(f"BATCH{BATCH_SIZE} {run.name} windows={start + len(group)}/{len(jobs)} "
                      f"batch_seconds={elapsed:.2f}", flush=True)
            for case_id, entry in entries.items():
                if any(part is None for part in entry["parts"]):
                    raise RuntimeError(f"Incomplete ASR windows: {run.name}/{case_id}")
                if entry["dest"].exists():
                    completed += 1
                    continue
                parts = entry["parts"]
                prediction = {
                    "text": " ".join(p["text"] for p in parts).strip(), "segments": parts,
                    "allocated_decode_seconds": sum(p["allocated_decode_seconds"] for p in parts),
                }
                if entry["record"]["status"] != "ok":
                    prediction["reason"] = "synthesis_failed"
                atomic_json(cache / f"{entry['key']['audio_sha256']}.json",
                            {**entry["key"], "prediction": prediction})
                atomic_json(entry["dest"], {
                    **entry["key"], "prediction": prediction,
                    **score(entry["record"]["reference"], prediction["text"]),
                })
                completed += 1
            print(f"ASR batch complete {run.name}: {completed}/{len(manifest)} WAV", flush=True)


def report():
    validation = m2.load(m2_resume.OUT / "validation.json")
    if validation["batch_runner_sha256"] != digest(Path(__file__)):
        raise RuntimeError("Batch runner changed since validation")
    m2_resume.report()
    extra = (
        "\n## Tăng tốc chấm ASR\n"
        f"- Batch {BATCH_SIZE}, vẫn Whisper large-v3 CUDA int8_float16; cùng greedy beam=1, "
        "cắt đoạn tối đa 28s và quy tắc no-speech ban đầu.\n"
        "- Gom các cửa sổ có độ dài gần nhau, không ghép âm thanh hay dùng câu trước làm ngữ cảnh.\n"
        "- Identity/cache ASR mới cho toàn bộ 1.464 WAV; không trộn điểm từ lượt ASR tuần tự dở dang.\n"
        "- TTS/RTF/RSS giữ nguyên. Cache cửa sổ ghi từng batch để resume không mất cả run.\n"
        "- Probe batch 4 đạt 1,63× so với batch 1 trên 10 cửa sổ. Đây là phép thử nhỏ, "
        "không phải hệ số tăng tốc bảo đảm cho toàn bộ corpus.\n"
        "- Probe 9 WAV khớp nguyên văn 8/9 với lượt ASR cũ; truyện khác một từ "
        "ở cả batch 1 và batch 4. Không coi hai identity ASR là tương đương bit-for-bit.\n"
    )
    for path in (m2_resume.OUT / "README.md", m2_resume.LEAD_REPORT):
        path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")


def suite():
    m2_resume.prepare()
    m2_resume.verify_tts()
    m2_resume.validate()
    validation = m2.load(m2_resume.OUT / "validation.json")
    validation["batch_runner_sha256"] = digest(Path(__file__))
    atomic_json(m2_resume.OUT / "validation.json", validation)
    transcribe()
    report()


def main():
    m2.environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("suite", "transcribe", "report"))
    parser.add_argument("--batch-size", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    bind(args.batch_size)
    globals()[args.command]()


if __name__ == "__main__":
    main()
