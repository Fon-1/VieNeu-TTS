"""Transcribe extracted emotion clips and build metadata.csv for prepare_dataset.py.

Input is a directory with ``raw_audio/`` and ``selection.jsonl`` from a source-specific
extractor. Whisper/faster-whisper transcripts are noisy measurement artifacts, not proof
of emotion quality; inspect rejected rows and a sample of accepted rows before training.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from io import StringIO
from pathlib import Path

EMOTION_TAGS = {
    "happy": "<|emotion_4|>",
    "sad": "<|emotion_5|>",
    "angry": "<|emotion_6|>",
    "neutral": "",
}


def csv_line(file_name: str, text: str) -> str:
    buf = StringIO()
    csv.writer(buf, delimiter="|", lineterminator="").writerow([file_name, text])
    return buf.getvalue()


def weighted_metrics(segments):
    total = sum(max(0.001, s.end - s.start) for s in segments) or 0.001
    avg_logprob = sum(s.avg_logprob * max(0.001, s.end - s.start) for s in segments) / total
    no_speech = max((s.no_speech_prob for s in segments), default=1.0)
    compression = max((s.compression_ratio for s in segments), default=0.0)
    return avg_logprob, no_speech, compression


def transcribe_files(records, dataset: Path, model_name: str, device: str, compute_type: str,
                     cpu_threads: int, beam_size: int):
    from faster_whisper import WhisperModel
    kwargs = {"device": device, "compute_type": compute_type}
    if device == "cpu":
        kwargs["cpu_threads"] = cpu_threads
    model = WhisperModel(model_name, **kwargs)
    for rec in records:
        path = dataset / "raw_audio" / rec["file_name"]
        import numpy as np
        import soundfile as sf
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != 16000:
            import soxr
            wav = soxr.resample(wav, sr, 16000).astype(np.float32)
        segments, info = model.transcribe(wav, language="vi", beam_size=beam_size,
                                          vad_filter=False, condition_on_previous_text=False)
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        avg_logprob, no_speech, compression = weighted_metrics(segments)
        yield {**rec, "text": text, "asr_duration": getattr(info, "duration", None),
               "avg_logprob": avg_logprob, "max_no_speech_prob": no_speech,
               "max_compression_ratio": compression,
               "segment_count": len(segments)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--model", default="large-v3", help="faster-whisper model name or local CT2 path")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--compute-type", default=None, help="default: int8_float16 on CUDA, int8 on CPU")
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--min-avg-logprob", type=float, default=-0.9)
    ap.add_argument("--max-no-speech", type=float, default=0.7)
    ap.add_argument("--max-compression-ratio", type=float, default=2.4)
    ap.add_argument("--min-chars", type=int, default=5)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true", help="append missing rows to an existing transcripts.jsonl")
    args = ap.parse_args(argv)

    dataset = args.dataset_dir
    selection = dataset / "selection.jsonl"
    if not selection.is_file():
        raise SystemExit(f"Missing {selection}")
    out_jsonl = dataset / "transcripts.jsonl"
    if out_jsonl.exists() and not (args.overwrite or args.resume):
        raise SystemExit(f"{out_jsonl} exists; pass --overwrite or --resume")
    records = [json.loads(line) for line in selection.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = {}
    if args.resume and out_jsonl.exists() and not args.overwrite:
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["file_name"]] = rec
    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    compute_type = args.compute_type or ("int8_float16" if device == "cuda" else "int8")
    todo = [rec for rec in records if rec["file_name"] not in existing]
    print(f"transcribing {len(todo)}/{len(records)} clips with {args.model} on {device}/{compute_type}", flush=True)

    results = dict(existing)
    t0 = time.perf_counter()
    mode = "a" if args.resume and not args.overwrite else "w"
    with out_jsonl.open(mode, encoding="utf-8") as out:
        for n, rec in enumerate(transcribe_files(todo, dataset, args.model, device, compute_type,
                                                 args.cpu_threads, args.beam_size), 1):
            results[rec["file_name"]] = rec
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} new rows ({time.perf_counter() - t0:.0f}s)", flush=True)

    all_records = []
    for rec in records:
        row = results[rec["file_name"]]
        reasons = []
        if len(row["text"]) < args.min_chars:
            reasons.append("empty_or_short_transcript")
        if row["avg_logprob"] < args.min_avg_logprob:
            reasons.append("low_avg_logprob")
        if row["max_no_speech_prob"] > args.max_no_speech:
            reasons.append("high_no_speech_prob")
        if row["max_compression_ratio"] > args.max_compression_ratio:
            reasons.append("high_compression_ratio")
        row["quality_reasons"] = reasons
        all_records.append(row)
    accepted = [rec for rec in all_records if not rec["quality_reasons"]]
    rejected = [rec for rec in all_records if rec["quality_reasons"]]
    with out_jsonl.open("w", encoding="utf-8") as out:
        for rec in all_records:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (dataset / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for rec in rejected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (dataset / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("file_name|text\n")
        for rec in accepted:
            tag = EMOTION_TAGS[rec["emotion"]]
            text = f"{tag} {rec['text']}" if tag else rec["text"]
            f.write(csv_line(rec["file_name"], text) + "\n")
    counts, rejected_counts = {}, {}
    for rec in accepted:
        counts[rec["emotion"]] = counts.get(rec["emotion"], 0) + 1
    for rec in rejected:
        rejected_counts[rec["emotion"]] = rejected_counts.get(rec["emotion"], 0) + 1
    summary = {"model": args.model, "device": device, "compute_type": compute_type,
               "rows": len(records), "accepted": len(accepted), "rejected": len(rejected),
               "accepted_by_emotion": counts, "rejected_by_emotion": rejected_counts,
               "thresholds": {"min_avg_logprob": args.min_avg_logprob,
                               "max_no_speech": args.max_no_speech,
                               "max_compression_ratio": args.max_compression_ratio,
                               "min_chars": args.min_chars},
               "seconds": time.perf_counter() - t0}
    (dataset / "transcription_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                                        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
