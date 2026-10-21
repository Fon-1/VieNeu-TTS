"""Independent ASR v2 sidecars. Never rewrite TTS measurements or ASR v1."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OPTIONS = {
    "language": "vi", "task": "transcribe", "beam_size": 1, "best_of": 1,
    "temperature": 0, "condition_on_previous_text": False, "vad_filter": False,
    "without_timestamps": True, "max_new_tokens": None,
    "no_speech_threshold": 0.6, "log_prob_threshold": -1.0,
    "compression_ratio_threshold": 2.4,
}


def prepare_device(device):
    """Keep DLL directory handles alive for the lifetime of a Windows CUDA run."""
    handles = []
    if device == "cuda" and os.name == "nt":
        dirs = sorted((ROOT / "bench" / ".cache" / "asr-python" / "nvidia").glob("*/bin"))
        for directory in dirs:
            handles.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = os.pathsep.join(map(str, dirs)) + os.pathsep + os.environ.get("PATH", "")
    return handles


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def record_identity(record, protocol):
    return {"id": record["id"], "status": record["status"],
            "audio_sha256": record.get("audio_sha256"),
            "reference_sha256": fingerprint(record["reference"]),
            "source_text_sha256": fingerprint(record["text"]),
            "protocol_sha256": protocol}


def decode(model, wav, sr):
    import numpy as np
    import soxr
    from bench.metrics import asr_segments
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000).astype(np.float32)
    if wav.ndim != 1 or not np.isfinite(wav).all() or not wav.size:
        raise ValueError("ASR requires non-empty, finite mono audio")
    parts = []
    for audio in asr_segments(wav, 16000, max_seconds=28):
        segments, _ = model.transcribe(audio, **OPTIONS)
        segments = list(segments)
        parts.append({"seconds": len(audio) / 16000,
                      "text": " ".join(s.text.strip() for s in segments).strip(),
                      "tokens": sum(len(s.tokens) for s in segments)})
    return {"text": " ".join(p["text"] for p in parts).strip(), "segments": parts}


def transcribe(args):
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import soundfile as sf
    from bench.metrics import atomic_json, digest, score
    root = Path(args.model_dir)
    if not (root / "model.bin").is_file():
        raise ValueError("A downloaded, pinned CTranslate2 model directory is required")
    _dll_handles = prepare_device(args.device)
    compute_type = "int8_float16" if args.device == "cuda" else "int8"
    packages = ["faster-whisper", "ctranslate2", "numpy", "soxr", "soundfile",
                "tokenizers", "huggingface-hub", "av"]
    if args.device == "cuda" and os.name == "nt":
        packages += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-nvrtc-cu12"]
    identity = {
        "protocol": "asr-ct2-v2", "engine": "faster-whisper/CTranslate2",
        "model": "Whisper large-v3", "model_revision": root.name,
        "device": args.device, "device_index": 0, "compute_type": compute_type, "threads": args.threads,
        "accelerator": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True).splitlines()[0] if args.device == "cuda" else None,
        "workers": 1, "max_segment_seconds": 28,
        "padding": "faster-whisper standard 30-second mel context",
        "options": OPTIONS,
        "versions": {p: importlib.metadata.version(p) for p in packages},
        "artifacts": {p.name: digest(p) for p in sorted(root.iterdir()) if p.is_file()},
        "normalization": "NFC + casefold + punctuation-to-space; no number rewriting",
        "metrics_sha256": digest(Path(__file__).with_name("metrics.py")),
        "harness_sha256": digest(Path(__file__)),
    }
    protocol = fingerprint(identity)
    cache = Path(args.cache) / protocol
    cache.mkdir(parents=True, exist_ok=True)
    atomic_json(cache / "config.json", identity)
    model = None
    for run in args.runs:
        out = Path(run)
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        sidecars = out / "asr_ct2"
        cp = sidecars / "config.json"
        if cp.exists() and json.loads(cp.read_text(encoding="utf-8")) != identity:
            raise RuntimeError(f"ASR protocol changed: {cp}; do not mix scores")
        atomic_json(cp, identity)
        for case_id in config["case_ids"]:
            rec = json.loads((out / f"{case_id}.json").read_text(encoding="utf-8"))
            key = record_identity(rec, protocol)
            dest = sidecars / f"{case_id}.json"
            audio_path = out / "audio" / f"{case_id}.wav"
            if rec["status"] == "ok" and digest(audio_path) != key["audio_sha256"]:
                raise RuntimeError(f"Original WAV was modified: {audio_path}")
            if dest.exists():
                previous = json.loads(dest.read_text(encoding="utf-8"))
                if any(previous.get(k) != v for k, v in key.items()):
                    raise RuntimeError(f"ASR input identity changed: {dest}")
                continue
            reused = False
            if rec["status"] != "ok":
                prediction = {"text": "", "segments": [], "reason": "synthesis_failed"}
            else:
                cached = cache / f"{key['audio_sha256']}.json"
                if cached.exists():
                    prediction = json.loads(cached.read_text(encoding="utf-8"))
                    reused = True
                else:
                    if model is None:
                        from faster_whisper import WhisperModel
                        model = WhisperModel(str(root), device=args.device, compute_type=compute_type,
                                             cpu_threads=args.threads, num_workers=1,
                                             local_files_only=True)
                    wav, sr = sf.read(audio_path, dtype="float32")
                    started = time.perf_counter()
                    prediction = decode(model, wav, sr)
                    prediction["decode_seconds"] = time.perf_counter() - started
                    atomic_json(cached, prediction)
            hypothesis = prediction["text"]
            result = {**key, "cache_reused": reused, "prediction": prediction,
                      "asr": {"text": hypothesis, **score(rec["reference"], hypothesis),
                              "raw_source_score": score(rec["text"], hypothesis)}}
            atomic_json(dest, result)
            print(f"CT2 {out.name}/{case_id}: CER={result['asr']['characters']['rate']}"
                  f" cache={reused}", flush=True)


def attach_scores(target, records):
    scores = [r["asr"] for r in records]
    chars = sum(a["characters"]["reference_length"] for a in scores)
    words = sum(a["words"]["reference_length"] for a in scores)
    target["asr_cases"] = len(scores)
    for name, unit, field, denominator in (
        ("cer", "characters", "errors", chars), ("wer", "words", "errors", words),
        ("deletion_rate", "characters", "deletions", chars),
        ("insertion_rate", "characters", "insertions", chars),
    ):
        target[name] = sum(a[unit][field] for a in scores) / denominator if denominator else None


def report(args):
    from bench.metrics import atomic_json
    from bench.run import summary
    summaries = []
    identity = None
    for run in args.runs:
        out = Path(run)
        current = json.loads((out / "asr_ct2" / "config.json").read_text(encoding="utf-8"))
        if identity is not None and identity != current:
            raise ValueError("Cannot compare different ASR protocols")
        identity = current
        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        records = []
        for case_id in config["case_ids"]:
            rec = json.loads((out / "asr_ct2" / f"{case_id}.json").read_text(encoding="utf-8"))
            source = json.loads((out / f"{case_id}.json").read_text(encoding="utf-8"))
            key = record_identity(source, fingerprint(identity))
            if any(rec.get(k) != v for k, v in key.items()):
                raise ValueError(f"ASR sidecar is stale: {run}/{case_id}")
            rec["category"] = source["category"]
            records.append(rec)
        s = summary(out)
        attach_scores(s["all"], records)
        for category, stats in s["categories"].items():
            attach_scores(stats, [r for r in records if r["category"] == category])
        s["asr_protocol"] = fingerprint(identity)
        summaries.append(s)
    base = Path(args.output)
    atomic_json(base.with_suffix(".json"), {"asr": identity, "runs": summaries})
    lines = ["# CPU TTS / ASR v2", "",
             "ASR v1 giữ nguyên, không dùng làm kết luận chất lượng. ASR v2: Whisper large-v3,"
             f" CTranslate2 {identity['compute_type']} {identity['device']}; cùng cấu hình trước/sau."
             " CER/WER vẫn có nhiễu biểu diễn số. TTS luôn đo trên CPU, ASR chạy sau TTS.", "",
             "| Run/nhóm | N/ASR/lỗi | CER | WER | Xóa | Chèn | RTF tổng/active | RTF p50/p95 | TTFA p50/p95 s | RSS MiB |",
             "|---|---:|---:|---:|---:|---:|---|---|---|---:|"]
    def fmt(value):
        return "n/a" if value is None else f"{value:.4f}"
    for s in summaries:
        for category, a in [("all", s["all"]), *s["categories"].items()]:
            lines.append(f"| {s['phase']}/{s['mode']}/{category} | {a['cases']}/{a['asr_cases']}/{a['failures']} | "
                         f"{fmt(a['cer'])} | {fmt(a['wer'])} | {fmt(a['deletion_rate'])} | {fmt(a['insertion_rate'])} | "
                         f"{fmt(a['rtf_total'])}/{fmt(a['rtf_active'])} | {fmt(a['rtf_p50'])}/{fmt(a['rtf_p95'])} | "
                         f"{fmt(a['ttfa_p50'])}/{fmt(a['ttfa_p95'])} | {a['peak_rss_bytes']/2**20:.1f} |")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(base.with_suffix(".md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("transcribe")
    p.set_defaults(func=transcribe)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--cache", type=Path, default=ROOT / "bench" / ".cache" / "asr_ct2")
    p.add_argument("--runs", nargs="+", required=True)
    p = sub.add_parser("report")
    p.set_defaults(func=report)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
