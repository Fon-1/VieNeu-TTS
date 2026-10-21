"""CPU benchmark: snapshot, synthesize, transcribe, report, compare.

Run from any directory: python bench/run.py --help. Results are resumable;
the corpus, source hashes, seed, threads and adapter settings are immutable.
"""
from __future__ import annotations

import argparse
import functools
import gc
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
sys.path.insert(0, str(ROOT))


def source_manifest(root):
    from bench.metrics import digest
    return {p.relative_to(root).as_posix(): digest(p)
            for package in ("vieneu", "vieneu_utils")
            for p in sorted((root / package).rglob("*"))
            if p.is_file() and p.suffix in (".py", ".json")}


def snapshot(args):
    from bench.metrics import atomic_json
    dest = Path(args.source_root)
    if dest.exists():
        raise SystemExit(f"Snapshot already exists: {dest}")
    for package in ("vieneu", "vieneu_utils"):
        shutil.copytree(ROOT / "src" / package, dest / package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.bak*"))
    atomic_json(dest / "manifest.json", source_manifest(dest))
    print(f"Snapshot frozen: {dest}", flush=True)


def settings(args):
    os.environ["HF_HOME"] = str(BENCH / ".cache" / "huggingface")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path.insert(0, str(Path(args.source_root).resolve()))


def synthesize(args):
    settings(args)  # must precede imports of NumPy/ORT/HF
    import numpy as np
    import soundfile as sf
    from bench.metrics import active_seconds, atomic_json, digest, rss_bytes
    from vieneu import Vieneu

    manifest_path = Path(args.corpus)
    corpus = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = corpus["cases"][:args.limit] if args.limit else corpus["cases"]
    if args.ids:
        ids = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in ids]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audio").mkdir(exist_ok=True)
    config = {
        "schema": 1, "phase": args.phase, "mode": args.mode, "seed": args.seed,
        "threads": args.threads, "blas_threads": 1, "voice_requested": args.voice,
        "corpus_sha256": digest(manifest_path), "case_ids": [c["id"] for c in cases],
        "source": source_manifest(Path(args.source_root)), "python": sys.version,
        "platform": platform.platform(), "active_threshold_db": -40.0,
        "versions": {p: importlib.metadata.version(p) for p in (
            "numpy", "onnxruntime", "sea-g2p", "soundfile", "soxr", "tokenizers")},
        "watermark": False, "max_chars": 140 if args.mode == "nano" else 256,
        "frame_block_adapter": int(args.mode[-1]) if args.mode in ("turbo8", "turbo0") else None,
        "stream_measurement": "first non-silent block at SDK boundary; iterator closed immediately",
    }
    cp = out / "config.json"
    if cp.exists() and json.loads(cp.read_text(encoding="utf-8")) != config:
        raise SystemExit("Run config changed. Use a NEW output directory, never mix baselines.")
    atomic_json(cp, config)
    todo = [c for c in cases if not (out / f"{c['id']}.json").exists()]
    if not todo:
        print("All synthesis cases already complete.", flush=True)
        return

    start = time.perf_counter()
    tts = Vieneu(mode="v3nano", threads=args.threads) if args.mode == "nano" else Vieneu(
        mode="v3turbo", backend="onnx", device="cpu", precision="fp32", threads=args.threads)
    load_seconds = time.perf_counter() - start
    voice = args.voice or tts._default_voice
    # Baseline wrapper swallows this knob. Bind it at the engine boundary,
    # without changing source or reimplementing text/chunking.
    has_block = "frame_block_n" in inspect.signature(tts.engine.infer).parameters
    if args.mode in ("turbo8", "turbo0"):
        if not has_block:
            raise RuntimeError("Legacy block baseline requested but engine no longer has that option.")
        tts.engine.infer = functools.partial(tts.engine.infer, frame_block_n=int(args.mode[-1]))
    elif args.mode == "turbo" and has_block:
        raise RuntimeError("Post-fix turbo requires the frame-block implementation to be removed.")

    options = {"voice": voice, "apply_watermark": False, "max_chars": config["max_chars"]}
    np.random.seed(args.seed)
    warm = dict(options, **({"seed": args.seed} if args.mode == "nano" else {}))
    tts.infer("Xin chào, đây là lượt làm nóng mô hình.", **warm)
    runtime = {"voice": voice, "sample_rate": tts.sample_rate, "load_seconds": load_seconds,
               "warmup_utterances": 1, "rss_after_load": rss_bytes(),
               "native_stream_frame_block": False if has_block else None}
    artifact_paths = set()
    for value in vars(tts.engine).values():
        model_path = getattr(value, "_model_path", None)
        if model_path:
            artifact_paths.add(Path(model_path))
    # Include external weights/heads/config/tokenizer, not just graph protobufs.
    for p in list(artifact_paths):
        artifact_paths.update(f for f in p.parent.iterdir()
                              if f.is_file() and f.suffix in (".data", ".npz", ".json"))
    runtime["artifacts"] = {str(p): digest(p) for p in sorted(artifact_paths)}
    atomic_json(out / "runtime.json", runtime)

    try:
        for case in todo:
            case_seed = args.seed + config["case_ids"].index(case["id"])
            record = {**case, "seed": case_seed, "sample_rate": tts.sample_rate}
            try:
                np.random.seed(case_seed)
                kwargs = dict(options, **({"seed": case_seed} if args.mode == "nano" else {}))
                start = time.perf_counter()
                wav = tts.infer(case["text"], **kwargs)
                elapsed = time.perf_counter() - start
                wav = np.asarray(wav, dtype=np.float32)
                if not np.isfinite(wav).all():
                    raise ValueError("Non-finite generated audio")
                duration = wav.size / tts.sample_rate
                active = active_seconds(wav, tts.sample_rate)
                audio_path = out / "audio" / f"{case['id']}.wav"
                sf.write(audio_path, wav, tts.sample_rate, subtype="FLOAT")
                record.update(seconds=elapsed, duration=duration, active_duration=active,
                              rtf=elapsed / duration if duration else None,
                              active_rtf=elapsed / active if active else None,
                              audio_sha256=digest(audio_path), rss=rss_bytes(), status="ok")
            except Exception as exc:
                record.update(status="error", error=f"{type(exc).__name__}: {exc}", rss=rss_bytes())

            # Reset RNG; timing begins before normalization/reference resolution.
            np.random.seed(case_seed)
            stream = None
            try:
                kw = dict(options)
                # Record baseline Nano's missing seed separately; don't pretend it was honored.
                if args.mode == "nano" and "seed" in inspect.signature(tts.infer_stream).parameters:
                    kw["seed"] = case_seed
                    record["stream_seed_honored"] = True
                elif args.mode == "nano":
                    record["stream_seed_honored"] = False
                start = time.perf_counter()
                stream = tts.infer_stream(case["text"], **kw)
                first = None
                for piece in stream:
                    if active_seconds(piece, tts.sample_rate) > 0:
                        first = time.perf_counter() - start
                        break
                record["ttfa_seconds"] = first
            except Exception as exc:
                record["stream_error"] = f"{type(exc).__name__}: {exc}"
                record["ttfa_seconds"] = None
            finally:
                if stream is not None:
                    stream.close()
            atomic_json(out / f"{case['id']}.json", record)
            print(json.dumps({"case": case["id"], "mode": args.mode, "status": record["status"],
                              "rtf": record.get("rtf"), "ttfa": record.get("ttfa_seconds")},
                             ensure_ascii=False), flush=True)
    finally:
        tts.close()


def transcribe(args):
    settings(args)
    import numpy as np
    import sherpa_onnx
    import soundfile as sf
    import soxr
    from bench.metrics import asr_segments, atomic_json, digest, score

    root = Path(args.asr_dir)
    paths = [root / "large-v3-encoder.int8.onnx", root / "large-v3-decoder.int8.onnx",
             root / "large-v3-tokens.txt"]
    identity = {"engine": "sherpa-onnx", "version": importlib.metadata.version("sherpa-onnx"),
                "threads": args.threads, "language": "vi", "task": "transcribe",
                "decoding": "greedy_search", "max_segment_seconds": 28,
                "artifacts": {str(p): digest(p) for p in paths},
                "normalization": "NFC + casefold + punctuation-to-space, no number/lexicon rewriting"}
    recognizer = None
    try:
        for run in args.runs:
            out = Path(run)
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            meta = out / "asr_config.json"
            if meta.exists() and json.loads(meta.read_text(encoding="utf-8")) != identity:
                raise RuntimeError("ASR identity changed; use a new run directory.")
            atomic_json(meta, identity)
            for case_id in config["case_ids"]:
                path = out / f"{case_id}.json"
                rec = json.loads(path.read_text(encoding="utf-8"))
                if "asr" in rec:
                    continue
                try:
                    if rec["status"] != "ok":
                        hypothesis = ""
                    else:
                        if recognizer is None:
                            recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                                encoder=str(paths[0]), decoder=str(paths[1]), tokens=str(paths[2]),
                                num_threads=args.threads, language="vi", task="transcribe",
                                decoding_method="greedy_search", provider="cpu")
                        wav, sr = sf.read(out / "audio" / f"{case_id}.wav", dtype="float32")
                        if sr != 16000:
                            wav = soxr.resample(wav, sr, 16000).astype(np.float32)
                        texts = []
                        for segment in asr_segments(wav, 16000):
                            stream = recognizer.create_stream()
                            stream.accept_waveform(16000, segment)
                            recognizer.decode_stream(stream)
                            texts.append(stream.result.text)
                        hypothesis = " ".join(texts).strip()
                    rec["asr"] = {"text": hypothesis, **score(rec["reference"], hypothesis),
                                  "raw_source_score": score(rec["text"], hypothesis)}
                    atomic_json(path, rec)
                    print(f"ASR {out.name}/{case_id}: CER={rec['asr']['characters']['rate']}", flush=True)
                except Exception as exc:
                    # Failure is not a perfect/empty ASR score. Retriable on resume.
                    rec["asr_error"] = f"{type(exc).__name__}: {exc}"
                    atomic_json(path, rec)
                    raise
    finally:
        del recognizer
        gc.collect()


def summary(run):
    import numpy as np
    out = Path(run)
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rows = [json.loads((out / f"{i}.json").read_text(encoding="utf-8"))
            for i in config["case_ids"] if (out / f"{i}.json").exists()]

    def aggregate(subset):
        good = [r for r in subset if r["status"] == "ok"]
        asr = [r["asr"] for r in subset if "asr" in r]
        chars = sum(a["characters"]["reference_length"] for a in asr)
        words = sum(a["words"]["reference_length"] for a in asr)
        times = [r["ttfa_seconds"] for r in subset if r.get("ttfa_seconds") is not None]
        rtfs = [r["rtf"] for r in good if r.get("rtf") is not None]
        total = sum(r["duration"] for r in good)
        active = sum(r["active_duration"] for r in good)
        elapsed = sum(r["seconds"] for r in good)
        return {
            "cases": len(subset), "failures": len(subset) - len(good), "asr_cases": len(asr),
            "cer": sum(a["characters"]["errors"] for a in asr) / chars if chars else None,
            "wer": sum(a["words"]["errors"] for a in asr) / words if words else None,
            "deletion_rate": sum(a["characters"]["deletions"] for a in asr) / chars if chars else None,
            "insertion_rate": sum(a["characters"]["insertions"] for a in asr) / chars if chars else None,
            "rtf_total": elapsed / total if total else None,
            "rtf_active": elapsed / active if active else None,
            "rtf_p50": float(np.percentile(rtfs, 50)) if rtfs else None,
            "rtf_p95": float(np.percentile(rtfs, 95)) if rtfs else None,
            "ttfa_p50": float(np.percentile(times, 50)) if times else None,
            "ttfa_p95": float(np.percentile(times, 95)) if times else None,
            "stream_failures": sum(r.get("ttfa_seconds") is None for r in subset),
            "peak_rss_bytes": max((r["rss"]["peak_rss"] for r in subset), default=0),
            "audio_seconds": total, "synthesis_seconds": elapsed,
        }

    return {"run": str(out), "phase": config["phase"], "mode": config["mode"],
            "corpus_sha256": config["corpus_sha256"], "expected_cases": len(config["case_ids"]),
            "all": aggregate(rows),
            "categories": {cat: aggregate([r for r in rows if r["category"] == cat])
                           for cat in sorted({r["category"] for r in rows})}}


def report(args):
    from bench.metrics import atomic_json
    summaries = [summary(r) for r in args.runs]
    base = Path(args.output)
    atomic_json(base.with_suffix(".json"), summaries)
    lines = ["# Đo CPU VieNeu", "",
             "CER/WER micro-average trên reference viết tay; không sửa cách ASR viết số. "
             "Active RTF dùng ngưỡng RMS -40 dBFS/10 ms, không phải neural VAD. "
             "TTFA đo ở SDK, không phải HTTP. Lỗi tổng hợp được chấm hypothesis rỗng.", "",
             "| Run/nhóm | N/ASR/lỗi | CER | WER | Xóa | Chèn | RTF tổng/active | RTF p50/p95 | TTFA p50/p95 (s) | RSS đỉnh MiB |",
             "|---|---:|---:|---:|---:|---:|---|---|---|---:|"]

    def fmt(x):
        return "n/a" if x is None else f"{x:.4f}"

    for s in summaries:
        for category, a in [("all", s["all"]), *s["categories"].items()]:
            lines.append(f"| {s['phase']}/{s['mode']}/{category} | {a['cases']}/{a['asr_cases']}/{a['failures']} | "
                         f"{fmt(a['cer'])} | {fmt(a['wer'])} | {fmt(a['deletion_rate'])} | {fmt(a['insertion_rate'])} | "
                         f"{fmt(a['rtf_total'])}/{fmt(a['rtf_active'])} | {fmt(a['rtf_p50'])}/{fmt(a['rtf_p95'])} | "
                         f"{fmt(a['ttfa_p50'])}/{fmt(a['ttfa_p95'])} | {a['peak_rss_bytes']/2**20:.1f} |")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(base.with_suffix(".md"), flush=True)


def suite(args):
    modes = ["turbo8", "turbo0", "nano"] if args.phase == "baseline" else ["turbo", "nano"]
    runs = []
    for mode in modes:
        out = Path(args.output) / f"{args.phase}_{mode}"
        runs.append(str(out))
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "synthesize",
               "--mode", mode, "--phase", args.phase, "--output", str(out),
               "--source-root", str(args.source_root), "--corpus", str(args.corpus),
               "--seed", str(args.seed), "--threads", str(args.threads)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        subprocess.run(cmd, check=True)
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "transcribe",
                    "--runs", *runs, "--asr-dir", str(args.asr_dir),
                    "--threads", str(args.threads)], check=True)
    report(argparse.Namespace(runs=runs, output=str(Path(args.output) / args.phase)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("snapshot", snapshot), ("synthesize", synthesize),
                     ("transcribe", transcribe), ("report", report), ("suite", suite)):
        p = sub.add_parser(name)
        p.set_defaults(func=fn)
        p.add_argument("--source-root", type=Path, default=ROOT / "src")
        if name in ("synthesize", "suite", "transcribe"):
            p.add_argument("--threads", type=int, default=6)
        if name in ("synthesize", "suite"):
            p.add_argument("--corpus", type=Path, default=BENCH / "corpus.json")
            p.add_argument("--phase", choices=("baseline", "m1"), default="baseline")
            p.add_argument("--seed", type=int, default=20261021)
            p.add_argument("--limit", type=int, default=0)
        if name == "synthesize":
            p.add_argument("--mode", choices=("turbo8", "turbo0", "turbo", "nano"), required=True)
            p.add_argument("--voice")
            p.add_argument("--ids")
        if name in ("transcribe", "suite"):
            p.add_argument("--asr-dir", type=Path, default=ROOT / "asr_models" / "whisper-large-v3-int8")
        if name in ("transcribe", "report"):
            p.add_argument("--runs", nargs="+", required=True)
        if name in ("synthesize", "suite", "report"):
            p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
