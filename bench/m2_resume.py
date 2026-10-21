"""Resume frozen M2 CPU TTS, then score in a separate CUDA ASR run.

Run: .venv/Scripts/python.exe bench/m2_resume.py suite
Never run another TTS/ASR job concurrently. m2.py and its protocol stay unchanged.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import m2

OUT = ROOT / "bench/results/m2_asr_cuda_int8_float16"
OVERLAY = ROOT / "bench/.cache/asr-python"
LEAD_REPORT = Path(r"C:\Users\darky\vieneu-lead\astra_m2.md")


def accelerator():
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=name,uuid,driver_version,memory.total",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    name, uuid, driver, memory = [s.strip() for s in result.stdout.strip().split(",")]
    if "RTX 3050" not in name:
        raise RuntimeError(f"Expected the Lead-approved RTX 3050, got {name}")
    return {"name": name, "uuid": uuid, "driver_version": driver, "memory_mib": int(memory)}


def protocol():
    from bench.metrics import digest
    return {
        "version": "m2-cpu-tts-cuda-asr-1",
        "tts_directory": str(m2.OUT), "tts_protocol_sha256": digest(m2.OUT / "protocol.json"),
        "tts_device": "cpu", "tts_harness": m2.load(m2.OUT / "protocol.json")["harness"],
        "asr_device": "cuda", "asr_device_index": 0, "asr_compute_type": "int8_float16",
        "accelerator": accelerator(), "asr_role": "measurement only, not product runtime",
        "order": "tests; CPU clone preflight; isolated CUDA smoke; all CPU TTS; CUDA ASR; report",
        "concurrent_tts_asr": False,
        "supersedes": "ASR CPU/int8 declaration only; original TTS protocol and hashes unchanged",
        "runner_sha256": digest(Path(__file__)),
    }


def verify_protocol():
    from bench.metrics import digest
    from bench.run import source_manifest
    stored = m2.load(OUT / "protocol.json")
    if stored != protocol():
        raise RuntimeError("Continuation identity changed; use a new ASR run directory")
    original = m2.load(m2.OUT / "protocol.json")
    if any(digest(ROOT / "bench" / p) != h for p, h in original["harness"].items()):
        raise RuntimeError("Frozen TTS harness changed")
    if source_manifest(m2.SOURCE) != original["source"] or source_manifest(ROOT / "src") != original["source"]:
        raise RuntimeError("Frozen/current TTS source changed")
    if digest(m2.OUT / "corpus.json") != original["corpus_sha256"]:
        raise RuntimeError("Frozen corpus changed")
    return stored


def prepare():
    m2.prepare()
    m2.locked(OUT / "protocol.json", protocol())
    verify_protocol()


def verify_tts(*, complete=True):
    """Validate checkpoints even for runs the frozen synthesizer skips entirely."""
    from bench.metrics import digest
    cases = m2.load(m2.OUT / "corpus.json")["cases"]
    protocol_hash = digest(m2.OUT / "protocol.json")
    manifest = {}
    for slug, _ in m2.VOICES:
        for mode in ("turbo", "nano"):
            run = m2.run_path(mode, slug)
            if not (run / "config.json").exists() and not complete:
                continue
            config = m2.load(run / "config.json")
            expected = {"mode": mode, "voice": dict(m2.VOICES)[slug],
                        "protocol_sha256": protocol_hash, "case_ids": [c["id"] for c in cases],
                        "reference_audio_sha256": digest(m2.OUT / "ngoc_linh_reference.wav")
                        if mode == "nano" and slug == "ngoc_linh" else None}
            if config != expected:
                raise RuntimeError(f"TTS config changed: {run}")
            runtime = m2.load(run / "runtime.json")
            if runtime["providers"] != ["CPUExecutionProvider"]:
                raise RuntimeError(f"Non-CPU TTS runtime: {run}")
            for i, case in enumerate(cases):
                path = run / f"{case['id']}.json"
                if not path.exists() and not complete:
                    continue
                rec = m2.load(path)
                if (any(rec[k] != v for k, v in case.items()) or rec["seed"] != m2.SEED + i
                        or rec["sample_rate"] != (48000 if mode == "turbo" else 24000)
                        or rec["status"] not in ("ok", "error")):
                    raise RuntimeError(f"TTS case identity changed: {path}")
                if rec["status"] == "ok":
                    if digest(run / "audio" / f"{case['id']}.wav") != rec["audio_sha256"]:
                        raise RuntimeError(f"WAV changed: {path}")
                manifest[f"{run.name}/{case['id']}"] = digest(path)
    return manifest


def asr_environment():
    # Called only in ASR children. Never put the overlay/CUDA DLLs in a TTS child.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    sys.path.insert(0, str(OVERLAY))
    paths = [OVERLAY / "nvidia" / package / "bin" for package in ("cublas", "cudnn", "cuda_nvrtc")]
    handles = [os.add_dll_directory(str(p)) for p in paths] if os.name == "nt" else []
    os.environ["PATH"] = os.pathsep.join([*(str(p) for p in paths), os.environ.get("PATH", "")])
    return handles


def asr_identity():
    from bench.asr_ct2 import OPTIONS
    from bench.metrics import digest
    continuation = verify_protocol()
    packages = ("faster-whisper", "ctranslate2", "numpy", "soxr", "soundfile", "tokenizers", "av",
                "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-nvrtc-cu12")
    return {
        "engine": "faster-whisper/CTranslate2", "model": "Whisper large-v3",
        "revision": m2.ASR_MODEL.name, "device": "cuda", "device_index": 0,
        "compute_type": "int8_float16", "threads": m2.THREADS, "workers": 1,
        "accelerator": continuation["accelerator"], "options": OPTIONS, "max_segment_seconds": 28,
        "artifacts": {p.name: digest(p) for p in sorted(m2.ASR_MODEL.iterdir()) if p.is_file()},
        "versions": {p: importlib.metadata.version(p) for p in packages},
        "tts_protocol_sha256": continuation["tts_protocol_sha256"],
        "continuation_protocol_sha256": digest(OUT / "protocol.json"),
        "normalization": "normalize_vietnamese on BOTH reference and hypothesis; <=4 tiếng separate",
    }


def asr_model():
    import ctranslate2
    from faster_whisper import WhisperModel
    if "int8_float16" not in ctranslate2.get_supported_compute_types("cuda", 0):
        raise RuntimeError("CUDA int8_float16 unsupported; no CPU fallback allowed")
    model = WhisperModel(str(m2.ASR_MODEL), device="cuda", device_index=0,
                         compute_type="int8_float16", cpu_threads=m2.THREADS,
                         num_workers=1, local_files_only=True)
    if model.model.device != "cuda" or model.model.compute_type != "int8_float16":
        raise RuntimeError("Unexpected actual ASR device/compute type")
    return model


def smoke():
    handles = asr_environment()
    import soundfile as sf
    from bench.asr_ct2 import decode, fingerprint
    from bench.metrics import atomic_json, digest
    identity = asr_identity()
    m2.locked(OUT / "asr_config.json", identity)
    path = m2.OUT / "ngoc_linh_reference.wav"
    if digest(path) != m2.load(m2.OUT / "reference.json")["audio_sha256"]:
        raise RuntimeError("Clone reference changed")
    model = asr_model()
    wav, sr = sf.read(path, dtype="float32")
    started = time.perf_counter()
    prediction = decode(model, wav, sr)
    if not prediction["text"].strip():
        raise RuntimeError("CUDA ASR smoke produced no text")
    atomic_json(OUT / "cuda_smoke.json", {
        "asr_protocol": fingerprint(identity), "audio_sha256": digest(path),
        "actual_device": model.model.device, "actual_compute_type": model.model.compute_type,
        "decode_seconds": time.perf_counter() - started, "prediction": prediction,
        "dll_directories": len(handles),
    })
    print(f"CUDA ASR smoke OK: {prediction['text']}", flush=True)


def input_key(rec, record_hash, identity):
    from bench.asr_ct2 import fingerprint
    return {"audio_sha256": rec.get("audio_sha256"), "record_sha256": record_hash,
            "reference_sha256": fingerprint(rec["reference"]), "asr_protocol": fingerprint(identity)}


def transcribe():
    handles = asr_environment()
    import soundfile as sf
    from bench.asr_ct2 import decode, fingerprint
    from bench.metrics import atomic_json
    from bench.m2_metrics import score
    identity = asr_identity()
    m2.locked(OUT / "asr_config.json", identity)
    manifest = verify_tts()
    m2.locked(OUT / "tts_records.json", manifest)
    cache = OUT / "transcript_cache" / fingerprint(identity)
    cache.mkdir(parents=True, exist_ok=True)
    m2.locked(cache / "config.json", identity)
    model = None
    for slug, _ in m2.VOICES:
        for mode in ("turbo", "nano"):
            run = m2.run_path(mode, slug)
            for case_id in m2.load(run / "config.json")["case_ids"]:
                rec = m2.load(run / f"{case_id}.json")
                dest = OUT / run.name / f"{case_id}.json"
                key = input_key(rec, manifest[f"{run.name}/{case_id}"], identity)
                if dest.exists():
                    if any(m2.load(dest).get(k) != v for k, v in key.items()):
                        raise RuntimeError(f"ASR input changed: {dest}")
                    continue
                prediction = {"text": "", "segments": [], "reason": "synthesis_failed"}
                reused = False
                if rec["status"] == "ok":
                    cached = cache / f"{rec['audio_sha256']}.json"
                    if cached.exists():
                        entry = m2.load(cached)
                        if (entry["asr_protocol"] != key["asr_protocol"]
                                or entry["audio_sha256"] != key["audio_sha256"]):
                            raise RuntimeError(f"ASR cache identity changed: {cached}")
                        prediction, reused = entry["prediction"], True
                    else:
                        if model is None:
                            model = asr_model()
                        wav, sr = sf.read(run / "audio" / f"{case_id}.wav", dtype="float32")
                        started = time.perf_counter()
                        prediction = decode(model, wav, sr)
                        prediction["decode_seconds"] = time.perf_counter() - started
                        atomic_json(cached, {"asr_protocol": key["asr_protocol"],
                                             "audio_sha256": key["audio_sha256"], "prediction": prediction})
                result = {**key, "prediction": prediction, "cache_reused": reused,
                          **score(rec["reference"], prediction["text"])}
                atomic_json(dest, result)
                print(f"ASR CUDA {run.name}/{case_id}: CER={result['characters']['rate']}", flush=True)


def report():
    from bench.asr_ct2 import fingerprint
    from bench.metrics import atomic_json, digest
    from bench.m2_metrics import score, summarize_scores
    continuation = verify_protocol()
    identity = m2.load(OUT / "asr_config.json")
    if identity["continuation_protocol_sha256"] != digest(OUT / "protocol.json"):
        raise RuntimeError("ASR continuation identity changed")
    manifest = verify_tts()
    if manifest != m2.load(OUT / "tts_records.json"):
        raise RuntimeError("TTS measurements changed since ASR")
    rows = []
    for slug, voice in m2.VOICES:
        for mode in ("turbo", "nano"):
            run = m2.run_path(mode, slug)
            records, scores = [], []
            for case_id in m2.load(run / "config.json")["case_ids"]:
                rec = m2.load(run / f"{case_id}.json")
                s = m2.load(OUT / run.name / f"{case_id}.json")
                key = input_key(rec, manifest[f"{run.name}/{case_id}"], identity)
                if any(s.get(k) != v for k, v in key.items()):
                    raise RuntimeError(f"Stale ASR score: {run.name}/{case_id}")
                checked = score(rec["reference"], s["prediction"]["text"])
                if any(s.get(k) != v for k, v in checked.items()):
                    raise RuntimeError(f"ASR score changed: {run.name}/{case_id}")
                records.append(rec)
                scores.append(s)
            good = [r for r in records if r["status"] == "ok"]
            story_index = next(i for i, r in enumerate(records) if r["id"] == "story_60")
            story = records[story_index]
            worst = sorted(zip(records, scores), key=lambda pair: pair[1]["characters"]["rate"] or 0,
                           reverse=True)[:3]
            rows.append({
                "voice": voice, "slug": slug, "mode": mode, "cases": len(records),
                "failures": len(records) - len(good), **summarize_scores(scores),
                "rtf": sum(r["seconds"] for r in good) / sum(r["duration"] for r in good) if good else None,
                "peak_rss_mib": max(r["rss"]["peak_rss"] for r in records) / 2**20,
                "story_seconds": story.get("duration"), "story_rtf": story.get("rtf"),
                "story_cer": scores[story_index]["characters"]["rate"],
                "worst_cases": [{"id": r["id"], "cer": s["characters"]["rate"],
                                 "wav": str(run / "audio" / f"{r['id']}.wav")} for r, s in worst],
            })
    validation = m2.load(OUT / "validation.json")
    if validation["pytest_exit_code"] or validation["runner_sha256"] != continuation["runner_sha256"]:
        raise RuntimeError("Missing successful validation for this runner")
    summary = {"rows": rows, "asr_protocol": fingerprint(identity), "audio_hashes_verified": True,
               "tts_records_verified": len(manifest), "protocol": continuation, "asr": identity}
    atomic_json(OUT / "summary.json", summary)
    test_summary = next(line for line in reversed((OUT / "pytest.log").read_text(encoding="utf-8").splitlines())
                        if " passed" in line)
    pct = lambda v: "n/a" if v is None else f"{v * 100:.2f}%"
    num = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = [
        "# Astra: M1.5 + M2, TTS CPU / chấm ASR CUDA", "",
        f"Hoàn tất {len(manifest):,} case, 12 run / 6 cặp giọng; đã xác minh hash WAV và checkpoint.",
        f"Lỗi sinh: {sum(r['failures'] for r in rows)}. Chưa nghe thủ công/MOS.", "",
        "## Thay đổi và kiểm thử",
        "- Runtime/apps/deploy chỉ CPU; Turbo ONNX fp32/int8, bỏ Torch/CUDA serving, Docker GPU và cuda extra.",
        "- Giữ module fine-tune và rep_history; normalizer tiếng Việt dùng chung trước G2P.",
        "- Đã sửa docstring merge/export/train trong finetune: checkpoint PyTorch cần export ONNX riêng.",
        f"- Full pytest: {test_summary}. Xem pytest.log và validation.json trong thư mục ASR mới.",
        "- Fine-tune cần Torch nên test tương ứng bị skip; chưa chạy training GPU hoặc build Docker.",
        "- Không sửa tools/novel, kết quả M1, harness/snapshot/protocol TTS cũ; không dùng các lệnh Git bị cấm.",
        "", "## Giao thức và identity",
        "- TTS: Ryzen 5600H, CPUExecutionProvider, ORT 6 threads, BLAS 1, từng model/giọng trong tiến trình riêng.",
        "- Turbo fp32 48 kHz; Nano 16 steps/CFG=3, 24 kHz; max_chars=140, warm-up=1, seed cố định, không watermark.",
        "- 121 case gốc + 1 truyện mới cho mỗi model/giọng. Tiếp tục checkpoint cũ, không sinh lại các case đã lưu.",
        f"- ASR đo lường, không phải runtime sản phẩm: Whisper large-v3 CUDA int8_float16 trên {identity['accelerator']['name']}.",
        "- ASR overlay bench/.cache/asr-python chỉ vào tiến trình ASR. Không chạy ASR đồng thời TTS khi đo RTF.",
        "- Smoke CUDA kết thúc trước TTS; chấm toàn corpus chỉ bắt đầu sau khi tất cả tiến trình TTS đã thoát.",
        "- Protocol TTS cũ vẫn ghi dự định ASR CPU/int8. Protocol tiếp tục thay thế riêng phần ASR, không sửa hash cũ.",
        f"- TTS protocol SHA256: `{continuation['tts_protocol_sha256']}`.",
        f"- ASR identity SHA256: `{fingerprint(identity)}`. Cache riêng theo identity, không dùng cache M1/CPU.",
        "- CER chuẩn hóa cả reference/hypothesis, micro-average câu >4 tiếng; câu ≤4 tiếng báo riêng, giữ cả ảo giác ASR.",
        "- RTF = tổng thời gian sinh / tổng thời lượng WAV. RSS = peak process lifetime, gồm model/warm-up/clone, không gồm ASR.",
        "- Đây là một lượt đo, có resume qua phiên khởi động lại, không phải kiểm định thống kê.",
        f"- Ngọc Linh Nano clone từ reference Turbo {m2.load(m2.OUT / 'reference.json')['seconds']:.2f}s (tối đa 5s), không denoise.",
        "- Reference này là giọng tổng hợp, không phải thu người thật. Tên preset chung không chứng minh cùng bản thu.",
        "", "| Giọng | Model | N >4 / ≤4 | CER >4 | CER ≤4 | RTF | RSS MiB | Lỗi |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['voice']} | {r['mode']} | {r['overall']['cases']} / {r['short_le4']['cases']} | "
                     f"{pct(r['overall']['cer'])} | {pct(r['short_le4']['cer'])} | {num(r['rtf'])} | "
                     f"{r['peak_rss_mib']:.0f} | {r['failures']} |")
    lines += ["", "## WAV truyện nghe đối chiếu", "Truyện cùng văn bản; thời lượng thực tế phụ thuộc model/giọng.",
              "| Giọng | Model | Giây | RTF | CER | WAV |", "|---|---|---:|---:|---:|---|"]
    for r in rows:
        wav = m2.run_path(r["mode"], r["slug"]) / "audio/story_60.wav"
        lines.append(f"| {r['voice']} | {r['mode']} | {num(r['story_seconds'])} | {num(r['story_rtf'])} | "
                     f"{pct(r['story_cer'])} | [{r['slug']}_{r['mode']}]({wav.as_posix()}) |")
    lines += ["", "## WAV cần nghe kiểm tra (3 CER cao nhất mỗi run)",
              "Bao gồm câu ngắn; CER cao có thể do TTS hoặc lỗi/ảo giác ASR, chưa phải kết luận nghe."]
    for r in rows:
        links = [f"[{w['id']}]({Path(w['wav']).as_posix()}) ({pct(w['cer'])})" for w in r["worst_cases"]]
        lines.append(f"- {r['voice']} / {r['mode']}: " + ", ".join(links))
    lines += ["", "## Giới hạn và LoRA",
              "CER đo nội dung, không đo độ giống giọng, độ tự nhiên hoặc cảm xúc. Chưa đánh giá nghe thủ công/MOS.",
              "Không so trực tiếp CER này với M1 vì normalizer/reference khác giao thức M1.",
              "`merge_lora.py` tạo checkpoint PyTorch safetensors, không phải backbone ONNX. Cần export",
              "prefill/decode_step/acoustic_cached, shared weights, heads/embeddings và config/tokenizer phù hợp,",
              "rồi kiểm chứng fp32/quantization. Graph phụ speaker/denoiser sao chép không chuyển đổi LoRA.",
              "Không triển khai export ONNX trong M2.", "",
              f"TTS/WAV/source/corpus: `{m2.OUT}`.", f"ASR/protocol/cache/summary/validation: `{OUT}`."]
    text = "\n".join(lines) + "\n"
    (OUT / "README.md").write_text(text, encoding="utf-8")
    LEAD_REPORT.write_text(text, encoding="utf-8")
    print("M2 report complete; all TTS records, WAV hashes and ASR scores verified.", flush=True)


def child(command):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), command], cwd=ROOT, check=True)


def validate():
    from bench.metrics import atomic_json, digest
    with (OUT / "pytest.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs"], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    atomic_json(OUT / "validation.json", {
        "pytest_exit_code": result.returncode, "command": "python -m pytest -q -rs",
        "runner_sha256": digest(Path(__file__)), "tts_device": "cpu", "asr_device": "cuda",
    })
    if result.returncode:
        raise RuntimeError("pytest failed; see continuation pytest.log")


def suite():
    prepare()
    print(f"Verified {len(verify_tts(complete=False))} existing TTS checkpoints.", flush=True)
    validate()
    m2.child("preflight")
    child("smoke")
    for slug, _ in m2.VOICES:
        for mode in ("turbo", "nano"):
            m2.child("synthesize", "--mode", mode, "--voice", slug)
    child("transcribe")
    child("report")


def main():
    m2.environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "smoke", "transcribe", "report", "suite"))
    args = parser.parse_args()
    globals()[args.command]()


if __name__ == "__main__":
    main()
