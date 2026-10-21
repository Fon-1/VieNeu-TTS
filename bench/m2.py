"""Frozen, resumable CPU-only six-voice comparison. Run: python bench/m2.py suite."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/m2_listen"
SOURCE = OUT / "source"
ASR_MODEL = ROOT / "bench/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478"
VOICES = [("adam", "Adam"), ("mai_anh", "Mai Anh"), ("my_duyen", "Mỹ Duyên"),
          ("truc_ly", "Trúc Ly"), ("duc_tri", "Đức Trí"), ("ngoc_linh", "Ngọc Linh")]
SEED, THREADS = 20261022, 6
REFERENCE = "Buổi sáng, ánh nắng dịu dàng chiếu qua khung cửa sổ nhỏ, đánh thức cả khu vườn."
STORY = """Chiều hôm ấy, Linh trở về ngôi làng bên sông sau nhiều năm xa cách. Con đường đất vẫn chạy quanh những hàng tre, nhưng chiếc cầu gỗ cũ đã được thay bằng một cây cầu mới. Cô dừng lại trước căn nhà nhỏ của bà, đưa tay chạm vào cánh cửa quen thuộc.

Trong bếp, nồi khoai đang tỏa hơi ấm. Bà ngẩng lên, mỉm cười như thể cô chỉ vừa đi chợ về. Không ai nói gì trong một lúc lâu. Linh đặt chiếc túi xuống, ngồi bên bà và nghe tiếng mưa bắt đầu rơi trên mái ngói.

Bà kể rằng cây xoài sau vườn năm nay sai quả. Đám trẻ hàng xóm thường đến xin hái, rồi giúp bà quét sân. Linh nhớ ngày còn bé, mình cũng từng đứng dưới gốc cây ấy, chờ một trái xoài chín rụng vào lòng bàn tay.

Khi mưa tạnh, hai bà cháu bước ra hiên. Mùi đất ẩm hòa với hương hoa nhài. Bên kia sông, những ô cửa lần lượt sáng đèn. Linh chợt hiểu rằng có những điều không cần tìm kiếm ở nơi xa. Chỉ cần trở về, ngồi xuống và lắng nghe, cô đã có thể tìm lại sự bình yên mà mình tưởng đã đánh mất."""


def environment():
    os.environ.update(HF_HOME=str(ROOT / "bench/.cache/huggingface"),
                      HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS=str(THREADS), NUMEXPR_NUM_THREADS="1")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(SOURCE if SOURCE.exists() else ROOT / "src"))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def locked(path, value):
    from bench.metrics import atomic_json
    value = json.loads(json.dumps(value, ensure_ascii=False))
    if path.exists() and load(path) != value:
        raise RuntimeError(f"Identity changed; use a new run directory: {path}")
    atomic_json(path, value)


def prepare():
    from bench.metrics import digest
    from bench.run import snapshot, source_manifest
    OUT.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        snapshot(SimpleNamespace(source_root=SOURCE))
    if load(SOURCE / "manifest.json") != source_manifest(SOURCE):
        raise RuntimeError("Frozen source has changed")
    if source_manifest(ROOT / "src") != source_manifest(SOURCE):
        raise RuntimeError("Current source differs from frozen M2 source")
    from vieneu_utils.normalize_vi import normalize_vietnamese
    original = ROOT / "bench/corpus.json"
    cases = [{"id": "story_60", "category": "story", "text": STORY}]
    cases += [{k: c[k] for k in ("id", "category", "text")} for c in load(original)["cases"]]
    for c in cases:
        # Fixed BEFORE generating anything. M1's hand-written references remain unchanged.
        c["reference"] = normalize_vietnamese(c["text"])
    locked(OUT / "corpus.json", {
        "original_sha256": digest(original), "cases": cases,
        "reference_policy": "shared normalize_vietnamese(source text), fixed before synthesis",
    })
    locked(OUT / "protocol.json", {
        "version": "m2-cpu-1", "seed": SEED, "threads": THREADS, "blas_threads": 1,
        "voices": VOICES, "device": "cpu", "turbo_precision": "fp32",
        "nano_steps": 16, "nano_cfg": 3., "max_chars_both": 140,
        "warmups": 1, "watermark": False, "asr_device": "cpu", "asr_compute_type": "int8",
        "reference_text": REFERENCE, "clone": "Nano Ngọc Linh from first 5s of fixed Turbo output; no denoise",
        "corpus_sha256": digest(OUT / "corpus.json"), "source": source_manifest(SOURCE),
        "harness": {p: digest(ROOT / "bench" / p) for p in ("m2.py", "m2_metrics.py", "metrics.py", "asr_ct2.py")},
        "python": sys.version,
        "versions": {p: importlib.metadata.version(p) for p in
                     ("numpy", "onnxruntime", "sea-g2p", "soundfile", "soxr", "tokenizers")},
    })


def make_tts(mode):
    from vieneu import Vieneu
    if mode == "nano":
        return Vieneu(mode="v3nano", threads=THREADS, steps=16, cfg=3.)
    return Vieneu(mode="v3turbo", backend="onnx", device="cpu", precision="fp32", threads=THREADS)


def artifacts(tts):
    from bench.metrics import digest
    sessions = []
    for v in vars(tts.engine).values():
        if getattr(v, "_model_path", None):
            sessions.append(v)
        session = getattr(v, "session", None)
        if session is not None and getattr(session, "_model_path", None):
            sessions.append(session)
    paths = set()
    for session in sessions:
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Non-CPU session: {session.get_providers()}")
        p = Path(session._model_path)
        paths.add(p)
        paths.update(f for f in p.parent.iterdir()
                     if f.is_file() and f.suffix in (".data", ".npz", ".json"))
    return {str(p): digest(p) for p in sorted(paths)}


def reference():
    import numpy as np
    import soundfile as sf
    from bench.metrics import atomic_json, digest
    if (OUT / "reference.json").exists():
        meta = load(OUT / "reference.json")
        if digest(OUT / "ngoc_linh_reference.wav") != meta["audio_sha256"]:
            raise RuntimeError("Clone reference changed")
        return
    tts = make_tts("turbo")
    try:
        np.random.seed(SEED - 1)
        wav = tts.infer(REFERENCE, voice="Ngọc Linh", apply_watermark=False, max_chars=140)
        sf.write(OUT / "ngoc_linh_reference_full.wav", wav, tts.sample_rate, subtype="FLOAT")
        clip = wav[:5 * tts.sample_rate]
        sf.write(OUT / "ngoc_linh_reference.wav", clip, tts.sample_rate, subtype="FLOAT")
        atomic_json(OUT / "reference.json", {
            "text": REFERENCE, "seed": SEED - 1, "seconds": len(clip) / tts.sample_rate,
            "full_seconds": len(wav) / tts.sample_rate,
            "audio_sha256": digest(OUT / "ngoc_linh_reference.wav"), "artifacts": artifacts(tts),
        })
    finally:
        tts.close()


def enroll(tts, mode, voice):
    if mode == "nano" and voice == "Ngọc Linh":
        tts.add_voice(voice, OUT / "ngoc_linh_reference.wav", denoise=False, save=False)
    else:
        tts.get_preset_voice(voice)  # no alias/default fallback in this comparison


def preflight():
    """Check real Nano cloning before spending hours on the paired corpus."""
    import numpy as np
    import soundfile as sf
    from bench.metrics import atomic_json, active_seconds
    reference()
    tts = make_tts("nano")
    try:
        enroll(tts, "nano", "Ngọc Linh")
        wav = tts.infer("Xin chào, đây là giọng Ngọc Linh được nhân bản.", voice="Ngọc Linh",
                        seed=SEED, max_chars=140, apply_watermark=False)
        assert len(wav) and np.isfinite(wav).all() and active_seconds(wav, tts.sample_rate) > 0
        sf.write(OUT / "ngoc_linh_nano_clone_probe.wav", wav, tts.sample_rate, subtype="FLOAT")
        atomic_json(OUT / "clone_preflight.json", {
            "status": "ok", "seconds": len(wav) / tts.sample_rate, "artifacts": artifacts(tts),
            "manual_listening": False,
        })
    finally:
        tts.close()


def run_path(mode, slug):
    return OUT / f"{slug}_{mode}"


def synthesize(mode, slug):
    import numpy as np
    import soundfile as sf
    from bench.metrics import atomic_json, active_seconds, digest, rss_bytes
    voice = dict(VOICES)[slug]
    out = run_path(mode, slug)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    cases = load(OUT / "corpus.json")["cases"]
    config = {"mode": mode, "voice": voice, "protocol_sha256": digest(OUT / "protocol.json"),
              "case_ids": [c["id"] for c in cases],
              "reference_audio_sha256": digest(OUT / "ngoc_linh_reference.wav")
              if mode == "nano" and slug == "ngoc_linh" else None}
    locked(out / "config.json", config)
    if all((out / f"{c['id']}.json").exists() for c in cases):
        return
    started = time.perf_counter()
    tts = make_tts(mode)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    enroll(tts, mode, voice)
    enroll_seconds = time.perf_counter() - started
    options = dict(voice=voice, apply_watermark=False, max_chars=140)
    try:
        np.random.seed(SEED)
        tts.infer("Xin chào, đây là lượt làm nóng mô hình.",
                  **options, **({"seed": SEED} if mode == "nano" else {}))
        atomic_json(out / "runtime.json", {
            "load_seconds": load_seconds, "enroll_seconds": enroll_seconds,
            "sample_rate": tts.sample_rate, "rss_after_warmup": rss_bytes(),
            "artifacts": artifacts(tts), "providers": ["CPUExecutionProvider"],
        })
        for i, case in enumerate(cases):
            dest = out / f"{case['id']}.json"
            if dest.exists():
                old = load(dest)
                if old["status"] == "ok" and digest(out / "audio" / f"{case['id']}.wav") != old["audio_sha256"]:
                    raise RuntimeError(f"WAV changed: {dest}")
                continue
            seed = SEED + i
            rec = {**case, "seed": seed, "sample_rate": tts.sample_rate}
            try:
                np.random.seed(seed)
                started = time.perf_counter()
                wav = np.asarray(tts.infer(case["text"], **options,
                                          **({"seed": seed} if mode == "nano" else {})), np.float32)
                seconds = time.perf_counter() - started
                if not len(wav) or not np.isfinite(wav).all():
                    raise ValueError("Empty or nonfinite audio")
                active = active_seconds(wav, tts.sample_rate)
                if not active:
                    raise ValueError("Silent audio")
                path = out / "audio" / f"{case['id']}.wav"
                sf.write(path, wav, tts.sample_rate, subtype="FLOAT")
                duration = len(wav) / tts.sample_rate
                rec.update(status="ok", seconds=seconds, duration=duration, active_duration=active,
                           rtf=seconds / duration, audio_sha256=digest(path))
            except Exception as exc:
                rec.update(status="error", error=f"{type(exc).__name__}: {exc}")
            rec["rss"] = rss_bytes()
            atomic_json(dest, rec)
            print(f"{slug}/{mode} {i+1}/{len(cases)} {case['id']} {rec['status']} RTF={rec.get('rtf')}", flush=True)
    finally:
        tts.close()


def transcribe():
    # This runs in a fresh child, so overlay packages never enter the TTS process.
    sys.path.insert(0, str(ROOT / "bench/.cache/asr-python"))
    import soundfile as sf
    from bench.asr_ct2 import decode, fingerprint, OPTIONS
    from bench.metrics import atomic_json, digest
    from bench.m2_metrics import score
    identity = {
        "engine": "faster-whisper", "device": "cpu", "compute_type": "int8", "threads": THREADS,
        "options": OPTIONS, "max_segment_seconds": 28, "revision": ASR_MODEL.name,
        "artifacts": {p.name: digest(p) for p in sorted(ASR_MODEL.iterdir()) if p.is_file()},
        "versions": {p: importlib.metadata.version(p) for p in
                     ("faster-whisper", "ctranslate2", "numpy", "tokenizers", "av")},
        "protocol_sha256": digest(OUT / "protocol.json"),
        "normalization": "normalize_vietnamese on BOTH reference and hypothesis; <=4 tiếng separate",
    }
    locked(OUT / "asr_config.json", identity)
    cache = OUT / "transcript_cache"
    cache.mkdir(exist_ok=True)
    model = None
    for slug, _ in VOICES:
        for mode in ("turbo", "nano"):
            out = run_path(mode, slug)
            (out / "asr").mkdir(exist_ok=True)
            for case_id in load(out / "config.json")["case_ids"]:
                rec = load(out / f"{case_id}.json")
                dest = out / "asr" / f"{case_id}.json"
                key = dict(audio_sha256=rec.get("audio_sha256"),
                           reference_sha256=fingerprint(rec["reference"]), asr_protocol=fingerprint(identity))
                if rec["status"] == "ok" and digest(out / "audio" / f"{case_id}.wav") != key["audio_sha256"]:
                    raise RuntimeError(f"WAV modified: {out}/{case_id}")
                if dest.exists():
                    if any(load(dest).get(k) != v for k, v in key.items()):
                        raise RuntimeError(f"ASR input changed: {dest}")
                    continue
                prediction = {"text": "", "segments": [], "reason": "synthesis_failed"}
                if rec["status"] == "ok":
                    cached = cache / f"{rec['audio_sha256']}.json"
                    if cached.exists():
                        prediction = load(cached)
                    else:
                        if model is None:
                            from faster_whisper import WhisperModel
                            model = WhisperModel(str(ASR_MODEL), device="cpu", compute_type="int8",
                                                 cpu_threads=THREADS, num_workers=1, local_files_only=True)
                        wav, sr = sf.read(out / "audio" / f"{case_id}.wav", dtype="float32")
                        started = time.perf_counter()
                        prediction = decode(model, wav, sr)
                        prediction["decode_seconds"] = time.perf_counter() - started
                        atomic_json(cached, prediction)
                result = {**key, "prediction": prediction, **score(rec["reference"], prediction["text"])}
                atomic_json(dest, result)
                print(f"ASR CPU {slug}/{mode}/{case_id}: CER={result['characters']['rate']}", flush=True)


def report():
    from bench.metrics import atomic_json, digest
    from bench.m2_metrics import summarize_scores
    from bench.asr_ct2 import fingerprint
    asr_id = fingerprint(load(OUT / "asr_config.json"))
    rows = []
    for slug, voice in VOICES:
        for mode in ("turbo", "nano"):
            out = run_path(mode, slug)
            records, scores = [], []
            for case_id in load(out / "config.json")["case_ids"]:
                rec, s = load(out / f"{case_id}.json"), load(out / "asr" / f"{case_id}.json")
                assert s["asr_protocol"] == asr_id and s["reference_sha256"] == fingerprint(rec["reference"])
                if rec["status"] == "ok":
                    assert s["audio_sha256"] == rec["audio_sha256"] == digest(out / "audio" / f"{case_id}.wav")
                records.append(rec)
                scores.append(s)
            good = [r for r in records if r["status"] == "ok"]
            story = records[0]
            rows.append({
                "voice": voice, "slug": slug, "mode": mode, "cases": len(records),
                "failures": len(records) - len(good), **summarize_scores(scores),
                "rtf": sum(r["seconds"] for r in good) / sum(r["duration"] for r in good) if good else None,
                "peak_rss_mib": max(r["rss"]["peak_rss"] for r in records) / 2**20,
                "story_seconds": story.get("duration"), "story_rtf": story.get("rtf"),
                "story_cer": scores[0]["characters"]["rate"],
            })
    atomic_json(OUT / "summary.json", {"rows": rows, "asr_protocol": asr_id, "audio_hashes_verified": True})
    pct = lambda v: "n/a" if v is None else f"{v*100:.2f}%"
    num = lambda v: "n/a" if v is None else f"{v:.3f}"
    validation = load(OUT / "validation.json")
    if validation["pytest_exit_code"] != 0:
        raise RuntimeError("Cannot finalize a report with failing pytest")
    test_summary = next((line for line in reversed((OUT / "pytest.log").read_text(encoding="utf-8").splitlines())
                         if " passed" in line), "Xem pytest.log")
    lines = [
        "# Astra: M1.5 + M2, chỉ CPU", "",
        "## Thay đổi và kiểm thử",
        "- Runtime Turbo chỉ ONNX fp32/int8; đã gỡ Torch/CUDA serving, GPU UI/Docker/extra và cập nhật uv.lock.",
        "- Giữ modeling/configuration/hub_load/prompt cho fine-tune; rep_history vẫn được ONNX dùng.",
        "- Chuẩn hóa chung trước G2P: số, thập phân, %, tiền, ngày/giờ, chương La Mã, viết tắt, đơn vị, ký hiệu.",
        f"- Full pytest: {test_summary}. Log: `pytest.log`; trạng thái: `validation.json`.",
        "",
        "## Giao thức",
        "- Ryzen 5600H, 6 ORT/ASR threads, BLAS 1; từng tiến trình TTS chạy tuần tự, sau đó ASR CPU int8 large-v3.",
        "- 121 case gốc + 1 truyện mới, mỗi case qua 6 cặp giọng; cùng seed, max_chars=140, warm-up=1, watermark tắt.",
        "- Turbo fp32 48 kHz; Nano 16 steps, CFG=3, 24 kHz. RTF tính tổng thời gian sinh/tổng thời lượng WAV.",
        "- Reference được chốt bằng normalizer từ text nguồn trước khi sinh; cùng normalizer cho ASR hypothesis.",
        "- CER tổng chỉ gồm câu >4 tiếng. Câu ≤4 tiếng giữ nguyên và báo riêng, kể cả ASR ảo giác.",
        "- Ngọc Linh Nano clone từ 5 giây đầu của audio Turbo cố định, không denoise. Đây là conditioning tổng hợp, không phải reference thu người thật.",
        "- RSS là peak process lifetime, gồm model/warm-up/clone; không gồm ASR. Một lượt đo, không phải kiểm định thống kê.",
        "",
        "| Giọng | Model | N >4 / ≤4 | CER >4 | CER ≤4 | RTF | RSS MiB | Lỗi |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['voice']} | {r['mode']} | {r['overall']['cases']} / {r['short_le4']['cases']} | "
                     f"{pct(r['overall']['cer'])} | {pct(r['short_le4']['cer'])} | {num(r['rtf'])} | "
                     f"{r['peak_rss_mib']:.0f} | {r['failures']} |")
    lines += ["", "## Truyện và WAV nghe đối chiếu",
              "| Giọng | Model | Giây | RTF | CER | WAV |", "|---|---|---:|---:|---:|---|"]
    for r in rows:
        wav = run_path(r["mode"], r["slug"]) / "audio/story_60.wav"
        lines.append(f"| {r['voice']} | {r['mode']} | {num(r['story_seconds'])} | {num(r['story_rtf'])} | "
                     f"{pct(r['story_cer'])} | [{r['slug']}_{r['mode']}]({wav.as_posix()}) |")
    lines += ["", "Chưa có đánh giá nghe thủ công/MOS. CER đo nội dung, không đo độ giống giọng, độ tự nhiên hay cảm xúc.",
              "Tên preset chung không chứng minh reference thu giống hệt nhau. Các WAV, transcript, source snapshot và hash nằm tại:",
              f"`{OUT}`.", "", "## LoRA và CPU",
              "`merge_lora.py` xuất checkpoint PyTorch safetensors (metadata pt), không xuất backbone ONNX.",
              "Cần export prefill/decode_step/acoustic_cached, shared weights, heads/embeddings và config/tokenizer tương ứng,",
              "rồi kiểm chứng fp32/quantization trước khi chạy CPU. Các graph phụ speaker/denoiser sao chép không chuyển đổi trọng số LoRA.",
              "Không triển khai export trong M2. Extra finetune và loader Torch được giữ cho máy GPU thuê.",
              "", "`tools/novel`: Ngọc Linh, `style=doc_truyen`; Turbo bỏ qua style deprecated, phong cách đến từ voice reference."]
    text = "\n".join(lines) + "\n"
    (OUT / "README.md").write_text(text, encoding="utf-8")
    Path(r"C:\Users\darky\vieneu-lead\astra_m2.md").write_text(text, encoding="utf-8")
    print("M2 report complete; all audio hashes verified.", flush=True)


def child(*args):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], cwd=ROOT, check=True)


def suite():
    from bench.metrics import atomic_json
    prepare()
    with (OUT / "pytest.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs"], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
    atomic_json(OUT / "validation.json", {"pytest_exit_code": result.returncode,
                "command": "python -m pytest -q -rs", "cuda_used": False})
    if result.returncode:
        raise RuntimeError("pytest failed; see pytest.log")
    child("preflight")
    for slug, _ in VOICES:
        for mode in ("turbo", "nano"):
            child("synthesize", "--mode", mode, "--voice", slug)
    child("transcribe")
    report()


def main():
    environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "preflight", "synthesize", "transcribe", "report", "suite"))
    parser.add_argument("--mode", choices=("turbo", "nano"))
    parser.add_argument("--voice", choices=[slug for slug, _ in VOICES])
    args = parser.parse_args()
    if args.command == "synthesize":
        if not args.mode or not args.voice:
            parser.error("synthesize requires --mode and --voice")
        synthesize(args.mode, args.voice)
    else:
        globals()[args.command]()


if __name__ == "__main__":
    main()
