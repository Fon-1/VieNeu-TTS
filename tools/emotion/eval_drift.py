"""Pair base/LoRA WAVs using one JSONL manifest; measure speaker drift and CER.

Each manifest row: id, file (relative WAV path), voice, emotion, text (no tags).
No audio is uploaded. Default speaker encoder must already exist in the HF cache;
--speaker-encoder accepts a local graph. ASR uses the existing asr_check helper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from bench.m2_metrics import score, summarize_scores
from tools.emotion import asr_check


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Speaker embeddings must be finite vectors with matching dimensions")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        raise ValueError("Zero speaker embedding cannot be scored")
    return float(np.clip(np.dot(a, b) / denom, -1, 1))


def wav_path(directory, relative):
    root = Path(directory).resolve()
    relative = Path(relative)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or path.suffix.lower() != ".wav":
        raise ValueError(f"Expected a relative WAV path within input directory: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_manifest(path, base_dir, lora_dir):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty evaluation manifest")
    ids, files = set(), set()
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip()
               for k in ("id", "file", "voice", "emotion", "text")):
            raise ValueError("Each pair needs non-empty id, file, voice, emotion, text")
        resolved = wav_path(base_dir, row["file"])
        if row["id"] in ids or resolved in files:
            raise ValueError("Duplicate pair id or WAV path")
        if "[" in row["text"] or "<|" in row["text"]:
            raise ValueError("Reference text must be clean speech without emotion tags")
        ids.add(row["id"])
        files.add(resolved)
        wav_path(lora_dir, row["file"])
    return rows


def read_audio(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = wav.mean(axis=1)
    if len(mono) < int(sr * 0.1) or not np.isfinite(mono).all() or not np.any(mono):
        raise ValueError(f"Empty, silent, too short or non-finite WAV: {path}")
    return mono, sr


def evaluate(rows, base_dir, lora_dir, encoder, *, threshold=0.85, transcribe=None, references=None):
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("Cosine threshold must be finite and in [-1, 1]")
    results = []
    for row in rows:
        rec = dict(row)
        embeddings = {}
        for side, directory in (("base", base_dir), ("lora", lora_dir)):
            path = wav_path(directory, row["file"])
            wav, sr = read_audio(path)
            embeddings[side] = encoder.embed(wav, sr)
            prediction = transcribe(wav, sr) if transcribe else None
            rec[side] = {"sha256": digest(path), "seconds": len(wav) / sr,
                         "transcript": prediction,
                         "score": score(row["text"], prediction) if prediction is not None else None}
            if references and row["voice"] in references:
                rec[side]["cosine_reference"] = cosine(embeddings[side], references[row["voice"]])
        rec["cosine"] = cosine(embeddings["base"], embeddings["lora"])
        rec["speaker_pass"] = rec["cosine"] >= threshold
        if "cosine_reference" in rec["base"]:
            rec["reference_delta"] = rec["lora"]["cosine_reference"] - rec["base"]["cosine_reference"]
        results.append(rec)
    if not results:
        raise ValueError("No WAV pairs evaluated")
    return {"threshold": threshold, "asr": "measured" if transcribe else "skipped",
            "summary": summarize(results), "pairs": results}


def summarize(rows):
    def group(items):
        cos = [r["cosine"] for r in items]
        result = {"pairs": len(items), "median": float(np.median(cos)),
                  "p10": float(np.percentile(cos, 10)), "min": min(cos),
                  "speaker_pass": all(r["speaker_pass"] for r in items)}
        for side in ("base", "lora"):
            scores = [r[side]["score"] for r in items if r[side]["score"] is not None]
            result[f"{side}_cer"] = summarize_scores(scores) if scores else None
        deltas = [r["reference_delta"] for r in items if "reference_delta" in r]
        if deltas:
            result["reference_delta_median"] = float(np.median(deltas))
            result["reference_warning"] = result["reference_delta_median"] < -0.03
        return result
    return {"overall": group(rows), "by_voice_emotion": [
        {"voice": voice, "emotion": emotion, **group([r for r in rows if (r["voice"], r["emotion"]) == (voice, emotion)])}
        for voice, emotion in sorted({(r["voice"], r["emotion"]) for r in rows})]}


def markdown(report):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    def cer(rec, side):
        s = rec[side]["score"]
        if s is None:
            return "n/a"
        chars = s["characters"]
        return f'{chars["errors"] / chars["reference_length"]:.3f}' if chars["reference_length"] else "n/a"
    lines = ["# Speaker drift", "",
             f'Cosine threshold: **{report["threshold"]:.2f}**. ASR: **{report["asr"]}**.',
             "Provisional speaker gate only, not proof of emotion, intelligibility or naturalness.",
             "Whisper can lower speaker-encoder similarity; listen to blind A/B samples.", "",
             "| Voice | Emotion | N | Median | p10 | Min | Speaker gate |",
             "|---|---|---:|---:|---:|---:|---|"]
    for r in report["summary"]["by_voice_emotion"]:
        lines.append(f'| {cell(r["voice"])} | {cell(r["emotion"])} | {r["pairs"]} | {r["median"]:.4f} | '
                     f'{r["p10"]:.4f} | {r["min"]:.4f} | {"pass" if r["speaker_pass"] else "review"} |')
    warnings = [f'{cell(r["voice"])} / {cell(r["emotion"])} ({r["reference_delta_median"]:+.4f})'
                for r in report["summary"]["by_voice_emotion"] if r.get("reference_warning")]
    if warnings:
        lines += ["", "**Reference warnings (median delta < -0.03):** " + "; ".join(warnings) + "."]
    lines += ["", "CER micro-averages and <=4-word cases are separate in JSON.", "",
              "| Pair | Voice | Emotion | Cosine | Base CER | LoRA CER | Reference delta |",
              "|---|---|---|---:|---:|---:|---:|"]
    for r in report["pairs"]:
        delta = f'{r["reference_delta"]:+.4f}' if "reference_delta" in r else "n/a"
        lines.append(f'| {cell(r["id"])} | {cell(r["voice"])} | {cell(r["emotion"])} | {r["cosine"]:.4f} | '
                     f'{cer(r, "base")} | {cer(r, "lora")} | {delta} |')
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", required=True, type=Path)
    ap.add_argument("--lora-dir", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="New report stem (.json + .md)")
    ap.add_argument("--speaker-encoder", type=Path)
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--skip-asr", action="store_true", help="Explicitly report unmeasured CER")
    ap.add_argument("--asr-device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--asr-model", type=Path, help="Local faster-whisper large-v3 directory")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    outputs = [args.out.with_suffix(ext) for ext in (".json", ".md")]
    if any(p.exists() for p in outputs):
        ap.error("Report already exists; use a new --out")
    rows = load_manifest(args.manifest, args.base_dir, args.lora_dir)
    encoder_path = args.speaker_encoder
    if encoder_path is None:
        from huggingface_hub import hf_hub_download
        encoder_path = Path(hf_hub_download("pnnbao-ump/VieNeu-TTS-v3-Turbo", "speaker_encoder.onnx",
                                           local_files_only=True))
    import onnxruntime as ort

    from vieneu._v3_turbo_engine.speaker import OnnxSpeakerEncoder
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    encoder = OnnxSpeakerEncoder(str(encoder_path), sess_options=opts)
    transcribe = None
    if not args.skip_asr:
        import soxr
        model = asr_check.load(args.asr_device, model_path=args.asr_model)
        def transcribe(wav, sr):
            return asr_check.transcribe(model, soxr.resample(wav, sr, 16000).astype(np.float32))
    presets = json.loads((ROOT / "src/vieneu/assets/voices_v3_turbo.json").read_text(encoding="utf-8"))
    refs = {name: v["speaker_emb"] for name, v in presets["presets"].items() if v.get("speaker_emb")}
    report = evaluate(rows, args.base_dir, args.lora_dir, encoder, threshold=args.threshold,
                      transcribe=transcribe, references=refs)
    report["protocol"] = {"manifest_sha256": digest(args.manifest), "speaker_encoder_sha256": digest(encoder_path),
                          "speaker_max_seconds": encoder.max_seconds, "asr_device": args.asr_device,
                          "asr_actual_device": str(model.model.device) if not args.skip_asr else None,
                          "asr_compute_type": str(model.model.compute_type) if not args.skip_asr else None,
                          "asr_model": str(args.asr_model or asr_check.MODEL) if not args.skip_asr else None,
                          "asr_settings": "vi, beam=1, no VAD, no previous-text context",
                          "normalizer_sha256": digest(ROOT / "src/vieneu_utils/normalize_vi.py")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    outputs[0].write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    outputs[1].write_text(markdown(report), encoding="utf-8")
    print(f'Evaluated {len(rows)} pairs. Reports: {outputs[0]}, {outputs[1]}')


if __name__ == "__main__":
    main()
