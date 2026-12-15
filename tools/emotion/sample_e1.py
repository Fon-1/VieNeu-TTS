"""Synthesize matched base/LoRA samples, 5 emotions x 2 VieNeu voices, on CPU.

Default is one held-out sentence per cell (a smoke set, not quality acceptance).
--texts accepts JSONL {id, text} to expand evaluation. --untagged creates the
untagged controls with the same seeds as a separate tagged run. E1 adapters are
trained without reference codec rows, so samples are embedding-only unless
--with-ref-codes is explicitly requested.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
VOICES = {"ngoc_linh": "Ngọc Linh", "duc_tri": "Đức Trí"}
TAGS = {"neutral": "", "happy": "[happy]", "sad": "[sad]", "angry": "[angry]", "whisper": "[whispers]"}
DEFAULT_TEXTS = [{"id": "meeting_001", "text": "Cuộc họp sẽ bắt đầu lúc ba giờ chiều."}]


def make_manifest(texts, *, seed=42, untagged=False):
    rows, seen = [], set()
    for text_index, item in enumerate(texts):
        ident, text = item["id"], item["text"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", ident) or ident in seen:
            raise ValueError("Sentence IDs must be unique safe filenames")
        if not text.strip() or "[" in text or "<|" in text:
            raise ValueError("Sample text must be clean speech without tags")
        seen.add(ident)
        for voice_index, (slug, voice) in enumerate(VOICES.items()):
            pair_seed = seed + text_index * len(VOICES) + voice_index
            for emotion, tag in TAGS.items():
                key = f"{slug}_{emotion}_{ident}"
                rows.append({"id": key, "file": key + ".wav", "voice": voice, "emotion": emotion,
                             "text": text, "input_text": f"{tag} {text}".strip() if not untagged else text,
                             "seed": pair_seed})
    if not rows:
        raise ValueError("No sample texts")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-onnx", required=True, type=Path)
    ap.add_argument("--lora-onnx", required=True, type=Path)
    ap.add_argument("--checkpoint", default="pnnbao-ump/VieNeu-TTS-v3-Turbo")
    ap.add_argument("--codec-dir", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--texts", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--untagged", action="store_true")
    ap.add_argument("--with-ref-codes", action="store_true",
                    help="use preset codec rows as in-context references (mismatches E1 training)")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out already exists; use a new directory")
    texts = ([json.loads(line) for line in args.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
             if args.texts else DEFAULT_TEXTS)
    rows = make_manifest(texts, seed=args.seed, untagged=args.untagged)
    from tools.emotion.eval_drift import digest
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.core_utils import strip_encoder_pad_frame
    preset_path = ROOT / "src/vieneu/assets/voices_v3_turbo.json"
    presets = json.loads(preset_path.read_text(encoding="utf-8"))["presets"]
    for voice in VOICES.values():
        if voice not in presets or not presets[voice].get("speaker_emb") or not presets[voice].get("codes"):
            raise ValueError(f"Missing preset voice: {voice}")
    sampling = {"temperature": 0.8, "top_k": 25, "top_p": 0.95, "repetition_penalty": 1.2,
                "max_new_frames": 180, "frame_cap": True}
    args.out.mkdir(parents=True)
    protocol = {"sampling": sampling, "seed": args.seed, "untagged": args.untagged,
                "with_ref_codes": args.with_ref_codes,
                "preset_sha256": digest(preset_path), "threads": args.threads,
                "note": "Same text/tag/seed/preset across base and LoRA; default set is smoke only.",
                "graphs": {}}
    for side, directory in (("base", args.base_onnx), ("lora", args.lora_onnx)):
        protocol["graphs"][side] = {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()}
        engine = OnnxV3LiteEngine(checkpoint_path=args.checkpoint, onnx_dir=str(directory),
                                  codec_dir=str(args.codec_dir) if args.codec_dir else None, threads=args.threads)
        engine.babble_retries = 0
        dest = args.out / side
        dest.mkdir()
        for row in rows:
            preset = presets[row["voice"]]
            np.random.seed(row["seed"])
            audio = engine.infer(text=row["input_text"],
                                 speaker_emb=np.asarray(preset["speaker_emb"], np.float32),
                                 ref_codes=(strip_encoder_pad_frame(np.asarray(preset["codes"], np.int64))
                                            if args.with_ref_codes else None),
                                 **sampling)
            if not len(audio) or not np.isfinite(audio).all():
                raise RuntimeError(f"Invalid synthesis: {side}/{row['id']}")
            sf.write(dest / row["file"], audio, engine.SAMPLE_RATE, subtype="PCM_16")
            print(f"{side}/{row['id']}: {len(audio) / engine.SAMPLE_RATE:.2f}s", flush=True)
        del engine
        gc.collect()
    # Write the manifest last so interrupted runs cannot look complete.
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Matched sample set ready: {args.out}")


if __name__ == "__main__":
    main()
