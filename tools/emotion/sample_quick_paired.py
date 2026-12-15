"""Generate a small seed-paired tagged/untagged synthesis set from one ONNX bundle."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
DEFAULT_VOICES = "Ngọc Linh,Đức Trí"
TAGS = {"happy": "[happy]", "sad": "[sad]", "angry": "[angry]"}
TEXT = "Cuộc họp sẽ bắt đầu lúc ba giờ chiều."
CONTEXTUAL_TEXTS = {
    "happy": "Tin vui quá, chúng ta vừa chiến thắng rồi!",
    "sad": "Tôi rất tiếc, nhưng chúng ta đã không kịp nữa.",
    "angry": "Tôi đã nói rồi, đừng làm như vậy nữa!",
}


def slugify_voice(name: str) -> str:
    import re
    import unicodedata
    text = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "voice"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--checkpoint", default="pnnbao-ump/VieNeu-TTS-v3-Turbo")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--emotion-scale", type=float, default=1.0)
    ap.add_argument("--emotion-guidance", type=float, default=1.0)
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--contextual", action="store_true", help="use short emotion-congruent prompts")
    ap.add_argument("--text", default=TEXT, help="neutral evaluation text when --contextual is off")
    ap.add_argument("--voices", default=DEFAULT_VOICES, help="comma-separated preset voice names")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit("--out already exists")
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    from vieneu_utils.core_utils import strip_encoder_pad_frame
    presets = json.loads((ROOT / "src/vieneu/assets/voices_v3_turbo.json").read_text(encoding="utf-8"))["presets"]
    engine = OnnxV3LiteEngine(checkpoint_path=args.checkpoint, onnx_dir=str(args.onnx), threads=args.threads)
    engine.babble_retries = 0
    sampling = {"temperature": args.temperature, "top_k": 25, "top_p": 0.95, "repetition_penalty": 1.2,
                "max_new_frames": 180, "frame_cap": True}
    for condition in ("tagged", "untagged"):
        dest = args.out / condition
        dest.mkdir(parents=True)
        voices = [v.strip() for v in args.voices.split(",") if v.strip()]
        for voice_index, voice in enumerate(voices):
            slug = slugify_voice(voice)
            preset = presets[voice]
            spk = np.asarray(preset["speaker_emb"], np.float32)
            ref = None if args.no_ref else strip_encoder_pad_frame(np.asarray(preset["codes"], np.int64))
            pair_seed = args.seed + voice_index
            for emotion, tag in TAGS.items():
                name = f"{slug}_{emotion}_meeting.wav"
                text = CONTEXTUAL_TEXTS[emotion] if args.contextual else args.text
                prompt = f"{tag} {text}" if condition == "tagged" else text
                np.random.seed(pair_seed)
                audio = engine.infer(text=prompt, speaker_emb=spk, ref_codes=ref, emotion_scale=args.emotion_scale,
                                     emotion_guidance=args.emotion_guidance, **sampling)
                sf.write(dest / name, audio, engine.SAMPLE_RATE, subtype="PCM_16")
                print(f"{condition}/{name}: {len(audio) / engine.SAMPLE_RATE:.2f}s", flush=True)
    (args.out / "protocol.json").write_text(json.dumps({"text": CONTEXTUAL_TEXTS if args.contextual else args.text,
                                                         "contextual": args.contextual, "seed": args.seed, "sampling": sampling,
                                                         "ref_codes": not args.no_ref, "emotion_scale": args.emotion_scale,
                                                         "emotion_guidance": args.emotion_guidance}, indent=2) + "\n", encoding="utf-8")
    del engine
    gc.collect()


if __name__ == "__main__":
    main()
