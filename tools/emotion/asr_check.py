"""Whisper large-v3 transcription helper for checking generated clips (measurement only).

Uses the faster-whisper overlay under bench/.cache/asr-python; CUDA when available, else CPU int8.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "bench/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478"
_handles = []


def load(device: str = "auto", *, model_path=None):
    model_path = Path(model_path) if model_path is not None else MODEL
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local faster-whisper model not found: {model_path}")
    sys.path.insert(0, str(ROOT / "bench/.cache/asr-python"))
    if device in ("auto", "cuda") and os.name == "nt":
        dirs = sorted((ROOT / "bench/.cache/asr-python/nvidia").glob("*/bin"))
        _handles.extend(os.add_dll_directory(str(d)) for d in dirs)
        os.environ["PATH"] = os.pathsep.join(map(str, dirs)) + os.pathsep + os.environ.get("PATH", "")
    from faster_whisper import WhisperModel
    if device in ("auto", "cuda"):
        try:
            return WhisperModel(str(model_path), device="cuda", compute_type="int8_float16")
        except Exception:
            if device == "cuda":
                raise
    return WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=6)


def transcribe(model, audio_16k) -> str:
    segs, _ = model.transcribe(audio_16k, language="vi", beam_size=1, vad_filter=False,
                               condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs).strip()
