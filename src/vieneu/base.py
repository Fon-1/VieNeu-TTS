from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Union, List, Dict, Any
import numpy as np
import logging

logger = logging.getLogger("Vieneu")


class BaseVieneuTTS(ABC):
    """
    Abstract base class for VieNeu-TTS engines (v3 Turbo, v3 Nano).
    Provides preset-voice lookup, watermarking, saving and lifecycle helpers.
    """

    def __init__(self):
        self.sample_rate = 24_000
        self._preset_voices: Dict[str, Any] = {}
        self._default_voice: Optional[str] = None

        self.watermarker = None
        self._init_watermarker()

    def _init_watermarker(self) -> None:
        """Initialize optional audio watermarker (Resemble Perth).

        Requires the ``resemble-perth`` package (``pip install vieneu[watermark]``),
        which itself needs torch/torchaudio. NOTE: the PyPI package literally named
        ``perth`` is an unrelated threading helper — importing it succeeds but it has
        no ``PerthImplicitWatermarker``; we must not fail silently in that case
        (issue #191).
        """
        try:
            import perth
        except ImportError:
            self.watermarker = None
            logger.debug("Audio watermark disabled: resemble-perth not installed (pip install vieneu[watermark]).")
            return
        try:
            wm_cls = getattr(perth, "PerthImplicitWatermarker", None)
            if wm_cls is None:
                raise AttributeError(
                    "module 'perth' has no 'PerthImplicitWatermarker' — the installed 'perth' package "
                    "is not resemble-perth, or its torch/torchaudio dependencies are missing"
                )
            self.watermarker = wm_cls()
            logger.info("🔒 Audio watermarking initialized (Perth)")
        except Exception as e:
            self.watermarker = None
            logger.warning("⚠️ Watermarker init failed — output audio will NOT be watermarked: %s", e)

    def list_preset_voices(self) -> List[tuple[str, str]]:
        """List available preset voices as (description, id)."""
        return [
            (v.get("description", k) if isinstance(v, dict) else str(v), k)
            for k, v in self._preset_voices.items()
        ]

    def get_preset_voice(self, voice_name: Optional[str] = None) -> Dict[str, Any]:
        """Return the preset entry for ``voice_name`` (default voice when None)."""
        if voice_name is None:
            voice_name = self._default_voice
            if voice_name is None:
                if self._preset_voices:
                    voice_name = next(iter(self._preset_voices))
                else:
                    raise ValueError("No voice specified and no preset voices available.")

        if voice_name not in self._preset_voices:
            raise ValueError(f"Voice '{voice_name}' not found. Available: {self.list_preset_voices()}")

        return self._preset_voices[voice_name]

    def save(self, audio: np.ndarray, output_path: Union[str, Path]) -> None:
        """Save audio waveform to a file."""
        import soundfile as sf
        sf.write(str(output_path), audio, self.sample_rate)

    def _apply_watermark(self, wav: np.ndarray) -> np.ndarray:
        """Apply watermark to audio if enabled."""
        if self.watermarker:
            return self.watermarker.apply_watermark(wav, sample_rate=self.sample_rate)
        return wav

    @abstractmethod
    def infer(self, text: str, apply_watermark: bool = True, **kwargs: Any) -> np.ndarray:
        """Main inference method for single text."""
        pass

    @abstractmethod
    def infer_batch(self, texts: List[str], apply_watermark: bool = True, **kwargs: Any) -> List[np.ndarray]:
        """Main inference method for batch processing."""
        pass

    def close(self) -> None:
        """Release resources."""
        pass

    def __enter__(self) -> 'BaseVieneuTTS':
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
