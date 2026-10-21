_MODES = ("v3turbo", "v3nano")


def Vieneu(mode="v3turbo", **kwargs):
    """Create a VieNeu-TTS engine.

    Args:
        mode: 'v3turbo' (default): v3 Turbo, 48 kHz. CPU runs torch-free via ONNX
              Runtime; CUDA uses PyTorch (``vieneu[cuda]``).
              'v3nano': v3 Nano, 24 kHz, ONNX/CPU only. Faster on weak CPUs,
              lower quality than Turbo (especially English / code-switched text).
        **kwargs: Passed to the engine constructor.

    Raises:
        ValueError: if ``mode`` is not one of the supported modes.
    """
    match mode:
        case "v3turbo":
            from .v3turbo import V3TurboVieNeuTTS
            return V3TurboVieNeuTTS(**kwargs)
        case "v3nano":
            from .v3nano import V3NanoVieNeuTTS
            return V3NanoVieNeuTTS(**kwargs)
    raise ValueError(f"Unknown mode {mode!r}. Valid modes: {', '.join(_MODES)}")
