import importlib
from pathlib import Path

import pytest

from vieneu.v3nano import OnnxV3NanoEngine
from vieneu_utils import core_utils


def test_removed_legacy_symbols_and_backups_stay_absent():
    phones = importlib.import_module("vieneu_utils.phonemize_text")
    for name in ("PhoneChunk", "split_into_chunks_v2", "get_silence_duration_v2",
                 "_pick_strongest", "_clean_phoneme_noise", "_find_best_split",
                 "_smart_split_body", "_split_sentence", "trust_remote_code_enabled"):
        assert not hasattr(core_utils, name)
    for name in ("phonemize_to_chunks", "normalize_to_chunks", "PuncNormalizer"):
        assert not hasattr(phones, name)
    root = Path(__file__).resolve().parents[1] / "src/vieneu/_v3_turbo_engine"
    assert not (root / "onnx_runtime_lite.py.bak").exists()
    assert not (root / "onnx_runtime_lite.py.bak_eos").exists()


@pytest.mark.parametrize("kwargs", [
    {"temperature": .5}, {"max_new_frames": 30}, {"use_ref_codes": False},
])
def test_nano_rejects_nondefault_turbo_options_before_session_calls(kwargs):
    engine = OnnxV3NanoEngine.__new__(OnnxV3NanoEngine)
    with pytest.raises(ValueError):
        engine.infer("a", None, None, **kwargs)


def test_nano_engine_rejects_unknown_kwargs():
    engine = OnnxV3NanoEngine.__new__(OnnxV3NanoEngine)
    with pytest.raises(TypeError, match="nonesuch"):
        engine.infer("a", None, None, nonesuch=True)
