"""Exercise real generation/retry control flow with synthetic codec output."""
import ast
import math
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
from vieneu_utils import core_utils as core


def fake_onnx(attempts, retries=2):
    """attempts = [(number of code frames, silent waveform), ...]."""
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    engine._lock = threading.RLock()
    engine.n_vq, engine.L, engine.sgs, engine.audio_pad = 1, 0, 0, 0
    engine.babble_retries, engine.sample_rate = retries, 48000
    engine._resolve_style_id = lambda: 0
    engine._speaker_anchor = lambda *a: None
    engine._build_rows = lambda *a: np.zeros((1, 2))
    engine._embed_rows = lambda *a: np.zeros((1, 1, 1))
    state = {"attempt": -1, "frame": 0}

    def prefill(*a):
        state["attempt"] += 1
        state["frame"] = 0
        assert state["attempt"] < len(attempts), "retry budget unexpectedly exceeded"
        return [np.zeros((1, 1, 1))]

    def frame(*a, **kw):
        state["frame"] += 1
        return [1], state["frame"] >= attempts[state["attempt"]][0]

    def decode(codes):
        return np.full(len(codes) * 3840, 0 if attempts[state["attempt"]][1] else .1, np.float32)

    engine.sess_pre = SimpleNamespace(run=prefill)
    engine.sess_dec = SimpleNamespace(run=lambda *a: [np.zeros((1, 1, 1))])
    engine._acoustic_frame, engine._decode_codes = frame, decode
    engine.sess_codec_step, engine._codec_stream_spec = object(), {}
    engine._stream_new_state = lambda: {}
    engine._stream_decode = lambda frames, st: decode(frames)
    return engine, state


@pytest.mark.parametrize("silent", [True, False])
def test_retry_cannot_replace_valid_babble_with_one_frame(silent):
    engine, state = fake_onnx([(13, False), (1, silent)], retries=1)
    wav = engine.infer(phonemes="a", repetition_penalty=1)
    assert len(wav) == 13 * 3840
    assert np.max(np.abs(wav)) > 0
    assert state["attempt"] == 1


@pytest.mark.parametrize("first", [(6, True), (1, False)])
def test_invalid_first_attempt_is_retried_before_return(first):
    engine, state = fake_onnx([first, (6, False)], retries=1)
    wav = engine.infer(phonemes="a", repetition_penalty=1)
    assert len(wav) == 6 * 3840 and np.any(wav)
    assert state["attempt"] == 1


@pytest.mark.parametrize("frame_cap", [True, False])
def test_all_invalid_attempts_raise_instead_of_returning_silence(frame_cap):
    engine, state = fake_onnx([(6, True)] * 3)
    with pytest.raises(RuntimeError, match="valid|silent|silence|short"):
        engine.infer(phonemes="a", repetition_penalty=1, frame_cap=frame_cap)
    assert state["attempt"] == 2


def test_zero_retry_budget_still_rejects_invalid_audio():
    engine, state = fake_onnx([(1, True)], retries=0)
    with pytest.raises(RuntimeError):
        engine.infer(phonemes="a", repetition_penalty=1)
    assert state["attempt"] == 0


def test_long_chunk_also_gets_floor_validation():
    engine, state = fake_onnx([(1, False), (10, False)], retries=1)
    wav = engine.infer(phonemes="a a a a a a a a a a", repetition_penalty=1)
    assert len(wav) == 10 * 3840 and state["attempt"] == 1


def test_short_stream_buffers_retry_before_first_yield():
    engine, state = fake_onnx([(1, True), (6, False)], retries=1)
    stream = engine.infer_stream(phonemes="a", repetition_penalty=1)
    first = next(stream)
    assert np.any(first) and len(first) == 6 * 3840
    assert state["attempt"] == 1
    stream.close()


def test_batch_retry_cannot_violate_floor_without_loading_torch():
    path = Path(__file__).resolve().parents[1] / "src/vieneu/v3_turbo_serve/engine.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "V3TurboBatchEngine")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "generate_batch")
    method.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                              method], type_ignores=[])
    import logging
    namespace = {**vars(core), "np": np, "math": math, "DEFAULT_REP_WINDOW": 64,
                 "_min_expected_frames": lambda ph: 3, "logger": logging.getLogger(__name__)}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)

    class Codes:
        def __init__(self, n):
            self.n = n
        def __len__(self):
            return self.n
        def cpu(self):
            return self

    attempts = iter([[Codes(13)], [Codes(1)]])
    engine = SimpleNamespace(babble_retries=1,
        _generate_codes_batch=lambda *a, **kw: next(attempts),
        tts=SimpleNamespace(sample_rate=48000,
                            _decode_codes=lambda c: np.full(c.n * 3840, .1, np.float32)))
    wav = namespace["generate_batch"](engine, [{"phonemes": "a"}], repetition_penalty=1, max_retries=1)[0]
    assert len(wav) == 13 * 3840
