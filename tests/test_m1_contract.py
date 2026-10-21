"""CPU-only regression fixtures: no model download and no global torch stubs."""
import ast
import inspect
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu import v3nano, v3turbo
from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
from vieneu_utils import phonemize_text as pt
from vieneu_utils.core_utils import join_audio_chunks


@pytest.fixture
def turbo(monkeypatch):
    tts = v3turbo.V3TurboVieNeuTTS.__new__(v3turbo.V3TurboVieNeuTTS)
    tts.sample_rate, tts.max_batch_size, tts.babble_retries = 1000, 4, 2
    tts._resolve_ref = lambda *a: (np.ones(192), None)
    tts._get_batch_engine = lambda: None
    tts._fused_available = lambda: False
    tts._get_stream_scheduler = lambda: None
    calls = []

    def infer(**kw):
        calls.append(kw)
        return np.ones(300, dtype=np.float32) * .1

    def stream(**kw):
        yield infer(**kw)

    tts.engine = SimpleNamespace(infer=infer, infer_stream=stream)
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps", lambda *a, **kw: (["a a a a a"], []))
    monkeypatch.setattr(v3turbo, "phonemize_text_with_emotions", lambda x: x)
    return tts, calls


@pytest.mark.parametrize("entry", ["infer", "infer_batch", "infer_stream"])
def test_frame_cap_false_survives_wrapper(turbo, entry):
    tts, calls = turbo
    text = ["x"] if entry == "infer_batch" else "x"
    result = getattr(tts, entry)(text, max_new_frames=100, frame_cap=False, apply_watermark=False)
    if entry == "infer_stream":
        list(result)
    assert calls[-1]["frame_cap"] is False
    assert calls[-1]["max_new_frames"] == 100


@pytest.mark.parametrize("entry", ["infer", "infer_batch", "infer_stream"])
def test_wrapper_rejects_unknown_arguments_before_generation(turbo, entry):
    tts, calls = turbo
    text = ["x"] if entry == "infer_batch" else "x"
    with pytest.raises(TypeError, match="nonesuch"):
        result = getattr(tts, entry)(text, nonesuch=True, apply_watermark=False)
        if entry == "infer_stream":
            list(result)
    assert not calls


def test_chunk_frames_forwarded_but_not_leaked_to_fallback(turbo):
    tts, calls = turbo
    list(tts.infer_stream("x", chunk_frames=7, apply_watermark=False))
    assert calls[-1]["chunk_frames"] == 7
    del tts.engine.infer_stream
    list(tts.infer_stream("x", chunk_frames=7, frame_cap=False, apply_watermark=False))
    assert "chunk_frames" not in calls[-1]
    assert calls[-1]["frame_cap"] is False


def test_onnx_stream_fallback_preserves_frame_cap():
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    engine.sess_codec_step = engine._codec_stream_spec = None
    seen = []
    engine.infer = lambda **kw: seen.append(kw) or np.ones(300)
    list(engine.infer_stream(phonemes="a a a a a", max_new_frames=100, frame_cap=False))
    assert seen[-1]["frame_cap"] is False
    assert seen[-1]["max_new_frames"] == 100


def test_frame_block_api_is_removed_and_repeated_code_is_allowed():
    assert "frame_block_n" not in inspect.signature(OnnxV3LiteEngine.infer).parameters
    assert "frames_recent" not in inspect.signature(OnnxV3LiteEngine._acoustic_frame).parameters
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    engine.hidden, engine.n_vq, engine.L_loc = 2, 2, 0
    engine.sgs, engine.eos_speech = 0, 1
    engine.text_emb = np.array([[1., 0.], [0., 1.]], np.float32)
    engine.audio_emb = np.array([[[0., 0.], [2., 0.], [0., 0.], [0., 0.]],
                                 [[0., 0.], [0., 0.], [0., 0.], [2., 0.]]], np.float32)
    engine._empty_past = lambda: {}
    engine.sess_ac = SimpleNamespace(run=lambda *a: [np.array([[[1., 0.], [1., 0.]]], np.float32)])
    first, _ = engine._acoustic_frame(np.ones((1, 2)), 0, 0, 1, 1, None)
    second, _ = engine._acoustic_frame(np.ones((1, 2)), 0, 0, 1, 1, None)
    assert first == second == [1, 3]


def test_stream_pause_counts_silence_across_multiple_blocks(turbo, monkeypatch):
    tts, _ = turbo
    a = np.r_[np.ones(200) * .1, np.zeros(100)].astype(np.float32)
    b = np.zeros(100, np.float32)
    c = np.ones(100, np.float32) * .1
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps", lambda *a, **kw: (["one", "two"], ["sentence"]))
    tts._stream_chunks_engine = lambda *args: iter([iter([a, b]), iter([c])])
    actual = np.concatenate(list(tts.infer_stream("x", apply_watermark=False)))
    expected = join_audio_chunks([np.r_[a, b], c], 1000, silence_ps=[.5])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("text", ["Bạn khỏe không?", "Thế à?", "Chào!"])
def test_v3_preserves_short_question_and_exclamation(text):
    chunks, _ = pt.normalize_to_chunks_v3_with_gaps(text)
    assert chunks[0].endswith(text[-1])
    assert pt.phonemize_text_with_emotions(chunks[0]).endswith(text[-1])


def test_forced_cut_retains_minor_category_and_paragraph():
    text = "một hai ba bốn năm sáu bảy tám chín mười mười một mười hai"
    chunks, gaps = pt.normalize_to_chunks_v3_with_gaps(text, max_chars=25, min_chunk_chars=0)
    assert len(chunks) >= 2 and gaps == ["minor"] * (len(chunks) - 1)
    _, gaps = pt.normalize_to_chunks_v3_with_gaps("Bạn khỏe không?\nTôi rất khỏe.", min_chunk_chars=0)
    assert gaps == ["para"]


def test_nano_clone_initialization_is_transactional_and_recoverable(monkeypatch):
    import onnxruntime
    from vieneu._v3_turbo_engine import speaker
    engine = v3nano.OnnxV3NanoEngine.__new__(v3nano.OnnxV3NanoEngine)
    engine._lock = threading.RLock()
    engine.s_codec_enc = engine.s_ref = engine.speaker_encoder = None
    engine.lat_mean = engine.lat_std = np.ones(1)
    engine._so, engine._prov = object(), ["CPUExecutionProvider"]
    engine._clone_file = lambda name: name
    fail = [True]
    monkeypatch.setattr(speaker, "OnnxSpeakerEncoder", lambda *a, **kw: object())

    def session(path, *a, **kw):
        if path == "reference_encoder.onnx" and fail[0]:
            raise RuntimeError("injected reference failure")
        return object()

    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    with pytest.raises(RuntimeError, match="injected"):
        engine._ensure_clone_sessions()
    assert engine.s_codec_enc is engine.s_ref is engine.speaker_encoder is None
    fail[0] = False
    engine._ensure_clone_sessions()
    assert all(x is not None for x in (engine.s_codec_enc, engine.s_ref, engine.speaker_encoder))


def test_nano_stream_uses_same_seed_per_chunk_as_infer(monkeypatch):
    tts = v3nano.V3NanoVieNeuTTS.__new__(v3nano.V3NanoVieNeuTTS)
    tts.sample_rate, tts.default_steps, tts.default_cfg = 1000, 16, 3.
    tts._resolve_voice = lambda *a: (None, None)
    calls = []

    def infer(*a, seed=None, **kw):
        calls.append(seed)
        return np.random.default_rng(seed).uniform(.1, .2, size=300).astype(np.float32)

    tts.engine = SimpleNamespace(infer=infer)
    monkeypatch.setattr(v3nano, "normalize_to_chunks_v3_with_gaps", lambda *a, **kw: (["first", "second"], ["sentence"]))
    monkeypatch.setattr(v3nano, "phonemize_text_with_emotions", lambda x: x)
    a = tts.infer("x", seed=42, apply_watermark=False)
    b = np.concatenate(list(tts.infer_stream("x", seed=42, apply_watermark=False)))
    assert calls == [42, 43, 42, 43]
    np.testing.assert_array_equal(a, b)


def extract_function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_dtype_loader_honors_requested_dtype_without_torch(dtype):
    path = Path(v3turbo.__file__).parent / "_v3_turbo_engine" / "hub_load_v3_turbo.py"
    fn = extract_function(path, "_apply_dtype", {"torch": SimpleNamespace(
        float32="float32", bfloat16="bfloat16", float16="float16")})

    class Model:
        dtype = "float32"
        def to(self, device=None, dtype=None):
            if dtype is not None:
                self.dtype = dtype
            return self
        def float(self):
            self.dtype = "float32"
            return self

    assert fn(Model(), SimpleNamespace(type="cuda"), dtype).dtype == dtype
