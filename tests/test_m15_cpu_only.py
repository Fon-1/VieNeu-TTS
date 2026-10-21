import ast
from pathlib import Path

import pytest

from vieneu import Vieneu
from vieneu import v3turbo
from vieneu._v3_turbo_engine import onnx_runtime_lite
from bench.asr_ct2 import prepare_device


@pytest.mark.parametrize("kwargs", [
    {"device": "cuda"}, {"device": "cuda:0"}, {"device": "mps"},
    {"backend": "pytorch"}, {"precision": "fp16"}, {"precision": "typo"},
])
def test_runtime_rejects_removed_backends_before_loading(kwargs):
    with pytest.raises(ValueError):
        Vieneu(**kwargs)


@pytest.mark.parametrize("key", ["max_batch_size", "max_streams", "dtype", "model_subfolder", "moss_tokenizer"])
def test_removed_constructor_options_are_not_silently_ignored(key):
    with pytest.raises(TypeError, match=key):
        Vieneu(**{key: 1})


@pytest.mark.parametrize("precision,subfolder", [("fp32", "onnx_update"), ("int8", "onnx_int8")])
def test_auto_is_cpu_without_torch_detection(monkeypatch, precision, subfolder):
    calls = []
    class Engine:
        def __init__(self, **kwargs):
            calls.append(kwargs)
    monkeypatch.setattr(onnx_runtime_lite, "OnnxV3LiteEngine", Engine)
    monkeypatch.setattr(v3turbo.V3TurboVieNeuTTS, "_load_repo_voices", lambda *args: None)
    tts = Vieneu(device="auto", backend="auto", precision=precision)
    assert tts.backend == "onnx"
    assert calls[0]["onnx_subfolder"] == subfolder
    assert not hasattr(tts, "_get_stream_scheduler")
    tts.close()


def test_asr_rejects_gpu():
    with pytest.raises(ValueError, match="CPU"):
        prepare_device("cuda")


def test_application_sources_have_no_torch_runtime_imports():
    root = Path(__file__).resolve().parents[1]
    for name in ("gradio_main.py", "openai_speech.py", "srt_speech.py", "ui_utils.py"):
        tree = ast.parse((root / "apps" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(n.name.startswith("torch") for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(("torch", "vieneu.v3_turbo_serve"))
