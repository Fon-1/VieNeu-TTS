import json

import pytest

from bench import m2


def test_protocol_lock_roundtrips_tuples_and_rejects_changes(tmp_path):
    path = tmp_path / "protocol.json"
    m2.locked(path, {"voices": m2.VOICES})
    m2.locked(path, {"voices": m2.VOICES})
    assert len(json.loads(path.read_text(encoding="utf-8"))["voices"]) == 6
    with pytest.raises(RuntimeError, match="Identity changed"):
        m2.locked(path, {"voices": []})


def test_comparison_has_exact_requested_voices_and_independent_story():
    assert [v for _, v in m2.VOICES] == ["Adam", "Mai Anh", "Mỹ Duyên", "Trúc Ly", "Đức Trí", "Ngọc Linh"]
    assert 200 <= len(m2.STORY.split()) <= 280
    assert m2.REFERENCE not in m2.STORY


def test_model_factory_never_requests_gpu(monkeypatch):
    import vieneu
    seen = []
    monkeypatch.setattr(vieneu, "Vieneu", lambda **kw: seen.append(kw))
    m2.make_tts("turbo")
    m2.make_tts("nano")
    assert seen[0]["device"] == "cpu" and seen[0]["backend"] == "onnx"
    assert seen[1] == {"mode": "v3nano", "threads": 6, "steps": 16, "cfg": 3.0}
