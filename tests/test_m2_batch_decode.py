import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bench.m2_batch_decode import BatchDecoder


def decoder(monkeypatch, results):
    monkeypatch.setitem(sys.modules, "faster_whisper.audio",
                        SimpleNamespace(pad_or_trim=lambda mel: mel))
    obj = BatchDecoder.__new__(BatchDecoder)
    obj.options = SimpleNamespace(
        beam_size=1, patience=1, length_penalty=1, repetition_penalty=1,
        no_repeat_ngram_size=0, suppress_blank=True, suppress_tokens=[2],
        max_initial_timestamp=1, no_speech_threshold=0.6, log_prob_threshold=-1,
    )
    obj.tokenizer = SimpleNamespace(decode=lambda tokens: "Xin chào")
    obj.prompt = [1, 2, 3]
    seen = {}
    def generate(encoded, prompts, **kwargs):
        seen.update(encoded=encoded, prompts=prompts, kwargs=kwargs)
        return results
    obj.model = SimpleNamespace(
        feature_extractor=lambda audio: np.ones((2, 5)), encode=lambda f: f,
        max_length=448, time_precision=0.02, model=SimpleNamespace(generate=generate))
    return obj, seen


def result(score, silence):
    return SimpleNamespace(sequences_ids=[[10, 11]], scores=[score], no_speech_prob=silence)


def test_batch_preserves_independent_prompts_and_frozen_defaults(monkeypatch):
    obj, seen = decoder(monkeypatch, [result(-0.2, 0.1), result(-0.2, 0.1)])
    parts = obj.decode([np.ones(1600), np.ones(3200)])
    assert [p["seconds"] for p in parts] == [0.1, 0.2]
    assert seen["encoded"].shape == (2, 2, 4)
    assert seen["prompts"] == [[1, 2, 3], [1, 2, 3]]
    assert seen["prompts"][0] is not seen["prompts"][1]
    assert seen["kwargs"]["beam_size"] == 1 and seen["kwargs"]["max_length"] == 448
    assert "sampling_temperature" not in seen["kwargs"]


@pytest.mark.parametrize("score,silence,expected", [
    (-2, 0.9, ""), (-0.2, 0.9, "Xin chào"), (-2, 0.1, "Xin chào"),
    (-1.5, 0.9, ""), (-2, 0.6, "Xin chào"),
])
def test_same_no_speech_threshold_and_logprob_override(monkeypatch, score, silence, expected):
    obj, _ = decoder(monkeypatch, [result(score, silence)])
    part = obj.decode([np.ones(1600)])[0]
    assert part["text"] == expected
    assert part["tokens"] == (2 if expected else 0)


@pytest.mark.parametrize("audio", [np.array([]), np.array([np.nan]), np.ones((2, 2)), np.ones(448001)])
def test_invalid_or_overlong_window_rejected(monkeypatch, audio):
    obj, _ = decoder(monkeypatch, [])
    with pytest.raises(ValueError, match="finite mono"):
        obj.decode([audio])


def test_batch_result_count_must_match_inputs(monkeypatch):
    obj, _ = decoder(monkeypatch, [])
    with pytest.raises(RuntimeError, match="count mismatch"):
        obj.decode([np.ones(1600)])
