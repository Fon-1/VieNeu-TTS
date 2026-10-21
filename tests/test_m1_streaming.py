"""CPU wrapper streaming, cancellation and waveform guards."""
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu import v3turbo
from vieneu_utils.core_utils import StreamingSilence, audio_candidate, edge_silence
from test_m1_quality import fake_onnx


def cpu_wrapper(monkeypatch, texts, engine):
    tts = v3turbo.V3TurboVieNeuTTS.__new__(v3turbo.V3TurboVieNeuTTS)
    tts.sample_rate, tts.babble_retries = 48000, 1
    tts._resolve_ref = lambda *a: (None, None)
    tts.engine = engine
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps",
                        lambda *a, **kw: (texts, ["sentence"] * (len(texts) - 1)))
    monkeypatch.setattr(v3turbo, "phonemize_text_with_emotions", lambda x: x)
    return tts


def test_cpu_short_stream_validates_before_emitting(monkeypatch):
    engine, state = fake_onnx([(1, True), (6, False)], retries=1)
    tts = cpu_wrapper(monkeypatch, ["a"], engine)
    wavs = list(tts.infer_stream("x", frame_cap=False, max_new_frames=100, apply_watermark=False))
    assert len(wavs) == 1 and np.any(wavs[0])
    assert state["attempt"] == 1


def test_cpu_stream_close_closes_active_chunk_without_starting_next(monkeypatch):
    started, closed = [], []
    def stream(**kwargs):
        started.append(kwargs["phonemes"])
        try:
            yield np.full(6 * 3840, .1, np.float32)
            yield np.full(6 * 3840, .1, np.float32)
        finally:
            closed.append(kwargs["phonemes"])
    tts = cpu_wrapper(monkeypatch, ["first", "second"], SimpleNamespace(infer_stream=stream))
    iterator = tts.infer_stream("x", apply_watermark=False)
    assert np.any(next(iterator))
    iterator.close()
    assert started == closed == ["first"]


def test_cpu_short_stream_all_invalid_raises(monkeypatch):
    engine, state = fake_onnx([(6, True)] * 2, retries=1)
    tts = cpu_wrapper(monkeypatch, ["a"], engine)
    with pytest.raises(RuntimeError, match="valid"):
        list(tts.infer_stream("x", apply_watermark=False))
    assert state["attempt"] == 1


@pytest.mark.parametrize("all_silent", [False, True])
def test_trailing_accumulator_matches_concatenation_for_split_windows(all_silent):
    wav = np.r_[np.zeros(23), np.full(155, .1), np.zeros(147)].astype(np.float32)
    if all_silent:
        wav[:] = 0
    for width in [1, 7, 13, 37, 95, 325]:
        state = StreamingSilence(1000)
        for i in range(0, len(wav), width):
            state.update(wav[i:i + width])
            assert state.pending.size < 10
        lead, tail = edge_silence(wav, 1000)
        assert state.tail == (len(wav) if lead == len(wav) else tail)


@pytest.mark.parametrize("value", [np.nan, np.inf, 0., 1e-7])
def test_validator_rejects_nonfinite_and_effective_silence(value):
    q = audio_candidate(np.full(6 * 3840, value, np.float32), 48000, "a", 13, 6)
    assert not q.valid
