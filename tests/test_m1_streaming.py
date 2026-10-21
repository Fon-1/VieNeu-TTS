import threading
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu import v3turbo
from vieneu_utils.core_utils import StreamingSilence, audio_candidate, edge_silence


class Handle:
    def __init__(self, wav):
        self.wav, self.closed = wav, False
        self.gen_done = threading.Event()
        self.gen_done.set()
    def __iter__(self):
        yield self.wav
    def close(self):
        self.closed = True


def gpu_wrapper(monkeypatch, texts, attempts):
    tts = v3turbo.V3TurboVieNeuTTS.__new__(v3turbo.V3TurboVieNeuTTS)
    tts.sample_rate, tts.babble_retries = 48000, 1
    tts._resolve_ref = lambda *a: (None, None)
    handles, requests = [], []
    def submit(**kw):
        requests.append(kw)
        handle = Handle(attempts[len(handles)])
        handles.append(handle)
        return handle
    tts._get_stream_scheduler = lambda: SimpleNamespace(submit=submit)
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps",
                        lambda *a, **kw: (texts, ["sentence"] * (len(texts) - 1)))
    monkeypatch.setattr(v3turbo, "phonemize_text_with_emotions", lambda x: x)
    return tts, handles, requests


def test_gpu_short_stream_validates_before_emitting(monkeypatch):
    tts, handles, requests = gpu_wrapper(monkeypatch, ["a"],
        [np.zeros(3840, np.float32), np.full(6 * 3840, .1, np.float32)])
    wavs = list(tts.infer_stream("x", frame_cap=False, max_new_frames=100, apply_watermark=False))
    assert len(wavs) == 1 and np.any(wavs[0])
    assert len(handles) == 2 and all(h.closed for h in handles)
    assert all(r["max_new_frames"] == 100 and r["frame_cap"] is False for r in requests)


def test_gpu_stream_close_cancels_prequeued_next_chunk(monkeypatch):
    tts, handles, _ = gpu_wrapper(monkeypatch, ["a a a a a", "a a a a a"],
        [np.full(6 * 3840, .1, np.float32)] * 2)
    stream = tts.infer_stream("x", apply_watermark=False)
    assert np.any(next(stream))
    assert len(handles) == 2
    stream.close()
    assert all(h.closed for h in handles)


def test_gpu_short_stream_all_invalid_raises_and_closes(monkeypatch):
    tts, handles, _ = gpu_wrapper(monkeypatch, ["a"], [np.zeros(6 * 3840, np.float32)] * 2)
    with pytest.raises(RuntimeError, match="valid"):
        list(tts.infer_stream("x", apply_watermark=False))
    assert len(handles) == 2 and all(h.closed for h in handles)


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
