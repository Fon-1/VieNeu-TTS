from types import SimpleNamespace

import numpy as np
import pytest

from bench.asr_ct2 import OPTIONS, attach_scores, decode, fingerprint, record_identity
from bench.build_long_corpus import corpus
from bench.metrics import score


def test_asr_identity_tracks_inputs_and_protocol():
    rec = dict(id="a", status="ok", text="Ba.", reference="ba", audio_sha256="abc")
    old = record_identity(rec, "v2")
    assert old != record_identity({**rec, "reference": "bốn"}, "v2")
    assert old != record_identity(rec, "v3")
    assert fingerprint({"b": 1, "a": 2}) == fingerprint({"a": 2, "b": 1})


def test_asr_windowing_keeps_every_original_sample():
    seen = []
    class Model:
        def transcribe(self, audio, **options):
            assert options == OPTIONS
            seen.append(audio)
            return iter([SimpleNamespace(text=" chào ", tokens=[1, 2])]), None
    wav = np.linspace(-0.1, 0.1, 16000 * 65, dtype=np.float32)
    result = decode(Model(), wav, 16000)
    np.testing.assert_array_equal(np.concatenate(seen), wav)
    assert max(map(len, seen)) <= 28 * 16000
    assert len(result["segments"]) == len(seen)
    assert result["text"] == " ".join(["chào"] * len(seen))


@pytest.mark.parametrize("wav", [np.array([]), np.array([np.nan]), np.zeros((2, 2))])
def test_asr_rejects_invalid_waveforms(wav):
    with pytest.raises(ValueError):
        decode(None, wav, 16000)


def test_asr_micro_average_includes_synthesis_failure():
    stats = {"rtf_total": 0.5, "cer": 99}
    attach_scores(stats, [{"asr": score("abc", "abc")}, {"asr": score("d", "")}])
    assert stats["cer"] == 0.25
    assert stats["deletion_rate"] == 0.25
    assert stats["asr_cases"] == 2
    assert stats["rtf_total"] == 0.5


def test_supplement_keeps_original_corpus_and_adds_longer_passage():
    data = corpus()
    assert data["long_form_words"] >= 780
    assert len(data["cases"]) == 1
    assert data["cases"][0]["id"] == "long_form_180"
    assert data["cases"][0]["text"] == data["cases"][0]["reference"]
    assert data["supplement_to_sha256"] == "fd94860994d1c97ace99cbfe84f9c913ba18767ef3a64fbda3baf5e8924b88e7"
