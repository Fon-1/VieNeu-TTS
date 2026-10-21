import numpy as np
import pytest

from bench.build_corpus import corpus
from bench.metrics import active_seconds, asr_segments, edit_counts, normalized_text, score


def test_corpus_has_fixed_categories_and_manual_references():
    data = corpus()
    assert len(data["cases"]) == 121
    assert len({c["id"] for c in data["cases"]}) == 121
    assert data["long_form_words"] >= 550
    assert all(c["reference"] and c["text"] for c in data["cases"])


def test_edit_counts_and_empty_failure():
    assert edit_counts("abc", "adc")["substitutions"] == 1
    assert edit_counts("abc", "ac")["deletions"] == 1
    assert edit_counts("abc", "abxc")["insertions"] == 1
    assert edit_counts("abc", "")["rate"] == 1
    assert score("Xin chào!", "xin chào.")["words"]["rate"] == 0
    assert normalized_text("1.000") != normalized_text("một nghìn")


def test_active_duration_and_asr_segments_do_not_drop_samples():
    wav = np.r_[np.zeros(16000), np.ones(16000) * .1].astype(np.float32)
    assert active_seconds(wav, 16000) == pytest.approx(1)
    long = np.linspace(-.1, .1, 16000 * 65, dtype=np.float32)
    parts = list(asr_segments(long, 16000))
    assert max(map(len, parts)) <= 28 * 16000
    np.testing.assert_array_equal(np.concatenate(parts), long)
