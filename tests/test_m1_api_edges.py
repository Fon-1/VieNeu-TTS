import pytest

from vieneu.v3nano import V3NanoVieNeuTTS
from vieneu.v3turbo import V3TurboVieNeuTTS
from vieneu_utils.core_utils import _classify_gap
from vieneu_utils.phonemize_text import phonemize_text_with_emotions


@pytest.mark.parametrize("kwargs", [{"silence_p": .3}, {"crossfade_p": .1}])
def test_turbo_rejects_ineffective_legacy_pause_overrides(kwargs):
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)
    with pytest.raises(ValueError, match="pauses"):
        tts.infer("x", **kwargs)


def test_empty_nano_batch_still_rejects_unknown_option():
    tts = V3NanoVieNeuTTS.__new__(V3NanoVieNeuTTS)
    with pytest.raises(TypeError, match="nonesuch"):
        tts.infer_batch([], nonesuch=True)


@pytest.mark.parametrize("text", ["Rồi sao…", '"Thật không?"', "(Đúng vậy!)"])
def test_original_sentence_end_behind_quote_or_ellipsis(text):
    assert _classify_gap(text) == "sentence"


def test_question_survives_inline_emotion_phonemization():
    assert phonemize_text_with_emotions("[cười] Bạn khỏe không?").endswith("?")
