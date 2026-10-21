import pytest

from vieneu_utils import phonemize_text as pt
from vieneu_utils.core_utils import babble_suspect, is_cue_only, max_expected_frames, syllable_count


@pytest.mark.parametrize("tag,k", [
    ("vui", 4), ("happy", 4), ("excited", 4), ("buồn", 5), ("sad", 5),
    ("giận", 6), ("angry", 6), ("thì thầm", 7), ("whispers", 7), ("whisper", 7),
])
def test_new_aliases_survive_normalization_and_phonemization(tag, k):
    text = f"[{tag.upper()}] Hôm nay chúng ta cùng đi qua khu vườn."
    chunks = pt.normalize_to_chunks_v3(text)
    phones = " ".join(pt.phonemize_text_with_emotions(c) for c in chunks)
    assert phones.startswith(f"<|emotion_{k}|>")
    assert phones.count("<|emotion_") == 1
    assert "[" not in phones


@pytest.mark.parametrize("k", [4, 5, 6, 7])
def test_style_tags_do_not_bypass_babble_guard_or_short_chunk_merge(k):
    import numpy as np
    token = f"<|emotion_{k}|>"
    ph = "tʃˈaː2w."
    tagged = token + " " + ph
    assert syllable_count(tagged) == 1
    assert max_expected_frames(tagged) == max_expected_frames(ph) == 13
    assert not is_cue_only(token)
    assert babble_suspect(np.zeros(4800), 48000, tagged, 13, 13)[0]
    chunks, gaps = pt._merge_short_chunks([token + " Chào.", "Đây là một câu dài hơn."], ["para"], 20)
    assert len(chunks) == 1 and not gaps and token in chunks[0]
    assert pt._effective_len(token + " Chào.") == len("Chào.")
