import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finetune"))
from prepare_dataset import check_codec_frames, check_tail_codes


def test_codec_guard_rejects_extra_and_missing_frames():
    correct = np.full((13, 16), 482, dtype=np.int64)  # one second, padded to 13 frames
    check_codec_frames(correct, 48000, 48000, 16)
    with pytest.raises(ValueError, match="frame count"):
        check_codec_frames(np.concatenate([correct, correct[:1]]), 48000, 48000, 16)
    with pytest.raises(ValueError, match="frame count"):
        check_codec_frames(correct[:-1], 48000, 48000, 16)
    with pytest.raises(ValueError, match="indices"):
        check_codec_frames(np.full((13, 16), 1024, np.int64), 48000, 48000, 16)


def test_repeated_silence_is_not_extra_pad_artifact():
    recs = [{"codes": [[123] * 16, [482] * 16]} for _ in range(25)]
    assert check_tail_codes(recs)["known_pad_tail_count"] == 0
    recs[0]["codes"][-1][0] = 455
    assert check_tail_codes(recs)["known_pad_tail_count"] == 1
    for r in recs:
        r["codes"][-1][0] = 455
    with pytest.raises(ValueError, match="pad artifact"):
        check_tail_codes(recs)
