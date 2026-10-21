"""Tests cho sliding-window repetition-penalty history (v3 Turbo)."""
import numpy as np
from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

from vieneu._v3_turbo_engine.rep_history import DEFAULT_REP_WINDOW, RepetitionHistory


def test_fifo_eviction():
    h = RepetitionHistory(2, window=4)
    for c in [10, 11, 12, 13]:
        h[0].add(c)
    assert set(h[0]) == {10, 11, 12, 13}
    h[0].add(14)  # đẩy 10 ra khỏi cửa sổ
    assert set(h[0]) == {11, 12, 13, 14}
    # kênh khác độc lập
    assert len(h[1]) == 0


def test_duplicate_counting():
    # Code lặp nhiều lần chỉ hết bị phạt khi MỌI bản sao đã ra khỏi cửa sổ.
    h = RepetitionHistory(1, window=3)
    h[0].add(7); h[0].add(7); h[0].add(8)
    h[0].add(9)   # đẩy bản 7 đầu tiên; 7 vẫn còn một bản trong cửa sổ
    assert set(h[0]) == {7, 8, 9}
    h[0].add(1)   # đẩy nốt bản 7 thứ hai
    assert set(h[0]) == {8, 9, 1}


def test_window_zero_is_unbounded():
    h = RepetitionHistory(1, window=0)
    for c in range(200):
        h[0].add(c)
    assert len(h[0]) == 200


def test_bounded_after_long_generation():
    # Chunk dài: số code bị phạt mỗi kênh không vượt quá window (thay vì ~45% codebook).
    rng = np.random.default_rng(0)
    h = RepetitionHistory(1, window=DEFAULT_REP_WINDOW)
    for _ in range(600):
        h[0].add(int(rng.integers(0, 1024)))
    assert len(h[0]) <= DEFAULT_REP_WINDOW


def test_setlike_interface_for_samplers():
    # Các hàm sampling dùng: truthiness, len(), iteration (sorted / np.fromiter).
    h = RepetitionHistory(1, window=8)
    assert not h[0]
    h[0].add(5); h[0].add(3)
    assert h[0]
    assert sorted(h[0]) == [3, 5]
    idx = np.fromiter(h[0], dtype=np.int64, count=len(h[0]))
    assert sorted(idx.tolist()) == [3, 5]


def test_sample_token_respects_window():
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    logits = np.array([2., 1.9] + [0.] * 126, np.float32)
    def sample(prev):
        return engine._sample(logits, 0., 25, .95, 1.2, prev)
    assert sample(None) == 0
    h = RepetitionHistory(1, window=8)
    h[0].add(0)
    assert sample(h[0]) == 1
    for c in range(100, 108):
        h[0].add(c)
    assert 0 not in set(h[0])
    assert sample(h[0]) == 0
