"""CPU sampler regressions, with explicit expected probability distributions."""
import numpy as np
import pytest

from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine


@pytest.mark.parametrize("top_k,top_p,probs,expected", [
    (2, 1., [.4, .3, .3], [.4, .3, .3]),  # retain ties at kth logit
    (0, .5, [.5, .5], [.5, .5]),          # retain threshold-crossing token
    (0, 0., [.6, .25, .15], [.6, .25, .15]),
    (0, -.5, [.6, .25, .15], [.6, .25, .15]),
    (2, .7, [.6, .25, .15], [1., 0., 0.]),  # top-k precedes nucleus
    (0, .7, [.6, .25, .15], [12/17, 5/17, 0.]),
    (99, 1., [.6, .25, .15], [.6, .25, .15]),
])
def test_numpy_sampler_distribution(monkeypatch, top_k, top_p, probs, expected):
    values = np.log(np.asarray(probs, np.float32))
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    actual = np.zeros(len(probs))
    for select in range(len(probs)):
        captured = []
        def choice(n, p):
            captured.append(np.asarray(p).copy())
            return min(select, n - 1)
        monkeypatch.setattr(np.random, "choice", choice)
        code = engine._sample(values, 1., top_k, top_p, 1., None)
        p = captured.pop()
        actual[code] = p[min(select, len(p) - 1)]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_temperature_zero_is_greedy_without_random_draw(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Greedy sampling must not draw a random token")
    monkeypatch.setattr(np.random, "choice", fail)
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    assert engine._sample(np.array([1., 3., 2.]), 0., 0, 1., 1., None) == 1
