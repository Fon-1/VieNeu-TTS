"""Sampler algebra tests use a NumPy tensor shim, not a mocked CUDA runtime.

This executes the actual scalar/row function AST without importing the GPU
model graph or installing torch. A separate optional real-torch check covers
API compatibility when that backend is installed.
"""
import ast
from collections import namedtuple
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

ROOT = Path(__file__).resolve().parents[1] / "src" / "vieneu"


class Tensor(np.ndarray):
    def __new__(cls, value):
        return np.asarray(value).view(cls)
    def argmax(self, dim=-1):
        return Tensor(np.asarray(self).argmax(axis=dim))
    def clamp(self, min=None, max=None):
        return Tensor(np.clip(np.asarray(self), min, max))
    def gather(self, dim, index):
        return Tensor(np.take_along_axis(np.asarray(self), np.asarray(index), axis=dim))
    def view(self, *shape):
        return Tensor(np.asarray(self).reshape(*shape))
    def cumsum(self, dim=-1):
        return Tensor(np.asarray(self).cumsum(axis=dim))
    def clone(self):
        return Tensor(np.asarray(self).copy())
    def masked_fill(self, mask, value):
        return Tensor(np.where(mask, value, self))
    def scatter_(self, dim, index, value):
        np.put_along_axis(self, np.asarray(index), np.asarray(value), axis=dim)
        return self
    def squeeze(self, dim):
        return Tensor(np.asarray(self).squeeze(axis=dim))
    def softmax(self, dim):
        return softmax(self, dim)
    def size(self, dim):
        return self.shape[dim]


def softmax(x, dim=-1):
    a = np.asarray(x)
    e = np.exp(a - np.max(a, axis=dim, keepdims=True))
    return Tensor(e / e.sum(axis=dim, keepdims=True))


def fake_torch(captured):
    Pair = namedtuple("Pair", "values indices")
    def sort(x, descending=True, dim=-1):
        indices = np.argsort(-np.asarray(x) if descending else np.asarray(x), axis=dim, kind="stable")
        return Pair(Tensor(np.take_along_axis(x, indices, axis=dim)), Tensor(indices))
    def topk(x, k, dim=-1):
        vals, idx = sort(x, dim=dim)
        return Pair(Tensor(np.take(vals, range(k), axis=dim)), Tensor(np.take(idx, range(k), axis=dim)))
    def multinomial(probs, num_samples=1):
        captured.append(np.asarray(probs).copy())
        return Tensor(np.asarray(probs).argmax(axis=-1)[..., None])
    return SimpleNamespace(
        sort=sort, topk=topk, multinomial=multinomial,
        nan_to_num=lambda x, **kw: Tensor(np.nan_to_num(x, **kw)),
        full_like=lambda x, v: Tensor(np.full_like(np.asarray(x), v)),
        where=lambda c, a, b: Tensor(np.where(c, a, b)),
    )


def load_function(relative_path, name, torch, namespace=None):
    path = ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), fn],
                        type_ignores=[])
    ns = {"torch": torch, "F": SimpleNamespace(softmax=softmax), "math": math, **(namespace or {})}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
    return ns[name]


@pytest.mark.parametrize("top_k,top_p", [(2, .7), (0, 0), (2, 0), (0, -.5), (99, 1), (0, .5)])
def test_scalar_and_row_gpu_probabilities_match(top_k, top_p):
    captured = []
    torch = fake_torch(captured)
    scalar = load_function("v3_turbo_serve/fused.py", "sample_gpu", torch)
    rows = load_function("v3_turbo_serve/fused.py", "sample_gpu_rows", torch)
    logits = Tensor(np.log([[.6, .25, .15]]))
    scalar(logits, 1., top_k, top_p)
    expected = captured.pop()
    rows(logits, Tensor([[1.]]), Tensor([[top_k]]), Tensor([[top_p]]))
    np.testing.assert_allclose(captured.pop(), expected, atol=1e-7)


@pytest.mark.parametrize("top_k,top_p,logits", [
    (2, 1., [.4, .3, .3]), (0, .5, [.5, .5]), (0, 0., [.6, .25, .15]),
    (0, -.5, [.6, .25, .15]), (2, .7, [.6, .25, .15]),
])
def test_numpy_sampler_matches_scalar_support(monkeypatch, top_k, top_p, logits):
    captured = []
    scalar = load_function("v3_turbo_serve/fused.py", "sample_gpu", fake_torch(captured))
    values = np.log(np.asarray(logits, np.float32))
    scalar(Tensor(values[None]), 1., top_k, top_p)
    expected = captured.pop()[0]
    engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    # Select every candidate index once to recover its mapping to original vocabulary.
    actual = np.zeros(len(logits))
    for select in range(len(logits)):
        def choice(n, p):
            captured.append(np.asarray(p).copy())
            return min(select, n - 1)
        monkeypatch.setattr(np.random, "choice", choice)
        code = engine._sample(values, 1., top_k, top_p, 1., None)
        p = captured.pop()
        actual[code] = p[min(select, len(p) - 1)]
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_single_torch_temperature_zero_is_greedy():
    captured = []
    fn = load_function("_v3_turbo_engine/modeling_v3_turbo.py", "_sample_token", fake_torch(captured))
    assert int(fn(Tensor([1., 3., 2.]), temperature=0, top_k=0, top_p=1)) == 1
    assert not captured, "greedy sampling must not draw a random token"


def test_real_torch_scalar_rows_when_installed(monkeypatch):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "tensor"):
        pytest.skip("A different test installed a torch stub")
    import torch.nn.functional as F
    captured = []
    def sample(p, num_samples):
        captured.append(p.clone())
        return p.argmax(-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", sample)
    scalar = load_function("v3_turbo_serve/fused.py", "sample_gpu", torch, {"F": F})
    rows = load_function("v3_turbo_serve/fused.py", "sample_gpu_rows", torch, {"F": F})
    logits = torch.tensor([[.6, .25, .15]]).log()
    scalar(logits, 1., 2, .7)
    rows(logits, torch.ones(1, 1), torch.tensor([[2]]), torch.tensor([[.7]]))
    torch.testing.assert_close(*captured)
