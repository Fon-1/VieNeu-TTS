"""Small, deterministic metrics with no ASR or TTS dependency."""
from __future__ import annotations

import ctypes
import hashlib
import json
import platform
import re
import unicodedata
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized_text(text: str) -> str:
    """Case/punctuation normalization only: never correct numbers or words."""
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in text).split())


def edit_counts(reference, hypothesis) -> dict:
    """Levenshtein counts; deterministic ties prefer substitution, deletion, insertion."""
    # tuple: cost, substitutions, deletions, insertions
    prev = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        row = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            if ref == hyp:
                row.append(prev[j - 1])
                continue
            c, s, d, ins = prev[j - 1]
            sub = (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            delete = (c + 1, s, d + 1, ins)
            c, s, d, ins = row[-1]
            insert = (c + 1, s, d, ins + 1)
            row.append(min((sub, delete, insert), key=lambda x: x[0]))
        prev = row
    cost, sub, delete, insert = prev[-1]
    return {"errors": cost, "substitutions": sub, "deletions": delete,
            "insertions": insert, "reference_length": len(reference),
            "rate": cost / len(reference) if reference else (0.0 if not hypothesis else None)}


def score(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalized_text(reference), normalized_text(hypothesis)
    return {"characters": edit_counts(ref, hyp), "words": edit_counts(ref.split(), hyp.split())}


def active_seconds(wav: np.ndarray, sr: int, threshold_db: float = -40.0) -> float:
    """10-ms RMS activity, an explicit proxy, not a neural speech detector."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    hop = max(1, round(sr * .01))
    if not wav.size:
        return 0.0
    power = np.add.reduceat(wav.astype(np.float64) ** 2, np.arange(0, len(wav), hop))
    sizes = np.minimum(hop, len(wav) - np.arange(0, len(wav), hop))
    active = power / sizes > 10 ** (threshold_db / 10)
    return float(sizes[active].sum() / sr)


def rss_bytes() -> dict:
    if platform.system() == "Windows":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                    "PrivateUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"rss": c.WorkingSetSize, "peak_rss": c.PeakWorkingSetSize}
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"rss": None, "peak_rss": int(value * (1 if platform.system() == "Darwin" else 1024))}


def atomic_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def asr_segments(wav: np.ndarray, sr: int, max_seconds: float = 28.0):
    """Contiguous bounded windows; prefer quiet boundaries in the last five seconds."""
    start, max_n, hop = 0, int(sr * max_seconds), max(1, sr // 100)
    while start < len(wav):
        end = min(len(wav), start + max_n)
        if end < len(wav):
            lo = max(start + hop, end - 5 * sr)
            candidates = np.arange(lo, end - hop + 1, hop)
            powers = [float(np.mean(wav[i:i + hop].astype(np.float64) ** 2)) for i in candidates]
            end = int(candidates[int(np.argmin(powers))] + hop // 2)
        yield wav[start:end]
        start = end
