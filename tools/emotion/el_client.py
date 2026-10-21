"""Minimal ElevenLabs text-to-speech client for building emotion training data.

The API key is read from ``ELEVENLABS_API_KEY`` or the repo ``.env``; it is never logged.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.elevenlabs.io"
SAMPLE_RATE = 48000


def api_key() -> str:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("ELEVENLABS_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("ELEVENLABS_API_KEY is not set (env or .env)")
    return key


class ElevenLabsError(RuntimeError):
    def __init__(self, status: int, body: str):
        # Never echo a remote error body: it may contain request data or credentials.
        try:
            detail = json.loads(body).get("detail", {})
            code = detail.get("status", "") if isinstance(detail, dict) else ""
        except (ValueError, AttributeError):
            code = ""
        known = {"quota_exceeded", "insufficient_credits", "rate_limit_exceeded",
                 "too_many_concurrent_requests", "invalid_api_key", "missing_permissions",
                 "voice_not_found", "model_not_found"}
        self.reason = code if code in known else "api_error"
        self.quota = status == 402 or "quota" in code.lower() or "credit" in code.lower()
        super().__init__(f"HTTP {status}: {self.reason}")
        self.status = status


def synthesize(text: str, voice_id: str, *, model: str = "eleven_v4", language: str = "vi",
               stability: float | None = None, seed: int | None = None,
               retries: int = 4, timeout: float = 180.0) -> tuple[np.ndarray, int]:
    """Return (float32 mono 48 kHz audio, character cost)."""
    body: dict = {"text": text, "model_id": model, "language_code": language}
    if stability is not None:
        body["voice_settings"] = {"stability": stability}
    if seed is not None:
        body["seed"] = int(seed)
    url = f"{API}/v1/text-to-speech/{voice_id}?output_format=pcm_{SAMPLE_RATE}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={"xi-api-key": api_key(), "Content-Type": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                pcm = resp.read()
                cost = int(resp.headers.get("character-cost") or -1)
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            return audio, cost
        except urllib.error.HTTPError as e:
            status, msg = e.code, e.read().decode("utf-8", "replace")
            # 429 = rate/concurrency limit, 5xx = transient; everything else is a caller error.
            error = ElevenLabsError(status, msg)
            if not error.quota and status in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2.0 * 2 ** attempt)
                continue
            raise error from None
        except (urllib.error.URLError, TimeoutError):
            # A timeout may occur after billing. Leave the caller's pending journal
            # intact rather than silently paying for the same sentence again.
            raise
    raise AssertionError("unreachable")
