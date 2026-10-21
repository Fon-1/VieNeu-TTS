"""E1 data tools: offline only. Paid API requests are always mocked."""
import io
import json
import sys
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.emotion import el_client, generate_e1
from tools.emotion.e1_common import BUDGET, VOICES, checked_records, load, plan


def test_corpus_budget_and_balanced_assignment():
    jobs, estimate = plan()
    assert estimate["counts"] == dict(happy=70, sad=70, angry=70, whisper=70, neutral=60)
    assert estimate["text_characters"] <= 30_000
    assert estimate["estimated_credit"] <= BUDGET
    assert Counter(v[2] for v in VOICES) == {"F": 4, "M": 4}
    for emotion in estimate["counts"]:
        counts = Counter(j["voice"] for j in jobs if j["emotion"] == emotion)
        assert len(counts) == 8 and max(counts.values()) - min(counts.values()) <= 1


def test_generator_resume_hash_and_no_duplicate_request(tmp_path, monkeypatch):
    jobs, estimate = plan()
    jobs = jobs[:2]
    calls = []
    def synth(text, voice, **kw):
        calls.append((text, voice))
        return np.ones(48000, np.float32) * 0.1, 30
    monkeypatch.setattr(el_client, "synthesize", synth)
    generate_e1.generate(tmp_path, jobs, estimate)
    generate_e1.generate(tmp_path, jobs, estimate)
    assert len(calls) == 2
    assert len(checked_records(tmp_path, jobs)) == 2
    assert load(tmp_path / "generation_summary.json")["actual_credit"] == 60
    (tmp_path / "wav" / f"{jobs[0]['id']}.wav").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        generate_e1.generate(tmp_path, jobs, estimate)
    assert len(calls) == 2


@pytest.mark.parametrize("status", [401, 402, 429])
def test_quota_and_auth_errors_are_not_retried_or_echoed(monkeypatch, status):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-only-not-a-real-key")
    calls = []
    def fail(req, **kw):
        calls.append(1)
        body = json.dumps({"detail": {"status": "quota_exceeded",
                                     "message": "test-only-not-a-real-key"}}).encode()
        raise urllib.error.HTTPError(req.full_url, status, "error", {}, io.BytesIO(body))
    monkeypatch.setattr(el_client.urllib.request, "urlopen", fail)
    with pytest.raises(el_client.ElevenLabsError) as exc:
        el_client.synthesize("offline test", "fake")
    assert len(calls) == 1
    assert "test-only-not-a-real-key" not in str(exc.value)


def test_pending_request_blocks_automatic_paid_retry(tmp_path, monkeypatch):
    jobs, estimate = plan()
    def uncertain(*a, **kw):
        raise TimeoutError("test transport failure")
    monkeypatch.setattr(el_client, "synthesize", uncertain)
    with pytest.raises(SystemExit, match="uncertain request"):
        generate_e1.generate(tmp_path, jobs[:1], estimate)
    with pytest.raises(RuntimeError, match="Uncertain paid request"):
        generate_e1.generate(tmp_path, jobs[:1], estimate)


def test_generation_lock_blocks_second_runner(tmp_path):
    jobs, estimate = plan()
    (tmp_path / "generation.lock").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_e1.generate(tmp_path, jobs, estimate)
    assert (tmp_path / "generation.lock").read_text() == "existing"


def test_trim_keeps_quiet_whisper_and_thresholds():
    from tools.emotion.verify_e1 import accepted_result, trim_edges
    sr = 48000
    tone = (np.sin(np.arange(sr * 4) * 2 * np.pi * 180 / sr) * 0.001).astype(np.float32)
    audio = np.concatenate([np.zeros(sr), tone, np.zeros(sr)])
    clip, start, end = trim_edges(audio, sr)
    assert 4 <= len(clip) / sr <= 4.21
    assert start > 0 and end > 0
    assert np.array_equal(clip, audio[start:len(audio) - end])
    assert accepted_result(4, 0.15, "whisper")[0]
    assert not accepted_result(4, 0.15, "sad")[0]
    assert not accepted_result(2.99, 0, "happy")[0]
    assert not accepted_result(15.01, 0, "happy")[0]
    assert len(trim_edges(np.zeros(sr), sr)[0]) == 0


def test_metadata_preserves_explicit_emotion_tokens(tmp_path):
    # Import preparation in a fresh interpreter: it must remain torch-free.
    import subprocess
    path = tmp_path / "metadata.csv"
    path.write_text('file_name|text\na.wav|"<|emotion_5|> Mẹ ơi, con về rồi."\n'
                    'b.wav|<|emotion_7|> Hãy nói khẽ thôi.|speaker\n', encoding="utf-8")
    code = (
        "import sys; sys.path.insert(0, 'finetune'); import prepare_dataset as p; "
        f"r=p.read_metadata({str(path)!r}); "
        "assert r[0]['text'].startswith('<|emotion_5|>'); "
        "assert r[1]['text'].startswith('<|emotion_7|>'); "
        "assert '<|emotion_5|>' in p.phonemize(r[0]['text']); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_verification_dataset_and_cache_round_trip(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tools.emotion import verify_e1
    jobs, estimate = plan()
    jobs = jobs[:2]
    tone = (np.sin(np.arange(48000 * 4) * 2 * np.pi * 180 / 48000) * 0.2).astype(np.float32)
    monkeypatch.setattr(el_client, "synthesize", lambda *a, **kw: (tone, 30))
    generate_e1.generate(tmp_path, jobs, estimate)
    monkeypatch.setattr(verify_e1, "plan", lambda: (jobs, estimate))
    monkeypatch.setattr(verify_e1.asr_check, "load",
                        lambda device: SimpleNamespace(model=SimpleNamespace(device="cpu", compute_type="int8")))
    calls = []
    def decode(*a):
        text = jobs[len(calls)]["text"]
        calls.append(text)
        return text
    monkeypatch.setattr(verify_e1.asr_check, "transcribe", decode)
    verify_e1.verify(tmp_path, "cpu", True)
    verify_e1.verify(tmp_path, "cpu", True)
    assert len(calls) == 2
    summary = load(tmp_path / "verification_summary.json")
    assert summary["overall"]["accepted"] == summary["dataset_rows"] == 2
    assert summary["overall"]["accepted_cer"] == 0
    assert len(list((tmp_path / "dataset/raw_audio").glob("*.wav"))) == 2
    assert "<|emotion_4|>" in (tmp_path / "dataset/metadata.csv").read_text(encoding="utf-8")
