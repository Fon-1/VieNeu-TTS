import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from bench import asr_ct2, m2, m2_resume
from bench.metrics import atomic_json, digest


@pytest.fixture
def run_fixture(tmp_path, monkeypatch):
    tts = tmp_path / "tts"
    out = tmp_path / "asr_cuda"
    monkeypatch.setattr(m2, "OUT", tts)
    monkeypatch.setattr(m2, "VOICES", [("adam", "Adam")])
    monkeypatch.setattr(m2_resume, "OUT", out)
    monkeypatch.setattr(m2_resume, "LEAD_REPORT", tmp_path / "lead.md")
    atomic_json(tts / "protocol.json", {"device": "cpu", "asr_device": "cpu"})
    cases = [{"id": "story_60", "category": "story", "text": "Hôm nay trời nắng rất đẹp.",
              "reference": "Hôm nay trời nắng rất đẹp."},
             {"id": "short", "category": "short", "text": "Xin chào.", "reference": "Xin chào."}]
    atomic_json(tts / "corpus.json", {"cases": cases})
    atomic_json(tts / "reference.json", {"seconds": 4.64})
    for mode in ("turbo", "nano"):
        run = tts / f"adam_{mode}"
        atomic_json(run / "config.json", {
            "mode": mode, "voice": "Adam", "protocol_sha256": digest(tts / "protocol.json"),
            "case_ids": [c["id"] for c in cases], "reference_audio_sha256": None,
        })
        atomic_json(run / "runtime.json", {"providers": ["CPUExecutionProvider"]})
        (run / "audio").mkdir()
        for i, case in enumerate(cases):
            sr = 48000 if mode == "turbo" else 24000
            path = run / "audio" / f"{case['id']}.wav"
            sf.write(path, np.ones(100 + i, dtype=np.float32) * 0.1, sr, subtype="FLOAT")
            atomic_json(run / f"{case['id']}.json", {
                **case, "status": "ok", "seed": m2.SEED + i, "sample_rate": sr,
                "seconds": 1.0, "duration": 2.0, "rtf": 0.5,
                "audio_sha256": digest(path), "rss": {"peak_rss": 2**20},
            })
    continuation = {"runner_sha256": digest(m2_resume.Path(m2_resume.__file__)),
                    "tts_protocol_sha256": digest(tts / "protocol.json")}
    atomic_json(out / "protocol.json", continuation)
    identity = {"device": "cuda", "compute_type": "int8_float16",
                "accelerator": {"name": "NVIDIA GeForce RTX 3050 Laptop GPU"},
                "continuation_protocol_sha256": digest(out / "protocol.json")}
    monkeypatch.setattr(m2_resume, "verify_protocol", lambda: continuation)
    monkeypatch.setattr(m2_resume, "asr_identity", lambda: identity)
    monkeypatch.setattr(m2_resume, "asr_environment", lambda: [])
    monkeypatch.setattr(m2_resume, "asr_model", lambda: object())
    return tts, out, identity


def test_verify_all_existing_checkpoints_including_completed_run(run_fixture):
    tts, _, _ = run_fixture
    assert len(m2_resume.verify_tts()) == 4
    (tts / "adam_turbo/audio/story_60.wav").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="WAV changed"):
        m2_resume.verify_tts(complete=False)


def test_complete_required_before_asr(run_fixture):
    tts, out, _ = run_fixture
    (tts / "adam_nano/short.json").unlink()
    assert len(m2_resume.verify_tts(complete=False)) == 3
    with pytest.raises(FileNotFoundError):
        m2_resume.transcribe()
    assert not (out / "tts_records.json").exists()


@pytest.mark.parametrize("kind", ["config", "provider", "reference", "seed", "sample_rate"])
def test_reject_changed_tts_identity(run_fixture, kind):
    tts, _, _ = run_fixture
    path = tts / "adam_turbo" / {
        "config": "config.json", "provider": "runtime.json",
    }.get(kind, "story_60.json")
    value = m2.load(path)
    if kind == "config":
        value["protocol_sha256"] = "changed"
    elif kind == "provider":
        value["providers"] = ["CUDAExecutionProvider"]
    elif kind == "reference":
        value["reference"] = "changed"
    else:
        value[kind] = 1
    atomic_json(path, value)
    with pytest.raises(RuntimeError, match="changed|Non-CPU"):
        m2_resume.verify_tts()


def test_cuda_cache_resume_and_report_do_not_modify_tts(run_fixture, monkeypatch):
    tts, out, identity = run_fixture
    before = {str(p.relative_to(tts)): digest(p) for p in tts.rglob("*") if p.is_file()}
    decoded = []
    monkeypatch.setattr(asr_ct2, "decode", lambda model, wav, sr:
                        decoded.append(sr) or {"text": "Hôm nay trời nắng rất đẹp.", "segments": []})
    m2_resume.transcribe()
    assert len(decoded) == 4
    m2_resume.transcribe()
    assert len(decoded) == 4
    assert (out / "transcript_cache" / asr_ct2.fingerprint(identity) / "config.json").is_file()
    assert not (tts / "asr_config.json").exists()
    atomic_json(out / "validation.json", {
        "pytest_exit_code": 0, "runner_sha256": digest(m2_resume.Path(m2_resume.__file__)),
    })
    (out / "pytest.log").write_text("10 passed, 1 skipped\n", encoding="utf-8")
    m2_resume.report()
    summary = m2.load(out / "summary.json")
    assert summary["tts_records_verified"] == 4
    assert all(r["rtf"] == 0.5 and r["peak_rss_mib"] == 1 for r in summary["rows"])
    assert "ASR CUDA" in m2_resume.LEAD_REPORT.read_text(encoding="utf-8")
    assert before == {str(p.relative_to(tts)): digest(p) for p in tts.rglob("*") if p.is_file()}
    path = out / "adam_turbo/story_60.json"
    value = m2.load(path)
    value["characters"]["errors"] += 1
    atomic_json(path, value)
    with pytest.raises(RuntimeError, match="ASR score changed"):
        m2_resume.report()


def test_reject_asr_identity_change_without_rewriting_old_config(run_fixture, monkeypatch):
    _, out, identity = run_fixture
    atomic_json(out / "asr_config.json", identity)
    original = digest(out / "asr_config.json")
    monkeypatch.setattr(m2_resume, "asr_identity", lambda: {**identity, "device": "cpu"})
    with pytest.raises(RuntimeError, match="Identity changed"):
        m2_resume.transcribe()
    assert digest(out / "asr_config.json") == original


def test_record_key_covers_tts_measurements_and_asr_device():
    record = {"audio_sha256": "wav", "reference": "Xin chào"}
    cuda = {"device": "cuda", "compute_type": "int8_float16"}
    original = m2_resume.input_key(record, "record", cuda)
    assert original != m2_resume.input_key(record, "new-rtf", cuda)
    assert original != m2_resume.input_key(record, "record", {"device": "cpu", "compute_type": "int8"})


def test_suite_finishes_cuda_smoke_before_cpu_tts_and_scores_after_all_tts(monkeypatch):
    seen = []
    monkeypatch.setattr(m2_resume, "prepare", lambda: seen.append("prepare"))
    monkeypatch.setattr(m2_resume, "verify_tts", lambda **kw: {})
    monkeypatch.setattr(m2_resume, "validate", lambda: seen.append("tests"))
    monkeypatch.setattr(m2_resume, "child", lambda command: seen.append(command))
    monkeypatch.setattr(m2, "child", lambda *args: seen.append(args))
    m2_resume.suite()
    assert seen[:4] == ["prepare", "tests", ("preflight",), "smoke"]
    assert seen[4:-2] == [("synthesize", "--mode", mode, "--voice", slug)
                         for slug, _ in m2.VOICES for mode in ("turbo", "nano")]
    assert seen[-2:] == ["transcribe", "report"]


@pytest.mark.parametrize("supported,actual", [(False, "int8_float16"), (True, "float16")])
def test_cuda_never_silently_falls_back(monkeypatch, supported, actual):
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(
        get_supported_compute_types=lambda *args: {"int8_float16"} if supported else {"int8"}))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(
        WhisperModel=lambda *args, **kw: SimpleNamespace(model=SimpleNamespace(device="cuda", compute_type=actual))))
    with pytest.raises(RuntimeError, match="unsupported|Unexpected actual"):
        m2_resume.asr_model()
