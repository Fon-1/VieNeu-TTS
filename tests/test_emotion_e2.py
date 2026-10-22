"""Offline CPU checks for paired drift, CER and sample planning."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.emotion import eval_drift, sample_e1


def pairs(tmp_path):
    base, lora = tmp_path / "base", tmp_path / "lora"
    base.mkdir()
    lora.mkdir()
    audio = np.sin(np.arange(16000) * 2 * np.pi * 200 / 16000).astype(np.float32) * 0.1
    for folder in (base, lora):
        sf.write(folder / "a.wav", audio, 16000)
    rows = [{"id": "a", "file": "a.wav", "voice": "Ngọc Linh", "emotion": "neutral",
             "text": "Hôm nay trời rất đẹp."}]
    path = tmp_path / "manifest.jsonl"
    path.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    return base, lora, rows, path


class Encoder:
    def embed(self, wav, sr):
        assert wav.ndim == 1 and sr == 16000
        return np.array([1, 2, 3], np.float32)


def test_cosine_normalization_and_rejection():
    assert eval_drift.cosine([1, 2], [3, 6]) == pytest.approx(1)
    assert eval_drift.cosine([1, 0], [0, 1]) == 0
    for bad in ([0, 0], [float("nan"), 1], [1]):
        with pytest.raises(ValueError):
            eval_drift.cosine([1, 2], bad)


def test_paired_report_with_cer_and_reference(tmp_path):
    base, lora, rows, path = pairs(tmp_path)
    loaded = eval_drift.load_manifest(path, base, lora)
    calls = []
    def transcribe(wav, sr):
        calls.append(sr)
        return rows[0]["text"] if len(calls) == 1 else "Hôm nay trời rất xấu."
    report = eval_drift.evaluate(loaded, base, lora, Encoder(), transcribe=transcribe,
                                 references={"Ngọc Linh": [1, 2, 3]})
    assert calls == [16000, 16000]
    assert report["pairs"][0]["speaker_pass"]
    assert report["pairs"][0]["reference_delta"] == 0
    overall = report["summary"]["overall"]
    assert overall["base_cer"]["overall"]["cer"] == 0
    assert overall["lora_cer"]["overall"]["cer"] > 0
    assert "Ngọc Linh" in eval_drift.markdown(report)
    assert json.loads(json.dumps(report, allow_nan=False))["asr"] == "measured"


def test_skipped_asr_is_not_zero_cer(tmp_path):
    base, lora, rows, _ = pairs(tmp_path)
    report = eval_drift.evaluate(rows, base, lora, Encoder())
    assert report["asr"] == "skipped"
    assert report["summary"]["overall"]["base_cer"] is None
    assert "n/a" in eval_drift.markdown(report)


def test_low_similarity_is_flagged(tmp_path):
    base, lora, rows, _ = pairs(tmp_path)
    class Drift:
        n = 0
        def embed(self, wav, sr):
            self.n += 1
            return [1, 0] if self.n == 1 else [0, 1]
    report = eval_drift.evaluate(rows, base, lora, Drift())
    assert not report["pairs"][0]["speaker_pass"]
    assert not report["summary"]["overall"]["speaker_pass"]


@pytest.mark.parametrize("bad_file", ["../a.wav", "/a.wav", "a.mp3", "missing.wav"])
def test_invalid_or_missing_wav_rejected(tmp_path, bad_file):
    base, lora, rows, path = pairs(tmp_path)
    rows[0]["file"] = bad_file
    path.write_text(json.dumps(rows[0]), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        eval_drift.load_manifest(path, base, lora)


def test_duplicate_and_empty_manifests_rejected(tmp_path):
    base, lora, rows, path = pairs(tmp_path)
    path.write_text((json.dumps(rows[0]) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        eval_drift.load_manifest(path, base, lora)
    alias = {**rows[0], "id": "alias", "file": "./a.wav"}
    path.write_text(json.dumps(rows[0]) + "\n" + json.dumps(alias), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        eval_drift.load_manifest(path, base, lora)
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty"):
        eval_drift.load_manifest(path, base, lora)


def test_silence_and_nonfinite_threshold_rejected(tmp_path):
    base, lora, rows, _ = pairs(tmp_path)
    with pytest.raises(ValueError, match="threshold"):
        eval_drift.evaluate(rows, base, lora, Encoder(), threshold=float("nan"))
    sf.write(lora / "a.wav", np.zeros(16000), 16000)
    with pytest.raises(ValueError, match="silent"):
        eval_drift.evaluate(rows, base, lora, Encoder())


def test_sample_grid_and_untagged_controls():
    tagged = sample_e1.make_manifest(sample_e1.DEFAULT_TEXTS)
    plain = sample_e1.make_manifest(sample_e1.DEFAULT_TEXTS, untagged=True)
    assert len(tagged) == 10
    assert len({r["id"] for r in tagged}) == 10
    assert {r["voice"] for r in tagged} == {"Ngọc Linh", "Đức Trí"}
    assert {r["emotion"] for r in tagged} == set(sample_e1.TAGS)
    assert [r["seed"] for r in tagged] == [r["seed"] for r in plain]
    assert all(r["input_text"] == r["text"] for r in plain)
    assert all(r["input_text"].startswith(sample_e1.TAGS[r["emotion"]]) for r in tagged)
    with pytest.raises(ValueError):
        sample_e1.make_manifest([{"id": "../bad", "text": "hello"}])


def test_tools_help_and_import_remain_torch_free():
    code = ("import sys; from tools.emotion import eval_drift, sample_e1, export_onnx; "
            "assert 'torch' not in sys.modules")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    for tool in ("eval_drift", "sample_e1", "export_onnx"):
        proc = subprocess.run([sys.executable, str(ROOT / "tools/emotion" / (tool + ".py")), "--help"],
                              cwd=ROOT, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_asr_missing_local_model_fails_before_import(tmp_path):
    from tools.emotion import asr_check
    with pytest.raises(FileNotFoundError, match="Local faster-whisper"):
        asr_check.load("cpu", model_path=tmp_path / "missing")
