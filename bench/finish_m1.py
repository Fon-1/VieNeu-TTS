"""Sequential, resumable M1 synthesis + supplemental long-form + ASR v2."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ct2-model", required=True, type=Path)
    parser.add_argument("--asr-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    full = BENCH / "results" / "full"
    old_report = full / "baseline.json"
    if not old_report.exists():
        raise SystemExit("ASR v1 baseline is not finished. Do not overlap timed TTS with it.")
    old = json.loads(old_report.read_text(encoding="utf-8"))
    if len(old) != 3 or any(r["all"]["asr_cases"] != r["expected_cases"] for r in old):
        raise SystemExit("ASR v1 baseline is incomplete.")
    source = BENCH / ".snapshots" / "m1"
    if not source.exists():
        raise SystemExit("Freeze the M1 source snapshot before running this pipeline.")
    env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1",
               HF_HOME=str(BENCH / ".cache" / "huggingface"), PYTHONUTF8="1")

    def run(script, *arguments, environment=env):
        subprocess.run([sys.executable, "-B", str(BENCH / script), *map(str, arguments)],
                       check=True, env=environment, cwd=ROOT)

    primary = [full / f"baseline_{m}" for m in ("turbo8", "turbo0", "nano")]
    for mode in ("turbo", "nano"):
        out = full / f"m1_{mode}"
        run("run.py", "synthesize", "--phase", "m1", "--mode", mode,
            "--source-root", source, "--output", out)
        baseline = primary[2 if mode == "nano" else 1]
        before = json.loads((baseline / "runtime.json").read_text(encoding="utf-8"))
        after = json.loads((out / "runtime.json").read_text(encoding="utf-8"))
        if before["artifacts"] != after["artifacts"] or before["voice"] != after["voice"]:
            raise RuntimeError(f"Model or voice changed: {out}")
        primary.append(out)
    long_root = BENCH / "results" / "long180"
    long_runs = []
    for phase, modes in (("baseline", ("turbo8", "turbo0", "nano")), ("m1", ("turbo", "nano"))):
        for mode in modes:
            out = long_root / f"{phase}_{mode}"
            long_runs.append(out)
            run("run.py", "synthesize", "--phase", phase, "--mode", mode,
                "--source-root", BENCH / ".snapshots" / phase,
                "--corpus", BENCH / "corpus_long.json", "--seed", "20261142", "--output", out)
    asr_env = dict(env, PYTHONPATH=str(BENCH / ".cache" / "asr-python") + os.pathsep + str(ROOT))
    run("asr_ct2.py", "transcribe", "--model-dir", args.ct2_model,
        "--device", args.asr_device, "--runs", *primary, *long_runs, environment=asr_env)
    run("asr_ct2.py", "report", "--runs", *primary,
        "--output", full / "comparison_v2", environment=asr_env)
    run("asr_ct2.py", "report", "--runs", *long_runs,
        "--output", long_root / "comparison_v2", environment=asr_env)


if __name__ == "__main__":
    main()
