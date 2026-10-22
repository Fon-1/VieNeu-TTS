#!/usr/bin/env bash
# Usage: bash finetune/run_e1_gpu.sh [run_name]
# Upload repo + emotion_data/e1/dataset/train.parquet and provenance/validation
# manifests ONLY after Lead approval. Never upload .env, API keys or the Windows
# venv/cache. Raw WAVs are optional for audit, not needed to train this parquet.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN="${1:-emotion_e1}"
[[ "$RUN" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid run name" >&2; exit 2; }
DATA="${E1_DATA:-$ROOT/emotion_data/e1/dataset/train.parquet}"
OUT="$ROOT/finetune/output/$RUN"
[[ -f "$DATA" ]] || { echo "Missing train.parquet: $DATA" >&2; exit 2; }
[[ ! -e "$OUT" ]] || { echo "Run exists; choose a NEW run name (not optimizer resume)." >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "A Linux NVIDIA CUDA host is required." >&2; exit 2; }
command -v uv >/dev/null || python3 -m pip install uv

# Separate training/export venv; serving .venv stays torch-free.
export UV_PROJECT_ENVIRONMENT="$ROOT/finetune/output/.venv-e1-gpu"
export HF_HOME="${HF_HOME:-$ROOT/bench/.cache/huggingface}"
uv sync --locked --extra finetune --group dev --python 3.12
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$PY" -r "$ROOT/finetune/requirements-onnx.txt"
"$PY" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the finetune environment")
mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
if mem < 15:
    raise SystemExit(f"Use a 16-24 GB GPU, found {mem:.1f} GiB")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This recipe requires bf16-capable CUDA")
print(f"Training on {torch.cuda.get_device_name(0)}, {mem:.1f} GiB; inference/export remain CPU")
PY

# Freeze the same model revision for training, export, and paired baseline.
BASE_REVISION="${E1_BASE_REVISION:-61b85e3d937fbbacb387714180e8182823512523}"
BASE_DIR="$("$PY" - "$BASE_REVISION" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download("pnnbao-ump/VieNeu-TTS-v3-Turbo", revision=sys.argv[1],
    allow_patterns=["update/*", "onnx_update/*", "config.json", "speaker_encoder.onnx", "denoiser.onnx"]))
PY
)"
mkdir -p "$OUT"
"$PY" - "$DATA" "$OUT" "$BASE_DIR" <<'PY'
import hashlib, json, pathlib, sys
data, out, base = map(pathlib.Path, sys.argv[1:])
with data.open("rb") as f:
    sha = hashlib.file_digest(f, "sha256").hexdigest()
(out / "input_manifest.json").write_text(json.dumps(
    {"data_sha256": sha, "base_snapshot": str(base)}, indent=2), encoding="utf-8")
PY
"$PY" -m pip freeze > "$OUT/environment.txt" 2>/dev/null || uv pip freeze --python "$PY" > "$OUT/environment.txt"
"$PY" finetune/train_lora.py \
  --base "$BASE_DIR" --subfolder update --data "$DATA" --run "$RUN" \
  --r 8 --alpha 16 --dropout 0.05 --target backbone --train-token-ids 12,13,14,15 \
  --batch-size "${E1_BATCH_SIZE:-2}" --grad-accum "${E1_GRAD_ACCUM:-4}" --max-length 512 \
  --lr 5e-5 --weight-decay 0.01 --max-steps "${E1_MAX_STEPS:-120}" --warmup-ratio 0.1 \
  --eval-ratio 0.1 --grad-checkpoint --eval-every 25 --save-every 25 \
  --log-every 5 --seed 42 --num-workers 2 2>&1 | tee "$OUT/train.log"
"$PY" tools/emotion/export_onnx.py --base "$BASE_DIR" --adapter "$OUT/adapter" \
  --out "$OUT/onnx" --int8 2>&1 | tee "$OUT/export.log"
for CONDITION in tagged untagged; do
  EXTRA=()
  [[ "$CONDITION" == untagged ]] && EXTRA+=(--untagged)
  "$PY" tools/emotion/sample_e1.py --base-onnx "$BASE_DIR/onnx_update" \
    --lora-onnx "$OUT/onnx/onnx_update" --checkpoint "$BASE_DIR" \
    --out "$OUT/samples_$CONDITION" "${EXTRA[@]}" 2>&1 | tee "$OUT/samples_$CONDITION.log"
  ASR=(--skip-asr)
  if [[ -n "${E1_ASR_MODEL:-}" ]]; then
    uv pip install --python "$PY" faster-whisper
    ASR=(--asr-model "$E1_ASR_MODEL" --asr-device "${E1_ASR_DEVICE:-cuda}")
  fi
  "$PY" tools/emotion/eval_drift.py --base-dir "$OUT/samples_$CONDITION/base" \
    --lora-dir "$OUT/samples_$CONDITION/lora" --manifest "$OUT/samples_$CONDITION/manifest.jsonl" \
    --speaker-encoder "$BASE_DIR/speaker_encoder.onnx" --out "$OUT/drift_$CONDITION" "${ASR[@]}"
done
echo "Done: $OUT. Smoke samples are NOT emotion-quality acceptance; review blind A/B and CER."
