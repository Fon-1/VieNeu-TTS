# E2: export ONNX, speaker drift, GPU recipe

Không gọi ElevenLabs, không cần API key. Không đưa Torch vào môi trường serving.
Adapter smoke hai bước CPU **không phải** mô hình đã học cảm xúc.

## 1. Export

Upstream GitHub `pnnbao97/VieNeu-TTS` hiện không có script export Turbo public
trong tree đã kiểm tra; Hub cung cấp graph, không cung cấp exporter.
Exporter mới dùng projection đã merge từ model, diễn tả attention/cache/RMSNorm
và RoPE tường minh, rồi đối chiếu với forward PyTorch gốc.

Trong môi trường finetune riêng (đã có extra `finetune`):

```bash
uv pip install --python /path/to/finetune/bin/python -r finetune/requirements-onnx.txt
/path/to/finetune/bin/python tools/emotion/export_onnx.py \
  --base pnnbao-ump/VieNeu-TTS-v3-Turbo \
  --revision 61b85e3d937fbbacb387714180e8182823512523 \
  --adapter finetune/output/emotion_e1/adapter \
  --out finetune/output/emotion_e1/onnx --int8
```

- `--base` cũng nhận thư mục snapshot local; `--subfolder update` là mặc định.
  Không truyền `--adapter` để export base, không phải một thư mục adapter rỗng.
  “Adapter rỗng” trong test nghĩa là adapter hợp lệ có LoRA B và token delta bằng 0.
- `load_adapter` + `merge_lora_into` cộng LoRA và delta token đúng một lần.
  Embedding và head tied sau merge được ghi vào `vieneu_v3_heads.npz`.
- `onnx_update/`: prefill, decode_step, acoustic_cached, một file shared data
  deduplicate trọng số, heads NPZ, config và tokenizer.
- `onnx_int8/`: cùng ABI; **weight-only W8A32**, linear weights int8 đối xứng
  per-output-channel qua ONNX `DequantizeLinear`; activations, heads, embeddings
  vẫn fp32. Dynamic quantization cả activation đã không qua gate Turbo, kể cả
  thử giữ attention fp32. W8A32 giảm dung lượng lưu trữ, **không hứa tăng tốc
  hoặc giảm RAM** (ORT có thể dequantize constant khi nạp). Không tương đương
  bản dynamic-int8 upstream; vẫn phải nghe/đo riêng so với fp32.
- Kiểm tra bắt buộc: nhiều độ dài prefill, cache backbone tăng dần, acoustic
  empty-cache rồi incremental, mọi audio head, EOS/text logits, speaker anchor
  và embedding NumPy của runtime. fp32 `atol=rtol=3e-4`; int8 normalized RMSE
  mỗi phép so <=0,08. Đây là numerical gate, chưa phải đánh giá chất lượng.
- Không ghi đè output có sẵn. Export vào staging, chỉ chuyển sang `--out` khi
  mọi graph yêu cầu qua validation. `export_report.json` giữ sai số.
- Không export lại MOSS codec, speaker encoder hay denoiser. Runtime tiếp tục
  dùng đúng file base. Khi triển khai offline, chuyển cả cache/model phụ.

Runtime **không cần Torch**:

```python
from vieneu import Vieneu
tts = Vieneu(mode="v3turbo",
             backbone_repo="pnnbao-ump/VieNeu-TTS-v3-Turbo",
             onnx_dir="finetune/output/emotion_e1/onnx/onnx_update")
wav = tts.infer("[happy] Hôm nay chúng ta cùng đi dạo nhé.", voice="Ngọc Linh")
```

Đổi `onnx_dir` thành `.../onnx_int8` để thử int8. Không đưa đường dẫn checkpoint
PyTorch `merged/update` vào `onnx_dir`.

Smoke thật, tùy chọn, CPU, cần base đã tải và parquet E1:

```bash
python finetune/smoke_onnx.py --base /models/turbo-snapshot \
  --data emotion_data/e1/dataset/train.parquet --out emotion_data/e2_smoke_new
```

Lệnh này tạo adapter zero và adapter rank 2 train hai bước trên hai mẫu E1 ngắn,
kiểm tra base exact/embedding rows, export fp32/int8. Không dùng adapter smoke
để kết luận chất lượng cảm xúc.

## 2. WAV ghép cặp và đo drift

Sinh 5 cảm xúc × Ngọc Linh/Đức Trí, base và LoRA cùng seed/text/tag/preset/sampler:

```bash
python tools/emotion/sample_e1.py \
  --base-onnx /models/turbo-snapshot/onnx_update \
  --lora-onnx finetune/output/emotion_e1/onnx/onnx_update \
  --checkpoint /models/turbo-snapshot --out emotion_data/e2_samples
```

`base/`, `lora/`, `manifest.jsonl`, `protocol.json` (hash graph/preset và sampler).
`--codec-dir` dùng codec ONNX local. Mặc định chỉ một câu held-out mỗi ô (20 WAV),
chưa đủ acceptance. `--texts heldout.jsonl` nhận mỗi dòng `{"id":"case_001",
"text":"Câu chưa có trong train."}`. Chạy thêm `--untagged` vào output mới để
có đủ bốn nhánh E1 (base/LoRA × có/không tag). Hai lần dùng cùng seed.

Có thể dùng hai bộ WAV tự sinh, chỉ cần một manifest ghép cặp:

```json
{"id":"ngoc_linh_happy_001","file":"ngoc_linh_happy_001.wav","voice":"Ngọc Linh","emotion":"happy","text":"Hôm nay chúng ta cùng đi dạo nhé."}
```

`file` là đường dẫn tương đối giống nhau dưới cả hai thư mục. `text` là lời đọc
sạch, không tag. Tool chặn thiếu file, duplicate, path traversal, WAV lỗi/silent
và embedding zero/NaN; không tự bỏ cặp lỗi khiến thống kê đẹp giả.

```bash
python tools/emotion/eval_drift.py \
  --base-dir emotion_data/e2_samples/base --lora-dir emotion_data/e2_samples/lora \
  --manifest emotion_data/e2_samples/manifest.jsonl \
  --speaker-encoder /models/turbo-snapshot/speaker_encoder.onnx \
  --out emotion_data/e2_drift --skip-asr
```

Không chỉ định encoder thì chỉ tra cache Turbo local, không tự tải encoder khác.
Mỗi WAV downmix mono, dùng cùng ONNX speaker encoder/fbank của runtime, resample
đúng trong encoder; encoder đọc tối đa 30 giây như runtime. Cosine chuẩn hóa L2.
Ngưỡng thử nghiệm **cosine >= 0,85** cho từng cặp; nhóm chỉ pass khi mọi cặp pass.
JSON/Markdown có median/p10/min theo giọng × cảm xúc; preset có sẵn thì thêm
cosine với reference và delta, cảnh báo median delta < -0,03 trong JSON.
Thì thầm có thể làm embedding kém ổn định, phải nghe A/B.

CER chạy qua `tools/emotion/asr_check.py`, dùng `bench.m2_metrics.score`.
Không truyền `--skip-asr` để đo CER thật. Nếu không có model local thì báo lỗi,
không tải model lớn tự động, không thay CER chưa đo bằng 0.

```bash
# Máy đo ASR có RTX 3050, faster-whisper + CUDA/cuDNN tương thích:
python tools/emotion/eval_drift.py \
  --base-dir emotion_data/e2_samples/base --lora-dir emotion_data/e2_samples/lora \
  --manifest emotion_data/e2_samples/manifest.jsonl \
  --speaker-encoder /models/turbo-snapshot/speaker_encoder.onnx \
  --asr-device cuda --asr-model /models/faster-whisper-large-v3 \
  --out emotion_data/e2_drift_asr
```

Whisper `vi`, beam 1, không VAD, không previous-text context. JSON giữ CER từng cặp,
micro-average và nhóm câu <=4 tiếng riêng, hash WAV/encoder/normalizer/manifest.
Speaker gate không thay thế CER, nghe mù, EOS, lỗi lặp hay đo cảm xúc.

## 3. Một lệnh trên Linux GPU thuê

**Chỉ upload sau khi Lead cho phép và kiểm tra license/quyền dùng dữ liệu.**

Cần upload:

1. Repo gồm thay đổi E1/E2, `uv.lock`, `pyproject.toml`, assets preset.
2. `emotion_data/e1/dataset/train.parquet` (338 dòng đã có phones/codes/speaker).
3. Nên kèm `dataset/train.validation.json`, `dataset/provenance.jsonl`,
   `verification_summary.json`, `accepted.jsonl` để truy nguồn. WAV gốc/trimmed
   chỉ cần khi audit/rebuild, **không cần** cho train parquet.

**Không upload** `.env`, key, credential, `.git`, Windows `.venv` hay toàn bộ home.
Có thể để script tải base/codec public. Nếu offline, upload đúng snapshot và cache
theo cấu trúc HF, không thay speaker encoder.

Host: Linux x86_64, Python/uv hoặc pip, NVIDIA driver hỗ trợ CUDA 12.8,
GPU bf16 16–24 GB, đủ RAM/disk cho export CPU (nên 16 GB RAM, 10 GB disk trống).

```bash
bash finetune/run_e1_gpu.sh emotion_e1_run1
```

Script dùng venv riêng `finetune/output/.venv-e1-gpu`, cài deps, pin snapshot base,
train cấu hình E1 120 steps, lưu checkpoint mỗi 25 steps, export fp32/int8,
sinh 40 WAV (5 × 2 × base/LoRA × tagged/untagged), đo drift. Không upload kết quả.
Run đã tồn tại bị chặn, không giả làm optimizer resume.

- Nếu OOM: run tên mới với `E1_BATCH_SIZE=1 E1_GRAD_ACCUM=8`.
- `E1_MAX_STEPS=...` chỉ đổi khi đã xem validation và nghe samples.
- Mặc định CER ghi **skipped** để không tải Whisper nặng.
  Có model ASR local: `E1_ASR_MODEL=/models/faster-whisper-large-v3` để bật CER,
  `E1_ASR_DEVICE=cuda` mặc định; `cpu` nếu cần.
- `E1_DATA`, `E1_BASE_REVISION`, `HF_HOME` có thể override.
- Đọc `train.log`, `export.log`, `export_report.json`, `drift_tagged.{json,md}`,
  `drift_untagged.{json,md}`, `input_manifest.json`, `environment.txt`.
  Numerical pass/smoke pass không phải cho phép đưa model lên production.

## Tests

```bash
# Runtime torch-free:
python -m pytest tests/test_emotion_e2.py tests/test_emotion_e1.py -q
python -m pytest -q
# Trong venv finetune, không bị torch stubs của tests/:
python -m pytest finetune/tests -q
bash -n finetune/run_e1_gpu.sh
```
