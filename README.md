# VieNeu-TTS (fork)

Bản fork của [pnnbao97/VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS), giấy phép Apache-2.0 (xem `LICENSE`).

Fork này chỉ giữ hai model **VieNeu-TTS v3**, ưu tiên chạy trên CPU:

- **v3 Turbo** (mặc định, 48 kHz): CPU chạy ONNX Runtime (fp32 hoặc int8), GPU chạy PyTorch. Hỗ trợ voice cloning từ audio mẫu.
- **v3 Nano** (preview, 24 kHz): model nhỏ, chỉ chạy ONNX trên CPU, dành cho máy yếu.

Các backend cũ (v1/v2, GGUF, LMDeploy, NeuCodec, XPU, remote) đã bị loại bỏ.

## Cài đặt

```bash
uv sync                  # bản CPU, không cần torch
uv sync --extra cuda     # thêm PyTorch cho GPU (tuỳ chọn)
```

## Chạy

```bash
uv run vieneu-web                      # Web UI (Gradio), http://127.0.0.1:7860
uv run python -m apps.openai_speech    # API tương thích OpenAI, http://127.0.0.1:8000
```

## SDK

```python
from vieneu import Vieneu

tts = Vieneu()                 # v3 Turbo; dùng Vieneu(mode="v3nano") cho v3 Nano
audio = tts.infer("Xin chào, đây là VieNeu-TTS.")
tts.save(audio, "out.wav")
```

## Kiểm thử

```bash
uv sync --group dev
uv run pytest
```
