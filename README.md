# VieNeu-TTS (fork)

Bản fork của [pnnbao97/VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS), giấy phép Apache-2.0 (xem `LICENSE`).

Fork này chỉ giữ hai model **VieNeu-TTS v3**, runtime **chỉ chạy CPU**:

- **v3 Turbo** (mặc định, 48 kHz): ONNX Runtime fp32 hoặc int8. Hỗ trợ voice cloning từ audio mẫu.
- **v3 Nano** (preview, 24 kHz): ONNX CPU, model nhỏ, hỗ trợ preset và voice cloning.

Các backend cũ (v1/v2, GGUF, LMDeploy, NeuCodec, XPU, remote) đã bị loại bỏ.

## Cài đặt

```bash
uv sync                  # bản CPU, không cần torch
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

`device="auto"` và `backend="auto"` vẫn được chấp nhận nhưng luôn dùng CPU/ONNX.
`cuda`, `mps`, backend PyTorch, `dtype`, `model_subfolder`, `moss_tokenizer`,
`max_batch_size`, `max_streams` của SDK và tham số sinh `batch_size` đã bị loại bỏ.
`infer_batch` vẫn trả danh sách waveform theo thứ tự, xử lý tuần tự trên CPU.
API HTTP vẫn có `VIENEU_MAX_STREAMS` để giới hạn số request đồng thời, không phải GPU batching.

## Fine-tune trên máy GPU riêng

```bash
uv sync --extra finetune
```

Các mô-đun modeling, configuration, checkpoint loader và prompt builder vẫn được giữ cho `finetune/`.
`finetune/merge_lora.py` tạo **checkpoint PyTorch** (`model.safetensors`, metadata `pt`),
**không** xuất backbone ONNX. Các file speaker encoder/denoiser ONNX được sao chép
không chứa trọng số backbone vừa học.

Muốn chạy checkpoint đã merge trên runtime CPU, cần bước export riêng sang bộ graph
`vieneu_prefill.onnx`, `vieneu_decode_step.onnx`, `vieneu_acoustic_cached.onnx`,
external weights `vieneu_backbone_shared.data`, heads/embedding `vieneu_v3_heads.npz`,
cùng config/tokenizer tương ứng; sau đó kiểm chứng kết quả fp32 (và lượng tử hóa nếu cần int8).
Fork chưa cung cấp bước export này. Không trỏ trực tiếp runtime CPU vào thư mục merge
hoặc dùng graph của model gốc rồi cho rằng trọng số LoRA đã được áp dụng.

`tools/novel` dùng giọng Ngọc Linh và truyền `style="doc_truyen"`. Trên Turbo,
`style` là tham số tương thích đã deprecated: phong cách đến từ reference của giọng,
không có chuyển đổi phong cách độc lập.

## Kiểm thử

Chuẩn hóa tiếng Việt chạy trước phonemization cho cả hai model. Quy ước:
`1.234` là một nghìn hai trăm ba mươi bốn, `3.14` và `3,14` là số thập phân;
ngày dùng ngày/tháng/năm (hoặc ISO), số La Mã chỉ được mở rộng sau nhãn chương/phần.
Emotion cue, dấu hỏi/cảm thán và xuống đoạn được giữ.

Benchmark M2: `python bench/m2.py suite`, chỉ CPU cho cả TTS và ASR.
Kết quả ở `bench/results/m2_listen/`, dùng cùng năm giọng preset và Ngọc Linh
clone vào Nano từ audio Turbo. CER chuẩn hóa hai phía giống nhau; câu ≤4 tiếng báo
riêng, không vào micro-average tổng. Giao thức/source được khóa khi chạy.

```bash
uv sync --group dev
uv run pytest
```
