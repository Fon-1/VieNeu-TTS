# E1: cảm xúc đa giọng, chuẩn bị LoRA

## Phạm vi

E1 chuẩn bị dữ liệu và mã huấn luyện, **không train mô hình thật**. Runtime sản phẩm
vẫn ONNX CPU, không thêm Torch/CUDA vào serving. Whisper CUDA chỉ dùng chấm dữ liệu.
Các tag mới chưa có tác dụng cảm xúc bảo đảm trên checkpoint gốc chưa train.

| Cảm xúc | Tag VieNeu (alias) | Token | ID | Tag ElevenLabs |
|---|---|---|---:|---|
| Vui/hào hứng | `[vui]`, `[happy]`, `[excited]` | `<|emotion_4|>` | 12 | `[happy]` |
| Buồn | `[buồn]`, `[sad]` | `<|emotion_5|>` | 13 | `[sad]` |
| Giận | `[giận]`, `[angry]` | `<|emotion_6|>` | 14 | `[angry]` |
| Thì thầm | `[thì thầm]`, `[whispers]`, `[whisper]` | `<|emotion_7|>` | 15 | `[whispers]` |
| Trung tính | Không tag | Không thêm token | | Không tag |

Các cue 1..3 giữ nguyên. Nano chỉ mã hóa token có trong `emotion_tags` của bundle;
token chưa hỗ trợ bị loại nguyên khối, không đọc thành chữ `emotion`.
Tag 4..7 không vô hiệu hóa babble guard câu ngắn; độ dài chunk bỏ qua markup.

## Dữ liệu, chi phí và tái lập

- `tools/emotion/corpus_e1.jsonl`: 340 câu tiếng Việt tự viết, không trích sách.
  Mỗi cảm xúc 70 câu, neutral 60 câu (17,6%). 23.303 ký tự sạch, 25.613 kể cả tag.
- Tám giọng: Laura, Alice, Matilda, Jessica (nữ); George, Adam, Charlie, Callum (nam).
  Cả hai câu probe sad/angry đều CER 0 ở tám giọng này. Probe không chứng minh
  toàn bộ cảm xúc/giọng đều tự nhiên. Chia vòng tròn trong từng cảm xúc, một giọng/câu.
- ElevenLabs `eleven_v4`, tiếng Việt, PCM mono 48 kHz, seed cố định từng câu.
  Dự toán làm tròn lên từng request: **11.676 credit**, giới hạn 15.000.
  Chi phí thật lấy từ header; probe cũ 1.159 credit tính riêng.
- Không truy vấn quota/list voice vì key chỉ có quyền TTS. Không in key hoặc body lỗi
  từ dịch vụ. Key chỉ đọc từ môi trường hoặc `.env`, không chép sang dữ liệu/log.
- `generate_e1.py` mặc định chỉ dự toán. `--execute` mới chi tiền. Khóa độc quyền,
  journal trước mỗi request, checkpoint/hash WAV sau mỗi clip, manifest ghi nguyên tử.
  HTTP 401/402/quota dừng ngay; timeout có thể đã tính phí nên không tự gọi lại.
  Retry rate-limit/5xx theo client, chi phí ở phía dịch vụ có thể khác tổng response
  nếu dịch vụ đã tính phí một request lỗi. Không tự xóa pending journal/lock để ép resume.
- `verify_e1.py`: giữ nguyên WAV gốc; cắt mép bằng RMS 10 ms, ngưỡng tương đối
  -40 dB, sàn 1e-5, giữ đệm 100 ms để không cắt mất thì thầm. Không denoise/đổi gain.
  Thời lượng **sau cắt** phải 3–15 s. CER dùng `bench.m2_metrics.score` trên text sạch;
  chấp nhận <=10%, riêng thì thầm <=20%. Clip sai thời lượng không chạy ASR.
  Mọi loại bỏ được ghi rõ; không tự sinh bù và không dùng CER để khẳng định cảm xúc.

Các lệnh dưới đây chạy từ thư mục repo. **Không chạy lại `--execute` khi đã có runner.**

```powershell
.\.venv\Scripts\python.exe tools/emotion/generate_e1.py
# Chỉ khi đã được phép chi phí và không có request pending chưa rõ kết quả:
.\.venv\Scripts\python.exe tools/emotion/generate_e1.py --execute
.\.venv\Scripts\python.exe tools/emotion/verify_e1.py --device cuda --build-dataset
uv pip install --python .venv/Scripts/python.exe pyarrow
$env:HF_HOME = "$PWD/bench/.cache/huggingface"
.\.venv\Scripts\python.exe finetune/prepare_dataset.py --dataset-dir emotion_data/e1/dataset --multi-speaker
```

`emotion_data/` được gitignore. `wav/` là bản gốc; `trimmed/` là bản cắt;
`accepted.jsonl`, `rejected.jsonl`, `verification_summary.json` lưu quyết định và CER.
`dataset/metadata.csv` trích token đầu câu, `raw_audio/` chỉ chứa clip accepted,
`provenance.jsonl` giữ voice/emotion/hash. CSV có quote vì token chứa dấu `|`.
`train.parquet` gồm phones/codes/speaker_embedding/duration/text/file_name.
Mỗi clip lấy speaker embedding riêng. Đa giọng là chủ ý, không gộp thành một speaker.
Chỉ chuẩn bị dữ liệu chạy CPU; cần PyArrow nhưng không cần Torch.

`prepare_dataset.py` kiểm tra số frame từng clip bằng độ dài audio, shape codebook
và miền chỉ số; vẫn chặn phần đuôi nghi lỗi `455`. Không kết luận lỗi chỉ vì nhiều
clip có cùng mã cuối: probe thật của E1 cho thấy im lặng mã hóa thành `482`, còn
frame thừa của graph là `455` và SDK đã loại đúng. Giữ bằng chứng ở
`emotion_data/e1/codec_probe.json`, thống kê cuối ở `dataset/train.validation.json`.
Nếu cache thiếu `speaker_encoder.onnx`, tải graph từ đúng repo Turbo trước khi bật
offline; không thay bằng encoder của model khác.

## Học embedding đúng hàng

`--train-token-ids 12,13,14,15` thêm `TokenRowDelta` kích thước 4 × hidden_size
(3.072 tham số nếu hidden_size=768). Embedding gốc đóng băng.
Delta được chia sẻ giữa input embedding và text output head vốn tied; embedding
của semantic backbone vẫn trỏ cùng module. Optimizer chỉ thấy delta nên weight decay
không làm dịch các hàng còn lại. Không dùng `--unfreeze text_embeddings` hoặc head.
Mặc định vẫn chỉ LoRA attention/MLP; giữ speaker projection và audio embeddings đóng băng.

Adapter lưu thêm `token_rows.json` và `token_rows.safetensors`. `load_adapter` phục hồi
delta cùng LoRA, `merge_lora_into` cộng đúng một lần rồi buộc lại tied weights.
Adapter cũ không có hai file này vẫn dùng được. `load_adapter` phục vụ inference/merge,
**không phải resume optimizer**; checkpoint chỉ lưu adapter, không lưu AdamW/scheduler.

## Chạy trên GPU thuê

Đọc điều khoản/license ElevenLabs và quyền dùng giọng cho huấn luyện trước khi train
hoặc phân phối trọng số/dữ liệu. Không đưa `.env` lên máy thuê. Chỉ chuyển dữ liệu
accepted, repo và manifest cần thiết sau khi Lead cho phép upload.

Trên Linux có CUDA, trong môi trường riêng:

```bash
uv sync --extra finetune --group dev
uv run python finetune/train_lora.py \
  --data emotion_data/e1/dataset/train.parquet --run emotion_e1 \
  --r 8 --alpha 16 --dropout 0.05 --target backbone \
  --train-token-ids 12,13,14,15 \
  --batch-size 2 --grad-accum 4 --max-length 512 \
  --lr 5e-5 --weight-decay 0.01 --max-steps 120 --warmup-ratio 0.1 \
  --eval-ratio 0.1 --grad-checkpoint --eval-every 25 --save-every 25 \
  --log-every 5 --seed 42 --num-workers 2
uv run python finetune/merge_lora.py \
  --adapter finetune/output/emotion_e1/adapter \
  --out finetune/output/emotion_e1/merged
```

- VRAM **ước tính, chưa đo**: khoảng 8–12 GB cho cấu hình trên; ưu tiên GPU 16–24 GB.
  Acoustic decoder teacher forcing theo mọi frame có thể chiếm nhiều bộ nhớ.
  Nếu OOM, batch=1/grad-accum=8 trước khi giảm max-length; kiểm tra số row bị lọc.
- Bắt đầu 120 optimizer steps, nghe/đánh giá ở 25/50/75/100/120; chỉ tăng tới
  khoảng 200 nếu validation và giọng chưa xấu đi. Không xem loss giảm là đủ.
  Dataset nhỏ nên nhiều epoch dễ học giọng ElevenLabs thay vì học cảm xúc.
- Split mặc định là ngẫu nhiên cố định seed, không phải hold-out theo voice/mẫu câu.
  Dùng thêm bộ text tự viết chưa train và voice VieNeu chưa có trong dataset;
  nếu cần tuyên bố khả năng tổng quát, tạo split theo voice và nhóm mẫu câu riêng.

## Đánh giá trước/sau

1. Khóa model gốc, model đã merge, seed, text, sampler và reference. Dùng ít nhất
   Ngọc Linh và Đức Trí, thêm các preset VieNeu khác nếu có thể.
2. Mỗi giọng: ít nhất 10 câu neutral và 10 câu mỗi cảm xúc chưa dùng train.
   Sinh baseline không tag, baseline có tag, bản mới không tag và bản mới có tag.
   Giữ cùng preset speaker embedding/reference trong các nhánh.
3. Dùng **cùng speaker encoder** trích embedding WAV; chuẩn hóa L2. Tính cosine
   output với reference preset và cosine output mới với output baseline cùng câu.
   Báo trung vị, p10, phân bố theo giọng×cảm xúc và chênh lệch so baseline.
   Ngưỡng cảnh báo thử nghiệm: median cosine với reference giảm >0,03 hoặc neutral
   giảm rõ trên Ngọc Linh/Đức Trí thì nghe lại/dừng; đây không phải ngưỡng chuẩn đã kiểm định.
   Thì thầm làm speaker encoder khó hơn, không kết luận mất giọng chỉ từ cosine.
4. Nghe mù A/B: nhận đúng cảm xúc, cường độ, tự nhiên, giữ giọng, không đổi nội dung.
   Ít nhất hai người nghe; ghi riêng tỷ lệ nhận đúng và độ giống giọng.
   Với neutral, kiểm tra tránh tự phát buồn/giận hoặc giọng chuyển sang giọng EL.
5. CER cùng normalizer; câu ngắn báo riêng. Kiểm tra lặp/bịa tiếng, mất chữ, EOS,
   thời lượng, chuyển đoạn, cue 1..3 và đường Nano bỏ tag mới.

## Export ONNX và đo drift (E2)

`merge_lora.py` vẫn chỉ tạo checkpoint **PyTorch safetensors**, không phải backbone
ONNX. Dùng `tools/emotion/export_onnx.py` để merge adapter/token delta và xuất đủ
prefill/decode_step/acoustic_cached, shared weights, heads/embeddings, config/tokenizer,
kèm kiểm tra parity fp32 và lượng tử hóa int8 nếu yêu cầu.
Xem [EMOTION_E2.md](EMOTION_E2.md) cho lệnh export, `eval_drift.py`, bộ WAV ghép cặp
và một lệnh GPU `bash finetune/run_e1_gpu.sh <run_moi>`.
Không tuyên bố đã học cảm xúc chỉ vì numerical test đạt hoặc tag được nhận diện.
