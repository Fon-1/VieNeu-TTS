# Astra: M1.5 + M2, TTS CPU / chấm ASR CUDA

Hoàn tất 1,464 case, 12 run / 6 cặp giọng; đã xác minh hash WAV và checkpoint.
Lỗi sinh: 0. Chưa nghe thủ công/MOS.

## Thay đổi và kiểm thử
- Runtime/apps/deploy chỉ CPU; Turbo ONNX fp32/int8, bỏ Torch/CUDA serving, Docker GPU và cuda extra.
- Giữ module fine-tune và rep_history; normalizer tiếng Việt dùng chung trước G2P.
- Đã sửa docstring merge/export/train trong finetune: checkpoint PyTorch cần export ONNX riêng.
- Full pytest: 258 passed, 1 skipped, 3 warnings in 15.45s. Xem pytest.log và validation.json trong thư mục ASR mới.
- Fine-tune cần Torch nên test tương ứng bị skip; chưa chạy training GPU hoặc build Docker.
- Không sửa tools/novel, kết quả M1, harness/snapshot/protocol TTS cũ; không dùng các lệnh Git bị cấm.

## Giao thức và identity
- TTS: Ryzen 5600H, CPUExecutionProvider, ORT 6 threads, BLAS 1, từng model/giọng trong tiến trình riêng.
- Turbo fp32 48 kHz; Nano 16 steps/CFG=3, 24 kHz; max_chars=140, warm-up=1, seed cố định, không watermark.
- 121 case gốc + 1 truyện mới cho mỗi model/giọng. Tiếp tục checkpoint cũ, không sinh lại các case đã lưu.
- ASR đo lường, không phải runtime sản phẩm: Whisper large-v3 CUDA int8_float16 trên NVIDIA GeForce RTX 3050 Laptop GPU.
- ASR overlay bench/.cache/asr-python chỉ vào tiến trình ASR. Không chạy ASR đồng thời TTS khi đo RTF.
- Smoke CUDA kết thúc trước TTS; chấm toàn corpus chỉ bắt đầu sau khi tất cả tiến trình TTS đã thoát.
- Protocol TTS cũ vẫn ghi dự định ASR CPU/int8. Protocol tiếp tục thay thế riêng phần ASR, không sửa hash cũ.
- TTS protocol SHA256: `d4c7d10692fd2766c27c9932146dcb17626a5a91aa0e88666c71fab82f349cde`.
- ASR identity SHA256: `de53d4cddb9069c379c71821428a2c3dc6552ac347aae705ae29f2b0ee6c537b`. Cache riêng theo identity, không dùng cache M1/CPU.
- CER chuẩn hóa cả reference/hypothesis, micro-average câu >4 tiếng; câu ≤4 tiếng báo riêng, giữ cả ảo giác ASR.
- RTF = tổng thời gian sinh / tổng thời lượng WAV. RSS = peak process lifetime, gồm model/warm-up/clone, không gồm ASR.
- Đây là một lượt đo, có resume qua phiên khởi động lại, không phải kiểm định thống kê.
- Ngọc Linh Nano clone từ reference Turbo 4.64s (tối đa 5s), không denoise.
- Reference này là giọng tổng hợp, không phải thu người thật. Tên preset chung không chứng minh cùng bản thu.

| Giọng | Model | N >4 / ≤4 | CER >4 | CER ≤4 | RTF | RSS MiB | Lỗi |
|---|---|---:|---:|---:|---:|---:|---:|
| Adam | turbo | 93 / 29 | 0.82% | 17.52% | 0.716 | 2190 | 0 |
| Adam | nano | 93 / 29 | 0.78% | 26.28% | 0.452 | 512 | 0 |
| Mai Anh | turbo | 93 / 29 | 0.89% | 2.55% | 0.701 | 2232 | 0 |
| Mai Anh | nano | 93 / 29 | 0.55% | 10.22% | 0.432 | 552 | 0 |
| Mỹ Duyên | turbo | 93 / 29 | 0.57% | 0.00% | 0.802 | 2408 | 0 |
| Mỹ Duyên | nano | 93 / 29 | 1.88% | 8.39% | 0.354 | 575 | 0 |
| Trúc Ly | turbo | 93 / 29 | 0.59% | 2.19% | 0.681 | 2091 | 0 |
| Trúc Ly | nano | 93 / 29 | 0.76% | 3.65% | 0.344 | 560 | 0 |
| Đức Trí | turbo | 93 / 29 | 0.46% | 26.64% | 0.614 | 3004 | 0 |
| Đức Trí | nano | 93 / 29 | 0.66% | 4.01% | 0.305 | 584 | 0 |
| Ngọc Linh | turbo | 93 / 29 | 2.90% | 78.83% | 0.575 | 2209 | 0 |
| Ngọc Linh | nano | 93 / 29 | 0.92% | 26.28% | 0.344 | 933 | 0 |

## WAV truyện nghe đối chiếu
Truyện cùng văn bản; thời lượng thực tế phụ thuộc model/giọng.
| Giọng | Model | Giây | RTF | CER | WAV |
|---|---|---:|---:|---:|---|
| Adam | turbo | 50.480 | 1.202 | 1.52% | [adam_turbo](E:/VieNeu-TTS/bench/results/m2_listen/adam_turbo/audio/story_60.wav) |
| Adam | nano | 47.610 | 0.292 | 2.07% | [adam_nano](E:/VieNeu-TTS/bench/results/m2_listen/adam_nano/audio/story_60.wav) |
| Mai Anh | turbo | 58.260 | 0.701 | 1.85% | [mai_anh_turbo](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_turbo/audio/story_60.wav) |
| Mai Anh | nano | 59.900 | 0.361 | 0.43% | [mai_anh_nano](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_nano/audio/story_60.wav) |
| Mỹ Duyên | turbo | 68.960 | 0.869 | 0.65% | [my_duyen_turbo](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_turbo/audio/story_60.wav) |
| Mỹ Duyên | nano | 74.250 | 0.282 | 0.87% | [my_duyen_nano](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_nano/audio/story_60.wav) |
| Trúc Ly | turbo | 48.670 | 0.708 | 0.65% | [truc_ly_turbo](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_turbo/audio/story_60.wav) |
| Trúc Ly | nano | 64.610 | 0.231 | 1.09% | [truc_ly_nano](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_nano/audio/story_60.wav) |
| Đức Trí | turbo | 71.190 | 0.703 | 0.54% | [duc_tri_turbo](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_turbo/audio/story_60.wav) |
| Đức Trí | nano | 81.000 | 0.257 | 0.54% | [duc_tri_nano](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_nano/audio/story_60.wav) |
| Ngọc Linh | turbo | 55.140 | 0.546 | 2.39% | [ngoc_linh_turbo](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_turbo/audio/story_60.wav) |
| Ngọc Linh | nano | 54.980 | 0.254 | 0.87% | [ngoc_linh_nano](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_nano/audio/story_60.wav) |

## WAV cần nghe kiểm tra (3 CER cao nhất mỗi run)
Bao gồm câu ngắn; CER cao có thể do TTS hoặc lỗi/ảo giác ASR, chưa phải kết luận nghe.
- Adam / turbo: [questions_02](E:/VieNeu-TTS/bench/results/m2_listen/adam_turbo/audio/questions_02.wav) (860.00%), [short_02](E:/VieNeu-TTS/bench/results/m2_listen/adam_turbo/audio/short_02.wav) (50.00%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/adam_turbo/audio/abbreviations_05.wav) (37.50%)
- Adam / nano: [short_04](E:/VieNeu-TTS/bench/results/m2_listen/adam_nano/audio/short_04.wav) (1280.00%), [short_05](E:/VieNeu-TTS/bench/results/m2_listen/adam_nano/audio/short_05.wav) (300.00%), [short_11](E:/VieNeu-TTS/bench/results/m2_listen/adam_nano/audio/short_11.wav) (41.67%)
- Mai Anh / turbo: [short_04](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_turbo/audio/short_04.wav) (100.00%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_turbo/audio/abbreviations_05.wav) (37.50%), [questions_06](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_turbo/audio/questions_06.wav) (20.00%)
- Mai Anh / nano: [short_02](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_nano/audio/short_02.wav) (175.00%), [short_03](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_nano/audio/short_03.wav) (125.00%), [short_05](E:/VieNeu-TTS/bench/results/m2_listen/mai_anh_nano/audio/short_05.wav) (100.00%)
- Mỹ Duyên / turbo: [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_turbo/audio/abbreviations_05.wav) (37.50%), [numbers_02](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_turbo/audio/numbers_02.wav) (13.51%), [abbreviations_03](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_turbo/audio/abbreviations_03.wav) (8.57%)
- Mỹ Duyên / nano: [abbreviations_20](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_nano/audio/abbreviations_20.wav) (110.87%), [short_15](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_nano/audio/short_15.wav) (73.33%), [questions_03](E:/VieNeu-TTS/bench/results/m2_listen/my_duyen_nano/audio/questions_03.wav) (60.00%)
- Trúc Ly / turbo: [short_02](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_turbo/audio/short_02.wav) (50.00%), [questions_04](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_turbo/audio/questions_04.wav) (40.00%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_turbo/audio/abbreviations_05.wav) (37.50%)
- Trúc Ly / nano: [short_01](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_nano/audio/short_01.wav) (125.00%), [short_03](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_nano/audio/short_03.wav) (125.00%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/truc_ly_nano/audio/abbreviations_05.wav) (37.50%)
- Đức Trí / turbo: [short_05](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_turbo/audio/short_05.wav) (7000.00%), [questions_02](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_turbo/audio/questions_02.wav) (60.00%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_turbo/audio/abbreviations_05.wav) (37.50%)
- Đức Trí / nano: [short_05](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_nano/audio/short_05.wav) (300.00%), [short_10](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_nano/audio/short_10.wav) (87.50%), [abbreviations_05](E:/VieNeu-TTS/bench/results/m2_listen/duc_tri_nano/audio/abbreviations_05.wav) (37.50%)
- Ngọc Linh / turbo: [short_05](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_turbo/audio/short_05.wav) (6900.00%), [short_19](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_turbo/audio/short_19.wav) (437.50%), [questions_06](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_turbo/audio/questions_06.wav) (330.00%)
- Ngọc Linh / nano: [short_04](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_nano/audio/short_04.wav) (1280.00%), [short_02](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_nano/audio/short_02.wav) (100.00%), [short_01](E:/VieNeu-TTS/bench/results/m2_listen/ngoc_linh_nano/audio/short_01.wav) (75.00%)

## Giới hạn và LoRA
CER đo nội dung, không đo độ giống giọng, độ tự nhiên hoặc cảm xúc. Chưa đánh giá nghe thủ công/MOS.
Không so trực tiếp CER này với M1 vì normalizer/reference khác giao thức M1.
`merge_lora.py` tạo checkpoint PyTorch safetensors, không phải backbone ONNX. Cần export
prefill/decode_step/acoustic_cached, shared weights, heads/embeddings và config/tokenizer phù hợp,
rồi kiểm chứng fp32/quantization. Graph phụ speaker/denoiser sao chép không chuyển đổi LoRA.
Không triển khai export ONNX trong M2.

TTS/WAV/source/corpus: `E:\VieNeu-TTS\bench\results\m2_listen`.
ASR/protocol/cache/summary/validation: `E:\VieNeu-TTS\bench\results\m2_asr_cuda_batch4`.

## Tăng tốc chấm ASR
- Batch 4, vẫn Whisper large-v3 CUDA int8_float16; cùng greedy beam=1, cắt đoạn tối đa 28s và quy tắc no-speech ban đầu.
- Gom các cửa sổ có độ dài gần nhau, không ghép âm thanh hay dùng câu trước làm ngữ cảnh.
- Identity/cache ASR mới cho toàn bộ 1.464 WAV; không trộn điểm từ lượt ASR tuần tự dở dang.
- TTS/RTF/RSS giữ nguyên. Cache cửa sổ ghi từng batch để resume không mất cả run.
- Probe batch 4 đạt 1,63× so với batch 1 trên 10 cửa sổ. Đây là phép thử nhỏ, không phải hệ số tăng tốc bảo đảm cho toàn bộ corpus.
- Probe 9 WAV khớp nguyên văn 8/9 với lượt ASR cũ; truyện khác một từ ở cả batch 1 và batch 4. Không coi hai identity ASR là tương đương bit-for-bit.
