# Tiếp tục Astra M1.5 + M2: TTS CPU, ASR CUDA riêng

## Trạng thái mới nhất: TTS xong, chuyển ASR batch 4

- Đã lưu đủ **1.464/1.464 TTS**, không lỗi sinh; không sinh lại hay đo lại RTF/RSS.
- Lead yêu cầu tăng tốc. Probe batch 4 nhanh **1,63×** trên 10 cửa sổ;
  thử batch 8 không tốt hơn. Probe 9 WAV khớp nguyên văn 8/9 với ASR tuần tự;
  một từ trong truyện khác ở cả batch 1 và 4, nên không coi identity tương đương.
- ASR tuần tự đã dừng; giữ toàn bộ kết quả dở dang tại
  `bench/results/m2_asr_cuda_int8_float16/`, không trộn vào điểm batch.
- Lượt batch 4 có protocol/identity/cache mới tại `bench/results/m2_asr_cuda_batch4/`.
  Giữ Whisper large-v3, CUDA int8_float16, greedy beam=1, cửa sổ tối đa 28s và
  quy tắc no-speech ban đầu. Không ghép âm thanh giữa các case.
- **Full pytest mới: 258 passed, 1 skipped, 3 warnings**, 31.78s.
- Lệnh tiếp tục hiện tại (không chạy khi đã có runner đang hoạt động):

```powershell
cd E:\VieNeu-TTS
.\.venv\Scripts\python.exe bench\m2_batch.py suite --batch-size 4
```

Runner kiểm tra TTS hiện có, chạy test rồi chỉ chấm ASR và báo cáo. Cache lưu
từng cửa sổ sau mỗi batch; nhóm batch cố định khi resume. Báo cáo cuối vẫn ghi
`C:\Users\darky\vieneu-lead\astra_m2.md`. Các mục checkpoint 124 case phía dưới
là lịch sử lúc tắt máy, không còn là trạng thái hiện tại.

## Quyết định tiếp tục của Lead, 2026-10-21

- TTS giữ nguyên CPU/fp32 và giao thức đã khóa. Không sửa `m2.py`, source snapshot,
  corpus hoặc hash protocol cũ.
- Chỉ công cụ chấm ASR dùng RTX 3050 CUDA `int8_float16`, overlay đã có tại
  `bench/.cache/asr-python`. Đã chạy probe thật: device/compute type đúng, nhận dạng
  được reference Ngọc Linh. Không fallback CPU âm thầm.
- Runner mới: `bench/m2_resume.py`; protocol, identity, cache và báo cáo ASR mới ở
  `bench/results/m2_asr_cuda_int8_float16/`. Protocol mới liên kết SHA256 protocol
  TTS gốc, thay thế riêng dự định ASR CPU/int8; không sửa hash cũ.
- Đã xác minh lại đủ 124 checkpoint/WAV trước khi chạy tiếp, không có lỗi sinh.
- Được mở rộng ownership `finetune/`; đã sửa docstring merge/export/train để nêu
  rõ checkpoint PyTorch cần export backbone ONNX riêng. Không triển khai exporter.
- Không sửa `tools/novel`; giữ quyết định fp32 của Lead.

## Checkpoint lịch sử khi tắt máy, 2026-10-21

Đã dừng cây tiến trình benchmark PID 34612 theo yêu cầu tắt máy.
Không còn benchmark do phiên này khởi chạy. Không commit/reset/stash/clean.
Code vẫn nằm trong working tree, kể cả các file mới chưa được Git track.

| Run | Case đã lưu | WAV hash hợp lệ | ASR đã lưu |
|---|---:|---:|---:|
| Adam Turbo | 122/122 | 122 | 0 |
| Adam Nano | 2/122 | 2 | 0 |
| 10 run còn lại | 0/1.220 | 0 | 0 |
| Tổng | **124/1.464** | **124** | **0** |

Source hiện tại khớp source snapshot; snapshot và harness đều khớp `protocol.json`.
Lượt đang sinh nhưng chưa có JSON checkpoint sẽ được sinh lại. Không xóa kết quả.

## Runner tuần tự trước khi chuyển batch (chỉ tham khảo)

```powershell
cd E:\VieNeu-TTS
.\.venv\Scripts\python.exe bench\m2_resume.py suite
```

Runner kiểm tra source/harness/corpus và mọi WAV đã lưu, chạy pytest, CPU clone
preflight và smoke CUDA trong tiến trình riêng. Smoke thoát trước khi đo TTS.
Sau đó bỏ qua case đã có checkpoint, chạy toàn bộ TTS tuần tự trên CPU; chỉ khi
tất cả TTS đã thoát mới chấm Whisper large-v3 CUDA int8_float16 và tạo báo cáo.
Không chạy song song job TTS/ASR khác khi đo hiệu năng. Không dùng `m2.py suite`
vì runner cũ vẫn giữ nguyên dự định ASR CPU của giao thức lịch sử.

Nếu báo `Identity changed` hoặc source khác snapshot, dừng và điều tra thay đổi.
Không sửa protocol/hash để ép chạy, không xóa snapshot hay kết quả đã lưu.

## Những gì đã hoàn thành

- Runtime/apps/deploy CPU-only; xóa CUDA serving, Docker GPU và cuda extra.
- Giữ các module fine-tune và `rep_history` vì ONNX dùng.
- Normalizer tiếng Việt dùng chung trước G2P; CER chuẩn hóa hai phía; câu ≤4 tiếng báo riêng.
- `uv lock`, `uv lock --check`, `git diff --check`: qua.
- Full pytest lúc tắt máy: **234 passed, 1 skipped, 3 warnings**. Bản mới nhất ở đầu tài liệu.
- Clone Ngọc Linh vào Nano từ audio Turbo đã qua preflight thực, chỉ CPU.

## File quan trọng

- Code benchmark TTS đóng băng: `bench/m2.py`, `bench/m2_metrics.py`.
- Runner tiếp tục/ASR CUDA: `bench/m2_resume.py`.
- Runner batch hiện tại: `bench/m2_batch.py`, `bench/m2_batch_decode.py`.
- Normalizer: `src/vieneu_utils/normalize_vi.py`.
- Kết quả: `E:\VieNeu-TTS\bench\results\m2_listen\`.
- Source đóng băng: `bench/results/m2_listen/source/`.
- Giao thức/corpus: `protocol.json`, `corpus.json` trong thư mục kết quả.
- Kiểm thử lần tiếp tục: `pytest.log`, `validation.json` trong thư mục ASR mới.
- Báo cáo tạm: `C:\Users\darky\vieneu-lead\astra_m2.md`.
- Khi xong, runner ghi `summary.json`, `README.md` tại thư mục ASR mới và thay
  báo cáo tạm bằng bảng CER/RTF/RSS từng giọng/model cùng danh sách WAV.

## Công việc còn lại cho Droid/Lead

1. Hoàn tất ASR batch 4 cho toàn bộ 1.464 case. TTS đã xong, không chạy lại.
2. Xác minh đủ kết quả/hash WAV, đọc bảng CER/RTF/RSS; không kết luận từ dữ liệu từng phần.
3. Cập nhật báo cáo cuối, giữ rõ giới hạn: chưa nghe thủ công/MOS, Nano Ngọc Linh dùng reference tổng hợp.

`tools/novel` do Lead sở hữu. `finetune/` đã được mở quyền sửa docstring.
Không chạy lại benchmark M1 hoặc sửa kết quả lịch sử.
