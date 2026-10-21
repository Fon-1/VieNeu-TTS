# M0: giao thức đo đã chốt trước khi sửa lõi

**Lưu ý:** phần dưới ghi lại giao thức v1. Không chạy lại ASR v1 để quyết định
chất lượng; xem đính chính ASR v2 ở cuối tài liệu. Các số đo TTS/WAV gốc giữ nguyên.

- Corpus `corpus.json`: 120 câu, 6 nhóm x 20, cộng một đoạn mục tiêu khoảng 3 phút.
  Reference số/ngày/tiền/viết tắt được viết tay. Không sửa reference từ kết quả ASR.
  Độ dài thực tế của đoạn dài được ghi trong từng kết quả, không giả định đúng 180 giây.
- Turbo: ONNX fp32, giọng mặc định trong snapshot; Nano: ONNX, 16 bước, CFG 3,
  giọng mặc định riêng. Đây không phải phép so sánh cùng speaker giữa hai model.
- Seed 20261021 + thứ tự mục. ORT 6 thread, BLAS 1 thread. Một lượt warmup không tính.
- Baseline `turbo8`/`turbo0` bind `frame_block_n` trực tiếp vào `engine.infer`.
  Không truyền knob bị wrapper nuốt. Native streaming baseline không có frame blocking.
- Nano baseline stream không hỗ trợ seed. Harness ghi `stream_seed_honored=false`,
  không khẳng định deterministic cho nhánh đó. M1 dùng seed khi API công khai hỗ trợ.
- RTF tổng = thời gian `infer` / tổng thời lượng WAV; active RTF dùng RMS -40 dBFS
  trên cửa sổ 10 ms. Đây là activity proxy, không phải speech VAD chuẩn.
- TTFA = thời gian từ gọi SDK đến block đầu tiên có activity. Đóng iterator ngay sau đó.
  Không đo HTTP, startup hay throughput streaming. Các phép đo chạy tuần tự.
- RSS = Windows WorkingSetSize và PeakWorkingSetSize của process TTS, không trộn ASR.
  Peak RSS là đỉnh lifetime process, không phải allocation riêng của từng câu.
- ASR: sherpa-onnx, Whisper large-v3 int8 local, CPU 6 thread, ngôn ngữ `vi`,
  greedy decode, cửa sổ liên tục tối đa 28 giây, ưu tiên cắt tại năng lượng thấp.
- CER/WER micro-average dùng NFC, casefold, bỏ dấu câu, gộp whitespace; CER giữ
  một dấu cách giữa từ. Không chuẩn hóa số hoặc sửa từ của ASR. Vì thế ASR xuất
  chữ số thay chữ đọc có thể bị tính lỗi. `raw_source_score` được giữ riêng để
  kiểm tra ảnh hưởng biểu diễn, không thay thế reference chính.
- ASR không chứng minh tự nhiên/ngữ điệu, và có thể đo nhầm lỗi nhận dạng thành
  lỗi TTS. Cần nghe thủ công các outlier trước khi kết luận chất lượng.
- Tổng hợp thất bại có hypothesis rỗng (deletion 100%); lỗi ASR không được chấm
  thành điểm hoàn hảo. JSON từng mục checkpoint sau mỗi lần đo.
- `config.json` khóa corpus hash, source hashes, package versions, seed, threads;
  `runtime.json` lưu model artifact hashes và giọng thực. Không resume nếu config đổi.
- Snapshot baseline ở `.snapshots/baseline` chỉ đọc. Trọng số/WAV không đưa vào Git.

Các lệnh (PowerShell, từ repo):

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_m0_bench.py -q
.\.venv\Scripts\python.exe -B bench/build_corpus.py
.\.venv\Scripts\python.exe -B bench/run.py snapshot --source-root E:\VieNeu-TTS\bench\.snapshots\baseline
.\.venv\Scripts\python.exe -B bench/run.py suite --phase baseline --source-root E:\VieNeu-TTS\bench\.snapshots\baseline --output E:\VieNeu-TTS\bench\results\full
# Chỉ sau khi baseline hoàn tất mới sửa lõi.
.\.venv\Scripts\python.exe -B bench/run.py suite --phase m1 --output E:\VieNeu-TTS\bench\results\full
.\.venv\Scripts\python.exe -B bench/run.py report --runs E:\VieNeu-TTS\bench\results\full\baseline_turbo8 E:\VieNeu-TTS\bench\results\full\baseline_turbo0 E:\VieNeu-TTS\bench\results\full\baseline_nano E:\VieNeu-TTS\bench\results\full\m1_turbo E:\VieNeu-TTS\bench\results\full\m1_nano --output E:\VieNeu-TTS\bench\results\full\comparison
```

Sau khi smoke đã tải đủ model, đặt `$env:HF_HUB_OFFLINE='1'` cho cả hai suite để
khóa snapshot trọng số cached. Không đặt offline ở lần tải đầu tiên.

## Đính chính phép chấm ASR và đoạn dài

- Mọi WAV/số đo baseline đã sinh xong trước khi sửa lõi. ASR v1 tiếp tục đọc
  WAV cố định trong lúc sửa mã, không gọi lại TTS.
- ASR v1 có thiên lệch bỏ sót đuôi: `baseline_turbo0/long_sentence_01` thiếu
  “để cùng chăm sóc những chậu hoa vừa nở”; thêm im lặng vào cùng WAV khôi phục
  phần này. `tail_paddings=1000` không giải quyết; waveform đủ 30 giây với
  `tail_paddings=0` khôi phục toàn bộ đuôi. Ba ca ngắn/dài và một cửa sổ 20 giây
  được lưu trong `asr_canonical_probe.json`. Không sửa WAV để làm đẹp số đo TTS.
- Giữ toàn bộ `asr` và `asr_config.json` v1 để kiểm toán. ASR v2 là sidecar
  `asr_ct2/`, không ghi đè record TTS hoặc ASR v1.
- V2 sử dụng Whisper large-v3 qua faster-whisper 1.2.1/CTranslate2. Đã kiểm chứng
  int8 CPU và int8_float16 CUDA trên cùng ba ca, cả hai nhận đủ đuôi. Lượt chấm
  chính thức dùng **CUDA chỉ cho ASR** trên RTX 3050 Laptop 4096 MiB, driver
  596.08; TTS vẫn đo hoàn toàn trên CPU. Không dùng ASR GPU để tuyên bố nhánh
  PyTorch/CUDA TTS đã được kiểm thử.
  Greedy beam 1, tiếng Việt, temperature 0, không VAD, không mang text từ cửa sổ
  trước. Giữ toàn bộ audio bằng các cửa sổ liên tục tối đa 28 giây, sử dụng
  mel context 30 giây chuẩn của faster-whisper, không cấp text reference cho ASR.
  Các ngưỡng/option khác, phiên bản và hash model được ghi trong config sidecar.
- Dependency ASR riêng ở `.cache/asr-python`; không thay package của môi trường
  TTS. Không đưa đường dẫn overlay ASR vào process TTS.
  Các package chính được khóa trong `asr_requirements.txt`; dùng
  `uv pip install --python .venv/Scripts/python.exe --target bench/.cache/asr-python -r bench/asr_requirements.txt`.
  Model: `Systran/faster-whisper-large-v3`, revision
  `edaa852ec7e145841d8ffdb056a99866b5f0a478`. Không tải lại revision khác khi resume.
  Windows không có quyền symlink: download ban đầu báo WinError 1314 sau khi tải
  model; resume tuần tự với `file_download.are_symlinks_supported=lambda cache_dir=None: False`
  trong riêng process download, không nâng quyền hay đổi cài đặt hệ thống.
  Các DLL CUDA riêng dùng `asr_cuda_requirements.txt`, cài vào cùng target.
  `prepare_device` đăng ký thư mục DLL chỉ trong process ASR; không đổi PATH hệ thống.
- Chấm lại **cả trước và sau** bằng cùng engine/model/config v2. Cache transcript
  theo SHA256 WAV và toàn bộ identity ASR, chỉ tái sử dụng khi audio hoàn toàn
  giống nhau. Reference khác vẫn được tính CER/WER lại, không cache điểm.
- Đoạn dài gốc thực tế 128.72/130.36/141.54 giây. `corpus_long.json` bổ sung
  một đoạn 799 từ; không sửa corpus 121 ca đã khóa. Chạy riêng đủ năm cấu hình,
  seed 20261142, baseline dùng snapshot gốc. Báo cáo riêng, không trộn micro-average.
- Chỉ chạy TTS tiếp theo sau khi ASR/probe kết thúc; toàn bộ lượt đo TTS và lượt
  chấm ASR chạy tuần tự. Không coi timing các probe chạy cạnh ASR là benchmark.

Lệnh hoàn tất (sau khi kiểm chứng CTranslate2 và đóng băng snapshot M1):

```powershell
.\.venv\Scripts\python.exe -B bench/run.py snapshot --source-root E:\VieNeu-TTS\bench\.snapshots\m1
.\.venv\Scripts\python.exe -B bench/finish_m1.py --asr-device cuda --ct2-model <đường-dẫn-snapshot-Whisper-trong-asr_ct2_probe.json>
```

Kết quả chính: `results/full/comparison_v2.{json,md}`; đoạn gần ba phút:
`results/long180/comparison_v2.{json,md}`. CER/WER v2 vẫn là proxy ASR, không
chứng minh tự nhiên/ngữ điệu và vẫn bị ảnh hưởng bởi cách ASR viết số.
