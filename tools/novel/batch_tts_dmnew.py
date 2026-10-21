import os
# Giới hạn mỗi worker chỉ dùng 2 CPU threads
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import glob
import wave
import gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

INPUT_DIR  = r"G:\dmnew\translated\draft"
OUTPUT_DIR = r"G:\dmnew\audio"
VOICE_ID   = "Ngọc Linh"   # Giọng Nữ Bắc - Phong cách kể chuyện
MAX_CHARS  = 250
NUM_WORKERS = 2            # 2 Workers song song (tránh OOM)

tts_model = None

def init_worker():
    global tts_model
    from vieneu import Vieneu
    print(f"[PID {os.getpid()}] 🔄 Loading VieNeu-TTS-v3-Turbo (int8)...", flush=True)
    tts_model = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")
    print(f"[PID {os.getpid()}] ✅ Model loaded.", flush=True)

def split_text(text: str, max_chars: int) -> list[str]:
    import re
    # Tách câu theo . ? ! (giữ nguyên dấu câu, không thêm dấu bừa)
    raw = text.replace("\n", " ").strip()
    # Split sau dấu câu kết thúc, giữ dấu câu lại với câu trước
    sentences = re.split(r'(?<=[.?!])\s+', raw)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Nếu câu đơn lẻ vẫn quá dài, tách thêm theo dấu phẩy
        if len(sentence) > max_chars:
            sub_parts = re.split(r'(?<=,)\s+', sentence)
            for part in sub_parts:
                part = part.strip()
                if not part:
                    continue
                if len(current) + len(part) + 1 <= max_chars:
                    current += (" " if current else "") + part
                else:
                    if current:
                        chunks.append(current)
                    # Nếu part vẫn quá dài, cắt cứng
                    current = part[:max_chars] if len(part) > max_chars else part
        else:
            if len(current) + len(sentence) + 1 <= max_chars:
                current += (" " if current else "") + sentence
            else:
                if current:
                    chunks.append(current)
                current = sentence
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]

def concat_wav(wav_files: list[str], output_path: str):
    data_list = []
    params = None
    for f in wav_files:
        with wave.open(f, "rb") as w:
            if params is None:
                params = w.getparams()
            data_list.append(w.readframes(w.getnframes()))
    with wave.open(output_path, "wb") as out:
        out.setparams(params)
        for d in data_list:
            out.writeframes(d)

def _save_numpy_wav(array, path: str, sample_rate: int = 48000):
    import numpy as np
    arr = array.flatten()
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

def process_file_task(txt_path: str) -> str:
    global tts_model
    name = Path(txt_path).stem
    out_path = os.path.join(OUTPUT_DIR, name + ".wav")

    # Skip already done
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1000:
        return f"SKIP (exists): {name}"

    tmp_files = []
    try:
        text = Path(txt_path).read_text(encoding="utf-8").strip()
        if not text:
            return f"EMPTY: {name}"

        chunks = split_text(text, MAX_CHARS)
        pid = os.getpid()
        for i, chunk in enumerate(chunks):
            tmp_path = os.path.join(OUTPUT_DIR, f"{name}_p{pid}_chunk{i}.wav")
            audio = tts_model.infer(chunk, voice=VOICE_ID, style="doc_truyen")
            gc.collect()
            if hasattr(audio, "tobytes"):
                _save_numpy_wav(audio, tmp_path, sample_rate=48000)
            else:
                Path(tmp_path).write_bytes(audio)
            tmp_files.append(tmp_path)

        if len(tmp_files) == 1:
            os.rename(tmp_files[0], out_path)
        else:
            concat_wav(tmp_files, out_path)
            for f in tmp_files:
                if os.path.exists(f):
                    os.remove(f)

        gc.collect()
        return f"DONE: {name}"
    except Exception as e:
        for f in tmp_files:
            if os.path.exists(f):
                os.remove(f)
        gc.collect()
        return f"ERROR ({name}): {e}"

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Chỉ lấy file chapter từ 1 đến 511 (format: {N}.txt)
    txt_files = []
    for i in range(1, 512):
        p = os.path.join(INPUT_DIR, f"{i}.txt")
        if os.path.exists(p):
            txt_files.append(p)

    # Skip already done
    pending = [f for f in txt_files if not (
        os.path.exists(os.path.join(OUTPUT_DIR, Path(f).stem + ".wav")) and
        os.path.getsize(os.path.join(OUTPUT_DIR, Path(f).stem + ".wav")) > 1000
    )]

    print(f"📚 Tổng chương: {len(txt_files)} | Cần TTS: {len(pending)} | Đã xong: {len(txt_files)-len(pending)}", flush=True)
    print(f"🚀 Chạy {NUM_WORKERS} workers song song | Giọng: {VOICE_ID}", flush=True)

    with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=init_worker) as executor:
        results = list(executor.map(process_file_task, pending))
        done = sum(1 for r in results if r.startswith("DONE"))
        errors = [r for r in results if r.startswith("ERROR")]
        print(f"\n✅ Xong: {done} | ❌ Lỗi: {len(errors)}", flush=True)
        for e in errors:
            print(f"  {e}", flush=True)

    print("\n🏁 Hoàn tất toàn bộ batch TTS!", flush=True)

if __name__ == "__main__":
    main()
