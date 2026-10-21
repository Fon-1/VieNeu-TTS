import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import glob
import wave
import gc
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

INPUT_DIR  = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\output"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio_backup_001_030"
MAIN_AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
VOICE_ID   = "Ngọc Linh"   # Giọng Nữ Bắc - Phong cách kể chuyện
MAX_CHARS  = 250
NUM_WORKERS = 3

tts_model = None

def init_worker():
    global tts_model
    from vieneu import Vieneu
    print(f"[PID {os.getpid()}] 🔄 Loading VieNeu-TTS-v3-Turbo (int8)...", flush=True)
    tts_model = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")
    print(f"[PID {os.getpid()}] ✅ Model loaded successfully.", flush=True)

def split_text(text: str, max_chars: int) -> list[str]:
    chunks = []
    current = ""
    for sentence in text.replace("\n", " ").split(". "):
        sentence = sentence.strip()
        if not sentence:
            continue
        if not sentence.endswith("."):
            sentence += "."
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
            if os.path.exists(out_path):
                os.remove(out_path)
            os.rename(tmp_files[0], out_path)
        else:
            concat_wav(tmp_files, out_path)
            for f in tmp_files:
                if os.path.exists(f):
                    os.remove(f)

        # Đáo bản ghi đè sang cả thư mục chính novels/999/audio
        main_out_path = os.path.join(MAIN_AUDIO_DIR, name + ".wav")
        shutil.copy2(out_path, main_out_path)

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
    os.makedirs(MAIN_AUDIO_DIR, exist_ok=True)
    all_txts = sorted(glob.glob(os.path.join(INPUT_DIR, "*.txt")))
    
    # Lấy 30 chương đầu (001 - 030)
    target_files = [f for f in all_txts if any(Path(f).stem.startswith(f"{i:03d}_") for i in range(1, 31))]

    print(f"📚 Tìm thấy {len(target_files)} chương (từ Chương 1 đến 30) cần chuyển đổi giọng Ngọc Linh.", flush=True)
    print(f"🚀 Khởi chạy {NUM_WORKERS} luồng/process song song...", flush=True)

    with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=init_worker) as executor:
        results = executor.map(process_file_task, target_files)
        for res in results:
            print(f"  → {res}", flush=True)

    print("\n🏁 Hoàn tất tạo backup giọng Ngọc Linh cho Chương 1-30!", flush=True)

if __name__ == "__main__":
    main()
