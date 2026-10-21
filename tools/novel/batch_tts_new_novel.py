import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import glob
import wave
import gc
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import imageio_ffmpeg

INPUT_DIR  = r"C:\Users\darky\Downloads\translated_novel"
OUTPUT_DIR = r"C:\Users\darky\Downloads\translated_novel\audio"
VOICE_ID   = "Ngọc Linh"   # Giọng Nữ Bắc - Phong cách kể chuyện
STYLE      = "doc_truyen"  # Phong cách Đọc Truyện truyền cảm
MAX_CHARS  = 250
NUM_WORKERS = 2
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

tts_model = None

def init_worker():
    global tts_model
    from vieneu import Vieneu
    print(f"[PID {os.getpid()}] 🔄 Loading VieNeu-TTS-v3-Turbo (int8)...", flush=True)
    tts_model = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")
    print(f"[PID {os.getpid()}] ✅ Model loaded successfully.", flush=True)

def split_text(text: str, max_chars: int) -> list[str]:
    import re
    chunks = []
    current = ""
    text = text.replace("\n", " ")
    
    raw_sentences = re.split(r'(?<=[.?!])\s+', text)
    
    sentences = []
    for s in raw_sentences:
        s = s.strip()
        if not s: continue
        
        if len(s) > max_chars:
            sub_parts = re.split(r'(?<=,)\s+', s)
            for sub in sub_parts:
                if sub.strip():
                    sentences.append(sub.strip())
        else:
            sentences.append(s)

    for sentence in sentences:
        sentence = sentence.strip(' "\'”“‘’...')
        if not sentence:
            continue
            
        if not sentence.endswith((".", "?", "!", ",")):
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

def convert_wav_to_mp3(wav_path: str, mp3_path: str):
    cmd = [FFMPEG_EXE, "-y", "-i", wav_path, "-b:a", "128k", mp3_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def process_file_task(txt_path: str) -> str:
    global tts_model
    name = Path(txt_path).stem
    out_mp3 = os.path.join(OUTPUT_DIR, name + ".mp3")
    out_wav = os.path.join(OUTPUT_DIR, name + ".wav")

    if os.path.exists(out_mp3) or os.path.exists(out_wav):
        return f"SKIP: {name}"

    tmp_files = []
    pid = os.getpid()
    tmp_merged_wav = os.path.join(OUTPUT_DIR, f"{name}_p{pid}_temp.wav")

    try:
        text = Path(txt_path).read_text(encoding="utf-8").strip()
        if not text:
            return f"EMPTY: {name}"

        chunks = split_text(text, MAX_CHARS)

        for i, chunk in enumerate(chunks):
            tmp_path = os.path.join(OUTPUT_DIR, f"{name}_p{pid}_chunk{i}.wav")
            audio = tts_model.infer(chunk, voice=VOICE_ID, style=STYLE)
            gc.collect()
            if hasattr(audio, "tobytes"):
                _save_numpy_wav(audio, tmp_path, sample_rate=48000)
            else:
                Path(tmp_path).write_bytes(audio)
            tmp_files.append(tmp_path)

        if len(tmp_files) == 1:
            convert_wav_to_mp3(tmp_files[0], out_mp3)
        else:
            concat_wav(tmp_files, tmp_merged_wav)
            convert_wav_to_mp3(tmp_merged_wav, out_mp3)

        # Cleanup temp files
        for f in tmp_files + [tmp_merged_wav]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass

        gc.collect()
        return f"DONE (MP3): {name}"
    except Exception as e:
        for f in tmp_files + [tmp_merged_wav]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass
        gc.collect()
        return f"ERROR ({name}): {e}"

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    txt_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.txt")))
    
    pending_files = []
    for txt_path in txt_files:
        name = Path(txt_path).stem
        out_mp3 = os.path.join(OUTPUT_DIR, name + ".mp3")
        out_wav = os.path.join(OUTPUT_DIR, name + ".wav")
        if not os.path.exists(out_mp3) and not os.path.exists(out_wav):
            pending_files.append(txt_path)

    print(f"📚 Tìm thấy {len(txt_files)} chương tổng cộng ({len(pending_files)} chương chưa tạo).", flush=True)
    print(f"🚀 Khởi chạy {NUM_WORKERS} luồng/process song song xuất MP3 (128kbps) với giọng Ngọc Linh, style='doc_truyen'...", flush=True)

    import multiprocessing
    with multiprocessing.Pool(processes=NUM_WORKERS, initializer=init_worker, maxtasksperchild=5) as pool:
        for res in pool.imap(process_file_task, pending_files):
            print(f"  → {res}", flush=True)

    print("\n🏁 Hoàn tất toàn bộ batch song song!", flush=True)

if __name__ == "__main__":
    main()
