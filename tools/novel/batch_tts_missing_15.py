import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import glob
import wave
import gc
import subprocess
from pathlib import Path
import imageio_ffmpeg
from vieneu import Vieneu

INPUT_DIR  = r"C:\Users\darky\Downloads\translated_novel"
OUTPUT_DIR = r"C:\Users\darky\Downloads\translated_novel\audio"
VOICE_ID   = "Ngọc Linh"
MAX_CHARS  = 250
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

MISSING_CHAPTERS = [232, 233, 234, 235, 236, 237, 238, 239, 240, 295, 296, 297, 298, 299, 300]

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

def convert_wav_to_mp3(wav_path: str, mp3_path: str):
    cmd = [FFMPEG_EXE, "-y", "-i", wav_path, "-b:a", "128k", mp3_path]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_files = []
    for c in MISSING_CHAPTERS:
        match = glob.glob(os.path.join(INPUT_DIR, f"{c:03d}_*.txt"))
        if match:
            all_files.append(match[0])
            
    print(f"🎙️ BẮT ĐẦU CHẠY VIENEU-TTS SẢN XUẤT AUDIO BỔ SUNG CHO {len(all_files)} CHƯƠNG THIẾU...", flush=True)

    print("🔄 Loading VieNeu-TTS-v3-Turbo (int8)...", flush=True)
    tts_model = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")
    print("✅ Model loaded successfully.", flush=True)

    for txt_path in all_files:
        name = Path(txt_path).stem
        out_mp3 = os.path.join(OUTPUT_DIR, name + ".mp3")
        if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 100000:
            print(f"  ⏭️ SKIP: {name}", flush=True)
            continue

        print(f"  🎙️ Đang tổng hợp TTS: {name}...", flush=True)
        tmp_files = []
        tmp_merged_wav = os.path.join(OUTPUT_DIR, f"{name}_temp.wav")

        try:
            text = Path(txt_path).read_text(encoding="utf-8").strip()
            if not text:
                continue

            chunks = split_text(text, MAX_CHARS)

            for i, chunk in enumerate(chunks):
                sub_wav = os.path.join(OUTPUT_DIR, f"{name}_sub_{i}.wav")
                audio = tts_model.infer(chunk, voice_id=VOICE_ID)
                if hasattr(audio, "tobytes"):
                    _save_numpy_wav(audio, sub_wav, sample_rate=48000)
                else:
                    Path(sub_wav).write_bytes(audio)
                tmp_files.append(sub_wav)

            concat_wav(tmp_files, tmp_merged_wav)
            convert_wav_to_mp3(tmp_merged_wav, out_mp3)
            print(f"  ✅ SUCCESS: {name} ({os.path.getsize(out_mp3)/1024:.1f} KB)", flush=True)

        except Exception as e:
            print(f"  ❌ ERROR ({name}): {e}", flush=True)
        finally:
            for f in tmp_files:
                if os.path.exists(f):
                    try: os.remove(f)
                    except: pass
            if os.path.exists(tmp_merged_wav):
                try: os.remove(tmp_merged_wav)
                except: pass

    # Update chapters_data.js for web player
    print("🔄 Cập nhật danh sách Web Player...", flush=True)
    subprocess.run(["python", r"E:\VieNeu-TTS\create_new_novel_player.py"], check=False)
    print("🎉 HOÀN THÀNH TOÀN BỘ 15 CHƯƠNG AUDIO MP3 VIENEU-TTS!", flush=True)

if __name__ == "__main__":
    main()
