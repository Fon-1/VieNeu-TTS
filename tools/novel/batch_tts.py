"""
Batch TTS - Đọc tất cả .txt trong thư mục input, tạo audio .wav output.
- Tự động skip file đã có audio (resume được)
- Tự động chunk text dài thành nhiều đoạn rồi ghép lại
Usage:
    uv run python batch_tts.py
"""
import os
import sys
import glob
import wave
import struct
from pathlib import Path

# ── CẤU HÌNH ──────────────────────────────────────────────────────────────────
INPUT_DIR  = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\output"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
VOICE_ID   = "Ngọc Linh"   # Giọng Nữ Bắc - Phong cách kể chuyện
MAX_CHARS  = 250             # Số ký tự tối đa mỗi chunk (giảm để tránh OOM)
# ──────────────────────────────────────────────────────────────────────────────

def load_tts():
    from vieneu import Vieneu
    print("🔄 Đang tải model VieNeu v3 Turbo (int8)...")
    tts = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")
    voices = tts.list_preset_voices()
    print(f"✅ Sẵn sàng. {len(voices)} giọng khả dụng.")
    return tts

def split_text(text: str, max_chars: int) -> list[str]:
    """Chia text thành chunks theo dấu câu, không vượt quá max_chars."""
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
    """Ghép nhiều file wav thành 1."""
    import wave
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

def process_file(tts, txt_path: str, out_path: str):
    text = Path(txt_path).read_text(encoding="utf-8").strip()
    if not text:
        print(f"  ⚠️  Rỗng, bỏ qua.")
        return

    chunks = split_text(text, MAX_CHARS)
    tmp_files = []

    for i, chunk in enumerate(chunks):
        tmp_path = out_path.replace(".wav", f"_chunk{i}.wav")
        audio = tts.infer(chunk, voice_id=VOICE_ID)
        import gc; gc.collect()
        # SDK trả về numpy array hoặc bytes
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
            os.remove(f)

def _save_numpy_wav(array, path: str, sample_rate: int = 48000):
    import numpy as np, wave, struct
    arr = array.flatten()
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    txt_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.txt")))
    print(f"📚 Tìm thấy {len(txt_files)} chương.")

    tts = load_tts()

    done = skipped = errors = 0
    for i, txt_path in enumerate(txt_files, 1):
        name = Path(txt_path).stem
        out_path = os.path.join(OUTPUT_DIR, name + ".wav")

        if os.path.exists(out_path):
            print(f"[{i:03d}/{len(txt_files)}] ⏭️  Đã có: {name[:50]}")
            skipped += 1
            continue

        print(f"[{i:03d}/{len(txt_files)}] 🎙️  {name[:60]}")
        try:
            process_file(tts, txt_path, out_path)
            print(f"            ✅ → {out_path}")
            done += 1
        except Exception as e:
            print(f"            ❌ Lỗi: {e}")
            errors += 1

    print(f"\n🏁 Xong! ✅ {done} mới | ⏭️ {skipped} bỏ qua | ❌ {errors} lỗi")
    print(f"📁 Audio lưu tại: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
