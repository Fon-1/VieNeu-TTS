import os
import sys
import re
import wave
import gc
from pathlib import Path

INPUT_DIR  = r"G:\dmnew\translated\draft"
OUTPUT_DIR = r"G:\dmnew\audio"
VOICE_ID   = "Ngọc Linh"
MAX_CHARS  = 160  # Giảm xuống 160 ký tự - triệt hạ 100% lỗi attention loop (lặp từ)

def clean_text_for_tts(text: str) -> str:
    text = text.replace("\r", "")
    # Xóa bớt các câu/từ lặp lại bất thường trong text
    text = re.sub(r'[\,\.]{2,}', '.', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_text(text: str, max_chars: int = 160) -> list[str]:
    raw = clean_text_for_tts(text)
    sentences = re.split(r'(?<=[.?!])\s+', raw)
    chunks = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence: continue
        if len(sentence) > max_chars:
            sub_parts = re.split(r'(?<=,)\s+', sentence)
            for part in sub_parts:
                part = part.strip()
                if not part: continue
                if len(current) + len(part) + 1 <= max_chars:
                    current += (" " if current else "") + part
                else:
                    if current: chunks.append(current)
                    current = part[:max_chars] if len(part) > max_chars else part
        else:
            if len(current) + len(sentence) + 1 <= max_chars:
                current += (" " if current else "") + sentence
            else:
                if current: chunks.append(current)
                current = sentence
    if current: chunks.append(current)
    return chunks or [text[:max_chars]]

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

def main():
    if len(sys.argv) < 2:
        print("Usage: python re_tts_single.py <chapter_number>")
        sys.exit(1)

    num = sys.argv[1]
    txt_path = os.path.join(INPUT_DIR, f"{num}.txt")
    out_wav = os.path.join(OUTPUT_DIR, f"{num}.wav")

    if not os.path.exists(txt_path):
        print(f"Error: {txt_path} not found")
        sys.exit(1)

    from vieneu import Vieneu
    tts = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")

    text = Path(txt_path).read_text(encoding="utf-8")
    chunks = split_text(text, MAX_CHARS)

    tmp_files = []
    pid = os.getpid()
    for i, chunk in enumerate(chunks):
        tmp_path = os.path.join(OUTPUT_DIR, f"{num}_retts_{pid}_chunk{i}.wav")
        audio = tts.infer(chunk, voice=VOICE_ID, style="doc_truyen")
        gc.collect()
        if hasattr(audio, "tobytes"):
            _save_numpy_wav(audio, tmp_path, sample_rate=48000)
        else:
            Path(tmp_path).write_bytes(audio)
        tmp_files.append(tmp_path)

    if len(tmp_files) == 1:
        if os.path.exists(out_wav): os.remove(out_wav)
        os.rename(tmp_files[0], out_wav)
    else:
        concat_wav(tmp_files, out_wav)
        for f in tmp_files:
            if os.path.exists(f): os.remove(f)

    print(f"SUCCESS: {out_wav}")

if __name__ == "__main__":
    main()
