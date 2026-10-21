import os
import sys
import re
import wave
import gc
import argparse
from pathlib import Path

INPUT_DIR   = r"G:\dmnew\translated\draft"
AUDIO_DIR   = r"G:\dmnew\audio"
CHUNKS_DIR  = r"G:\dmnew\audio\chunks"
VOICE_ID    = "Ngọc Linh"
MAX_CHARS   = 160

def clean_text_for_tts(text: str) -> str:
    text = text.replace("\r", "")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("num", type=str)
    parser.add_argument("chunk_idx", type=int)
    parser.add_argument("--custom_text", type=str, default="")
    args = parser.parse_args()

    num = args.num
    target_idx = args.chunk_idx

    txt_path = os.path.join(INPUT_DIR, f"{num}.txt")
    out_wav  = os.path.join(AUDIO_DIR, f"{num}.wav")
    c_dir    = os.path.join(CHUNKS_DIR, str(num))
    os.makedirs(c_dir, exist_ok=True)

    if not os.path.exists(txt_path):
        print(f"Error: {txt_path} not found")
        sys.exit(1)

    text = Path(txt_path).read_text(encoding="utf-8")
    chunks = split_text(text, MAX_CHARS)

    if target_idx < 0 or target_idx >= len(chunks):
        print(f"Error: Invalid chunk index {target_idx}")
        sys.exit(1)

    from vieneu import Vieneu
    tts = Vieneu(model="VieNeu-TTS-v3-Turbo (int8)")

    chunk_text = args.custom_text.strip() if args.custom_text else chunks[target_idx]
    chunk_wav_path = os.path.join(c_dir, f"chunk_{target_idx}.wav")
    
    print(f"🔄 Re-generating chunk {target_idx}/{len(chunks)}: '{chunk_text[:30]}...'")
    audio = tts.infer(chunk_text, voice=VOICE_ID, style="doc_truyen")
    gc.collect()

    if hasattr(audio, "tobytes"):
        _save_numpy_wav(audio, chunk_wav_path, sample_rate=48000)
    else:
        Path(chunk_wav_path).write_bytes(audio)

    # Check if all other chunks exist; if missing, generate them
    chunk_files = []
    for i, c_txt in enumerate(chunks):
        c_path = os.path.join(c_dir, f"chunk_{i}.wav")
        if not os.path.exists(c_path):
            print(f"Generating missing chunk {i}: '{c_txt[:30]}...'")
            audio_m = tts.infer(c_txt, voice=VOICE_ID, style="doc_truyen")
            gc.collect()
            if hasattr(audio_m, "tobytes"):
                _save_numpy_wav(audio_m, c_path, sample_rate=48000)
            else:
                Path(c_path).write_bytes(audio_m)
        chunk_files.append(c_path)

    concat_wav(chunk_files, out_wav)
    print(f"✅ SUCCESS: Re-stitched {out_wav}")

if __name__ == "__main__":
    main()
