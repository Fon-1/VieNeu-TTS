import os
import glob
import json

NOVEL_DIR = r"C:\Users\darky\Downloads\translated_novel"
AUDIO_DIR = os.path.join(NOVEL_DIR, "audio")

txt_files = sorted(glob.glob(os.path.join(NOVEL_DIR, "*.txt")))
chapters = []

for idx, txt_path in enumerate(txt_files, 1):
    stem = os.path.splitext(os.path.basename(txt_path))[0]
    mp3_path = os.path.join(AUDIO_DIR, stem + ".mp3")
    wav_path = os.path.join(AUDIO_DIR, stem + ".wav")
    
    if os.path.exists(mp3_path):
        has_audio = True
        audio_ext = ".mp3"
    elif os.path.exists(wav_path):
        has_audio = True
        audio_ext = ".wav"
    else:
        has_audio = False
        audio_ext = ".mp3"

    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        content = ""

    chapters.append({
        "id": idx,
        "stem": stem,
        "title": stem.replace("_", " "),
        "hasAudio": has_audio,
        "audioExt": audio_ext,
        "text": content
    })

js_content = f"window.NOVEL_CHAPTERS = {json.dumps(chapters, ensure_ascii=False, indent=2)};"
with open(os.path.join(NOVEL_DIR, "chapters_data.js"), "w", encoding="utf-8") as f:
    f.write(js_content)

print(f"✅ Created chapters_data.js for {len(chapters)} chapters of new novel.")
