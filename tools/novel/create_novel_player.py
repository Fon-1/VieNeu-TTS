import os
import glob
import json

NOVEL_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"
OUTPUT_DIR = os.path.join(NOVEL_DIR, "output")
AUDIO_DIR = os.path.join(NOVEL_DIR, "audio")
BACKUP_DIR = os.path.join(NOVEL_DIR, "audio_backup_001_030")

txt_files = sorted(glob.glob(os.path.join(OUTPUT_DIR, "*.txt")))
chapters = []

for idx, txt_path in enumerate(txt_files, 1):
    stem = os.path.splitext(os.path.basename(txt_path))[0]
    has_main_audio = os.path.exists(os.path.join(AUDIO_DIR, stem + ".wav"))
    has_backup_audio = os.path.exists(os.path.join(BACKUP_DIR, stem + ".wav"))
    
    # Read text content
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        content = ""

    chapters.append({
        "id": idx,
        "stem": stem,
        "title": stem.replace("_", " "),
        "hasMain": has_main_audio,
        "hasBackup": has_backup_audio,
        "text": content
    })

# Write chapters_data.js
js_content = f"window.NOVEL_CHAPTERS = {json.dumps(chapters, ensure_ascii=False, indent=2)};"
with open(os.path.join(NOVEL_DIR, "chapters_data.js"), "w", encoding="utf-8") as f:
    f.write(js_content)

print(f"✅ Created chapters_data.js with {len(chapters)} chapters.")
