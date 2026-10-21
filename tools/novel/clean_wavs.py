import os
import glob
import time

d = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"
wavs = glob.glob(os.path.join(d, "BO_TRUYEN_*.wav"))

print(f"Checking {len(wavs)} giant WAV files...")
removed = 0
for w in wavs:
    mp3 = os.path.splitext(w)[0] + ".mp3"
    if os.path.exists(mp3) and os.path.getsize(mp3) > 0:
        try:
            os.remove(w)
            removed += 1
            print(f"Deleted: {os.path.basename(w)}")
        except Exception as e:
            print(f"Lock on {os.path.basename(w)}, will retry later: {e}")

remaining = len(glob.glob(os.path.join(d, "BO_TRUYEN_*.wav")))
print(f"✅ Removed {removed} files. Remaining giant WAVs: {remaining}")
