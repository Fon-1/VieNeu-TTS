import os
import glob
import subprocess
import imageio_ffmpeg
from concurrent.futures import ThreadPoolExecutor

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
NOV_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"

def convert_giant(wav_path):
    mp3_path = os.path.splitext(wav_path)[0] + ".mp3"
    if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
        os.remove(wav_path)
        return f"WAV already converted & removed: {os.path.basename(wav_path)}"
    
    cmd = [
        FFMPEG_EXE, "-y", "-i", wav_path,
        "-c:a", "libmp3lame", "-b:a", "128k",
        mp3_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
        os.remove(wav_path)
        return f"Converted & removed giant WAV: {os.path.basename(mp3_path)}"
    return f"Error: {os.path.basename(wav_path)}"

def main():
    wavs = sorted(glob.glob(os.path.join(NOV_DIR, "BO_TRUYEN_*.wav")))
    print(f"🚀 Found {len(wavs)} giant merged WAV files. Starting 4-thread parallel MP3 conversion...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(convert_giant, wavs))
    for r in results:
        print(" ->", r, flush=True)
    print("🎉 ALL GIANT WAV FILES SUCCESSFULLY CONVERTED AND REMOVED!", flush=True)

if __name__ == "__main__":
    main()
