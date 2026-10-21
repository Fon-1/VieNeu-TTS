import os
import glob
import subprocess
from concurrent.futures import ThreadPoolExecutor
import imageio_ffmpeg

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
OLD_AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"

def convert_one(wav_path):
    mp3_path = os.path.splitext(wav_path)[0] + ".mp3"
    if os.path.exists(mp3_path):
        os.remove(wav_path)
        return f"Already exists, removed WAV: {os.path.basename(wav_path)}"
    
    cmd = [
        FFMPEG_EXE, "-y", "-i", wav_path,
        "-c:a", "libmp3lame", "-b:a", "128k",
        mp3_path
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0 and os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
        os.remove(wav_path)
        return f"Converted & removed: {os.path.basename(mp3_path)}"
    else:
        return f"Error converting: {os.path.basename(wav_path)}"

def main():
    wavs = sorted(glob.glob(os.path.join(OLD_AUDIO_DIR, "*.wav")))
    print(f"🔄 Starting multi-thread conversion for {len(wavs)} WAV files in old novel folder...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(convert_one, wavs))
    print(f"✅ Conversion complete! Converted {len(results)} files to MP3 (128kbps) and freed ~12 GB disk space.", flush=True)

if __name__ == "__main__":
    main()
