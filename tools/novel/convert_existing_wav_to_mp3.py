import os
import glob
import subprocess
import imageio_ffmpeg

AUDIO_DIR = r"C:\Users\darky\Downloads\translated_novel\audio"
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

wav_files = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
wav_files = [f for f in wav_files if "_chunk" not in f and "_temp" not in f]

print(f"🔄 Found {len(wav_files)} WAV files to convert to MP3...")

converted_count = 0
for wav_path in wav_files:
    mp3_path = os.path.splitext(wav_path)[0] + ".mp3"
    if not os.path.exists(mp3_path):
        cmd = [FFMPEG_EXE, "-y", "-i", wav_path, "-b:a", "128k", mp3_path]
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if res.returncode == 0 and os.path.exists(mp3_path):
            try:
                os.remove(wav_path)
                converted_count += 1
            except Exception:
                pass
    else:
        # If MP3 already exists, just remove WAV
        try:
            os.remove(wav_path)
            converted_count += 1
        except Exception:
            pass

print(f"✅ Successfully converted and cleaned up {converted_count} WAV files to MP3.")
