import os
import glob
import wave
import time

AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
OUTPUT_MERGED_FILE = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\BO_TRUYEN_999_FULL_260_CHUONG.wav"

def main():
    wav_files = sorted([os.path.join(AUDIO_DIR, f) for f in os.listdir(AUDIO_DIR) if f.endswith('.wav') and '_chunk' not in f])
    total_files = len(wav_files)
    print(f"📦 Tìm thấy {total_files} file audio cần gộp...", flush=True)

    if total_files == 0:
        print("❌ Không tìm thấy file audio nào!", flush=True)
        return

    t0 = time.time()
    params = None

    # Lấy thông số từ file đầu tiên
    with wave.open(wav_files[0], 'rb') as first_wav:
        params = first_wav.getparams()

    print(f"📊 Thông số Audio: Channels={params.nchannels}, SampleWidth={params.sampwidth}B, SampleRate={params.framerate}Hz", flush=True)
    print(f"🚀 Bắt đầu nối {total_files} chương...", flush=True)

    total_frames = 0
    with wave.open(OUTPUT_MERGED_FILE, 'wb') as out_wav:
        out_wav.setparams(params)
        for idx, fpath in enumerate(wav_files, 1):
            fname = os.path.basename(fpath)
            with wave.open(fpath, 'rb') as w:
                frames = w.readframes(w.getnframes())
                out_wav.writeframes(frames)
                total_frames += w.getnframes()
            if idx % 20 == 0 or idx == total_files:
                print(f"  → Đã nối {idx}/{total_files} chương ({fname})", flush=True)

    duration_sec = total_frames / params.framerate
    duration_hours = duration_sec / 3600
    elapsed = time.time() - t0
    size_mb = os.path.getsize(OUTPUT_MERGED_FILE) / (1024 * 1024)

    print(f"\n🎉 HOÀN TẤT GỘP TRUYỆN!")
    print(f"📁 Path: {OUTPUT_MERGED_FILE}")
    print(f"⏱️ Tổng thời lượng audio: {duration_hours:.2f} giờ ({duration_sec:.0f} giây)")
    print(f"💾 Kích thước file: {size_mb:.2f} MB")
    print(f"⚡ Thời gian xử lý: {elapsed:.2f} giây")

if __name__ == "__main__":
    main()
