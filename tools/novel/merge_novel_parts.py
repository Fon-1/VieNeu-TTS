import os
import wave
import time

AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"

PARTS = [
    ("BO_TRUYEN_999_PHAN_1_CHUONG_001_050.wav", 1, 50),
    ("BO_TRUYEN_999_PHAN_2_CHUONG_051_100.wav", 51, 100),
    ("BO_TRUYEN_999_PHAN_3_CHUONG_101_150.wav", 101, 150),
    ("BO_TRUYEN_999_PHAN_4_CHUONG_151_200.wav", 151, 200),
    ("BO_TRUYEN_999_PHAN_5_CHUONG_201_260.wav", 201, 260),
]

def merge_part(out_filename, start_ch, end_ch):
    all_wavs = sorted([os.path.join(AUDIO_DIR, f) for f in os.listdir(AUDIO_DIR) if f.endswith('.wav') and '_chunk' not in f])
    
    target_wavs = []
    for f in all_wavs:
        stem = os.path.basename(f)
        try:
            num = int(stem.split('_')[0])
            if start_ch <= num <= end_ch:
                target_wavs.append(f)
        except Exception:
            pass

    out_path = os.path.join(OUTPUT_DIR, out_filename)
    if not target_wavs:
        print(f"⚠️ Không tìm thấy file trong khoảng {start_ch}-{end_ch}")
        return

    with wave.open(target_wavs[0], 'rb') as first_wav:
        params = first_wav.getparams()

    total_frames = 0
    with wave.open(out_path, 'wb') as out_wav:
        out_wav.setparams(params)
        for fpath in target_wavs:
            with wave.open(fpath, 'rb') as w:
                out_wav.writeframes(w.readframes(w.getnframes()))
                total_frames += w.getnframes()

    duration_sec = total_frames / params.framerate
    duration_min = duration_sec / 60
    duration_hours = duration_min / 60
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"✅ Created {out_filename} ({len(target_wavs)} chương) - {duration_hours:.2f} giờ ({duration_min:.1f} phút) - {size_mb:.1f} MB", flush=True)

def main():
    print("🚀 Bắt đầu gộp bộ truyện thành 5 Phần chuẩn WAV...", flush=True)
    # Remove old partial file if exists
    old_file = os.path.join(OUTPUT_DIR, "BO_TRUYEN_999_PHAN_1_CHUONG_001_100.wav")
    if os.path.exists(old_file):
        try: os.remove(old_file)
        except Exception: pass

    for fname, start_ch, end_ch in PARTS:
        merge_part(fname, start_ch, end_ch)
    print("\n🎉 HOÀN TẤT GỘP TOÀN BỘ 5 PHẦN TRUYỆN!", flush=True)

if __name__ == "__main__":
    main()
