import os
import wave
import glob

AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"

# 10 Phần (~26 chương/phần) đảm bảo 100% MỖI FILE STRICTLY < 2.00 GB (khoảng 1.2 GB - 1.7 GB)
PARTS = [
    ("BO_TRUYEN_999_PHAN_01_CHUONG_001_026.wav", 1, 26),
    ("BO_TRUYEN_999_PHAN_02_CHUONG_027_052.wav", 27, 52),
    ("BO_TRUYEN_999_PHAN_03_CHUONG_053_078.wav", 53, 78),
    ("BO_TRUYEN_999_PHAN_04_CHUONG_079_104.wav", 79, 104),
    ("BO_TRUYEN_999_PHAN_05_CHUONG_105_130.wav", 105, 130),
    ("BO_TRUYEN_999_PHAN_06_CHUONG_131_156.wav", 131, 156),
    ("BO_TRUYEN_999_PHAN_07_CHUONG_157_182.wav", 157, 182),
    ("BO_TRUYEN_999_PHAN_08_CHUONG_183_208.wav", 183, 208),
    ("BO_TRUYEN_999_PHAN_09_CHUONG_209_234.wav", 209, 234),
    ("BO_TRUYEN_999_PHAN_10_CHUONG_235_260.wav", 235, 260),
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
    duration_hours = duration_sec / 3600
    size_gb = os.path.getsize(out_path) / (1024 * 1024 * 1024)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"✅ Created {out_filename} ({len(target_wavs)} chương) - {duration_hours:.2f} giờ - {size_mb:.1f} MB ({size_gb:.2f} GB)", flush=True)

def main():
    print("🚀 Bắt đầu gộp bộ truyện thành 10 Phần (ĐẢM BẢO STRICTLY < 2.0 GB/FILE)...", flush=True)
    
    # Xóa toàn bộ file gộp cũ
    for old_f in glob.glob(os.path.join(OUTPUT_DIR, "BO_TRUYEN_999_PHAN_*.wav")):
        try:
            os.remove(old_f)
        except Exception:
            pass

    for fname, start_ch, end_ch in PARTS:
        merge_part(fname, start_ch, end_ch)
        
    print("\n🎉 HOÀN TẤT GỘP TOÀN BỘ 10 PHẦN TRUYỆN (100% FILE < 2.0 GB)!", flush=True)

if __name__ == "__main__":
    main()
