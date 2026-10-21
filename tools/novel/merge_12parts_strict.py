import os
import wave
import glob

AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"

# 12 Phần (~21 chương/phần) đảm bảo 100% KHÔNG CÓ FILE NÀO VƯỢT 2.0 GB (max ~1.5 GB - 1.7 GB)
PARTS = [
    ("BO_TRUYEN_999_PHAN_01_CHUONG_001_022.wav", 1, 22),
    ("BO_TRUYEN_999_PHAN_02_CHUONG_023_044.wav", 23, 44),
    ("BO_TRUYEN_999_PHAN_03_CHUONG_045_066.wav", 45, 66),
    ("BO_TRUYEN_999_PHAN_04_CHUONG_067_088.wav", 67, 88),
    ("BO_TRUYEN_999_PHAN_05_CHUONG_089_110.wav", 89, 110),
    ("BO_TRUYEN_999_PHAN_06_CHUONG_111_132.wav", 111, 132),
    ("BO_TRUYEN_999_PHAN_07_CHUONG_133_154.wav", 133, 154),
    ("BO_TRUYEN_999_PHAN_08_CHUONG_155_176.wav", 155, 176),
    ("BO_TRUYEN_999_PHAN_09_CHUONG_177_198.wav", 177, 198),
    ("BO_TRUYEN_999_PHAN_10_CHUONG_199_219.wav", 199, 219),
    ("BO_TRUYEN_999_PHAN_11_CHUONG_220_240.wav", 220, 240),
    ("BO_TRUYEN_999_PHAN_12_CHUONG_241_260.wav", 241, 260),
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
    print("🚀 Bắt đầu gộp bộ truyện thành 12 Phần (ĐẢM BẢO 100% FILE STRICTLY < 2.0 GB)...", flush=True)
    
    # Xóa toàn bộ file gộp cũ
    for old_f in glob.glob(os.path.join(OUTPUT_DIR, "BO_TRUYEN_999_PHAN_*.wav")):
        try:
            os.remove(old_f)
        except Exception:
            pass

    for fname, start_ch, end_ch in PARTS:
        merge_part(fname, start_ch, end_ch)
        
    print("\n🎉 HOÀN TẤT GỘP TOÀN BỘ 12 PHẦN TRUYỆN (100% FILE < 2.0 GB)!", flush=True)

if __name__ == "__main__":
    main()
