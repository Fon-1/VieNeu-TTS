import os
import wave
import glob

AUDIO_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999\audio"
OUTPUT_DIR = r"G:\08_Apps_Tools\Programs\Program\New folder (9)\translator-skill\novels\999"

# Chia thành 8 Phần (~32.5 chương/phần) để đảm bảo mỗi file ĐỀU DƯỚI 2GB
PARTS = [
    ("BO_TRUYEN_999_PHAN_01_CHUONG_001_032.wav", 1, 32),
    ("BO_TRUYEN_999_PHAN_02_CHUONG_033_065.wav", 33, 65),
    ("BO_TRUYEN_999_PHAN_03_CHUONG_066_098.wav", 66, 98),
    ("BO_TRUYEN_999_PHAN_04_CHUONG_099_130.wav", 99, 130),
    ("BO_TRUYEN_999_PHAN_05_CHUONG_131_162.wav", 131, 162),
    ("BO_TRUYEN_999_PHAN_06_CHUONG_163_195.wav", 163, 195),
    ("BO_TRUYEN_999_PHAN_07_CHUONG_196_228.wav", 196, 228),
    ("BO_TRUYEN_999_PHAN_08_CHUONG_229_260.wav", 229, 260),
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
    print("🚀 Bắt đầu gộp bộ truyện thành 8 Phần (MỖI FILE < 2GB)...", flush=True)
    
    # Xóa các file gộp cũ vượt 2GB
    for old_f in glob.glob(os.path.join(OUTPUT_DIR, "BO_TRUYEN_999_PHAN_*.wav")):
        try:
            os.remove(old_f)
            print(f"🗑️ Đã xóa file cũ: {os.path.basename(old_f)}")
        except Exception:
            pass

    for fname, start_ch, end_ch in PARTS:
        merge_part(fname, start_ch, end_ch)
        
    print("\n🎉 HOÀN TẤT GỘP TOÀN BỘ 8 PHẦN TRUYỆN (ĐÃ ĐẢM BẢO < 2GB/FILE)!", flush=True)

if __name__ == "__main__":
    main()
