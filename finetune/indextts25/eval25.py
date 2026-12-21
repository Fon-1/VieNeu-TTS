"""Merge checkpoint + run inference eval: fidelity (ASR) + emotion."""
import sys, os, time
sys.path.insert(0, '/home/ubuntu/indextts2/index-tts')
sys.path.insert(0, '/home/ubuntu/it25')
import warnings
warnings.filterwarnings('ignore')

step = sys.argv[1] if len(sys.argv) > 1 else 'final'
lora_path = f'/home/ubuntu/it25/trained/lora_step{step}.pt' if step != 'final' else '/home/ubuntu/it25/trained/lora_final.pt'
merged = '/home/ubuntu/it25/ckpt_merged/gpt.pth'
os.makedirs('/home/ubuntu/it25/ckpt_merged', exist_ok=True)

# symlink aux files once
import subprocess
if not os.path.exists('/home/ubuntu/it25/ckpt_merged/config.yaml'):
    for f in os.listdir('/home/ubuntu/indextts2/ckpt25'):
        if f in ('gpt.pth', 'LICENSE'): continue
        src = f'/home/ubuntu/indextts2/ckpt25/{f}'
        dst = f'/home/ubuntu/it25/ckpt_merged/{f}'
        if os.path.isdir(src):
            if not os.path.exists(dst): os.symlink(src, dst)
        elif not os.path.exists(dst):
            os.symlink(src, dst)

from merge_infer import merge
merge(lora_path, merged)

t0 = time.time()
from indextts.infer_v2_5 import IndexTTS2
tts = IndexTTS2(cfg_path='/home/ubuntu/it25/ckpt_merged/config.yaml',
                model_dir='/home/ubuntu/it25/ckpt_merged',
                use_bf16=True, use_cuda_kernel=False)
print(f'loaded {time.time()-t0:.0f}s', flush=True)

ROOT = '/home/ubuntu/repos/VieNeu-TTS'
SPK = f'{ROOT}/emotion_data/emotion_tts_vn/raw/normal_1126_ly.wav'
out = f'/home/ubuntu/it25/eval_{step}'
os.makedirs(out, exist_ok=True)

TEXTS = {
  'neutral': 'Cuộc họp sắp bắt đầu lúc ba giờ chiều hôm nay.',
  'happy': 'Hôm nay là ngày tuyệt vời nhất trong đời tôi!',
  'angry': 'Tôi thật sự không thể chịu đựng được nữa rồi!',
  'sad':   'Tôi cảm thấy thật buồn và trống rỗng trong lòng.',
}
VECS = {
  'happy': [1.0,0,0,0,0,0,0,0],
  'angry': [0,1.0,0,0,0,0,0,0],
  'sad':   [0,0,1.0,0,0,0,0,0],
}
try:
    tts.infer(spk_audio_prompt=SPK, text=TEXTS['neutral'], output_path=f'{out}/neutral.wav', lang='VI', use_random=True, verbose=False)
    print('neutral done', flush=True)
except Exception as e:
    print(f'neutral ERROR {str(e)[:150]}', flush=True)
for emo in ['happy','angry','sad']:
    try:
        tts.infer(spk_audio_prompt=SPK, text=TEXTS[emo], output_path=f'{out}/vec_{emo}.wav',
                  lang='VI', emo_vector=VECS[emo], use_random=True, verbose=False)
        print(f'vec_{emo} done', flush=True)
    except Exception as e:
        print(f'vec_{emo} ERROR {str(e)[:150]}', flush=True)
print('EVAL GEN DONE', flush=True)
