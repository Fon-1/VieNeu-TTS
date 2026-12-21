import sys, os, json, csv
sys.path.insert(0, '/home/ubuntu/indextts2/index-tts')
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch, torchaudio
from pathlib import Path
from omegaconf import OmegaConf
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
from huggingface_hub import hf_hub_download
import safetensors.torch

from indextts.gpt.model_v2_5 import UnifiedVoice
from indextts.codec.models import EnhancedCodec
from indextts.utils.tokenizer import get_tokenizer
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus

device = torch.device('cuda')
OUT = Path('/home/ubuntu/it25/processed')
for d in ['codes','condition','emo_vec','text_ids']:
    (OUT/d).mkdir(parents=True, exist_ok=True)

print('loading models...', flush=True)
cfg = OmegaConf.load('/home/ubuntu/indextts2/ckpt25/config.yaml')
gpt = UnifiedVoice(**cfg.gpt)
ckpt = torch.load('/home/ubuntu/indextts2/ckpt25/gpt.pth', map_location='cpu', weights_only=False)
gpt.load_state_dict(ckpt.get('model', ckpt), strict=False)
gpt = gpt.to(device).eval()

semantic_model = Wav2Vec2BertModel.from_pretrained('facebook/w2v-bert-2.0')
stat = torch.load('/home/ubuntu/indextts2/ckpt25/wav2vec2bert_stats.pt', map_location='cpu')
sm_mean, sm_std = stat['mean'], torch.sqrt(stat['var'])
semantic_model = semantic_model.to(device).eval()
feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')

semantic_codec = EnhancedCodec(**cfg.semantic_codec, cfg=cfg.semantic_codec)
semantic_codec.load_checkpoint('/home/ubuntu/indextts2/ckpt25/codec.pth')
semantic_codec = semantic_codec.to(device).eval()

campplus = CAMPPlus(feat_dim=80, embedding_size=192)
campplus.load_state_dict(torch.load('/home/ubuntu/indextts2/ckpt25/hf_cache/campplus_cn_common.bin', map_location='cpu'))
campplus = campplus.to(device).eval()

tok = get_tokenizer(multilingual=True, model_dir='/home/ubuntu/indextts2/ckpt25')
print('models loaded', flush=True)

rows = []
with open('/home/ubuntu/it25/metadata.csv') as f:
    for r in csv.DictReader(f, delimiter='|'):
        rows.append(r)
print(f'{len(rows)} rows', flush=True)

def load_audio(p, target_sr=24000):
    wav, sr = torchaudio.load(p)
    if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr: wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav, target_sr

manifest = []
BATCH = 4
skips = 0
for start in range(0, len(rows), BATCH):
    batch = rows[start:start+BATCH]
    prepared = []
    for r in batch:
        try:
            wav, sr = load_audio(r['audio'])
            text = r['text'].strip()
            ids = tok.encode('<|vi|> ' + text, allowed_special='all')
            if len(ids) < 3: raise ValueError('too short')
            prepared.append({'row': r, 'wav': wav, 'sr': sr, 'ids': ids})
        except Exception:
            skips += 1
    if not prepared: continue
    arrays = []
    for item in prepared:
        cur = torchaudio.functional.resample(item['wav'], item['sr'], 16000)
        arrays.append(cur.squeeze(0).cpu().numpy())
    inputs = feature_extractor(arrays, sampling_rate=16000, return_tensors='pt', padding=True)
    inp = inputs['input_features'].to(device)
    att = inputs['attention_mask'].to(device)
    with torch.inference_mode():
        outputs = semantic_model(input_features=inp, attention_mask=att, output_hidden_states=True)
        feat = outputs.hidden_states[17]
        feat = (feat - sm_mean.to(feat)) / sm_std.to(feat)
        cond_lengths = att.sum(dim=1).long().to(device)
        emo_vec = gpt.get_emovec(feat, cond_lengths)
        true_lens = att.sum(dim=1).cpu().numpy()
        codes_list = []
        for si in range(feat.shape[0]):
            nfr = int(true_lens[si])
            f_one = feat[si:si+1, :nfr].clone()
            c_one, _ = semantic_codec.quantize(f_one)
            codes_list.append(c_one.reshape(-1).detach().cpu().numpy().astype(np.int32))
        spk_embs = []
        for arr in arrays:
            a16 = torch.from_numpy(arr).unsqueeze(0).to(device)
            fb = torchaudio.compliance.kaldi.fbank(a16, num_mel_bins=80, dither=0, sample_frequency=16000)
            fb = fb - fb.mean(dim=0, keepdim=True)
            spk_embs.append(campplus(fb.unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float32))
    emo_np = emo_vec.detach().cpu().numpy().astype(np.float32)
    for idx, item in enumerate(prepared):
        uid = f"s{start+idx:05d}"
        c_arr = codes_list[idx]
        n_frames = int(c_arr.size)
        np.save(OUT/'codes'/f'{uid}.npy', c_arr)
        np.save(OUT/'condition'/f'{uid}.npy', spk_embs[idx])
        np.save(OUT/'emo_vec'/f'{uid}.npy', emo_np[idx])
        np.save(OUT/'text_ids'/f'{uid}.npy', np.asarray(item['ids'], dtype=np.int32))
        manifest.append({
            'id': uid,
            'audio_path': item['row']['audio'],
            'text': item['row']['text'],
            'text_ids_path': f'text_ids/{uid}.npy', 'text_len': len(item['ids']),
            'codes_path': f'codes/{uid}.npy', 'code_len': n_frames,
            'condition_path': f'condition/{uid}.npy', 'condition_len': 1,
            'emo_vec_path': f'emo_vec/{uid}.npy',
        })
    if (start//BATCH) % 20 == 0:
        print(f'{start+len(prepared)}/{len(rows)} done', flush=True)

with open(OUT/'train_manifest.jsonl', 'w') as f:
    for m in manifest:
        f.write(json.dumps(m, ensure_ascii=False)+'\n')
print(f'DONE: {len(manifest)} processed, {skips} skipped', flush=True)
