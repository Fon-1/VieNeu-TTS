"""Diagnostic: compare merged-model teacher-forcing accuracy vs original checkpoint on training data.
If merged >> original, training works in TF. Compare also generation consistency."""
import sys, json
sys.path.insert(0, '/home/ubuntu/indextts2/index-tts')
sys.path.insert(0, '/home/ubuntu/it25')
import warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from indextts.gpt.model_v2_5 import UnifiedVoice
from indextts.utils.tokenizer import LANGUAGE_DICT

device = torch.device('cuda')
cfg = OmegaConf.load('/home/ubuntu/indextts2/ckpt25/config.yaml')
VI = LANGUAGE_DICT.get('vi', 0)
ROOT = '/home/ubuntu/it25/processed'

def load_model(path):
    m = UnifiedVoice(**cfg.gpt)
    sd = torch.load(path, map_location='cpu', weights_only=False)
    m.load_state_dict(sd.get('model', sd), strict=False)
    return m.to(device).eval()

def tf_top1(model, n=20):
    recs = [json.loads(l) for l in open(f'{ROOT}/train_manifest.jsonl')][:n]
    correct, total = 0, 0
    with torch.inference_mode():
        for r in recs:
            text_ids = torch.from_numpy(np.load(f"{ROOT}/{r['text_ids_path']}").astype(np.int64)).unsqueeze(0).to(device)
            codes = torch.from_numpy(np.load(f"{ROOT}/{r['codes_path']}").astype(np.int64)).unsqueeze(0).to(device)
            cond = torch.from_numpy(np.load(f"{ROOT}/{r['condition_path']}").astype(np.float32)).unsqueeze(0).to(device)
            emo = torch.from_numpy(np.load(f"{ROOT}/{r['emo_vec_path']}").astype(np.float32)).unsqueeze(0).to(device)
            tl = torch.tensor([text_ids.shape[1]], device=device)
            cl = torch.tensor([codes.shape[1]], device=device)
            spk = model.spk_emb_proj(cond).unsqueeze(1)
            zeros = torch.zeros(1, 2, spk.size(2), device=device)
            conds = torch.cat((spk + emo.unsqueeze(1), zeros), dim=1)
            ti = model.set_text_padding(text_ids.clone(), tl)
            ti = F.pad(ti, (0,1), value=model.stop_text_token)
            ti, tt = model.build_aligned_inputs_and_targets(ti, model.start_text_token, model.stop_text_token)
            mi = model.set_mel_padding(codes.clone(), cl)
            mi = F.pad(mi, (0,1), value=model.stop_mel_token)
            mi, mt = model.build_aligned_inputs_and_targets(mi, model.start_mel_token, model.stop_mel_token)
            lang = torch.full((1,), VI, dtype=torch.long, device=device)
            te = model.text_embedding(ti) + model.text_pos_embedding(ti) + model.lang_embedding(lang).unsqueeze(1)
            me = model.mel_embedding(mi) + model.mel_pos_embedding(mi)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tlog, mlog = model.get_logits(conds, te, model.text_head, me, model.mel_head)
            mmask = torch.arange(mt.size(1), device=device).unsqueeze(0) < (cl + 1).unsqueeze(1)
            hit = ((mlog.argmax(dim=1) == mt) & mmask).float()
            correct += hit.sum().item(); total += mmask.sum().item()
    return correct / max(total, 1)

if __name__ == '__main__':
    merged = sys.argv[1] if len(sys.argv) > 1 else '/home/ubuntu/it25/ckpt_merged/gpt.pth'
    print('loading merged...', flush=True)
    m1 = load_model(merged)
    print(f'merged TF top1: {tf_top1(m1):.4f}', flush=True)
    del m1; torch.cuda.empty_cache()
    print('loading original...', flush=True)
    m2 = load_model('/home/ubuntu/indextts2/ckpt25/gpt.pth')
    print(f'original TF top1: {tf_top1(m2):.4f}', flush=True)
