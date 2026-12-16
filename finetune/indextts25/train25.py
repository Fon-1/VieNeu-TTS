import sys, os, json, math, time
sys.path.insert(0, '/home/ubuntu/indextts2/index-tts')
sys.path.insert(0, '/home/ubuntu/it25')
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.data import Dataset, DataLoader

from indextts.gpt.model_v2_5 import UnifiedVoice
from indextts.utils.tokenizer import LANGUAGE_DICT
from lora import attach_lora, lora_state_dict

device = torch.device('cuda')
OUT = Path('/home/ubuntu/it25/trained')
OUT.mkdir(exist_ok=True)
ROOT = Path('/home/ubuntu/it25/processed')

print('loading model...', flush=True)
cfg = OmegaConf.load('/home/ubuntu/indextts2/ckpt25/config.yaml')
model = UnifiedVoice(**cfg.gpt)
ckpt = torch.load('/home/ubuntu/indextts2/ckpt25/gpt.pth', map_location='cpu', weights_only=False)
model.load_state_dict(ckpt.get('model', ckpt), strict=False)
model = model.to(device)

# freeze everything
for p in model.parameters():
    p.requires_grad = False

# attach LoRA to transformer
n_lora = attach_lora(model, rank=32, alpha=64)
model = model.to(device)
print(f'lora modules: {n_lora}', flush=True)

# unfreeze text + lang embeddings (input-side, cannot harm generation machinery)
model.text_embedding.weight.requires_grad = True
model.lang_embedding.weight.requires_grad = True

trainable = [p for p in model.parameters() if p.requires_grad]
print(f'trainable params: {sum(p.numel() for p in trainable)/1e6:.1f}M', flush=True)

VI_LANG_ID = LANGUAGE_DICT.get('vi', 0)
print(f'vi lang id: {VI_LANG_ID}', flush=True)

class TTSDataset(Dataset):
    def __init__(self, manifest_path):
        self.records = [json.loads(l) for l in open(manifest_path)]
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        r = self.records[i]
        return {
            'text_ids': torch.from_numpy(np.load(ROOT/r['text_ids_path']).astype(np.int64)),
            'codes': torch.from_numpy(np.load(ROOT/r['codes_path']).astype(np.int64)),
            'condition': torch.from_numpy(np.load(ROOT/r['condition_path']).astype(np.float32)),
            'emo_vec': torch.from_numpy(np.load(ROOT/r['emo_vec_path']).astype(np.float32)),
        }

def collate(batch):
    text_ids = torch.nn.utils.rnn.pad_sequence([b['text_ids'] for b in batch], batch_first=True, padding_value=model.stop_text_token)
    codes = torch.nn.utils.rnn.pad_sequence([b['codes'] for b in batch], batch_first=True, padding_value=model.stop_mel_token)
    return {
        'text_ids': text_ids,
        'text_lengths': torch.tensor([len(b['text_ids']) for b in batch]),
        'codes': codes,
        'code_lengths': torch.tensor([len(b['codes']) for b in batch]),
        'condition': torch.stack([b['condition'] for b in batch]),
        'emo_vec': torch.stack([b['emo_vec'] for b in batch]),
    }

ds = TTSDataset(ROOT/'train_manifest.jsonl')
dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate, drop_last=True)
print(f'dataset: {len(ds)} samples, {len(dl)} batches/epoch', flush=True)

emb_params = [model.text_embedding.weight]
lang_params = [model.lang_embedding.weight]
lora_params = [p for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n]
print(f'lora params: {sum(p.numel() for p in lora_params)/1e6:.1f}M, emb: {sum(p.numel() for p in emb_params)/1e6:.1f}M', flush=True)
opt = torch.optim.AdamW([
    {'params': lora_params, 'lr': 1e-4},
    {'params': lang_params, 'lr': 1e-4},
    {'params': emb_params, 'lr': 5e-6},
], weight_decay=0.01)
EPOCHS = 15
total_steps = len(dl) * EPOCHS
warmup = 50
def lr_at(step):
    if step < warmup: return 1e-4 * step / warmup
    p = (step - warmup) / max(1, total_steps - warmup)
    return 1e-4 * 0.5 * (1 + math.cos(math.pi * p))

def compute_losses(batch):
    condition = batch['condition'].to(device)      # (b, 192) campplus
    text_ids = batch['text_ids'].to(device)
    codes = batch['codes'].to(device)
    emo_vec = batch['emo_vec'].to(device)          # (b, 1280)
    text_lengths = batch['text_lengths'].to(device)
    code_lengths = batch['code_lengths'].to(device)
    b = text_ids.size(0)

    spk_latent = model.spk_emb_proj(condition).unsqueeze(1)  # (b,1,1280)
    zeros = torch.zeros(b, 2, spk_latent.size(2), device=device)
    conds = torch.cat((spk_latent + emo_vec.unsqueeze(1), zeros), dim=1)  # (b,3,1280)

    text_inputs = model.set_text_padding(text_ids.clone(), text_lengths)
    text_inputs = F.pad(text_inputs, (0, 1), value=model.stop_text_token)
    text_inputs, text_targets = model.build_aligned_inputs_and_targets(text_inputs, model.start_text_token, model.stop_text_token)

    mel_inputs = model.set_mel_padding(codes.clone(), code_lengths)
    mel_inputs = F.pad(mel_inputs, (0, 1), value=model.stop_mel_token)
    mel_inputs, mel_targets = model.build_aligned_inputs_and_targets(mel_inputs, model.start_mel_token, model.stop_mel_token)

    lang_ids = torch.full((b,), VI_LANG_ID, dtype=torch.long, device=device)
    text_emb = model.text_embedding(text_inputs) + model.text_pos_embedding(text_inputs) + model.lang_embedding(lang_ids).unsqueeze(1)
    mel_emb = model.mel_embedding(mel_inputs) + model.mel_pos_embedding(mel_inputs)

    text_logits, mel_logits = model.get_logits(conds, text_emb, model.text_head, mel_emb, model.mel_head)

    text_mask = torch.arange(text_targets.size(1), device=device).unsqueeze(0) < (text_lengths + 1).unsqueeze(1)
    mel_mask = torch.arange(mel_targets.size(1), device=device).unsqueeze(0) < (code_lengths + 1).unsqueeze(1)
    text_ce = F.cross_entropy(text_logits, text_targets, reduction='none')
    mel_ce = F.cross_entropy(mel_logits, mel_targets, reduction='none')
    text_loss = (text_ce * text_mask).sum() / text_mask.sum().clamp_min(1)
    mel_loss = (mel_ce * mel_mask).sum() / mel_mask.sum().clamp_min(1)
    with torch.no_grad():
        top1 = ((mel_logits.argmax(dim=1) == mel_targets) & mel_mask).float().sum() / mel_mask.sum().clamp_min(1)
    return text_loss, mel_loss, top1.item()

print('starting training', flush=True)
step = 0
t0 = time.time()
model.train()
ACCUM = 2
for epoch in range(EPOCHS):
    for bi, batch in enumerate(dl):
        lr = lr_at(step)
        scale = lr / 1e-4
        for g in opt.param_groups:
            if 'base_lr' not in g: g['base_lr'] = g['lr']
            g['lr'] = g['base_lr'] * scale
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            text_loss, mel_loss, top1 = compute_losses(batch)
            loss = text_loss + mel_loss
        (loss / ACCUM).backward()
        if (bi + 1) % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f'step {step}/{total_steps//ACCUM} ep{epoch} text {text_loss.item():.3f} mel {mel_loss.item():.3f} top1 {top1:.3f} lr {lr:.2e} {time.time()-t0:.0f}s', flush=True)
            if step % 200 == 0:
                state = {'lora': lora_state_dict(model), 'text_embedding': model.text_embedding.weight.detach().cpu(), 'lang_embedding': model.lang_embedding.weight.detach().cpu(), 'step': step}
                torch.save(state, OUT/f'lora_step{step}.pt')
                print(f'checkpoint saved step {step}', flush=True)

state = {'lora': lora_state_dict(model), 'text_embedding': model.text_embedding.weight.detach().cpu(), 'lang_embedding': model.lang_embedding.weight.detach().cpu(), 'step': step}
torch.save(state, OUT/'lora_final.pt')
print(f'TRAINING DONE in {(time.time()-t0)/60:.0f} min', flush=True)
