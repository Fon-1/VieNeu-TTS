"""Merge LoRA + trained embeddings into a full gpt.pth for the 2.5 inference pipeline.

Usage: python merge_infer.py <lora_package.pt> <out_gpt.pth> [ckpt25_dir] [indextts_repo_dir]
ckpt25_dir must contain config.yaml and the ORIGINAL IndexTTS-2.5 gpt.pth.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from omegaconf import OmegaConf
from lora import attach_lora

def merge(lora_path, out_path, ckpt_dir='/home/ubuntu/indextts2/ckpt25', indextts_repo='/home/ubuntu/indextts2/index-tts'):
    sys.path.insert(0, indextts_repo)
    from indextts.gpt.model_v2_5 import UnifiedVoice
    cfg = OmegaConf.load(os.path.join(ckpt_dir, 'config.yaml'))
    model = UnifiedVoice(**cfg.gpt)
    ckpt = torch.load(os.path.join(ckpt_dir, 'gpt.pth'), map_location='cpu', weights_only=False)
    sd = ckpt.get('model', ckpt)
    model.load_state_dict(sd, strict=False)
    attach_lora(model, rank=32, alpha=64)
    state = torch.load(lora_path, map_location='cpu', weights_only=False)
    # apply trained embeddings
    with torch.no_grad():
        model.text_embedding.weight.copy_(state['text_embedding'])
        model.lang_embedding.weight.copy_(state['lang_embedding'])
        # merge lora into base weights: delta = (A @ B) * scale added to Conv1D weight
        lora = state['lora']
        merged = 0
        for name, module in model.gpt.named_modules():
            if hasattr(module, 'lora_A'):
                a_key, b_key = None, None
                for k in lora:
                    if k.endswith('lora_A') and name.split('.')[-1] in k:
                        pass
                # keys look like gpt.h.0.attn.c_attn.lora_A — find by matching
                prefix = name
                cand_a = f'gpt.{prefix}.lora_A'
                cand_b = f'gpt.{prefix}.lora_B'
                if cand_a in lora and cand_b in lora:
                    delta = (lora[cand_a] @ lora[cand_b]) * module.scale
                    module.base.weight.data += delta.to(module.base.weight.dtype)
                    merged += 1
        print(f'merged {merged} lora modules')
    # extract final state dict with base module weights (unwrap LoRA)
    final_sd = {}
    for name, module in model.named_modules():
        pass
    # simpler: state_dict includes both base and lora params; rebuild clean sd
    clean = {}
    raw = model.state_dict()
    for k, v in raw.items():
        if 'lora_A' in k or 'lora_B' in k:
            continue
        k2 = k.replace('.base.', '.')
        clean[k2] = v
    torch.save(clean, out_path)
    print(f'saved {out_path}')

if __name__ == '__main__':
    merge(sys.argv[1], sys.argv[2],
          sys.argv[3] if len(sys.argv) > 3 else '/home/ubuntu/indextts2/ckpt25',
          sys.argv[4] if len(sys.argv) > 4 else '/home/ubuntu/indextts2/index-tts')
