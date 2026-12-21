"""LoRA fine-tuning of VieNeu-TTS v3 Turbo for voice or multi-speaker emotion adaptation.

Voice datasets usually contain one speaker; emotion datasets intentionally contain
many. Each clip supplies its own speaker embedding, without an in-context reference.
New emotion slots need --train-token-ids 12,13,14,15 in addition to attention/MLP LoRA.

    uv run python finetune/train_lora.py --data finetune/dataset/train.parquet --run my_voice

Needs a CUDA GPU (≈6 GB for the defaults) and the ``finetune`` extra:
``uv sync --extra finetune`` (torch, transformers, peft, datasets, accelerate).

Outputs (under ``--output-dir/<run>``):
    adapter/            LoRA adapter (PEFT layout) — small, load it with merge_lora.py
    checkpoint-*/       intermediate adapters
    merged/             PyTorch safetensors checkpoint (written when --merge is set)
                        Needs a separate ONNX backbone export and validation before
                        use with this fork's CPU-only Vieneu runtime; see merge_lora.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "finetune"))

from vieneu_lora import (V3TurboLoraDataset, attach_lora, compute_loss, load_rows, save_adapter)   # noqa: E402
from vieneu_lora.lora import export_merged, merge_lora_into, trainable_parameters               # noqa: E402
from vieneu_lora.utils import safe_path                                                          # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="train.parquet from prepare_dataset.py (or .jsonl)")
    ap.add_argument("--run", default="lora_run", help="run name (sub-folder of --output-dir)")
    ap.add_argument("--output-dir", default=str(ROOT / "finetune" / "output"))
    ap.add_argument("--base", default="pnnbao-ump/VieNeu-TTS-v3-Turbo")
    ap.add_argument("--subfolder", default="update", help="weights sub-folder inside --base")
    # LoRA
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target", default="backbone", help="'backbone' (default), 'all' (+acoustic decoder) or a regex")
    ap.add_argument("--unfreeze", default="", help="comma-separated sub-modules to train fully, e.g. xvec_proj")
    ap.add_argument("--train-token-ids", default="",
                    help="comma-separated text IDs with trainable tied embedding deltas; E1: 12,13,14,15")
    ap.add_argument("--freeze-lora", action="store_true",
                    help="freeze attention/MLP LoRA weights, for token/anchor-only emotion adaptation")
    ap.add_argument("--init-adapter", default="",
                    help="warm-start LoRA weights, token-row deltas and emotion offsets from this adapter dir")
    ap.add_argument("--contour", default="", help="contours.npz with per-frame pitch/energy for each row index")
    ap.add_argument("--contour-dropout", type=float, default=0.2,
                    help="per-row probability of zeroing the contour input, preserving unconditional generation")
    # data
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--eval-ratio", type=float, default=0.03)
    # optimisation
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--token-lr-mult", type=float, default=1.0,
                    help="learning-rate multiplier for --train-token-ids deltas")
    ap.add_argument("--token-init-style-id", type=int, default=-1,
                    help="initialise trainable emotion rows from this pretrained style row; -1 keeps zeros")
    ap.add_argument("--token-init-map", default="",
                    help="comma token=source_row overrides, e.g. 12=9,13=10,14=11; takes precedence")
    ap.add_argument("--token-init-noise-std", type=float, default=0.0,
                    help="small deterministic noise added to initial trainable token-row deltas")
    ap.add_argument("--initial-frame-count", type=int, default=0,
                    help="number of first generated frames eligible for extra loss weight")
    ap.add_argument("--initial-frame-boost", type=float, default=1.0,
                    help="multiplier applied to initial generated-frame audio loss")
    ap.add_argument("--cb0-loss-weight", type=float, default=1.0,
                    help="relative weight for the coarse first audio codebook")
    ap.add_argument("--emotion-spk-offsets", action="store_true",
                    help="train additive emotion-conditioned speaker-embedding offsets")
    ap.add_argument("--emotion-spk-lr-mult", type=float, default=1.0,
                    help="learning-rate multiplier for emotion speaker offsets")
    ap.add_argument("--emotion-spk-init-npz", default="",
                    help="optional npz with happy/sad/angry/whisper offset initialization")
    ap.add_argument("--emotion-spk-init-scale", type=float, default=1.0)
    ap.add_argument("--emotion-anchor-offsets", action="store_true",
                    help="train additive emotion-conditioned post-projection speaker-anchor offsets")
    ap.add_argument("--emotion-anchor-lr-mult", type=float, default=1.0,
                    help="learning-rate multiplier for emotion anchor offsets")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = use --epochs)")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--text-loss-weight", type=float, default=1.0)
    ap.add_argument("--audio-loss-weight", type=float, default=8.0)
    ap.add_argument("--audio-context-dropout", type=float, default=0.0,
                    help="hide teacher-forced target audio context with this probability to reduce exposure-gap copying")
    ap.add_argument("--audio-context-mode", choices=["suffix", "frame", "mixed"], default="suffix",
                    help="drop generated-audio context as a random suffix, independent frames, or a mix")
    ap.add_argument("--emotion-contrastive-weight", type=float, default=0.0,
                    help="weight for correct-vs-wrong emotion-token first-frame margin loss")
    ap.add_argument("--emotion-contrastive-margin", type=float, default=0.25,
                    help="desired wrong-minus-correct first-frame audio-loss gap")
    ap.add_argument("--emotion-contrastive-frame-count", type=int, default=12,
                    help="generated frames scored by the emotion contrastive loss")
    ap.add_argument("--grad-checkpoint", action="store_true", help="backbone gradient checkpointing (less VRAM)")
    ap.add_argument("--no-bf16", action="store_true", help="disable bf16 autocast")
    # bookkeeping
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", action="store_true", help="also write the merged full model at the end")
    ap.add_argument("--num-workers", type=int, default=2)
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, autocast, args):
    model.eval()
    tot, n, acc = 0.0, 0, 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast():
            loss, m = compute_loss(model, batch, args.text_loss_weight, args.audio_loss_weight,
                         args.initial_frame_count, args.initial_frame_boost, args.cb0_loss_weight,
                         contour_dropout=0.0)
        tot += loss.item(); acc += m["acc_cb0"]; n += 1
    model.train()
    return (tot / max(n, 1), acc / max(n, 1))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("LoRA training needs a CUDA GPU.")
    device = torch.device("cuda")
    out_dir = safe_path(Path(args.output_dir) / args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")

    # ── model + tokenizer (fp32 master weights, bf16 autocast for compute) ──
    from transformers import AutoTokenizer, get_scheduler
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    print(f"loading {args.base}/{args.subfolder} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.base, subfolder=args.subfolder or "", trust_remote_code=True)
    model = load_v3_turbo_checkpoint(args.base, subfolder=args.subfolder or None, device=device, dtype=torch.float32)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    if args.grad_checkpoint:
        model.semantic_backbone.gradient_checkpointing_enable()
    unfreeze = [s.strip() for s in args.unfreeze.split(",") if s.strip()]
    train_token_ids = [int(s.strip()) for s in args.train_token_ids.split(",") if s.strip()]
    # Refuse a tokenizer/config mismatch before spending GPU time.
    for k in range(4, 8):
        expected = getattr(model.config, f"emotion_{k}_token_id")
        if expected in train_token_ids and tokenizer.encode(f"<|emotion_{k}|>", add_special_tokens=False) != [expected]:
            raise ValueError(f"Tokenizer/config mismatch for emotion_{k}")
    base_text_weight = model.text_embeddings.weight.detach().clone()
    peft_model = attach_lora(model, r=args.r, alpha=args.alpha, dropout=args.dropout,
                             target=args.target, unfreeze=unfreeze, train_token_ids=train_token_ids)
    if args.contour:
        # attach AFTER peft wraps the model: get_peft_model freezes every non-LoRA
        # parameter, which would freeze the projection if it already existed.
        from vieneu_lora.contour import attach_contour_proj
        proj = attach_contour_proj(model)
        for prm in proj.parameters():
            prm.requires_grad = True
        print("contour projection attached (3 -> hidden)")
    if args.freeze_lora:
        n_frozen = 0
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(False)
                n_frozen += 1
        print(f"froze {n_frozen} LoRA parameter tensors")
    emotion_spk_param = None
    if args.emotion_spk_offsets:
        from vieneu_lora.emotion_offsets import attach_emotion_speaker_offsets
        init = None
        if args.emotion_spk_init_npz:
            z = np.load(safe_path(args.emotion_spk_init_npz))
            init = {}
            for name, k in [("happy", 4), ("sad", 5), ("angry", 6), ("whisper", 7)]:
                if name in z:
                    init[getattr(model.config, f"emotion_{k}_token_id")] = z[name] * args.emotion_spk_init_scale
        emotion_spk_param = attach_emotion_speaker_offsets(model, init=init)
    emotion_anchor_param = None
    if args.emotion_anchor_offsets:
        from vieneu_lora.emotion_anchor_offsets import attach_emotion_anchor_offsets
        emotion_anchor_param = attach_emotion_anchor_offsets(model)
    n_train = sum(p.numel() for p in trainable_parameters(model))
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train/1e6:.2f}M / {n_all/1e6:.1f}M ({100*n_train/n_all:.2f}%)  "
          f"target={args.target} unfreeze={unfreeze} train_token_ids={train_token_ids}")

    # ── data ──
    rows = load_rows(safe_path(args.data))
    if args.contour:
        z = np.load(safe_path(args.contour))
        n_ct = 0
        for i, r in enumerate(rows):
            key = str(i)
            if key in z:
                r["contour"] = z[key]
                n_ct += 1
        print(f"contour features attached to {n_ct}/{len(rows)} rows")
        if n_ct == 0:
            raise ValueError("--contour file had no matching rows")
    rng.shuffle(rows)
    n_eval = max(1, int(len(rows) * args.eval_ratio)) if len(rows) >= 20 else 0
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    mk = lambda rs: V3TurboLoraDataset(rs, tokenizer, model.config, max_length=args.max_length)
    train_ds = mk(train_rows)
    eval_ds = mk(eval_rows) if eval_rows else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False,
                              num_workers=args.num_workers, collate_fn=train_ds.collate, pin_memory=True)
    eval_loader = (DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=eval_ds.collate)
                   if eval_ds else None)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = args.max_steps or math.ceil(args.epochs * steps_per_epoch)
    print(f"train rows {len(train_ds)} | eval rows {len(eval_ds) if eval_ds else 0} | "
          f"{steps_per_epoch} steps/epoch | {total_steps} total steps | effective batch {args.batch_size * args.grad_accum}")

    # ── optimiser ──
    from vieneu_lora.token_rows import token_rows
    row_delta = token_rows(model)
    token_param_ids = {id(row_delta.delta)} if row_delta is not None else set()
    emotion_param_ids = {id(emotion_spk_param)} if emotion_spk_param is not None else set()
    anchor_param_ids = {id(emotion_anchor_param)} if emotion_anchor_param is not None else set()
    excluded = token_param_ids | emotion_param_ids | anchor_param_ids
    regular_params = [p for p in trainable_parameters(model) if id(p) not in excluded]
    param_groups = [{"params": regular_params, "lr": args.lr}]
    if row_delta is not None:
        if not np.isfinite(args.token_lr_mult) or args.token_lr_mult <= 0:
            raise ValueError("--token-lr-mult must be positive and finite")
        init_map = {}
        if args.token_init_map:
            for item in args.token_init_map.split(","):
                if not item.strip():
                    continue
                dst_text, src_text = item.split("=", 1)
                init_map[int(dst_text)] = int(src_text)
        if init_map or args.token_init_style_id >= 0:
            if args.token_init_style_id >= base_text_weight.shape[0]:
                raise ValueError("--token-init-style-id is outside the text vocabulary")
            bad_src = [src for src in init_map.values() if src < 0 or src >= base_text_weight.shape[0]]
            if bad_src:
                raise ValueError("--token-init-map source row is outside the text vocabulary")
            with torch.no_grad():
                for i, token_id in enumerate(row_delta.token_ids.tolist()):
                    source_id = init_map.get(token_id, args.token_init_style_id)
                    if source_id >= 0:
                        row_delta.delta[i].copy_(base_text_weight[source_id] - base_text_weight[token_id])
                if args.token_init_noise_std:
                    if not np.isfinite(args.token_init_noise_std) or args.token_init_noise_std < 0:
                        raise ValueError("--token-init-noise-std must be non-negative and finite")
                    row_delta.delta.add_(torch.randn_like(row_delta.delta) * args.token_init_noise_std)
            print(f"initialised token rows from style token {args.token_init_style_id} with overrides {init_map}")
        param_groups.append({"params": [row_delta.delta], "lr": args.lr * args.token_lr_mult, "weight_decay": 0.0})
    if emotion_spk_param is not None:
        if not np.isfinite(args.emotion_spk_lr_mult) or args.emotion_spk_lr_mult <= 0:
            raise ValueError("--emotion-spk-lr-mult must be positive and finite")
        param_groups.append({"params": [emotion_spk_param], "lr": args.lr * args.emotion_spk_lr_mult, "weight_decay": 0.0})
    if emotion_anchor_param is not None:
        if not np.isfinite(args.emotion_anchor_lr_mult) or args.emotion_anchor_lr_mult <= 0:
            raise ValueError("--emotion-anchor-lr-mult must be positive and finite")
        param_groups.append({"params": [emotion_anchor_param], "lr": args.lr * args.emotion_anchor_lr_mult, "weight_decay": 0.0})
    if args.init_adapter:
        init_dir = safe_path(args.init_adapter)
        from safetensors.torch import load_file
        n_loaded = 0
        lora_file = init_dir / "adapter_model.safetensors"
        if lora_file.is_file():
            sd = load_file(str(lora_file))
            # saved PEFT keys omit the ".default" adapter-name infix the live model uses
            sd = {(k.replace("lora_A.weight", "lora_A.default.weight")
                   .replace("lora_B.weight", "lora_B.default.weight")): v for k, v in sd.items()}
            model_keys = set(peft_model.state_dict())
            matched = sum(1 for k in sd if k in model_keys)
            if matched != len(sd):
                raise ValueError(f"warm-start LoRA key mismatch: {matched}/{len(sd)} keys matched")
            peft_model.load_state_dict(sd, strict=False)
            n_loaded += len(sd)
            print(f"warm-start: loaded {len(sd)} LoRA tensors from {lora_file.name}")
        tok_file = init_dir / "token_rows.safetensors"
        if tok_file.is_file() and row_delta is not None:
            saved = load_file(str(tok_file))["delta"].to(row_delta.delta.device)
            if tuple(saved.shape) != tuple(row_delta.delta.shape):
                raise ValueError(f"init token_rows shape {tuple(saved.shape)} != {tuple(row_delta.delta.shape)}")
            with torch.no_grad():
                row_delta.delta.copy_(saved)
            n_loaded += 1
            print("warm-start: loaded token-row deltas")
        for fname, param, label in [
            ("emotion_speaker_offsets.safetensors", emotion_spk_param, "speaker offsets"),
            ("emotion_anchor_offsets.safetensors", emotion_anchor_param, "anchor offsets"),
        ]:
            f = init_dir / fname
            if f.is_file() and param is not None:
                saved = load_file(str(f))["offsets"].to(param.device)
                if tuple(saved.shape) != tuple(param.shape):
                    raise ValueError(f"init {fname} shape {tuple(saved.shape)} != {tuple(param.shape)}")
                with torch.no_grad():
                    param.copy_(saved)
                n_loaded += 1
                print(f"warm-start: loaded {label}")
        if n_loaded == 0:
            raise ValueError(f"--init-adapter {init_dir} had no loadable weights")

    optim = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    sched = get_scheduler("cosine", optim, num_warmup_steps=math.ceil(total_steps * args.warmup_ratio), num_training_steps=total_steps)
    use_bf16 = not args.no_bf16
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)

    if eval_loader:
        l0, a0 = evaluate(model, eval_loader, device, autocast, args)
        print(f"[eval] step 0  loss {l0:.4f}  acc_cb0 {a0:.3f}")

    # ── loop ──
    model.train()
    step, micro, t0, done = 0, 0, time.perf_counter(), False
    run_loss, run_m = 0.0, {"text_loss": 0.0, "audio_loss": 0.0, "acc_cb0": 0.0,
                            "contrastive_loss": 0.0, "contrastive_gap": 0.0}
    log = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    while not done:
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast():
                loss, m = compute_loss(model, batch, args.text_loss_weight, args.audio_loss_weight,
                         args.initial_frame_count, args.initial_frame_boost, args.cb0_loss_weight,
                         args.audio_context_dropout, args.audio_context_mode, args.contour_dropout,
                         args.emotion_contrastive_weight, args.emotion_contrastive_margin,
                         args.emotion_contrastive_frame_count)
            (loss / args.grad_accum).backward()
            run_loss += loss.item() / args.grad_accum
            for k in run_m:
                run_m[k] += m[k] / args.grad_accum
            micro += 1
            if micro % args.grad_accum:
                continue
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(trainable_parameters(model)), args.max_grad_norm)
            optim.step(); sched.step(); optim.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                rec = {"step": step, "loss": round(run_loss / min(step, 1) if step == 1 else run_loss / args.log_every, 4),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.perf_counter() - t0)}
                rec.update({k: round(v / (1 if step == 1 else args.log_every), 4) for k, v in run_m.items()})
                print(f"step {step}/{total_steps}  loss {rec['loss']:.4f}  text {rec['text_loss']:.3f}  "
                      f"audio {rec['audio_loss']:.3f}  acc_cb0 {rec['acc_cb0']:.3f}  lr {rec['lr']:.2e}  {rec['elapsed_s']}s")
                log.write(json.dumps(rec) + "\n"); log.flush()
                run_loss, run_m = 0.0, {k: 0.0 for k in run_m}
            if eval_loader and step % args.eval_every == 0:
                le, ae = evaluate(model, eval_loader, device, autocast, args)
                print(f"[eval] step {step}  loss {le:.4f}  acc_cb0 {ae:.3f}")
                log.write(json.dumps({"step": step, "eval_loss": round(le, 4), "eval_acc_cb0": round(ae, 4)}) + "\n"); log.flush()
            if step % args.save_every == 0 and step < total_steps:
                save_adapter(peft_model, out_dir / f"checkpoint-{step}", tokenizer)
            if step >= total_steps:
                done = True
                break

    save_adapter(peft_model, out_dir / "adapter", tokenizer)
    if eval_loader:
        le, ae = evaluate(model, eval_loader, device, autocast, args)
        print(f"[eval] final  loss {le:.4f}  acc_cb0 {ae:.3f}")
    print(f"adapter saved to {out_dir / 'adapter'}")
    if args.merge:
        merged = merge_lora_into(peft_model)
        export_merged(merged, tokenizer, args.base, out_dir / "merged", subfolder=args.subfolder)
        print(f"merged model written to {out_dir / 'merged'}")


if __name__ == "__main__":
    main()
