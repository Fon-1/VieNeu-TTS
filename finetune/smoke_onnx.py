"""Opt-in real-checkpoint CPU smoke test, not emotion training or GPU benchmarking."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "finetune")]


def main():
    import torch
    from transformers import AutoTokenizer
    from vieneu_lora.data import V3TurboLoraDataset, load_rows
    from vieneu_lora.lora import (
        attach_lora,
        load_adapter,
        merge_lora_into,
        save_adapter,
        trainable_parameters,
    )
    from vieneu_lora.model import compute_loss
    from vieneu_lora.token_rows import token_rows

    from tools.emotion.export_onnx import export_fp32, quantize_bundle, validate_bundle
    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Local pinned Turbo snapshot")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model = load_v3_turbo_checkpoint(str(args.base), subfolder="update", device=torch.device("cpu"),
                                     dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(str(args.base / "update"), local_files_only=True)
    source_tok = args.base / "update/tokenizer.json"
    original_rows = model.text_embeddings.weight.detach().clone()
    model.requires_grad_(False)
    peft = attach_lora(model, r=2, alpha=4, dropout=0, train_token_ids=[12, 13, 14, 15])
    save_adapter(peft, args.out / "empty_adapter")
    # A zero-B/zero-token-delta adapter must export exactly the base state.
    empty = merge_lora_into(load_adapter(
        load_v3_turbo_checkpoint(str(args.base), subfolder="update", device=torch.device("cpu"),
                                 dtype=torch.float32), args.out / "empty_adapter")).eval()
    export_fp32(empty, source_tok, args.out / "base/onnx_update")
    report = {"base": str(args.base), "empty": validate_bundle(empty, args.out / "base/onnx_update")}
    base_state = empty.state_dict()
    plain = load_v3_turbo_checkpoint(str(args.base), subfolder="update", device=torch.device("cpu"),
                                     dtype=torch.float32)
    report["empty_adapter_exact_base"] = all(torch.equal(v, plain.state_dict()[k]) for k, v in base_state.items())
    assert report["empty_adapter_exact_base"]
    del plain, empty, base_state
    rows = [r for r in load_rows(args.data) if any(f"<|emotion_{k}|>" in r["phones"] for k in range(4, 8))]
    rows = sorted(rows, key=lambda r: len(r["codes"]) + len(r["phones"]))[:2]
    ds = V3TurboLoraDataset(rows, tok, model.config, max_length=512)
    opt = torch.optim.AdamW(list(trainable_parameters(model)), lr=1e-5)
    losses = []
    model.train()
    for i in range(2):
        opt.zero_grad()
        loss, _ = compute_loss(model, ds.collate([ds[i % len(ds)]]))
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        print(f"CPU smoke step {i+1}: loss={losses[-1]:.6f}", flush=True)
    model.eval()
    report["cpu_smoke_losses"] = losses
    report["token_delta_l2"] = float(token_rows(model).delta.detach().norm())
    save_adapter(peft, args.out / "adapter")
    merged = merge_lora_into(peft).eval()
    unchanged = [i for i in range(model.config.text_vocab_size) if i not in (12, 13, 14, 15)]
    assert torch.equal(merged.text_embeddings.weight[unchanged], original_rows[unchanged])
    assert report["token_delta_l2"] > 0
    export_fp32(merged, source_tok, args.out / "adapted/onnx_update")
    report["adapted_fp32"] = validate_bundle(merged, args.out / "adapted/onnx_update")
    quantize_bundle(args.out / "adapted/onnx_update", args.out / "adapted/onnx_int8")
    report["adapted_int8"] = validate_bundle(merged, args.out / "adapted/onnx_int8", quantized=True)
    (args.out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"CPU smoke passed: {args.out}", flush=True)


if __name__ == "__main__":
    main()
