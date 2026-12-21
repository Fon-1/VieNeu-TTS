"""Merge Turbo LoRA + token-row deltas and export the CPU runtime bundle.

Run in a separate finetune environment, never install Torch into serving.
Output: onnx_update/ (fp32), optionally onnx_int8/ (W8A32 weight-only int8).
Every bundle is validated against the original merged PyTorch model before
publication. An absent --adapter exports the unmodified base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "finetune")]
GRAPH_NAMES = ("vieneu_prefill.onnx", "vieneu_decode_step.onnx", "vieneu_acoustic_cached.onnx")
SHARED = "vieneu_backbone_shared.data"
DEFAULT_BASE = "pnnbao-ump/VieNeu-TTS-v3-Turbo"


def pack_graphs(sources, destination):
    """One external-data file, deduplicated across prefill/decode by content."""
    import onnx
    from onnx import numpy_helper
    from onnx.external_data_helper import set_external_data

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    seen = {}
    with (destination / SHARED).open("xb") as data:
        for source, name in zip(sources, GRAPH_NAMES):
            graph = onnx.load(str(source), load_external_data=True)
            for tensor in graph.graph.initializer:
                raw = numpy_helper.to_array(tensor).tobytes()
                if not raw:
                    continue
                signature = (tensor.data_type, tuple(tensor.dims), hashlib.sha256(raw).digest())
                if signature not in seen:
                    offset = data.tell()
                    data.write(raw)
                    seen[signature] = (offset, len(raw))
                offset, length = seen[signature]
                tensor.ClearField("external_data")
                for field in ("float_data", "int32_data", "int64_data", "double_data", "uint64_data"):
                    tensor.ClearField(field)
                tensor.raw_data = raw
                set_external_data(tensor, location=SHARED, offset=offset, length=length)
                tensor.ClearField("raw_data")
            onnx.save_model(graph, str(destination / name))
    for name in GRAPH_NAMES:
        onnx.checker.check_model(str(destination / name))


def export_heads(model, destination):
    def array(t):
        return t.detach().cpu().numpy().astype(np.float32)
    if model.text_lm_head.weight is not model.text_embeddings.weight:
        raise ValueError("Runtime requires tied text embeddings/head")
    if any(h.weight is not e.weight for h, e in zip(model.audio_lm_heads, model.audio_embeddings)):
        raise ValueError("Runtime requires tied audio embeddings/heads")
    heads = {"text_emb": array(model.text_embeddings.weight),
             "audio_emb": np.stack([array(e.weight) for e in model.audio_embeddings])}
    if getattr(model, "emotion_speaker_offsets", None) is not None:
        heads["emotion_spk_offsets"] = array(model.emotion_speaker_offsets)
    if getattr(model, "emotion_anchor_offsets", None) is not None:
        heads["emotion_anchor_offsets"] = array(model.emotion_anchor_offsets)
    if model.xvec_proj is not None:
        linear, norm = model.xvec_proj
        heads.update(xvec_w=array(linear.weight), xvec_b=array(linear.bias),
                     xvec_ln_w=array(norm.weight), xvec_ln_b=array(norm.bias),
                     xvec_ln_eps=np.array(norm.eps, dtype=np.float32))
    np.savez(Path(destination) / "vieneu_v3_heads.npz", **heads)


def export_fp32(model, tokenizer_file, destination):
    import torch
    from vieneu_lora.onnx_graphs import AcousticGraph, BackboneGraph

    model = model.cpu().float().eval()
    cfg = model.config
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vieneu-trace-", dir=destination.parent) as tmp:
        tmp = Path(tmp)
        graphs = (BackboneGraph(model, prefill=True), BackboneGraph(model), AcousticGraph(model))
        for j, graph in enumerate(graphs):
            local = j == 2
            layers = cfg.local_num_hidden_layers if local else cfg.num_hidden_layers
            nh = cfg.local_num_attention_heads if local else cfg.num_key_value_heads
            hd = cfg.hidden_size // nh if local else cfg.head_dim
            seq, past_len = (3, 0) if j == 0 else ((2, 0) if local else (1, 3))
            emb_name = "token_emb" if local else "inputs_embeds"
            args = (torch.randn(1, seq, cfg.hidden_size),)
            names = [emb_name]
            axes = {emb_name: {1: "sequence"}}
            if j:
                args += (torch.arange(past_len, past_len + seq)[None],)
                names += ["position_ids"]
                axes["position_ids"] = {1: "sequence"}
                for kind in ("k", "v"):
                    for i in range(layers):
                        key = f"past_{kind}_{i}"
                        names.append(key)
                        args += (torch.zeros(1, nh, past_len, hd),)
                        axes[key] = {2: "past_sequence"}
            outputs = ["hidden"] + [f"present_{kind}_{i}" for kind in ("k", "v") for i in range(layers)]
            axes["hidden"] = {1: "sequence"}
            axes.update({key: {2: "total_sequence"} for key in outputs[1:]})
            with torch.no_grad():
                torch.onnx.export(graph.eval(), args, str(tmp / GRAPH_NAMES[j]), opset_version=17,
                                  input_names=names, output_names=outputs, dynamic_axes=axes,
                                  dynamo=False, do_constant_folding=True)
        pack_graphs([tmp / name for name in GRAPH_NAMES], destination)
    export_heads(model, destination)
    model.config.save_pretrained(str(destination))
    shutil.copyfile(tokenizer_file, destination / "tokenizer.json")


def quantize_bundle(source, destination):
    import onnx
    from onnx import helper, numpy_helper
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vieneu-quant-", dir=destination.parent) as tmp:
        tmp = Path(tmp)
        for name in GRAPH_NAMES:
            model = onnx.load(str(Path(source) / name))
            initializers = {t.name: t for t in model.graph.initializer}
            replacements, dequant, extra = {}, [], []
            for node in model.graph.node:
                if node.op_type != "MatMul" or node.input[1] not in initializers:
                    continue
                key = node.input[1]
                if key not in replacements:
                    weight = numpy_helper.to_array(initializers[key])
                    if weight.dtype != np.float32 or weight.ndim != 2:
                        continue
                    # Symmetric int8 weights per output channel, float activations.
                    # Dynamic activation quantization failed Turbo's parity gate.
                    scale = np.maximum(np.abs(weight).max(axis=0) / 127, np.finfo(np.float32).tiny)
                    quant = np.clip(np.rint(weight / scale), -127, 127).astype(np.int8)
                    out, qname, sname, zname = (key + suffix for suffix in ("_dq", "_int8", "_scale", "_zero"))
                    extra.extend((numpy_helper.from_array(quant, qname),
                                  numpy_helper.from_array(scale, sname),
                                  numpy_helper.from_array(np.zeros(scale.shape, np.int8), zname)))
                    dequant.append(helper.make_node("DequantizeLinear", [qname, sname, zname],
                                                    [out], name=out, axis=1))
                    replacements[key] = out
                node.input[1] = replacements[key]
            if not replacements:
                raise ValueError(f"No linear weights found in {name}; refusing a fake int8 export")
            nodes = list(model.graph.node)
            model.graph.ClearField("node")
            model.graph.node.extend(dequant + nodes)
            # Keep an original initializer only if a non-MatMul consumer needs it.
            used = {key for node in nodes for key in node.input}
            keep = [t for t in model.graph.initializer if t.name not in replacements or t.name in used]
            model.graph.ClearField("initializer")
            model.graph.initializer.extend(keep + extra)
            onnx.save_model(model, str(tmp / name), save_as_external_data=True,
                            all_tensors_to_one_file=True, location=name + ".data", size_threshold=0)
        pack_graphs([tmp / name for name in GRAPH_NAMES], destination)
    for name in ("vieneu_v3_heads.npz", "config.json", "tokenizer.json"):
        shutil.copyfile(Path(source) / name, destination / name)


def validate_bundle(model, directory, *, quantized=False):
    """Compare original Torch full-prefix forwards with ORT cached execution.

    Includes dynamic prefill lengths, three cached backbone steps, empty then
    growing acoustic caches, all audio heads, EOS/text logits, and speaker anchor.
    Int8 is a lossy export: report normalized RMSE separately, never fp32 parity.
    """
    import onnxruntime as ort
    import torch

    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

    model = model.cpu().float().eval()
    cfg = model.config
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(str(Path(directory) / n), opts,
                                    providers=["CPUExecutionProvider"]) for n in GRAPH_NAMES]
    stats = {}
    failures = []

    def check(name, actual, expected):
        expected = expected.detach().cpu().numpy() if torch.is_tensor(expected) else expected
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"Non-finite values in {name}")
        err = np.asarray(actual, np.float64) - expected
        nrms = float(np.sqrt(np.mean(err ** 2)) / max(np.sqrt(np.mean(expected ** 2)), 1e-8))
        stats[name] = {"max_abs": float(np.max(np.abs(err))), "normalized_rmse": nrms}
        if quantized:
            if nrms > 0.08:
                failures.append((nrms, name))
        else:
            np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4, err_msg=name)

    def cache_feed(out, layers):
        return {f"past_{kind}_{i}": out[1 + k * layers + i]
                for k, kind in enumerate(("k", "v")) for i in range(layers)}

    rng = np.random.default_rng(42)
    with np.load(Path(directory) / "vieneu_v3_heads.npz") as z:
        text_emb, audio_emb = z["text_emb"], z["audio_emb"]
        # Exercise the actual runtime's numpy embedding and speaker projection.
        engine = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
        engine.text_emb, engine.audio_emb = text_emb, audio_emb
        engine.n_vq, engine.audio_pad = cfg.n_vq, cfg.audio_pad_token_id
        engine.use_speaker_embedding = cfg.use_speaker_embedding
        engine.xvec_w = z.get("xvec_w")
        if engine.xvec_w is not None:
            for name in ("xvec_b", "xvec_ln_w", "xvec_ln_b", "xvec_ln_eps"):
                setattr(engine, name, z[name])
    with torch.no_grad():
        speaker = rng.normal(size=(cfg.speaker_embedding_dim,)).astype(np.float32)
        anchor = engine._speaker_anchor(speaker)
        for length in (3, 7, 31):
            # Runtime-shaped text prompts and speaker-conditioned audio rows.
            # Arbitrary Gaussian decode vectors are not inputs the runtime emits.
            rows = np.full((length, cfg.n_vq + 1), cfg.audio_pad_token_id, np.int64)
            rows[:, 0] = np.arange(length) % 4 + 12
            rows[0, 0] = cfg.default_style_token_id
            rows[1, 0] = cfg.text_prompt_start_token_id
            rows[-1, 0] = cfg.text_prompt_end_token_id
            x = engine._embed_rows(rows, anchor)
            expected_x = model._build_inputs_embeds(torch.from_numpy(rows[None]),
                                                   torch.from_numpy(speaker[None]))
            check(f"embeddings_{length}", x, expected_x)
            out = sessions[0].run(None, {"inputs_embeds": x})
            for step in range(4):
                expected = model.semantic_backbone(inputs_embeds=torch.from_numpy(x),
                                                   use_cache=False, return_dict=True).last_hidden_state
                current = expected if step == 0 else expected[:, -1:]
                check(f"backbone_{length}_{step}", out[0], current)
                # The runtime's text/EOS head belongs to acoustic slot 0, not
                # the semantic hidden state. Check the actual logits below.
                if step < 3:
                    row = rng.integers(0, cfg.audio_vocab_size, size=(1, cfg.n_vq + 1))
                    row[:, 0] = cfg.speech_generation_start_token_id
                    token = engine._embed_rows(row, anchor)
                    feed = {"inputs_embeds": token, "position_ids": np.array([[x.shape[1]]], np.int64)}
                    feed.update(cache_feed(out, cfg.num_hidden_layers))
                    out = sessions[1].run(None, feed)
                    x = np.concatenate((x, token), axis=1)
            # Compare the whole chain, including backbone error in acoustic logits.
            local = np.stack((out[0][0, -1], text_emb[cfg.speech_generation_start_token_id]))[None]
            reference_local = np.stack((expected[0, -1].numpy(),
                                        text_emb[cfg.speech_generation_start_token_id]))[None]
            empty = np.zeros((1, cfg.local_num_attention_heads, 0,
                              cfg.hidden_size // cfg.local_num_attention_heads), np.float32)
            feed = {f"past_{kind}_{i}": empty for kind in ("k", "v")
                    for i in range(cfg.local_num_hidden_layers)}
            for ch in range(cfg.n_vq):
                token = local if ch == 0 else local[:, -1:]
                positions = np.arange(local.shape[1] - token.shape[1], local.shape[1])[None].astype(np.int64)
                feed.update(token_emb=token, position_ids=positions)
                ac = sessions[2].run(None, feed)
                expected = model.acoustic_decoder(torch.from_numpy(reference_local))
                current = expected if ch == 0 else expected[:, -1:]
                check(f"acoustic_{length}_{ch}", ac[0], current)
                check(f"audio_logits_{length}_{ch}", ac[0][:, -1] @ audio_emb[ch].T,
                      model.audio_lm_heads[ch](expected[:, -1]))
                if ch == 0:
                    check(f"eos_logits_{length}", ac[0][:, 0] @ text_emb.T,
                          model.text_lm_head(expected[:, 0]))
                feed = cache_feed(ac, cfg.local_num_hidden_layers)
                if ch + 1 < cfg.n_vq:
                    teacher = audio_emb[ch, ch % cfg.audio_vocab_size][None, None]
                    local = np.concatenate((local, teacher), axis=1)
                    reference_local = np.concatenate((reference_local, teacher), axis=1)
    if failures:
        worst = ", ".join(f"{name}={error:.6f}" for error, name in sorted(failures, reverse=True)[:5])
        raise AssertionError(f"Int8 normalized RMSE > 0.08 ({len(failures)} comparisons): {worst}")
    return {"precision": "int8" if quantized else "fp32", "passed": True,
            "quantization": "W8A32 per-output-channel int8 weights; activations/heads/embeddings fp32" if quantized else None,
            "tolerance": {"normalized_rmse": 0.08} if quantized else {"atol": 3e-4, "rtol": 3e-4},
            "comparisons": stats}


def resolve_base(base, subfolder, revision=None, offline=False):
    base_path = Path(base)
    if base_path.is_dir():
        return base_path
    from huggingface_hub import snapshot_download
    prefix = f"{subfolder}/" if subfolder else ""
    return Path(snapshot_download(base, revision=revision, local_files_only=offline,
                                  allow_patterns=[prefix + n for n in
                                                  ("config.json", "model.safetensors", "tokenizer.json")]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--subfolder", default="update")
    ap.add_argument("--revision", help="Pin a Hub commit; recorded in export metadata")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--token-delta-scale", type=float, default=1.0,
                    help="experimental inference-time multiplier for trained token-row deltas")
    ap.add_argument("--emotion-spk-scale", type=float, default=1.0,
                    help="experimental inference-time multiplier for trained speaker-space emotion offsets")
    ap.add_argument("--emotion-anchor-scale", type=float, default=1.0,
                    help="experimental inference-time multiplier for trained anchor-space emotion offsets")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="experimental multiplier for LoRA adaptation strength before merging")
    ap.add_argument("--out", type=Path, required=True, help="New bundle root; existing paths are refused")
    ap.add_argument("--int8", action="store_true", help="Also validate W8A32 weight-only int8 (no speed claim)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out already exists; use a new directory")
    import torch
    from vieneu_lora.lora import load_adapter, merge_lora_into

    from vieneu._v3_turbo_engine.hub_load_v3_turbo import load_v3_turbo_checkpoint
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    base = resolve_base(args.base, args.subfolder, args.revision, args.offline)
    weights = base / args.subfolder if args.subfolder else base
    model = load_v3_turbo_checkpoint(str(base), subfolder=args.subfolder or None,
                                     device=torch.device("cpu"), dtype=torch.float32)
    if args.adapter:
        if not np.isfinite(args.token_delta_scale) or args.token_delta_scale <= 0:
            raise ValueError("--token-delta-scale must be positive and finite")
        if not np.isfinite(args.emotion_spk_scale) or args.emotion_spk_scale <= 0:
            raise ValueError("--emotion-spk-scale must be positive and finite")
        if not np.isfinite(args.emotion_anchor_scale) or args.emotion_anchor_scale <= 0:
            raise ValueError("--emotion-anchor-scale must be positive and finite")
        if not np.isfinite(args.lora_scale) or args.lora_scale < 0:
            raise ValueError("--lora-scale must be non-negative and finite")
        model = load_adapter(model, args.adapter)
        if args.token_delta_scale != 1.0:
            from vieneu_lora.token_rows import token_rows
            row = token_rows(model)
            if row is None:
                raise ValueError("--token-delta-scale requires an adapter trained with --train-token-ids")
            with torch.no_grad():
                row.delta.mul_(args.token_delta_scale)
        if args.emotion_spk_scale != 1.0:
            offsets = getattr(model, "emotion_speaker_offsets", None)
            if offsets is None:
                raise ValueError("--emotion-spk-scale requires an adapter trained with --emotion-spk-offsets")
            with torch.no_grad():
                offsets.mul_(args.emotion_spk_scale)
        if args.emotion_anchor_scale != 1.0:
            offsets = getattr(model, "emotion_anchor_offsets", None)
            if offsets is None:
                raise ValueError("--emotion-anchor-scale requires an adapter trained with --emotion-anchor-offsets")
            with torch.no_grad():
                offsets.mul_(args.emotion_anchor_scale)
        if args.lora_scale != 1.0:
            n_scaled = 0
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "lora_B" in name:
                        param.mul_(args.lora_scale)
                        n_scaled += 1
            if not n_scaled:
                raise ValueError("--lora-scale requires a LoRA adapter")
        model = merge_lora_into(model)
    model.eval()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json"))
    for k in range(4, 8):
        if tokenizer.encode(f"<|emotion_{k}|>", add_special_tokens=False).ids != [getattr(model.config, f"emotion_{k}_token_id")]:
            raise ValueError(f"Tokenizer/config mismatch for emotion_{k}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # A failed parity check must not leave a publishable output directory.
    with tempfile.TemporaryDirectory(prefix="vieneu-export-", dir=args.out.parent) as tmp:
        root = Path(tmp) / "bundle"
        fp32 = root / "onnx_update"
        export_fp32(model, weights / "tokenizer.json", fp32)
        reports = [validate_bundle(model, fp32)]
        if args.int8:
            quantize_bundle(fp32, root / "onnx_int8")
            reports.append(validate_bundle(model, root / "onnx_int8", quantized=True))
        report = {"base": args.base, "resolved_base": str(base), "subfolder": args.subfolder,
                  "adapter": str(args.adapter) if args.adapter else None,
                  "token_delta_scale": args.token_delta_scale if args.adapter else None,
                  "emotion_spk_scale": args.emotion_spk_scale if args.adapter else None,
                  "emotion_anchor_scale": args.emotion_anchor_scale if args.adapter else None,
                  "lora_scale": args.lora_scale if args.adapter else None,
                  "tokenizer_sha256": hashlib.sha256((weights / "tokenizer.json").read_bytes()).hexdigest(),
                  "adapter_files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(args.adapter.iterdir()) if p.is_file()
                                    and p.suffix in (".json", ".safetensors")} if args.adapter else {},
                  "torch": torch.__version__, "validation": reports,
                  "note": "Codec and root speaker/denoiser remain from the base, not retrained."}
        (root / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        root.rename(args.out)
    print(f"Validated bundle: {args.out}")


if __name__ == "__main__":
    main()
