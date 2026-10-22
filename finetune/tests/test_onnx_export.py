"""Real CPU PEFT -> merge -> ONNX checks, isolated from serving test stubs."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "finetune")]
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
from vieneu._v3_turbo_engine.configuration_v3_turbo import VieNeuV3TurboConfig
from vieneu._v3_turbo_engine.modeling_v3_turbo import VieNeuV3TurboForTTS


def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    return VieNeuV3TurboForTTS(VieNeuV3TurboConfig(
        text_vocab_size=48, audio_vocab_size=16, audio_pad_token_id=16, n_vq=3,
        hidden_size=24, num_hidden_layers=2, num_attention_heads=3,
        num_key_value_heads=1, head_dim=8, intermediate_size=48,
        local_num_hidden_layers=2, local_num_attention_heads=3, local_intermediate_size=48,
        use_speaker_embedding=True, speaker_embedding_dim=8)).eval()


def tokenizer(path):
    from tokenizers import Tokenizer, models
    tok = Tokenizer(models.WordLevel({"[UNK]": 43, "hello": 44}, unk_token="[UNK]"))
    tok.save(str(path))
    return path


def adapt(model):
    model.requires_grad_(False)
    return attach_lora(model, r=2, alpha=4, dropout=0, target="all", train_token_ids=[12, 13, 14, 15])


def train_two_steps(model):
    opt = torch.optim.AdamW(list(trainable_parameters(model)), lr=1e-3)
    ids = torch.randint(0, 16, (1, 6, 4))
    ids[:, :, 0] = torch.tensor([16, 3, 12, 13, 5, 6])
    ids[:, :4, 1:] = 16
    ids[:, -1, 1:] = 16
    batch = {"input_ids": ids, "prompt_len": torch.tensor([4]),
             "attention_mask": torch.ones(1, 6, dtype=torch.bool), "speaker_emb": torch.ones(1, 8)}
    model.train()
    for _ in range(2):
        opt.zero_grad()
        loss, _ = compute_loss(model, batch)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    model.eval()


@pytest.mark.parametrize("trained", [False, True])
def test_adapter_export_parity(tmp_path, trained):
    base = tiny()
    original = copy.deepcopy(base.state_dict())
    peft = adapt(base)
    if trained:
        train_two_steps(base)
        assert token_rows(base).delta.abs().sum() > 0
    save_adapter(peft, tmp_path / "adapter")
    merged = merge_lora_into(load_adapter(tiny(), tmp_path / "adapter")).eval()
    if not trained:
        assert all(torch.equal(v, original[k]) for k, v in merged.state_dict().items())
    else:
        assert not torch.equal(merged.text_embeddings.weight[12:16], original["text_embeddings.weight"][12:16])
        untouched = [i for i in range(48) if i not in range(12, 16)]
        assert torch.equal(merged.text_embeddings.weight[untouched], original["text_embeddings.weight"][untouched])
    dest = tmp_path / "onnx_update"
    export_fp32(merged, tokenizer(tmp_path / "tokenizer.json"), dest)
    report = validate_bundle(merged, dest)
    assert report["passed"]
    with np.load(dest / "vieneu_v3_heads.npz") as heads:
        np.testing.assert_array_equal(heads["text_emb"], merged.text_embeddings.weight.detach().numpy())
    # Instantiate the existing runtime, using a minimal codec fixture only.
    import onnx
    from onnx import TensorProto, helper
    codec = tmp_path / "codec"
    codec.mkdir()
    graph = helper.make_graph([helper.make_node("Identity", ["audio_codes"], ["audio"])], "codec",
                              [helper.make_tensor_value_info("audio_codes", TensorProto.INT32, [1, None, 3])],
                              [helper.make_tensor_value_info("audio", TensorProto.INT32, [1, None, 3])])
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.save(proto, codec / "moss_audio_tokenizer_decode_full.onnx")
    from unittest.mock import patch

    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    with patch.object(OnnxV3LiteEngine, "_load_denoiser", return_value=None):
        engine = OnnxV3LiteEngine(checkpoint_path=str(tmp_path), onnx_dir=str(dest),
                                  codec_dir=str(codec), threads=2)
    out = engine.sess_pre.run(None, {"inputs_embeds": np.ones((1, 5, 24), np.float32)})
    assert out[0].shape == (1, 5, 24)
    quant = tmp_path / "onnx_int8"
    quantize_bundle(dest, quant)
    graph = onnx.load(str(quant / "vieneu_prefill.onnx"))
    assert any(t.data_type == TensorProto.INT8 for t in graph.graph.initializer)
    assert any(n.op_type == "DequantizeLinear" for n in graph.graph.node)
    assert validate_bundle(merged, quant, quantized=True)["passed"]


def test_export_rejects_untied_head(tmp_path):
    from tools.emotion.export_onnx import export_heads
    model = tiny()
    model.text_lm_head.weight = torch.nn.Parameter(model.text_lm_head.weight.clone())
    with pytest.raises(ValueError, match="tied text"):
        export_heads(model, tmp_path)


def test_rope_theta_is_taken_from_checkpoint_not_transformers_default():
    model = tiny()  # cfg default 1e6 differs from Qwen3 4.x default 1e4
    expected = 1.0 / (model.config.rope_theta ** (torch.arange(0, 8, 2).float() / 8))
    torch.testing.assert_close(model.semantic_backbone.rotary_emb.inv_freq, expected)
