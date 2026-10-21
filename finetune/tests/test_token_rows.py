"""Real CPU autograd/PEFT tests on a tiny synthetic model, never production training."""
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import PretrainedConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vieneu_lora.lora import attach_lora, export_merged, load_adapter, merge_lora_into, save_adapter, trainable_parameters
from vieneu_lora.token_rows import attach_token_rows, token_rows


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.text_embeddings = torch.nn.Embedding(24, 8)
        self.semantic_backbone = torch.nn.Module()
        self.semantic_backbone.embed_tokens = self.text_embeddings
        self.semantic_backbone.proj = torch.nn.Linear(8, 8, bias=False)
        self.text_lm_head = torch.nn.Linear(8, 24, bias=False)
        self.text_lm_head.weight = self.text_embeddings.weight

    def forward(self, ids):
        return self.text_lm_head(self.semantic_backbone.proj(self.text_embeddings(ids)))

    def get_input_embeddings(self):
        return self.text_embeddings

    def get_output_embeddings(self):
        return self.text_lm_head


def fresh():
    torch.manual_seed(37)
    model = Tiny()
    model.requires_grad_(False)
    return model


def adapted(model, ids=(12, 13, 14, 15)):
    return attach_lora(model, target=r"semantic_backbone\.proj", r=2, alpha=4, dropout=0,
                       train_token_ids=ids)


def test_adamw_changes_only_selected_rows_and_keeps_tied_head():
    model = fresh()
    original = model.text_embeddings.weight.detach().clone()
    adapted(model)
    opt = torch.optim.AdamW(list(trainable_parameters(model)), lr=0.1, weight_decay=0.5)
    ids = torch.tensor([[12, 13, 14, 15, 2]])
    for _ in range(3):
        opt.zero_grad()
        model(ids).square().mean().backward()
        assert token_rows(model).delta.grad.abs().sum() > 0
        opt.step()
    after = model.text_embeddings.weight.detach()
    unselected = [i for i in range(24) if i not in (12, 13, 14, 15)]
    assert torch.equal(after[unselected], original[unselected])
    assert not torch.equal(after[12:16], original[12:16])
    assert torch.equal(after, model.text_lm_head.weight)
    assert torch.equal(model.text_embeddings.parametrizations.weight.original, original)
    assert model.semantic_backbone.embed_tokens is model.text_embeddings


def test_save_load_merge_round_trip_no_double_delta(tmp_path):
    model = fresh()
    base = model.text_embeddings.weight.detach().clone()
    peft_model = adapted(model)
    with torch.no_grad():
        token_rows(model).delta.fill_(0.125)
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.02)
    model.eval()
    ids = torch.tensor([[1, 12, 13, 14, 15]])
    expected = model(ids).detach()
    save_adapter(peft_model, tmp_path)
    assert (tmp_path / "token_rows.safetensors").is_file()
    restored = fresh()
    loaded = load_adapter(restored, tmp_path)
    assert torch.allclose(restored(ids), expected, atol=1e-6)
    merged = merge_lora_into(loaded)
    assert token_rows(merged) is None
    assert torch.equal(merged.text_embeddings.weight[12:16], base[12:16] + 0.125)
    assert merged.text_lm_head.weight is merged.text_embeddings.weight
    assert torch.allclose(merged(ids), expected, atol=1e-6)
    from safetensors.torch import load_file
    export_merged(merged, None, str(tmp_path), tmp_path / "merged", dtype=torch.float32)
    saved = load_file(str(tmp_path / "merged/update/model.safetensors"))
    assert torch.equal(saved["text_embeddings.weight"], merged.text_embeddings.weight)
    assert not any("parametrizations" in k or "lora_" in k for k in saved)


def test_legacy_adapter_without_token_rows_still_loads_and_merges(tmp_path):
    model = fresh()
    peft_model = adapted(model, ids=())
    save_adapter(peft_model, tmp_path)
    assert not (tmp_path / "token_rows.json").exists()
    restored = fresh()
    merged = merge_lora_into(load_adapter(restored, tmp_path))
    assert token_rows(merged) is None
    assert torch.equal(merged.text_embeddings.weight, model.text_embeddings.weight)


@pytest.mark.parametrize("ids", [[], [12, 12], [-1], [24], [1.5]])
def test_bad_token_ids_rejected(ids):
    with pytest.raises(ValueError, match="distinct valid"):
        attach_token_rows(fresh(), ids)


def test_unfrozen_or_untied_embeddings_rejected():
    model = fresh()
    model.text_embeddings.weight.requires_grad_(True)
    with pytest.raises(ValueError, match="unfrozen"):
        attach_token_rows(model, [12])
    model = fresh()
    model.text_lm_head.weight = torch.nn.Parameter(model.text_lm_head.weight.clone(), requires_grad=False)
    with pytest.raises(ValueError, match="shared"):
        attach_token_rows(model, [12])


def test_incompatible_delta_checkpoint_rejected(tmp_path):
    save_adapter(adapted(fresh()), tmp_path)
    cfg = json.loads((tmp_path / "token_rows.json").read_text())
    cfg["embedding_shape"] = [999, 8]
    (tmp_path / "token_rows.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="incompatible"):
        load_adapter(fresh(), tmp_path)
