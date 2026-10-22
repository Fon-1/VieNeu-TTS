"""Export-only, cache-explicit Turbo forwards (no dependency in serving).

Use the model's actual projection weights, but spell out attention/RMSNorm to
avoid tracing Transformers' version-dependent cache and causal-mask machinery.
The exporter checks these forwards against the original PyTorch model.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def rms(x, layer):
    # Qwen3RMSNorm calls this variance_epsilon; torch.nn.RMSNorm calls it eps.
    eps = layer.variance_epsilon if hasattr(layer, "variance_epsilon") else layer.eps
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * layer.weight


def attention(q, k, v, past_length):
    nq, nk = q.shape[-2], k.shape[-2]
    allowed = torch.arange(nk, device=q.device)[None, :] <= (
        torch.arange(nq, device=q.device)[:, None] + past_length)
    scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    scores = scores.masked_fill(~allowed, torch.finfo(q.dtype).min)
    return scores.softmax(-1) @ v


class BackboneGraph(nn.Module):
    def __init__(self, model, *, prefill=False):
        super().__init__()
        self.backbone = model.semantic_backbone
        self.prefill = prefill
        cfg = model.config
        self.layers = cfg.num_hidden_layers
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        if self.nh % self.nkv or self.hd % 2:
            raise ValueError("Unsupported Qwen head geometry")
        rope = self.backbone.config.rope_parameters
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Only default Qwen RoPE is supported")
        self.register_buffer("inv_freq", self.backbone.rotary_emb.inv_freq.detach().clone())

    def forward(self, inputs_embeds, position_ids=None, *past):
        x = inputs_embeds
        b, s, _ = x.shape
        if self.prefill:
            position_ids = torch.arange(s, device=x.device)[None]
        freq = position_ids.float().unsqueeze(-1) * self.inv_freq
        phase = torch.cat((freq, freq), dim=-1).unsqueeze(1)
        cos, sin = phase.cos(), phase.sin()
        keys, values = [], []
        for i, layer in enumerate(self.backbone.layers):
            a = layer.self_attn
            n = rms(x, layer.input_layernorm)
            q = a.q_proj(n).reshape(b, s, self.nh, self.hd).transpose(1, 2)
            k = a.k_proj(n).reshape(b, s, self.nkv, self.hd).transpose(1, 2)
            v = a.v_proj(n).reshape(b, s, self.nkv, self.hd).transpose(1, 2)
            q, k = rms(q, a.q_norm), rms(k, a.k_norm)
            q = q * cos + torch.cat((-q[..., self.hd // 2:], q[..., :self.hd // 2]), -1) * sin
            k = k * cos + torch.cat((-k[..., self.hd // 2:], k[..., :self.hd // 2]), -1) * sin
            p = 0
            if not self.prefill:
                p = past[i].shape[2]
                k = torch.cat((past[i], k), dim=2)
                v = torch.cat((past[self.layers + i], v), dim=2)
            keys.append(k)
            values.append(v)
            k = k.repeat_interleave(self.nh // self.nkv, dim=1)
            v = v.repeat_interleave(self.nh // self.nkv, dim=1)
            h = attention(q, k, v, p).transpose(1, 2).reshape(b, s, self.nh * self.hd)
            x = x + a.o_proj(h)
            n = rms(x, layer.post_attention_layernorm)
            x = x + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(n)) * layer.mlp.up_proj(n))
        return (rms(x, self.backbone.norm), *keys, *values)


class AcousticGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.acoustic_decoder
        self.layers = len(self.decoder.layers)

    def forward(self, token_emb, position_ids, *past):
        x = token_emb + self.decoder.slot_pos_emb(position_ids)
        b, s, h = x.shape
        p = past[0].shape[2]
        keys, values = [], []
        for i, layer in enumerate(self.decoder.layers):
            a = layer.attn
            qkv = a.qkv(rms(x, layer.norm1)).reshape(b, s, 3, a.num_heads, a.head_dim)
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
            q, k = rms(q, a.q_norm), rms(k, a.k_norm)
            k = torch.cat((past[i], k), dim=2)
            v = torch.cat((past[self.layers + i], v), dim=2)
            keys.append(k)
            values.append(v)
            attn = attention(q, k, v, p).transpose(1, 2).reshape(b, s, h)
            x = x + a.o_proj(attn)
            n = rms(x, layer.norm2)
            x = x + layer.ff_down(F.silu(layer.ff_gate(n)) * layer.ff_up(n))
        return (rms(x, self.decoder.norm), *keys, *values)
