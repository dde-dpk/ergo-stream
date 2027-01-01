"""Build a tiny, randomly initialized Ergo model with the real architecture, for parity testing."""

from __future__ import annotations

import argparse
import tempfile

import torch
from transformers import ErgoConfig, ErgoForCausalLM


def tiny_config(**overrides) -> ErgoConfig:
    kw = dict(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        first_dense_intermediate_size=512,
        num_dense_blocks=1,
        moe_intermediate_size=128,
        shared_intermediate_size=256,
        num_experts=16,
        num_experts_per_tok=8,
        sliding_window=4,
        global_attention_every_n_layers=3,
        max_position_embeddings=4096,
    )
    kw.update(overrides)
    return ErgoConfig(**kw)


def build_tiny(seed: int = 0, **overrides) -> ErgoForCausalLM:
    """Random weights, with the parameters that default to 0/1 perturbed so every code path matters."""
    torch.manual_seed(seed)
    cfg = tiny_config(**overrides)
    cfg._attn_implementation = "eager"
    model = ErgoForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") or "layernorm" in name or "post_expert_norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "residual_gate" in name:
                p.copy_(torch.randn_like(p))
            elif "experts.up_proj" in name or "experts.down_proj" in name:
                p.normal_(0.0, 0.1)
        for name, b in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                b.copy_(0.1 * torch.randn_like(b))
    return model


def save_tiny(out: str, seed: int = 0, dtype: torch.dtype = torch.float32, **overrides) -> str:
    """Save a tiny model. For bf16, round-trip through from_pretrained so the fp32-strict modules stay fp32."""
    model = build_tiny(seed, **overrides)
    if dtype == torch.float32:
        model.save_pretrained(out)
        return out
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        ErgoForCausalLM.from_pretrained(tmp, dtype=dtype).save_pretrained(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    save_tiny(a.out, a.seed, getattr(torch, a.dtype))
    print(f"saved tiny Ergo to {a.out}")


if __name__ == "__main__":
    main()
