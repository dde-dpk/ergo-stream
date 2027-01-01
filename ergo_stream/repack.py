"""Repack a Hugging Face Ergo checkpoint into the layer-streaming layout.

Output layout (DST/):
    manifest.json             sizes, dtypes, layer types
    config.json               the ErgoConfig
    embed.npy                 input embeddings, float32, read with mmap (row gather on CPU)
    resident.safetensors      final norm + lm_head (kept on the GPU)
    layer_XXX.safetensors     everything in a layer except the routed experts
    layer_XXX.experts         routed experts, one fixed-stride record per expert. manifest["expert_parts"]
                              lists the record's tensors (name, dtype, shape, byte offset):
                                dense:  up [H, I], down [I, H] in the checkpoint's float dtype
                                mxfp4:  up_blocks [I, H/2], up_scales [I, H/32],
                                        down_blocks [H, I/2], down_scales [H, I/32]   (all uint8)

Both float checkpoints (Amazon-FMR/Ergo-bf16, the tiny test model) and the MXFP4 checkpoint
(Amazon-FMR/Ergo) are supported. MXFP4 experts are copied as-is and decoded on the GPU at use.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import ErgoConfig

FORMAT_VERSION = 2
DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16", torch.uint8: "uint8"}
NAME_DTYPES = {v: k for k, v in DTYPE_NAMES.items()}
FLOAT_DTYPE_NAMES = ["bfloat16", "float16", "float32"]


def _part_nbytes(part: dict) -> int:
    n = 1
    for d in part["shape"]:
        n *= d
    return n * torch.empty(0, dtype=NAME_DTYPES[part["dtype"]]).element_size()


# Ergo checkpoints use their training framework's names. These mirror the "ergo" entry of
# transformers' conversion_mapping.py: (pattern, replacement, transpose_2d).
_NATIVE_TO_HF = [
    (r"feed_forward\.gate_kernel", "mlp.gate.linear.weight", True),
    (r"feed_forward\.shared_up_proj", "mlp.shared_experts.up_proj.weight", True),
    (r"feed_forward\.shared_down_proj", "mlp.shared_experts.down_proj.weight", True),
    (r"^tok_embeddings\.", "model.embed_tokens.", False),
    (r"^norm\.", "model.norm.", False),
    (r"^output\.", "lm_head.", False),
    (r"^layers\.", "model.layers.", False),
    (r"\.attention_norm\.", ".input_layernorm.", False),
    (r"\.post_attention_norm\.", ".post_attention_layernorm.", False),
    (r"\.ffn_norm\.", ".pre_feedforward_layernorm.", False),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm.", False),
    (r"\.post_attention_residual\.scale", ".attention_residual_gate.weight", False),
    (r"\.post_ffn_residual\.scale", ".feedforward_residual_gate.weight", False),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj.", False),
    (r"\.attention\.wo\.", ".self_attn.o_proj.", False),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm.", False),
    (r"\.attention\.k_norm\.", ".self_attn.k_norm.", False),
    (r"\.feed_forward\.up\.", ".mlp.up_proj.", False),
    (r"\.feed_forward\.down\.", ".mlp.down_proj.", False),
    (r"\.feed_forward\.router_bias", ".mlp.gate.e_score_correction_bias", False),
    (r"\.feed_forward\.up_proj", ".mlp.experts.up_proj", False),
    (r"\.feed_forward\.down_proj", ".mlp.experts.down_proj", False),
    (r"\.feed_forward\.expert_output_norm\.scale", ".mlp.experts.post_expert_norm.weight", False),
    (r"\.feed_forward\.shared_expert_output_norm\.scale", ".mlp.shared_experts.norm.weight", False),
]


def _to_hf_name(name: str) -> tuple[str, bool]:
    transpose = False
    for pat, repl, tr in _NATIVE_TO_HF:
        new = re.sub(pat, repl, name)
        if new != name:
            transpose |= tr
            name = new
    return name, transpose


class _Checkpoint:
    """Lazy, tensor-by-tensor access to a (possibly sharded) safetensors checkpoint, by transformers names.

    Accepts both the native Ergo layout (what the released checkpoints and save_pretrained use) and
    transformers' module names.
    """

    def __init__(self, src: Path):
        index = src / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            single = src / "model.safetensors"
            with safe_open(single, "pt") as f:
                weight_map = {k: single.name for k in f.keys()}
        self._handles = {fn: safe_open(src / fn, "pt", device="cpu") for fn in set(weight_map.values())}
        self._map: dict[str, tuple[str, str, bool]] = {}
        for native, fn in weight_map.items():
            hf, transpose = _to_hf_name(native)
            self._map[hf] = (native, fn, transpose)

    def names(self):
        return self._map.keys()

    def get(self, name: str) -> torch.Tensor:
        native, fn, transpose = self._map[name]
        t = self._handles[fn].get_tensor(native)
        return t.T.contiguous() if transpose else t

    def slice(self, name: str):
        native, fn, transpose = self._map[name]
        if transpose:
            raise ValueError(f"{name} is stored transposed; use get()")
        return self._handles[fn].get_slice(native)


def _write_tensor(f, t: torch.Tensor) -> int:
    buf = t.contiguous().view(torch.uint8).numpy()
    f.write(buf.tobytes())
    return buf.nbytes


def repack(src: str | os.PathLike, dst: str | os.PathLike, expert_dtype: str | None = None, log=print) -> Path:
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    cfg = ErgoConfig.from_pretrained(src)
    ckpt = _Checkpoint(src)
    names = set(ckpt.names())
    H, I, E, L = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, cfg.num_hidden_layers

    mxfp4 = any(n.endswith("mlp.experts.up_proj_scale") for n in names)
    quant = (getattr(cfg, "quantization_config", None) or {}).get("quant_method")
    if quant not in (None, "mxfp4") or (quant == "mxfp4") != mxfp4:
        raise NotImplementedError(f"unsupported expert format: quant_method={quant!r}, mxfp4 scales found={mxfp4}")
    if mxfp4 and expert_dtype:
        raise ValueError("--expert-dtype does not apply to MXFP4 experts (they are stored packed)")
    if any(n.endswith(("_blocks", "_scales")) for n in names):
        raise NotImplementedError("gpt-oss style *_blocks/*_scales tensors are not an Ergo layout")

    # Input embeddings -> float32 .npy, filled in row chunks so the full table never sits in RAM.
    emb_name = "model.embed_tokens.weight"
    emb_slice = ckpt.slice(emb_name)
    V = emb_slice.get_shape()[0]
    emb = np.lib.format.open_memmap(dst / "embed.npy", mode="w+", dtype=np.float32, shape=(V, H))
    chunk = 16384
    for a in range(0, V, chunk):
        emb[a : a + chunk] = emb_slice[a : a + chunk].float().numpy()
    emb.flush()
    del emb
    log(f"embed: {V} x {H}")

    save_file(
        {"norm.weight": ckpt.get("model.norm.weight").contiguous(), "lm_head.weight": ckpt.get("lm_head.weight").contiguous()},
        dst / "resident.safetensors",
    )

    branch_dtype = None
    parts = None
    for li in range(L):
        prefix = f"model.layers.{li}."
        ex = prefix + "mlp.experts."
        expert_names = {ex + n for n in ("up_proj", "down_proj", "up_proj_scale", "down_proj_scale")}
        dense = {
            k[len(prefix) :]: ckpt.get(k).contiguous() for k in names if k.startswith(prefix) and k not in expert_names
        }
        branch_dtype = branch_dtype or dense["self_attn.o_proj.weight"].dtype
        save_file(dense, dst / f"layer_{li:03d}.safetensors")

        if cfg.mlp_layer_types[li] == "sparse":
            if mxfp4:
                # Stored [E, out, in/2] and [E, out, in/32], blocked along the input dimension.
                srcs = [
                    ("up_blocks", ckpt.slice(ex + "up_proj"), [I, H // 2]),
                    ("up_scales", ckpt.slice(ex + "up_proj_scale"), [I, H // 32]),
                    ("down_blocks", ckpt.slice(ex + "down_proj"), [H, I // 2]),
                    ("down_scales", ckpt.slice(ex + "down_proj_scale"), [H, I // 32]),
                ]
                out_dtype = None
            else:
                srcs = [("up", ckpt.slice(ex + "up_proj"), [H, I]), ("down", ckpt.slice(ex + "down_proj"), [I, H])]
                out_dtype = NAME_DTYPES[expert_dtype] if expert_dtype else None
            for pname, sl, shape in srcs:
                assert list(sl.get_shape()) == [E, *shape], (li, pname, sl.get_shape(), shape)
            layer_parts, offset = [], 0
            with open(dst / f"layer_{li:03d}.experts", "wb") as f:
                for e in range(E):
                    for pname, sl, shape in srcs:
                        t = sl[e : e + 1][0]
                        if out_dtype is not None:
                            t = t.to(out_dtype)
                        n = _write_tensor(f, t)
                        if e == 0:
                            layer_parts.append({"name": pname, "dtype": DTYPE_NAMES[t.dtype], "shape": shape, "offset": offset})
                            offset += n
            if parts is None:
                parts = layer_parts
            assert parts == layer_parts, f"layer {li} expert layout differs from earlier layers"
        log(f"layer {li}: {cfg.layer_types[li]} / {cfg.mlp_layer_types[li]}")

    record = parts[-1]["offset"] + _part_nbytes(parts[-1]) if parts else 0
    manifest = {
        "format_version": FORMAT_VERSION,
        "num_layers": L,
        "hidden_size": H,
        "moe_intermediate_size": I,
        "num_experts": E,
        "vocab_size": V,
        "branch_dtype": DTYPE_NAMES[branch_dtype],
        "expert_format": "mxfp4" if mxfp4 else "dense",
        "expert_parts": parts or [],
        "expert_nbytes": record,
        "layer_types": list(cfg.layer_types),
        "mlp_layer_types": list(cfg.mlp_layer_types),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    cfg.to_json_file(dst / "config.json")
    for tok_file in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "chat_template.jinja",
        "generation_config.json",
    ):
        if (src / tok_file).exists():
            (dst / tok_file).write_bytes((src / tok_file).read_bytes())
    log(f"done -> {dst}")
    return dst


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", help="HF checkpoint directory (config.json + safetensors)")
    p.add_argument("dst", help="output directory")
    p.add_argument("--expert-dtype", choices=FLOAT_DTYPE_NAMES, help="convert float experts to this dtype")
    a = p.parse_args()
    repack(a.src, a.dst, a.expert_dtype)


if __name__ == "__main__":
    main()
