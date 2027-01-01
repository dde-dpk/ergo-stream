"""MXFP4 experts: the decoder vs vLLM's reference, and the engine on an MXFP4 checkpoint vs transformers.

transformers can't load Ergo's MXFP4 checkpoint (its model card points it at the BF16 one), so the reference
model here runs transformers' Ergo on the experts decoded by vLLM's reference decoder. The engine reads the
packed MXFP4 bytes and decodes them itself.
"""

from __future__ import annotations

import json
import re

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import DynamicCache, ErgoForCausalLM

from _mxfp_reference import downcast_to_mxfp_torch, upcast_from_mxfp_torch
from ergo_stream import ErgoStreamingEngine, mxfp4, repack
from ergo_stream.tiny import save_tiny

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
PROMPT = [5, 17, 256, 999, 3, 42, 42, 7, 100, 612, 88, 9, 23, 480, 71, 2, 300, 301, 302, 11, 64, 820, 19]


# ---- decoder ------------------------------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_decoder_matches_reference_on_every_code(device, dtype):
    g = torch.Generator().manual_seed(0)
    rows, K = 64, 512
    blocks = torch.arange(256, dtype=torch.uint8).repeat(rows * (K // 2) // 256).view(rows, K // 2)
    blocks = blocks[torch.randperm(rows, generator=g)]
    scales = torch.randint(100, 150, (rows, K // 32), generator=g, dtype=torch.uint8)
    scales[0, :4] = torch.tensor([0, 1, 127, 254], dtype=torch.uint8)  # edge exponents
    blocks, scales = blocks.to(device), scales.to(device)
    want = upcast_from_mxfp_torch(blocks, scales, dtype, axis=-1)
    got = mxfp4.dequantize(blocks, scales, dtype)
    assert got.shape == want.shape == (rows, K)
    assert torch.equal(got, want)


def test_decoder_is_exact_for_representable_values():
    lut = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    vals = torch.cat([lut, -lut]).repeat(4)  # 64 values = 2 blocks, each with max |v| = 6
    x = torch.stack([vals * 2.0**k for k in (-3, 0, 5)])  # per-row power-of-two scales
    blocks, scales = downcast_to_mxfp_torch(x, torch.uint8, axis=-1)
    assert torch.equal(mxfp4.dequantize(blocks, scales, torch.float32), x)


# ---- engine on an MXFP4 checkpoint -------------------------------------------------------------
def _make_mxfp4_checkpoint(root, dtype):
    """Tiny Ergo in the real MXFP4 layout, plus a transformers model holding the reference-decoded experts."""
    float_dir, q_dir = root / "float", root / "mxfp4"
    save_tiny(str(float_dir), dtype=dtype)
    tensors = load_file(float_dir / "model.safetensors")
    decoded = {}
    for name in list(tensors):
        m = re.fullmatch(r"layers\.(\d+)\.feed_forward\.(up|down)_proj", name)
        if not m:
            continue
        w = tensors.pop(name)  # stored [E, in, out]; the MXFP4 checkpoint stores [E, out, in], blocked along in
        blocks, scales = downcast_to_mxfp_torch(w.transpose(1, 2).contiguous(), torch.uint8, axis=-1)
        tensors[name], tensors[name + "_scale"] = blocks.contiguous(), scales.contiguous()
        decoded[(int(m[1]), m[2])] = upcast_from_mxfp_torch(blocks, scales, dtype, axis=-1).transpose(1, 2).contiguous()
    q_dir.mkdir()
    save_file(tensors, q_dir / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((float_dir / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
    (q_dir / "config.json").write_text(json.dumps(cfg))

    ref = ErgoForCausalLM.from_pretrained(
        float_dir, dtype=dtype, attn_implementation="eager", experts_implementation="eager"
    )
    with torch.no_grad():
        for (li, which), w in decoded.items():
            getattr(ref.model.layers[li].mlp.experts, f"{which}_proj").data = w
    return q_dir, ref.to(DEVICE).eval()


@pytest.fixture(scope="module", params=[torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def mxfp4_model(request, tmp_path_factory):
    if request.param == torch.bfloat16 and DEVICE != "cuda":
        pytest.skip("bf16 path targets the GPU")
    root = tmp_path_factory.mktemp(f"mxfp4_{request.param}".replace("torch.", ""))
    q_dir, ref = _make_mxfp4_checkpoint(root, request.param)
    packed = repack(q_dir, root / "packed", log=lambda *_: None)
    return request.param, ref, packed


def test_packed_layout(mxfp4_model):
    _, ref, packed = mxfp4_model
    m = json.loads((packed / "manifest.json").read_text())
    H, I = ref.config.hidden_size, ref.config.moe_intermediate_size
    assert m["expert_format"] == "mxfp4"
    assert [p["name"] for p in m["expert_parts"]] == ["up_blocks", "up_scales", "down_blocks", "down_scales"]
    assert m["expert_nbytes"] == H * I // 2 * 2 + H * I // 32 * 2  # about 1/4 of bf16


def test_prefill_matches_reference(mxfp4_model):
    dtype, ref, packed = mxfp4_model
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    got = eng.forward(torch.tensor(PROMPT), all_logits=True)
    with torch.inference_mode():
        want = ref(torch.tensor([PROMPT], device=DEVICE), use_cache=False).logits[0].float()
    if dtype == torch.bfloat16:
        assert torch.equal(got, want)
    else:
        assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()


def test_decode_matches_reference_with_cache(mxfp4_model):
    _, ref, packed = mxfp4_model
    eng = ErgoStreamingEngine(str(packed), DEVICE, dense_cache_gb=0, expert_cache_gb=0)
    got = [eng.forward(torch.tensor(PROMPT[:8]), all_logits=True)]
    for t in PROMPT[8:]:
        got.append(eng.forward(torch.tensor([t]), all_logits=True))
    with torch.inference_mode():
        cache = DynamicCache(config=ref.config)
        want = [ref(torch.tensor([PROMPT[:8]], device=DEVICE), cache=cache, use_cache=True).logits[0]]
        for t in PROMPT[8:]:
            want.append(ref(torch.tensor([[t]], device=DEVICE), cache=cache, use_cache=True).logits[0])
    got, want = torch.cat(got), torch.cat(want).float()
    rel = ((got - want).abs().max() / want.abs().max()).item()
    assert rel < 1e-3, f"relative max diff {rel:.3e}"
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    assert eng.store.stats["expert_hits"] == 0  # everything streamed from disk


def test_cache_holds_packed_records(mxfp4_model):
    _, _, packed = mxfp4_model
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    eng.forward(torch.tensor(PROMPT))
    s = eng.store
    assert s.expert_cache.used == len(s.expert_cache) * s.expert_nbytes
    assert s.stats["expert_read_bytes"] == s.stats["expert_misses"] * s.expert_nbytes


def test_quant_config_without_scales_is_rejected(tmp_path):
    save_tiny(str(tmp_path / "m"))
    cfg = json.loads((tmp_path / "m" / "config.json").read_text())
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
    (tmp_path / "m" / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(NotImplementedError):
        repack(tmp_path / "m", tmp_path / "p", log=lambda *_: None)
