"""Parity tests: the layer-streaming engine vs transformers' ErgoForCausalLM on a tiny random model."""

from __future__ import annotations

import pytest
import torch
from transformers import DynamicCache, ErgoForCausalLM

from ergo_stream import ErgoStreamingEngine, repack
from ergo_stream.tiny import save_tiny

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROMPT = [5, 17, 256, 999, 3, 42, 42, 7, 100, 612, 88, 9, 23, 480, 71, 2, 300, 301, 302, 11, 64, 820, 19]


def _setup(tmp_path_factory, name, dtype=torch.float32, **overrides):
    root = tmp_path_factory.mktemp(name)
    hf_dir, packed = root / "hf", root / "packed"
    save_tiny(str(hf_dir), dtype=dtype, **overrides)
    repack(hf_dir, packed, log=lambda *_: None)
    # Eager attention and the eager per-expert loop are the reference math. transformers' default grouped
    # expert kernel rounds differently in bf16, which on a random tiny model is enough to flip router picks.
    ref = ErgoForCausalLM.from_pretrained(
        hf_dir, dtype=dtype, attn_implementation="eager", experts_implementation="eager"
    ).to(DEVICE).eval()
    return ref, packed


@pytest.fixture(scope="module")
def fp32(tmp_path_factory):
    return _setup(tmp_path_factory, "fp32")


@torch.inference_mode()
def _ref_logits(ref, ids):
    return ref(torch.tensor([ids], device=DEVICE), use_cache=False).logits[0].float()


def _close(a, b, atol, rtol=0.0):
    diff = (a - b).abs().max().item()
    assert torch.allclose(a, b, atol=atol, rtol=rtol), f"max abs diff {diff:.3e}"


def test_prefill_matches_reference(fp32):
    ref, packed = fp32
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    got = eng.forward(torch.tensor(PROMPT), all_logits=True)
    _close(got, _ref_logits(ref, PROMPT), atol=1e-4)


@pytest.mark.parametrize("prefill,step", [(1, 1), (7, 1), (7, 3), (2, 5)])
def test_incremental_decode_matches_full_forward(fp32, prefill, step):
    """Feeding tokens in pieces (KV cache + sliding-window trimming) must equal one full forward."""
    ref, packed = fp32
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    want = _ref_logits(ref, PROMPT)
    got = [eng.forward(torch.tensor(PROMPT[:prefill]), all_logits=True)]
    for a in range(prefill, len(PROMPT), step):
        got.append(eng.forward(torch.tensor(PROMPT[a : a + step]), all_logits=True))
    _close(torch.cat(got), want, atol=1e-4)


def test_no_cache_forces_streaming_and_still_matches(fp32):
    """With zero-byte caches every layer and expert is re-read from disk on every step."""
    ref, packed = fp32
    eng = ErgoStreamingEngine(str(packed), DEVICE, dense_cache_gb=0, expert_cache_gb=0)
    got = [eng.forward(torch.tensor(PROMPT[:5]), all_logits=True)]
    for t in PROMPT[5:]:
        got.append(eng.forward(torch.tensor([t]), all_logits=True))
    _close(torch.cat(got), _ref_logits(ref, PROMPT), atol=1e-4)
    s = eng.store.stats
    assert s["expert_hits"] == 0 and s["expert_misses"] > 0
    assert s["dense_hits"] == 0 and s["dense_misses"] == eng.L * (1 + len(PROMPT) - 5)


def test_expert_cache_hits_on_repeat(fp32):
    _, packed = fp32
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    eng.forward(torch.tensor(PROMPT))
    misses = eng.store.stats["expert_misses"]
    eng.reset()
    eng.forward(torch.tensor(PROMPT))
    assert eng.store.stats["expert_misses"] == misses, "second identical pass should be served from cache"


def test_greedy_generation_matches_hf_generate(fp32):
    ref, packed = fp32
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    prompt = PROMPT[:9]
    with torch.inference_mode():
        out = ref.generate(
            torch.tensor([prompt], device=DEVICE), max_new_tokens=12, do_sample=False, eos_token_id=None, pad_token_id=0
        )
    want = out[0, len(prompt) :].tolist()
    got = eng.generate(prompt, max_new_tokens=12, eos_token_id=[]).token_ids
    assert got == want


def test_global_attention_scale(tmp_path_factory):
    ref, packed = _setup(tmp_path_factory, "gscale", global_attention_scale=2.0)
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    _close(eng.forward(torch.tensor(PROMPT), all_logits=True), _ref_logits(ref, PROMPT), atol=1e-4)


def test_multiple_dense_blocks_and_odd_window(tmp_path_factory):
    ref, packed = _setup(tmp_path_factory, "variant", num_dense_blocks=2, sliding_window=5, global_attention_every_n_layers=2)
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    got = [eng.forward(torch.tensor(PROMPT[:6]), all_logits=True)]
    for t in PROMPT[6:]:
        got.append(eng.forward(torch.tensor([t]), all_logits=True))
    _close(torch.cat(got), _ref_logits(ref, PROMPT), atol=1e-4)


@pytest.mark.skipif(DEVICE != "cuda", reason="bf16 path targets the GPU")
def test_bf16_checkpoint(tmp_path_factory):
    """bf16 branch weights with fp32 residual stream, like the real checkpoint."""
    ref, packed = _setup(tmp_path_factory, "bf16", dtype=torch.bfloat16)
    assert ref.model.layers[1].self_attn.o_proj.weight.dtype == torch.bfloat16
    assert ref.model.embed_tokens.weight.dtype == torch.float32
    # One full forward: same ops, same casts, same kernels -> bit-identical.
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    assert torch.equal(eng.forward(torch.tensor(PROMPT), all_logits=True), _ref_logits(ref, PROMPT))

    # Token-by-token: in bf16 the reference itself drifts from its own full forward (different GEMM
    # shapes round differently, which can flip router picks), so compare against the reference run
    # the same way, with its KV cache.
    eng.reset()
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
