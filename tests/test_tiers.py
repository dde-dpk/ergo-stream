"""Storage tiers: multiple (partial) sources, parallel reads, and frequency-admission caches."""

from __future__ import annotations

import json
import shutil

import pytest
import torch

from ergo_stream import ErgoStreamingEngine
from ergo_stream.store import GB, FrequencyCache, parse_sources
from test_parity import DEVICE, PROMPT, _close, _ref_logits, _setup


@pytest.fixture(scope="module")
def fp32(tmp_path_factory):
    return _setup(tmp_path_factory, "tiers")


def _partial_copy(packed, dst, expert_layers, dense_layers):
    """A staged copy like the NVMe tier: all small files plus only some layer files."""
    dst.mkdir()
    for f in packed.iterdir():
        if not f.name.startswith("layer_"):
            shutil.copy(f, dst / f.name)
    for li in expert_layers:
        shutil.copy(packed / f"layer_{li:03d}.experts", dst)
    for li in dense_layers:
        shutil.copy(packed / f"layer_{li:03d}.safetensors", dst)
    return dst


def test_cyclic_access_does_not_thrash():
    """LRU with 3 slots over a cycle of 5 keys never hits; frequency admission keeps 3 keys resident."""
    c = FrequencyCache(3)
    hits = 0
    for _ in range(10):
        for k in range(5):
            if c.get(k) is not None:
                hits += 1
            else:
                c.put(k, k, 1)
    assert hits == 3 * 9
    assert sorted(c._d) == [0, 1, 2]


def test_frequent_key_displaces_rare_one():
    c = FrequencyCache(2)
    for k in ("a", "b"):
        c.get(k)
        c.put(k, k, 1)
    for _ in range(3):
        assert c.get("hot") is None
    assert c.put("hot", "hot", 1)
    assert "hot" in c and len(c) == 2 and c.used == 2
    c.get("cold")
    assert not c.put("cold", "cold", 1), "a once-used key must not evict anything used as often"


def test_parse_sources():
    assert [(str(p), t) for p, t in parse_sources(["/a/b:4", "/c", ("/d", 2)])] == [("/a/b", 4), ("/c", 8), ("/d", 2)]


def test_partial_source_plus_primary_matches_reference(fp32, tmp_path):
    ref, packed = fp32
    fast = _partial_copy(packed, tmp_path / "nvme", expert_layers=[1, 3, 5], dense_layers=[2])
    eng = ErgoStreamingEngine(
        str(packed), DEVICE, dense_cache_gb=0, expert_cache_gb=0, io_threads=3, sources=[f"{fast}:2"]
    )
    assert [s.path for s in eng.store.sources] == [fast, packed]
    got = [eng.forward(torch.tensor(PROMPT[:5]), all_logits=True)]
    for t in PROMPT[5:9]:
        got.append(eng.forward(torch.tensor([t]), all_logits=True))
    _close(torch.cat(got), _ref_logits(ref, PROMPT[:9]), atol=1e-4)
    s = eng.store.stats
    # Both sources served expert reads, and only the primary could serve layers 2 and 4.
    assert s["src0_expert_bytes"] > 0 and s["src1_expert_bytes"] > 0
    assert s["src0_expert_bytes"] + s["src1_expert_bytes"] == s["expert_read_bytes"]
    assert eng.store._sources_for("layer_002.experts") == [eng.store.sources[1]]


def test_mismatched_source_is_rejected(fp32, tmp_path):
    _, packed = fp32
    bad = _partial_copy(packed, tmp_path / "bad", expert_layers=[], dense_layers=[])
    m = json.loads((bad / "manifest.json").read_text())
    m["expert_nbytes"] += 1
    (bad / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="expert_nbytes"):
        ErgoStreamingEngine(str(packed), DEVICE, sources=[str(bad)])


def test_file_missing_everywhere(fp32, tmp_path):
    _, packed = fp32
    only = _partial_copy(packed, tmp_path / "only", expert_layers=[1], dense_layers=[])
    eng = ErgoStreamingEngine(str(only), DEVICE, dense_cache_gb=0, expert_cache_gb=0)
    with pytest.raises(FileNotFoundError, match="layer_000.safetensors"):
        eng.forward(torch.tensor(PROMPT[:3]))


def test_dense_budget_pins_a_fixed_subset(fp32):
    """A dense budget below the working set keeps the same layers every step instead of thrashing."""
    ref, packed = fp32
    probe = ErgoStreamingEngine(str(packed), DEVICE, dense_cache_gb=1, expert_cache_gb=0)
    probe.forward(torch.tensor(PROMPT[:2]))
    per_layer = probe.store.dense_cache.used / probe.L
    eng = ErgoStreamingEngine(str(packed), DEVICE, dense_cache_gb=2.5 * per_layer / GB, expert_cache_gb=0)
    got = [eng.forward(torch.tensor(PROMPT[:4]), all_logits=True)]
    for t in PROMPT[4:8]:
        got.append(eng.forward(torch.tensor([t]), all_logits=True))
    _close(torch.cat(got), _ref_logits(ref, PROMPT[:8]), atol=1e-4)
    s = eng.store.stats
    pinned = len(eng.store.dense_cache)
    assert pinned >= 1
    steps = 5
    assert s["dense_hits"] == pinned * (steps - 1)
    assert s["dense_misses"] == eng.L * steps - s["dense_hits"]
