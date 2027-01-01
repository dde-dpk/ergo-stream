"""Weight store for a repacked Ergo checkpoint.

* Reads come from one or more *sources*: copies of the packed directory on different storage (instance-store
  NVMe, EFS, EBS). A source may hold only some files (e.g. a partially staged NVMe copy). Each read is split
  into segments that per-source worker threads pull from a shared queue, so faster sources take more of the
  work and the bandwidths add up.
* GPU caches use frequency-based admission instead of LRU. Layers are visited cyclically, so an LRU smaller
  than the working set evicts every entry just before it is needed again (0% hits). Here a full cache only
  replaces an entry with one that has been used more often, so a fixed subset of dense layers stays pinned
  and the experts the router picks most often stay resident.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import mxfp4
from .repack import FORMAT_VERSION, NAME_DTYPES

GB = 1 << 30
SEGMENT_BYTES = 4 << 20  # small enough that the slowest source's last segment doesn't stall a read

_ST_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool,
}  # fmt: skip


class FrequencyCache:
    """Byte-budgeted cache. When full, a new entry evicts only entries used strictly less often than itself.

    Use counts are kept for every key looked up (cached or not), so under cyclic access with equal counts the
    first entries admitted stay put rather than thrashing.
    """

    def __init__(self, budget_bytes: int):
        self.budget = int(budget_bytes)
        self.used = 0
        self._d: dict = {}
        self.counts: collections.Counter = collections.Counter()

    def get(self, key):
        self.counts[key] += 1
        item = self._d.get(key)
        return None if item is None else item[0]

    def __contains__(self, key):
        return key in self._d

    def put(self, key, value, nbytes: int) -> bool:
        if key in self._d:
            self.used -= self._d.pop(key)[1]
        if nbytes > self.budget:
            return False
        c = self.counts[key]
        victims, freed = [], 0
        if self.used + nbytes > self.budget:
            for k in sorted(self._d, key=lambda k: self.counts[k]):
                if self.counts[k] >= c or self.used - freed + nbytes <= self.budget:
                    break
                victims.append(k)
                freed += self._d[k][1]
            if self.used - freed + nbytes > self.budget:
                return False
        for k in victims:
            del self._d[k]
        self.used -= freed
        self._d[key] = (value, nbytes)
        self.used += nbytes
        return True

    def __len__(self):
        return len(self._d)


def _nbytes(tensors: dict) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


def parse_sources(specs) -> list[tuple[Path, int]]:
    """'PATH' or 'PATH:THREADS' (or (path, threads) tuples) -> [(Path, threads)]."""
    out = []
    for s in specs or []:
        if isinstance(s, (tuple, list)):
            out.append((Path(s[0]), int(s[1])))
            continue
        path, _, n = str(s).rpartition(":")
        out.append((Path(path), int(n)) if path and n.isdigit() else (Path(s), 8))
    return out


class _Source:
    def __init__(self, idx: int, path: Path, threads: int, prefix: str):
        self.idx, self.path, self.threads = idx, path, threads
        self.expert_pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix=f"{prefix}-x{idx}")
        self.dense_pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix=f"{prefix}-d{idx}")
        self._fds: dict[str, int] = {}
        self._lock = threading.Lock()

    def fd(self, rel: str) -> int:
        with self._lock:
            fd = self._fds.get(rel)
            if fd is None:
                fd = self._fds[rel] = os.open(self.path / rel, os.O_RDONLY)
            return fd

    def close(self):
        self.expert_pool.shutdown(wait=False)
        self.dense_pool.shutdown(wait=False)
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()


def _pread_full(fd: int, view: memoryview, offset: int) -> None:
    done, n = 0, len(view)
    while done < n:
        got = os.preadv(fd, [view[done:]], offset + done)
        if got <= 0:
            raise IOError(f"short read at offset {offset + done}")
        done += got


class PackedStore:
    def __init__(
        self,
        path: str | os.PathLike,
        device: str | torch.device = "cuda",
        dense_cache_gb: float = 8.0,
        expert_cache_gb: float = 8.0,
        io_threads: int = 16,
        pinned_buffers: int = 16,
        sources=None,
        prefetch_depth: int = 2,
    ):
        """`path` is the primary packed directory (read with `io_threads` threads). `sources` adds more copies,
        as 'PATH[:THREADS]' strings; list the fastest first, since small files (embeddings, resident weights)
        come from the first source that has them."""
        self.path = Path(path)
        self.device = torch.device(device)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        m = self.manifest
        if m.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{self.path} was packed with format {m.get('format_version')}; re-run repack")
        self.L = m["num_layers"]
        self.H, self.I, self.E = m["hidden_size"], m["moe_intermediate_size"], m["num_experts"]
        self.expert_format = m["expert_format"]
        self.compute_dtype = NAME_DTYPES[m["branch_dtype"]]
        self.expert_nbytes = m["expert_nbytes"]
        self._parts = [(p["name"], NAME_DTYPES[p["dtype"]], tuple(p["shape"]), p["offset"]) for p in m["expert_parts"]]

        specs = parse_sources(sources)
        if all(p.resolve() != self.path.resolve() for p, _ in specs):
            specs.append((self.path, io_threads))
        self.sources = [_Source(i, p, t, "ergo-io") for i, (p, t) in enumerate(specs)]
        self._check_sources()
        self._have: dict[str, list[_Source]] = {}

        self.dense_cache = FrequencyCache(dense_cache_gb * GB)
        self.expert_cache = FrequencyCache(expert_cache_gb * GB)
        self.stats = collections.Counter()
        self._stats_lock = threading.Lock()
        self._prefetch = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ergo-prefetch")
        self.prefetch_depth = prefetch_depth
        self._pending: dict[int, Future] = {}
        self._lock = threading.Lock()

        pin = self.device.type == "cuda"
        self._pinned = [torch.empty(self.expert_nbytes, dtype=torch.uint8, pin_memory=pin) for _ in range(pinned_buffers)]

        self._embed = np.load(self._first_with("embed.npy") / "embed.npy", mmap_mode="r")
        res = self._load_safetensors("resident.safetensors")
        self.resident = {k: v.to(self.device) for k, v in res.items()}

    # ---- sources ----------------------------------------------------------------------------
    def _check_sources(self):
        for s in self.sources:
            mf = s.path / "manifest.json"
            if mf.exists():
                other = json.loads(mf.read_text())
                for k in ("format_version", "expert_nbytes", "expert_format", "num_layers", "hidden_size"):
                    if other.get(k) != self.manifest.get(k):
                        raise ValueError(f"source {s.path} differs from {self.path} in {k}")

    def _sources_for(self, rel: str) -> list[_Source]:
        have = self._have.get(rel)
        if have is None:
            have = [s for s in self.sources if (s.path / rel).exists()]
            if not have:
                raise FileNotFoundError(f"{rel} is in none of the sources {[str(s.path) for s in self.sources]}")
            sizes = {(s.path / rel).stat().st_size for s in have}
            if len(sizes) != 1:
                raise ValueError(f"{rel} has different sizes across sources: {sizes}")
            self._have[rel] = have
        return have

    def _first_with(self, rel: str) -> Path:
        return self._sources_for(rel)[0].path

    def _parallel_read(self, rel: str, segments: list[tuple[int, memoryview]], kind: str) -> None:
        """Fill each (file offset, destination) segment, spreading segments over every source with `rel`."""
        q: queue.SimpleQueue = queue.SimpleQueue()
        for seg in segments:
            q.put(seg)
        have = self._sources_for(rel)

        def worker(src: _Source) -> int:
            fd, moved = src.fd(rel), 0
            while True:
                try:
                    off, view = q.get_nowait()
                except queue.Empty:
                    return moved
                _pread_full(fd, view, off)
                moved += len(view)

        futs = []
        for src in have:
            pool = src.expert_pool if kind == "expert" else src.dense_pool
            n = min(src.threads, len(segments))
            futs += [(src, pool.submit(worker, src)) for _ in range(n)]
        per_src = collections.Counter()
        for src, f in futs:
            per_src[src.idx] += f.result()
        with self._stats_lock:
            for idx, b in per_src.items():
                self.stats[f"src{idx}_{kind}_bytes"] += b

    # ---- safetensors via parallel reads -------------------------------------------------------
    def _load_safetensors(self, rel: str) -> dict[str, torch.Tensor]:
        fd = self._sources_for(rel)[0].fd(rel)
        (hlen,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        header = json.loads(os.pread(fd, hlen, 8))
        header.pop("__metadata__", None)
        base = 8 + hlen
        total = max((v["data_offsets"][1] for v in header.values()), default=0)
        buf = torch.empty(total, dtype=torch.uint8)
        view = memoryview(buf.numpy())
        segs = [(base + o, view[o : min(o + SEGMENT_BYTES, total)]) for o in range(0, total, SEGMENT_BYTES)]
        self._parallel_read(rel, segs, "dense")
        out = {}
        for name, info in header.items():
            a, b = info["data_offsets"]
            out[name] = buf[a:b].view(_ST_DTYPES[info["dtype"]]).view(info["shape"])
        return out

    # ---- embeddings -------------------------------------------------------------------------
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        rows = np.ascontiguousarray(self._embed[ids.cpu().numpy()])
        return torch.from_numpy(rows).to(self.device)

    # ---- dense (non-expert) layer weights --------------------------------------------------
    def _load_dense_cpu(self, layer: int) -> dict:
        t0 = time.perf_counter()
        tensors = self._load_safetensors(f"layer_{layer:03d}.safetensors")
        with self._stats_lock:
            self.stats["dense_read_bytes"] += _nbytes(tensors)
            self.stats["dense_read_s"] += time.perf_counter() - t0
        return tensors

    def prefetch_dense(self, layer: int) -> None:
        """Start reading the next `prefetch_depth` layers from `layer` on that are not cached on the GPU."""
        with self._lock:
            scheduled = 0
            for li in range(max(layer, 0), self.L):
                if scheduled >= self.prefetch_depth:
                    break
                if ("dense", li) in self.dense_cache:
                    continue
                if li not in self._pending:
                    self._pending[li] = self._prefetch.submit(self._load_dense_cpu, li)
                scheduled += 1

    def get_dense(self, layer: int) -> dict:
        key = ("dense", layer)
        cached = self.dense_cache.get(key)
        if cached is not None:
            self.stats["dense_hits"] += 1
            return cached
        self.stats["dense_misses"] += 1
        with self._lock:
            fut = self._pending.pop(layer, None)
        t0 = time.perf_counter()
        cpu = fut.result() if fut is not None else self._load_dense_cpu(layer)
        self.stats["dense_wait_s"] += time.perf_counter() - t0
        weights = {k: v.to(self.device) for k, v in cpu.items()}
        self.dense_cache.put(key, weights, _nbytes(weights))
        return weights

    # ---- routed experts -----------------------------------------------------------------------
    def _split(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for name, dt, shape, off in self._parts:
            n = torch.Size(shape).numel() * torch.empty(0, dtype=dt).element_size()
            out[name] = raw[off : off + n].view(dt).view(shape)
        return out

    def decode(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """A cached expert record -> (up [H, I], down [I, H]) in the compute dtype, contiguous."""
        p = self._split(raw)
        if self.expert_format == "dense":
            return p["up"].to(self.compute_dtype), p["down"].to(self.compute_dtype)
        t0 = time.perf_counter()
        # Stored [out, in]; the math (like transformers' experts) uses [in, out].
        up = mxfp4.dequantize(p["up_blocks"], p["up_scales"], self.compute_dtype).T.contiguous()
        down = mxfp4.dequantize(p["down_blocks"], p["down_scales"], self.compute_dtype).T.contiguous()
        self.stats["dequant_s"] += time.perf_counter() - t0
        return up, down

    def get_experts(self, layer: int, experts: list[int]) -> dict[int, torch.Tensor]:
        """Raw expert records on the device (cached as stored). Pass each to decode() right before use."""
        out, misses = {}, []
        for e in experts:
            cached = self.expert_cache.get((layer, e))
            if cached is None:
                misses.append(e)
            else:
                out[e] = cached
        self.stats["expert_hits"] += len(experts) - len(misses)
        self.stats["expert_misses"] += len(misses)
        if not misses:
            return out

        rel = f"layer_{layer:03d}.experts"
        nb = len(self._pinned)
        for start in range(0, len(misses), nb):
            chunk = misses[start : start + nb]
            t0 = time.perf_counter()
            segs = []
            for i, e in enumerate(chunk):
                view, base = memoryview(self._pinned[i].numpy()), e * self.expert_nbytes
                segs += [(base + o, view[o : o + SEGMENT_BYTES]) for o in range(0, self.expert_nbytes, SEGMENT_BYTES)]
            self._parallel_read(rel, segs, "expert")
            self.stats["expert_read_s"] += time.perf_counter() - t0
            self.stats["expert_read_bytes"] += len(chunk) * self.expert_nbytes
            for i, e in enumerate(chunk):
                raw = self._pinned[i]
                raw = raw.to(self.device, non_blocking=True) if self.device.type == "cuda" else raw.clone()
                out[e] = raw
                self.expert_cache.put((layer, e), raw, self.expert_nbytes)
            if self.device.type == "cuda":
                # The pinned buffers are reused by the next chunk, so the copies must finish first.
                torch.cuda.current_stream(self.device).synchronize()
        return out

    def close(self):
        self._prefetch.shutdown(wait=False)
        for s in self.sources:
            s.close()
