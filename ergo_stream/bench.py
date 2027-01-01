"""Run a prompt through the streaming engine and print per-token timing and I/O.

    python -m ergo_stream.bench PACKED_DIR --prompt "Write a haiku about GPUs." --max-new 8
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from .engine import ErgoStreamingEngine


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("packed_dir")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--chat", action="store_true", help="wrap the prompt with the tokenizer's chat template")
    p.add_argument("--max-new", type=int, default=4)
    p.add_argument("--dense-cache-gb", type=float, default=8.0)
    p.add_argument("--expert-cache-gb", type=float, default=4.0)
    p.add_argument("--io-threads", type=int, default=16, help="reader threads for PACKED_DIR")
    p.add_argument("--source", action="append", default=[], metavar="PATH[:THREADS]",
                   help="another copy of the packed dir (may be partial); fastest first; repeatable")
    p.add_argument("--prefetch-depth", type=int, default=2)
    a = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.packed_dir)
    if a.chat:
        ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True)
    else:
        ids = tok.encode(a.prompt)
    print(f"prompt tokens: {len(ids)}", flush=True)

    t0 = time.perf_counter()
    eng = ErgoStreamingEngine(
        a.packed_dir, "cuda", a.dense_cache_gb, a.expert_cache_gb, a.io_threads,
        sources=a.source, prefetch_depth=a.prefetch_depth,
    )
    print(f"sources: {[(str(x.path), x.threads) for x in eng.store.sources]}", flush=True)
    print(f"engine ready in {time.perf_counter() - t0:.1f}s; GPU mem {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    def on_token(t):
        print(f"token {t!r} -> {tok.decode([t])!r}", flush=True)

    res = eng.generate(ids, a.max_new, on_token=on_token)
    print("prefill:", json.dumps(res.prefill.__dict__), flush=True)
    for i, s in enumerate(res.decode):
        print(f"decode {i}:", json.dumps(s.__dict__), flush=True)
    print("text:", repr(tok.decode(res.token_ids)))
    print(f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("counters:", json.dumps(dict(eng.store.stats)))
    print(f"cached: {len(eng.store.dense_cache)} dense layers ({eng.store.dense_cache.used / 1e9:.1f} GB), "
          f"{len(eng.store.expert_cache)} experts ({eng.store.expert_cache.used / 1e9:.1f} GB)")


if __name__ == "__main__":
    main()
