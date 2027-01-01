"""Minimal completion server for the layer-streaming engine.

Binds to 127.0.0.1 by default: reach it through an SSH tunnel (e.g. `plink -L 8100:localhost:8100 ...`).
One request runs at a time; others wait on a lock.
"""

from __future__ import annotations

import argparse
import asyncio
import threading
from dataclasses import asdict

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .engine import ErgoStreamingEngine


class CompletionRequest(BaseModel):
    prompt: str | list[int]
    max_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None


def build_app(engine: ErgoStreamingEngine, tokenizer=None) -> FastAPI:
    app = FastAPI(title="ergo-stream")
    lock = threading.Lock()

    @app.get("/health")
    def health():
        return {"status": "ok", "busy": lock.locked()}

    @app.get("/stats")
    def stats():
        s = engine.store
        return {
            "counters": dict(s.stats),
            "dense_cache_gb": s.dense_cache.used / 1e9,
            "expert_cache_gb": s.expert_cache.used / 1e9,
            "expert_cache_entries": len(s.expert_cache),
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        if isinstance(req.prompt, str):
            if tokenizer is None:
                raise HTTPException(400, "no tokenizer loaded; send prompt as a list of token ids")
            ids = tokenizer.encode(req.prompt)
        else:
            ids = req.prompt
        if not ids:
            raise HTTPException(400, "empty prompt")

        def run():
            with lock:
                return engine.generate(ids, req.max_tokens, req.temperature, req.top_p, seed=req.seed)

        res = await asyncio.to_thread(run)
        text = tokenizer.decode(res.token_ids) if tokenizer is not None else None
        decode_s = sum(s.seconds for s in res.decode)
        return {
            "object": "text_completion",
            "choices": [{"index": 0, "text": text, "token_ids": res.token_ids}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(res.token_ids)},
            "timing": {
                "prefill": asdict(res.prefill) if res.prefill else None,
                "decode_seconds": decode_s,
                "seconds_per_token": decode_s / len(res.decode) if res.decode else None,
            },
        }

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packed_dir")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dense-cache-gb", type=float, default=8.0)
    p.add_argument("--expert-cache-gb", type=float, default=8.0)
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--source", action="append", default=[], metavar="PATH[:THREADS]",
                   help="another copy of the packed dir (may be partial); fastest first; repeatable")
    p.add_argument("--tokenizer", help="tokenizer path or HF id (defaults to packed_dir if it has one)")
    a = p.parse_args()

    engine = ErgoStreamingEngine(
        a.packed_dir, a.device, a.dense_cache_gb, a.expert_cache_gb, a.io_threads, sources=a.source
    )
    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(a.tokenizer or a.packed_dir)
    except Exception as exc:  # noqa: BLE001 - token-id prompts still work without a tokenizer
        print(f"no tokenizer loaded ({exc.__class__.__name__}); prompts must be token id lists")
    uvicorn.run(build_app(engine, tokenizer), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
