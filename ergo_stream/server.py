"""Completion and chat server for the layer-streaming engine, with a chat page at `/`.

Binds to 127.0.0.1 by default: reach it through an SSH tunnel (e.g. `plink -L 8100:127.0.0.1:8100 ...`).
There is no authentication, so keep it on loopback. One generation runs at a time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import ErgoStreamingEngine


class CompletionRequest(BaseModel):
    prompt: str | list[int]
    max_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(32, ge=1, le=4096)
    temperature: float = Field(0.0, ge=0.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    seed: int | None = None
    thinking: bool = False  # False closes Ergo's thinking block right away, so every token goes to the answer


CHAT_PAGE = Path(__file__).with_name("static") / "chat.html"
# Ergo's chat template opens the assistant turn with <ctrl1> (thinking) and the answer follows <ctrl2>.
THINK_START, THINK_END = "<ctrl1>", "<ctrl2>"


def _as_ids(x) -> list[int]:
    if hasattr(x, "keys"):  # BatchEncoding / dict from newer transformers
        x = x["input_ids"]
    return list(x)


def build_app(engine: ErgoStreamingEngine, tokenizer=None, eos_token_id=None) -> FastAPI:
    app = FastAPI(title="ergo-stream")
    lock = threading.Lock()
    vocab = tokenizer.get_vocab() if tokenizer is not None else {}
    think_start, think_end = vocab.get(THINK_START), vocab.get(THINK_END)

    @app.get("/", response_class=HTMLResponse)
    def chat_page():
        return CHAT_PAGE.read_text(encoding="utf-8")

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

    @app.post("/v1/chat")
    async def chat(req: ChatRequest):
        """Streams newline-delimited JSON events: start, prefill, token (channel thinking|answer), done|error."""
        if tokenizer is None:
            raise HTTPException(400, "no tokenizer loaded")
        msgs = [m.model_dump() for m in req.messages]
        ids = _as_ids(tokenizer.apply_chat_template(msgs, add_generation_prompt=True))
        if not req.thinking and think_start is not None and think_end is not None and ids[-1] == think_start:
            ids.append(think_end)  # the same <ctrl1><ctrl2> the template writes for past assistant turns
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "busy: another generation is running")

        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def emit(ev):
            loop.call_soon_threadsafe(events.put_nowait, ev)

        def run():
            channel = "thinking" if think_start is not None and ids[-1] == think_start else "answer"
            seg: list[int] = []
            shown = ""
            last = [time.perf_counter()]

            def on_prefill(st, reused):
                last[0] = time.perf_counter()
                emit({"type": "prefill", "seconds": st.seconds, "tokens": st.tokens, "reused_tokens": reused})

            def on_token(tok):
                nonlocal channel, seg, shown
                now = time.perf_counter()
                dt, last[0] = now - last[0], now
                if tok == think_end and channel == "thinking":
                    channel, seg, shown = "answer", [], ""
                    emit({"type": "token", "channel": "answer", "text": "", "seconds": dt})
                    return
                seg.append(tok)
                text = tokenizer.decode(seg, skip_special_tokens=True)
                if text.endswith("\ufffd"):  # an incomplete UTF-8 sequence; wait for the next token
                    delta = ""
                else:
                    delta, shown = text[len(shown):], text
                emit({"type": "token", "channel": channel, "text": delta, "seconds": dt})

            try:
                res = engine.generate(
                    ids, req.max_tokens, req.temperature, req.top_p, eos_token_id=eos_token_id, seed=req.seed,
                    on_token=on_token, on_prefill=on_prefill, should_stop=stop.is_set, reuse_prefix=True,
                )
                decode_s = sum(s.seconds for s in res.decode)
                emit({
                    "type": "done",
                    "completion_tokens": len(res.token_ids),
                    "stopped": res.stopped,
                    "finish_reason": "stop" if res.token_ids and res.token_ids[-1] in engine_eos() else "length",
                    "seconds_per_token": decode_s / len(res.decode) if res.decode else None,
                })
            except Exception as exc:  # noqa: BLE001 - report to the client instead of dropping the stream
                emit({"type": "error", "message": f"{exc.__class__.__name__}: {exc}"})
            finally:
                lock.release()
                emit(None)

        def engine_eos():
            e = eos_token_id if eos_token_id is not None else engine.cfg.eos_token_id
            return set(e if isinstance(e, list) else [e])

        threading.Thread(target=run, name="ergo-chat", daemon=True).start()

        async def stream():
            try:
                yield json.dumps({"type": "start", "prompt_tokens": len(ids)}) + "\n"
                while (ev := await events.get()) is not None:
                    yield json.dumps(ev) + "\n"
            finally:
                stop.set()  # the client went away or the run finished

        return StreamingResponse(stream(), media_type="application/x-ndjson")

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
    p.add_argument("--prefetch-depth", type=int, default=2)
    p.add_argument("--source", action="append", default=[], metavar="PATH[:THREADS]",
                   help="another copy of the packed dir (may be partial); fastest first; repeatable")
    p.add_argument("--tokenizer", help="tokenizer path or HF id (defaults to packed_dir if it has one)")
    a = p.parse_args()

    engine = ErgoStreamingEngine(
        a.packed_dir, a.device, a.dense_cache_gb, a.expert_cache_gb, a.io_threads,
        sources=a.source, prefetch_depth=a.prefetch_depth,
    )
    tokenizer, eos = None, None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(a.tokenizer or a.packed_dir)
    except Exception as exc:  # noqa: BLE001 - token-id prompts still work without a tokenizer
        print(f"no tokenizer loaded ({exc.__class__.__name__}); prompts must be token id lists")
    try:
        from transformers import GenerationConfig

        eos = GenerationConfig.from_pretrained(a.packed_dir).eos_token_id  # includes Ergo's end-of-turn token
    except Exception:  # noqa: BLE001 - fall back to config.eos_token_id
        pass
    print(f"serving on http://{a.host}:{a.port}/", flush=True)
    uvicorn.run(build_app(engine, tokenizer, eos), host=a.host, port=a.port)


if __name__ == "__main__":
    main()
