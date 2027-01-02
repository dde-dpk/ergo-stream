"""Chat server and engine prefix reuse, on the tiny model with a stand-in tokenizer."""

from __future__ import annotations

import json

import pytest
import torch
from fastapi.testclient import TestClient

from ergo_stream import ErgoStreamingEngine
from ergo_stream.server import build_app
from test_parity import DEVICE, PROMPT, _setup

THINK_START, THINK_END, END_TURN = 901, 902, 903


class FakeTokenizer:
    """Maps characters to ids 10..; a template in the shape of Ergo's (assistant turn opens with <ctrl1>)."""

    special = {"<ctrl1>": THINK_START, "<ctrl2>": THINK_END, "<ctrl100>": END_TURN}

    def get_vocab(self):
        return dict(self.special)

    def _enc(self, s):
        return [10 + (ord(c) % 800) for c in s]

    def apply_chat_template(self, messages, add_generation_prompt=True):
        ids = []
        for m in messages:
            ids += self._enc(m["role"][0]) + (self._enc(m["content"]) + [END_TURN] if m["role"] != "assistant"
                                               else [THINK_START, THINK_END] + self._enc(m["content"]) + [END_TURN])
        return {"input_ids": ids + (self._enc("a") + [THINK_START] if add_generation_prompt else [])}

    def decode(self, ids, skip_special_tokens=False):
        return "".join("" if i in self.special.values() else chr(65 + i % 26) for i in ids)


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    return _setup(tmp_path_factory, "server")[1]


def _events(resp):
    return [json.loads(line) for line in resp.iter_lines() if line]


def test_prefix_reuse_matches_fresh_generation(packed):
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    first = eng.generate(PROMPT[:9], 4)
    follow = PROMPT[:9] + first.token_ids[:-1] + PROMPT[9:14]
    reused = eng.generate(follow, 5, reuse_prefix=True)
    assert reused.reused_tokens == 9 + len(first.token_ids) - 1
    fresh = ErgoStreamingEngine(str(packed), DEVICE).generate(follow, 5)
    assert reused.token_ids == fresh.token_ids
    # A prompt that does not extend the cached tokens starts over.
    again = eng.generate(PROMPT[3:12], 2, reuse_prefix=True)
    assert again.reused_tokens == 0


def test_should_stop_ends_generation(packed):
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    res = eng.generate(PROMPT[:5], 10, eos_token_id=[], should_stop=lambda: True)
    assert res.stopped and len(res.token_ids) == 1


def test_chat_page_and_stream(packed):
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    client = TestClient(build_app(eng, FakeTokenizer(), eos_token_id=[END_TURN]))
    page = client.get("/")
    assert page.status_code == 200 and "/v1/chat" in page.text

    body = {"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 6, "thinking": True}
    with client.stream("POST", "/v1/chat", json=body) as r:
        assert r.status_code == 200
        ev = _events(r)
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds[1] == "prefill" and kinds[-1] == "done"
    toks = [e for e in ev if e["type"] == "token"]
    assert 1 <= len(toks) <= 6 and all(e["channel"] in ("thinking", "answer") for e in toks)
    assert toks[0]["channel"] == "thinking"  # the prompt ends with <ctrl1>
    assert ev[-1]["completion_tokens"] == len(toks)
    assert client.get("/health").json()["busy"] is False

    body["thinking"] = False  # the server closes the thinking block, so tokens go straight to the answer
    with client.stream("POST", "/v1/chat", json=body) as r:
        toks = [e for e in _events(r) if e["type"] == "token"]
    assert toks and all(e["channel"] == "answer" for e in toks)


def test_chat_rejects_bad_requests(packed):
    eng = ErgoStreamingEngine(str(packed), DEVICE)
    client = TestClient(build_app(eng, FakeTokenizer()))
    assert client.post("/v1/chat", json={"messages": []}).status_code == 422
    assert client.post("/v1/chat", json={"messages": [{"role": "tool", "content": "x"}]}).status_code == 422
    assert TestClient(build_app(eng, None)).post(
        "/v1/chat", json={"messages": [{"role": "user", "content": "x"}]}
    ).status_code == 400
