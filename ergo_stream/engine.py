"""Layer-streaming inference for Ergo.

Runs one decoder layer at a time: the layer's dense weights come from a GPU LRU cache (prefetched from
disk one layer ahead), and only the routed experts the router picks are read from the per-layer expert
file. The math follows transformers' modeling_ergo.py operation for operation (same dtypes and casts),
so outputs match the reference implementation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers import ErgoConfig

from .store import PackedStore


def _rms(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    shape = (x.shape[-1],)
    w = weight.float() if weight is not None else None
    return F.rms_norm(x.float(), shape, w, eps).to(x.dtype)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.square(F.relu(x))


def _linear_fp32_out(h: torch.Tensor, w: torch.Tensor, cast_input_to_weight_dtype: bool) -> torch.Tensor:
    """transformers' ErgoLinearWithFP32Output: round operands to the branch dtype, accumulate in fp32."""
    if cast_input_to_weight_dtype:
        h = h.to(w.dtype)
    w = w.to(h.dtype)
    if h.is_cuda and h.dtype in (torch.float16, torch.bfloat16):
        out = torch.mm(h.reshape(-1, w.shape[1]), w.T, out_dtype=torch.float32)
        return out.reshape(*h.shape[:-1], w.shape[0])
    return F.linear(h.float(), w.float())


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], dim=-1).flatten(-2)


def _apply_rope(q, k, cos, sin):
    dtype = q.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return ((q * cos) + (_rotate_half(q) * sin)).to(dtype), ((k * cos) + (_rotate_half(k) * sin)).to(dtype)


def _residual_gate(h: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    w = weight.float()
    branch = w.sigmoid()
    res = torch.sqrt(1.0 + branch) * torch.exp(-0.5 * F.softplus(w))
    return branch * h + res * residual


@dataclass
class StepStats:
    tokens: int
    seconds: float
    expert_read_gb: float
    dense_read_gb: float
    expert_hit_rate: float


@dataclass
class GenerationResult:
    token_ids: list[int]
    prefill: StepStats | None = None
    decode: list[StepStats] = field(default_factory=list)
    reused_tokens: int = 0  # prompt tokens served from the KV cache of the previous call
    stopped: bool = False  # ended early because should_stop() returned True


class ErgoStreamingEngine:
    def __init__(
        self,
        packed_dir: str,
        device: str = "cuda",
        dense_cache_gb: float = 8.0,
        expert_cache_gb: float = 8.0,
        io_threads: int = 16,
        attn_query_chunk: int = 1024,
        sources=None,
        prefetch_depth: int = 2,
        expert_batch: int = 16,
    ):
        self.cfg = c = ErgoConfig.from_pretrained(packed_dir)
        self.device = torch.device(device)
        self.store = PackedStore(
            packed_dir, device, dense_cache_gb, expert_cache_gb, io_threads, sources=sources, prefetch_depth=prefetch_depth
        )
        self.L = c.num_hidden_layers
        self.nh, self.nkv = c.num_attention_heads, c.num_key_value_heads
        self.hd = c.hidden_size // c.num_attention_heads
        self.window = c.sliding_window
        self.eps = c.rms_norm_eps
        self.top_k = c.num_experts_per_tok
        self.routed_scale = c.moe_routed_scaling_factor
        self.global_scale = c.global_attention_scale
        self.layer_types = list(c.layer_types)
        self.mlp_types = list(c.mlp_layer_types)
        self.q_chunk = attn_query_chunk
        self.expert_batch = expert_batch

        rp = c.rope_parameters
        rp = rp if "rope_type" in rp else rp["sliding_attention"]
        if rp is not None and rp.get("rope_type", "default") != "default":
            raise NotImplementedError(f"rope_type {rp['rope_type']!r} is not supported yet")
        base = rp["rope_theta"]
        self.inv_freq = (1.0 / (base ** (torch.arange(0, self.hd, 2, dtype=torch.float) / self.hd))).to(self.device)
        self.reset()

    # ---- state -------------------------------------------------------------------------------
    def reset(self) -> None:
        self.kv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * self.L
        self.seq_len = 0
        self.fed: list[int] = []  # every token fed through forward() since the last reset

    # ---- one forward step over n new tokens ------------------------------------------------
    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, all_logits: bool = False) -> torch.Tensor:
        """Feed n new tokens (1-D LongTensor). Returns fp32 logits for the last token (or all of them)."""
        ids = ids.reshape(-1)
        n = ids.numel()
        pos = torch.arange(self.seq_len, self.seq_len + n, device=self.device)
        h = self.store.embed(ids).unsqueeze(0)  # [1, n, H], float32 residual stream

        freqs = pos[None, :, None].double() * self.inv_freq.double()
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        cos, sin = emb.cos().to(h.dtype), emb.sin().to(h.dtype)

        self.store.prefetch_dense(0)
        for li in range(self.L):
            self.store.prefetch_dense(li + 1)
            w = self.store.get_dense(li)
            h = self._layer(li, w, h, pos, cos, sin)
        self.store.prefetch_dense(0)
        self.seq_len += n
        self.fed.extend(ids.tolist())

        h = _rms(h, self.store.resident["norm.weight"], self.eps)
        if not all_logits:
            h = h[:, -1:]
        return _linear_fp32_out(h, self.store.resident["lm_head.weight"], cast_input_to_weight_dtype=True)[0]

    def _layer(self, li, w, h, pos, cos, sin):
        branch = w["self_attn.o_proj.weight"].dtype
        residual = h
        x = _rms(h, w["input_layernorm.weight"], self.eps).to(branch)
        a = self._attention(li, w, x, pos, cos, sin)
        a = _rms(a.float(), w["post_attention_layernorm.weight"], self.eps)
        h = _residual_gate(a, residual, w["attention_residual_gate.weight"])

        residual = h
        x = _rms(h, w["pre_feedforward_layernorm.weight"], self.eps).to(branch)
        m = self._dense_mlp(w, x) if self.mlp_types[li] == "dense" else self._moe(li, w, x)
        m = _rms(m.float(), w["post_feedforward_layernorm.weight"], self.eps)
        return _residual_gate(m, residual, w["feedforward_residual_gate.weight"])

    def _attention(self, li, w, x, pos, cos, sin):
        B, n, _ = x.shape
        qkv = F.linear(x, w["self_attn.qkv_proj.weight"]).view(B, n, -1, self.hd)
        q, k, v = qkv.split((self.nh, self.nkv, self.nkv), dim=-2)
        q = _rms(q, w["self_attn.q_norm.weight"], self.eps).transpose(1, 2)
        k = _rms(k, w["self_attn.k_norm.weight"], self.eps).transpose(1, 2)
        v = v.transpose(1, 2)

        sliding = self.layer_types[li] == "sliding_attention"
        if sliding:
            q, k = _apply_rope(q, k, cos, sin)
        elif self.global_scale is not None:
            s = torch.tensor(self.global_scale**0.5).to(q.dtype)
            q, k = q * s, k * s

        prev = self.kv[li]
        if prev is None:
            K, V, P = k, v, pos
        else:
            K, V, P = torch.cat([prev[0], k], 2), torch.cat([prev[1], v], 2), torch.cat([prev[2], pos])

        rep = self.nh // self.nkv
        Kr = K.repeat_interleave(rep, dim=1) if rep > 1 else K
        Vr = V.repeat_interleave(rep, dim=1) if rep > 1 else V
        scaling = self.hd**-0.5
        outs = []
        for a in range(0, n, self.q_chunk):
            qc, pc = q[:, :, a : a + self.q_chunk], pos[a : a + self.q_chunk]
            allowed = P[None, :] <= pc[:, None]
            if sliding:
                allowed &= P[None, :] > pc[:, None] - self.window
            scores = torch.matmul(qc, Kr.transpose(2, 3)) * scaling
            scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(qc.dtype)
            outs.append(torch.matmul(probs, Vr))
        o = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, n, -1)

        if sliding and self.window > 1:
            keep = self.window - 1
            K, V, P = K[:, :, -keep:], V[:, :, -keep:], P[-keep:]
        self.kv[li] = (K, V, P)
        return F.linear(o, w["self_attn.o_proj.weight"])

    def _dense_mlp(self, w, x):
        return F.linear(_relu2(F.linear(x, w["mlp.up_proj.weight"])), w["mlp.down_proj.weight"])

    def _moe(self, li, w, x):
        H = x.shape[-1]
        xs = x.reshape(-1, H)
        T = xs.shape[0]
        logits = _linear_fp32_out(xs, w["mlp.gate.linear.weight"], cast_input_to_weight_dtype=False)
        scores = logits.sigmoid()
        idx = (scores + w["mlp.gate.e_score_correction_bias"]).topk(self.top_k, sorted=False).indices
        wts = scores.gather(1, idx)
        wts = wts / (wts.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scale
        wts = wts.to(xs.dtype).float()

        needed = idx.unique().tolist()
        proj = xs.new_zeros(T, self.top_k, H)
        # A long prompt can route to all 256 experts (~9 GB of MXFP4 records), so only a batch is on the GPU at once.
        for b in range(0, len(needed), self.expert_batch):
            batch = needed[b : b + self.expert_batch]
            records = self.store.get_experts(li, batch)
            for e in batch:
                tok, slot = torch.where(idx == e)
                up, down = self.store.decode(records[e])  # one expert's float weights alive at a time
                proj[tok, slot] = _relu2(xs[tok] @ up) @ down
                del up, down
            del records

        norm_w = w["mlp.experts.post_expert_norm.weight"]
        flat = F.rms_norm(proj.view(T * self.top_k, H).float(), (H,), eps=self.eps)
        proj = (flat * norm_w[idx.reshape(-1)]).to(xs.dtype)
        routed = (proj.view(T, self.top_k, H) * wts.unsqueeze(-1)).sum(1).to(xs.dtype).view(x.shape)

        shared = F.linear(_relu2(F.linear(x, w["mlp.shared_experts.up_proj.weight"])), w["mlp.shared_experts.down_proj.weight"])
        shared = _rms(shared, w["mlp.shared_experts.norm.weight"], self.eps)
        return routed + shared

    # ---- generation --------------------------------------------------------------------------
    def _timed(self, fn, tokens):
        s0 = dict(self.store.stats)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        out = fn()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        d = {k: self.store.stats[k] - s0.get(k, 0) for k in self.store.stats}
        lookups = d.get("expert_hits", 0) + d.get("expert_misses", 0)
        st = StepStats(
            tokens=tokens,
            seconds=dt,
            expert_read_gb=d.get("expert_read_bytes", 0) / 1e9,
            dense_read_gb=d.get("dense_read_bytes", 0) / 1e9,
            expert_hit_rate=(d.get("expert_hits", 0) / lookups) if lookups else 1.0,
        )
        return out, st

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | list[int] | None = None,
        seed: int | None = None,
        on_token=None,
        on_prefill=None,
        should_stop=None,
        reuse_prefix: bool = False,
    ) -> GenerationResult:
        """With reuse_prefix, a prompt that extends the tokens already fed (e.g. the next turn of a chat) only
        runs the new suffix. on_prefill(stats, reused_tokens) fires after the prompt; should_stop() is checked
        after every token."""
        prompt_ids = list(prompt_ids)
        reused = len(self.fed)
        if not (reuse_prefix and 0 < reused < len(prompt_ids) and prompt_ids[:reused] == self.fed):
            self.reset()
            reused = 0
        eos = eos_token_id if eos_token_id is not None else self.cfg.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)

        ids = torch.tensor(prompt_ids[reused:], dtype=torch.long)
        logits, pre = self._timed(lambda: self.forward(ids), len(ids))
        result = GenerationResult(token_ids=[], prefill=pre, reused_tokens=reused)
        if on_prefill is not None:
            on_prefill(pre, reused)
        for _ in range(max_new_tokens):
            tok = self._sample(logits[-1], temperature, top_p, gen)
            result.token_ids.append(tok)
            if on_token is not None:
                on_token(tok)
            if tok in eos or len(result.token_ids) == max_new_tokens:
                break
            if should_stop is not None and should_stop():
                result.stopped = True
                break
            logits, st = self._timed(lambda: self.forward(torch.tensor([tok])), 1)
            result.decode.append(st)
        return result

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
        if temperature <= 0:
            return int(logits.argmax())
        probs = torch.softmax(logits.float().cpu() / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = probs.sort(descending=True)
            cut = (sp.cumsum(0) - sp) > top_p
            sp[cut] = 0
            probs = torch.zeros_like(probs).scatter_(0, si, sp)
        return int(torch.multinomial(probs / probs.sum(), 1, generator=gen))
