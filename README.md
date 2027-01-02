# ergo-stream

Layer-streaming inference for the Ergo MoE model (Amazon-FMR/Ergo, 1.1T total / 55B active) on a
single small GPU (A10G, 24 GB). It runs one decoder layer at a time: dense layer weights are pinned on the
GPU up to a budget and the rest are prefetched two layers ahead, and only the routed experts the router picks
are read, in parallel from every storage copy that has them.

## Layout

| File | Purpose |
|---|---|
| `ergo_stream/repack.py` | HF checkpoint → streaming layout: per-layer dense `.safetensors` plus one fixed-stride `.experts` file per layer. Reads the native Ergo tensor names. |
| `ergo_stream/store.py` | Multi-source parallel reads, frequency-admission GPU caches, dense prefetch. |
| `ergo_stream/engine.py` | The forward pass: it mirrors `transformers` `modeling_ergo.py` op for op, with KV cache, sliding-window trimming and greedy or top-p generation. |
| `ergo_stream/server.py` | FastAPI `/v1/completions`, `/health`, `/stats`. Binds to 127.0.0.1. |
| `ergo_stream/tiny.py` | A tiny random Ergo with the real architecture, for testing. |
| `tests/test_parity.py` | Engine vs `ErgoForCausalLM`: fp32 and bf16, prefill, incremental decode, zero-cache streaming, generation. |
| `ergo_stream/static/chat.html` | The chat page served at `/`: streaming, stop, thinking toggle, no dependencies. |
| `tests/test_server.py` | Chat streaming, thinking channels, request validation, KV prefix reuse, stop. |
| `tests/test_tiers.py` | Partial and mismatched sources, cache admission under cyclic access, dense pinning. |

## Getting started

### Requirements

| Need | Tested with | Why |
|---|---|---|
| NVIDIA GPU, 24 GB | A10G, driver 595 | The math runs in bf16. The cache sizes below assume about 22 GiB usable. |
| About 16 GB RAM | g5.xlarge | Dense prefetch and the OS page cache. |
| About 1.2 TB of disk | EBS, EFS, NVMe | 584 GiB raw checkpoint plus a 584 GB packed copy. The raw copy can be deleted after repacking. |
| Fast storage | ~1–1.5 GB/s combined | Time per token is almost all read time (see Storage tiers). |

### Install and test

```bash
git clone https://github.com/dde-dpk/ergo-stream.git && cd ergo-stream
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu132   # pick the CUDA build for your driver
pip install -e ".[test]"
pytest -q   # 38 tests against a tiny random Ergo; no download needed (~20 s on a GPU)
```

Tested with torch 2.16 and transformers 5.27.1. Transformers 5.27 or newer is needed, because that's the
first version with Ergo support.

### Download and repack the model (one time)

```bash
hf download Amazon-FMR/Ergo --local-dir /data/ergo          # 584 GiB
PYTHONPATH=. python -m ergo_stream.repack /data/ergo /data/ergo-packed
```

If the model is gated on Hugging Face, accept its terms first and run `hf auth login`. The download took
about 18 minutes on the EC2 box. The repack is limited by disk speed, and at EBS's 87 MB/s baseline it takes
hours.

### Run the chat server

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -m ergo_stream.server /data/ergo-packed \
  --host 127.0.0.1 --port 8100 --dense-cache-gb 12 --expert-cache-gb 1
```

Open `http://localhost:8100/`. On a remote machine, forward the port over SSH:
`ssh -L 127.0.0.1:8100:127.0.0.1:8100 user@host`, or plink with the same `-L`. Add other copies of the packed
directory with `--source PATH:THREADS`, fastest first (see Storage tiers). Keep `--host 127.0.0.1`: the server
has no authentication.

For a one-off benchmark without the server:
`PYTHONPATH=. python -m ergo_stream.bench /data/ergo-packed --max-new 4 --dense-cache-gb 12 --expert-cache-gb 1`.

The `demo/*.sh` scripts are the exact commands used on the EC2 box (`/mnt/efs`, `/mnt/nvme`, `/home/ec2-user`).
Adjust the paths before reusing them.

## Chat page

`demo/chat_server.sh` starts the server for the real model with the tiered sources. Open `http://localhost:8100/`
through the tunnel. The page streams tokens from `POST /v1/chat`, which sends newline-delimited JSON events:
`start`, `prefill`, `token` (channel `thinking` or `answer`), then `done` or `error`.

- **Follow-up turns reuse the KV cache** when the new prompt extends the tokens already fed. A second turn
  prefilled 14 new tokens in 150 s and reused 62, where a cold 61-token prompt took 308 s.
- **Thinking is off by default.** The server closes Ergo's `<ctrl1>` thinking block right away, which is the same
  `<ctrl1><ctrl2>` the chat template writes for past turns. With thinking on, a one-word answer used all
  12 tokens on reasoning first.
- **One generation at a time.** A second request gets `409 busy`. Stop (or closing the page) takes effect after
  the current token. The prefill itself can't be interrupted.
- Routed experts are loaded onto the GPU 16 at a time (`expert_batch`). A long prompt can route to all 256
  experts of a layer (~9 GB), which ran out of memory before this change.
- There is no authentication, so keep `--host 127.0.0.1`.

## MXFP4 (the 626 GB `Amazon-FMR/Ergo` checkpoint)

The repacker copies the MXFP4 experts as-is, at about 36 MB per expert instead of 134 MB in bf16. The GPU
cache holds these packed records, and `store.decode()` turns one expert into bf16 right before it is used
(`ergo_stream/mxfp4.py`). The A10G has no FP4 tensor cores, so the matrix multiplies run in bf16.

- **Format.** E2M1 values, two per byte with the low nibble first. One E8M0 scale per 32 values, meaning
  2^(s-127). Blocked along the input dimension, stored `[E, out, in/2]`. This is vLLM 0.36's triton_kernels
  reference decoder. `tests/test_mxfp4.py` checks it bit for bit against a vendored copy, and checks the
  engine against transformers running the reference-decoded experts.
- **Known numeric difference from vLLM.** vLLM runs Ergo's MXFP4 and MXFP8 experts on activations quantized
  to MXFP8 ("the reference runs its MXFP8 and MXFP4 experts on MXFP8 activations"). This engine keeps
  activations in bf16. Outputs will be close to vLLM's but not identical.

## Storage tiers (g5.xlarge)

Pass extra copies of the packed directory with `--source PATH[:THREADS]`, fastest first. A copy may be
partial. Each read is cut into 4 MB segments, and per-source threads take them from one queue, so the
bandwidths add up and a slow source doesn't hold up the rest.

The GPU caches only replace an entry with one that is used more often. Layers are visited in a cycle, so
an LRU smaller than the working set evicted every entry just before its next use (0% hits).

| Source | Measured read | Notes |
|---|---|---|
| EFS `/mnt/efs/ergo-packed` | ~1.2 GB/s parallel | Complete copy. Elastic throughput bills about $0.03/GB read. |
| NVMe instance store `/mnt/nvme/ergo-packed` | ~0.33 GB/s, flat across fio queue depths, block sizes and direct/buffered reads (an instance-level cap) | 233 GB: dense layers, embeddings and 20 expert layers. **Wiped on stop/start**; re-run `demo/stage_nvme.sh`. |
| EBS `~/ergo-packed` | 87 MB/s sustained, ~0.45 GB/s burst | Instance-level EBS cap. Use 2 threads: 4 MB segments keep it from straggling. |

Measured with `--dense-cache-gb 12 --expert-cache-gb 1` (peak GPU 20.0 GB):

| | Before (EBS only, LRU) | EFS + NVMe (`demo/bench2.sh`) | + EBS:2 (`demo/bench3.sh`) |
|---|---|---|---|
| Prefill, 5 tokens | 921 s | 108 s | 96 s |
| Decode, per token | 642 s | 44 s | 39 s |

EFS runs at the instance's network limit: `ethtool -S ens5` counted `bw_in_allowance_exceeded` 9 million times
during one run. g5.xlarge networking is "up to 10 Gbps" with a lower baseline, so long runs may slow down once
the network burst is spent. More read bandwidth needs a larger instance, or fewer bytes (FP8 dense weights).

A decode token reads about 17.5 GB of experts and 25.7 GB of dense weights (20 of 64 dense layers are
pinned). Dense reads overlap with expert reads: prefetch wait was 1.1 s across the run. So a token is
bound by combined read bandwidth, about 1 GB/s.

## Not done yet

- **FP8 dense weights.** This would halve the 25.7 GB of dense reads per token and fit twice as many pinned
  layers. It changes the numerics.

- **Batching.** One request runs at a time. Batching several sequences would share each weight pass.
- **Speculative expert prefetch.** Experts are only read after the router runs for that layer.
- **Real-scale tuning.** `--dense-cache-gb` and `--expert-cache-gb` must fit in about 22 GiB usable
  alongside lm_head (4.3 GB), the KV cache and the working set. 14.5 + 1.5 ran out of memory; 12 + 1 fits.

## License

Apache-2.0; see [LICENSE](LICENSE). `tests/_mxfp_reference.py` is vendored from Triton's `triton_kernels`
(via vLLM) and stays under its original MIT license, reproduced at the top of that file.
