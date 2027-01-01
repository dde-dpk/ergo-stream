#!/bin/bash
# Tiered run: EFS (complete copy) + NVMe (dense/embed + 20 expert layers). EBS left out: its 87 MB/s baseline would be the straggler.
cd ~/ergo-stream
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. exec .venv/bin/python -u -m ergo_stream.bench /mnt/efs/ergo-packed --io-threads 16 --source /mnt/nvme/ergo-packed:16 --prompt "The capital of France is" --max-new 4 --dense-cache-gb 12 --expert-cache-gb 1
