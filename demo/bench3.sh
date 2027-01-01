#!/bin/bash
# Tiered run plus EBS as a 2-thread source.
cd ~/ergo-stream
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. exec .venv/bin/python -u -m ergo_stream.bench /mnt/efs/ergo-packed --io-threads 16 --source /mnt/nvme/ergo-packed:16 --source /home/ec2-user/ergo-packed:2 --prompt "The capital of France is" --max-new 4 --dense-cache-gb 12 --expert-cache-gb 1
