#!/bin/bash
# Chat server for the real model on 127.0.0.1:8100 (loopback only; no auth). Reach it with an SSH tunnel:
#   plink -N -L 127.0.0.1:8100:127.0.0.1:8100 ec2-user@HOST   then open http://localhost:8100/
cd ~/ergo-stream
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. exec .venv/bin/python -u -m ergo_stream.server /mnt/efs/ergo-packed   --host 127.0.0.1 --port 8100 --io-threads 16 --source /mnt/nvme/ergo-packed:16 --source /home/ec2-user/ergo-packed:2   --dense-cache-gb 12 --expert-cache-gb 1
