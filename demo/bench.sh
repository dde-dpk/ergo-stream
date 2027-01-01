#!/bin/bash
cd ~/ergo-stream
PYTHONPATH=. exec .venv/bin/python -u -m ergo_stream.bench /home/ec2-user/ergo-packed --prompt "The capital of France is" --max-new 3 --dense-cache-gb 8 --expert-cache-gb 4
