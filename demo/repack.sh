#!/bin/bash
cd ~/ergo-stream
PYTHONPATH=. exec .venv/bin/python -u -m ergo_stream.repack /mnt/efs/ergo /home/ec2-user/ergo-packed
