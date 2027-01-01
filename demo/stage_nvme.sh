#!/bin/bash
# Stage the packed model's small/hot files plus as many expert layers as fit onto the instance-store NVMe.
# Reads from EFS (fastest source right now). Instance store is wiped on stop/start: re-run after a restart.
set -eu
SRC=/mnt/efs/ergo-packed; DST=/mnt/nvme/ergo-packed; RESERVE_GB=6
mkdir -p $DST
cd $SRC
ls | grep -v '\.experts$' | xargs -P 8 -I{} cp {} $DST/{}
echo "$(date +%T) staged dense/resident/embed: $(du -sh $DST | cut -f1)"
size=$(stat -c %s $SRC/layer_001.experts)
fit=$(( ($(df --output=avail -B1 /mnt/nvme | tail -1) - RESERVE_GB * 1073741824) / size ))
# Sequential fit check up front: checking free space inside the loop raced with the parallel copies.
ls layer_*.experts | while read f; do [ -f $DST/$f ] && [ $(stat -c %s $DST/$f) = $size ] || echo $f; done | head -n $(( fit > 0 ? fit : 0 )) | xargs -r -P 4 -I{} cp {} $DST/{}
echo "$(date +%T) done: $(ls $DST/*.experts | wc -l) expert layers, $(du -sh $DST | cut -f1), free $(df -h --output=avail /mnt/nvme | tail -1)"
