#!/bin/bash
# Wait for the repack (pid 2414387) to finish, then copy ~/ergo-packed to EFS with 8 parallel writers and verify sizes.
set -u
SRC=/home/ec2-user/ergo-packed; DST=/mnt/efs/ergo-packed
while ps -p 2414387 >/dev/null; do sleep 30; done
if ! grep -q 'done ->' ~/ergo-stream/demo/repack.log; then echo "$(date +%T) repack did not finish cleanly; not copying"; exit 1; fi
echo "$(date +%T) repack done; copying to $DST"
mkdir -p $DST
cd $SRC && ls -1 | xargs -P 8 -I{} cp --preserve=timestamps {} $DST/{}
bad=0; for f in $SRC/*; do n=$(basename $f); [ "$(stat -c %s $f)" = "$(stat -c %s $DST/$n 2>/dev/null)" ] || { echo "size mismatch: $n"; bad=1; }; done
echo "$(date +%T) copy finished: $(ls $DST | wc -l) files, $(du -sh $DST | cut -f1), mismatches=$bad"
