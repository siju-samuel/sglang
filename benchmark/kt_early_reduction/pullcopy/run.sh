#!/bin/bash
# The CPU-only copy a pull design needs on this stack (pullcopy.c): writer on rank 0's proxy core, one copier per
# other GPU on that GPU's socket, cached and non-temporal writer. Cores as in the paper's first host (two sockets of
# 128 cores; rank 0's proxy 102, the other ranks' 92 on socket 0 and 240, 220, 200, 180 on socket 1); adjust to yours.
# Usage: run.sh TSC_GHZ > ../results/alt/pullcopy.txt
cd "$(dirname "$0")"
gcc -O2 -march=native -o pullcopy pullcopy.c || exit 1
for m in "" nt; do
  for cfg in 240 92 92,240,220 92,240,220,200,180; do
    echo "copiers $cfg $m"
    ./pullcopy "${1:?TSC GHz}" 102 $cfg $m
  done
done
