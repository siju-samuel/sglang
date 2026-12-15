#!/bin/bash
# Scaling with parallel delivery (earlypar_*: one writer thread per other card, on its socket), every mode in one build
# and, per GPU count N, one session: V (bit-exact), T grid (graph; n 1/4/16, CPU 0/25/100, cols 0 / 16384/N / 8192),
# X sweep. CARDS2/CARDS4/CARDS6 name the cards for 2, 4 and 6 GPUs (two per socket where possible).
cd "$(dirname "$0")"
ulimit -c 0
TAG=${TAG:-p}
export MC_PROBE=mc_probe_par.py
log() { echo "$(date -u +%T) $1: load $(cut -d' ' -f1-3 /proc/loadavg)"; }
M=noar,ccl_only,symm_only,gi_noar,gi_ccl,gi_symm,gidev_ccl,early_ccl,early_symm,earlypar_ccl,earlypar_symm,fused_push
MX=gi_noar,gi_ccl,early_ccl,earlypar_ccl,fused_push
declare -A CARDSET=([2]=${CARDS2:-0,1} [4]=${CARDS4:-0,1,2,3} [6]=${CARDS6:-0,1,2,3,4,5})
declare -A STRONG=([2]=8192 [4]=4096 [6]=2731)
mkdir -p results logs
log start
for k in 2 4 6; do
  CARDS=${CARDSET[$k]} TO=900 ./run_probe2.sh results/${TAG}${k}_v --world $k --phase V --layers 48 --viters 100 \
    --modes $M > logs/${TAG}${k}_v.log 2>&1
  log "V$k"
done
for k in 2 4 6; do
  cols=0,8192
  [ "${STRONG[$k]}" != 8192 ] && cols=0,${STRONG[$k]},8192
  CARDS=${CARDSET[$k]} TO=2400 ./run_probe2.sh results/${TAG}${k}_t --world $k --phase T --layers 48 --iters 100 \
    --reps 2 --modes $M --tgraphs 1 --tcols $cols > logs/${TAG}${k}_t.log 2>&1
  log "T$k"
done
for k in 2 4 6; do
  CARDS=${CARDSET[$k]} TO=1800 ./run_probe2.sh results/${TAG}${k}_x --world $k --phase X --layers 48 --iters 100 \
    --reps 2 --ns 1,4,16 --cols 8192 --cpus 0,25,50,75,100,125,150,200 --modes $MX > logs/${TAG}${k}_x.log 2>&1
  log "X$k"
done
log end
