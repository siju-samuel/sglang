#!/bin/bash
# Session Y: the two simpler deliveries against today's order and early reduction, on 2, 4 and 6 GPUs
# (mc_probe_alt.py; final build, 16-byte copies; recorded graphs, T grid, two mirrored repetitions):
#   bcast_ccl    early all-reduce, then rank 0 reads c from host memory and a second all-reduce broadcasts it;
#   pullemu_ccl  early all-reduce, then every GPU reads c from its own process's host memory (a lower bound on a pull).
# ATTN=1 (the paper's session Y, TAG alta): a stand-in attention all-reduce per layer and claimed delivery with
# sleeping helpers (ep_pA) as a further arm; ATTN=0 (TAG alt): neither.
# Placement (ZE_AFFINITY_MASK): set CARDS2, CARDS4, CARDS6, e.g. CARDS4=1,3,4,5 (two GPUs per socket).
# The copy a pull needs on this stack is measured on the CPU alone by pullcopy/pullcopy.c (see pullcopy/run.sh).
cd "$(dirname "$0")"
ulimit -c 0
: "${MC_SITE:?set MC_SITE}" "${CARDS2:?}" "${CARDS4:?}" "${CARDS6:?}"
TAG=${TAG:-alta}
export KT_MC_VEC_COPY=1 MC_PROBE=mc_probe_alt.py
M=noar,ccl_only,gi_ccl,early_ccl,bcast_ccl,pullemu_ccl
if [ "${ATTN:-1}" = 1 ]; then
  export MC_ATTN_AR=1 MC_EP=pA:claim:predict:s0:A
  M=noar,gi_ccl,early_ccl,ep_pA,bcast_ccl,pullemu_ccl
fi
declare -A CARDSET=([2]=$CARDS2 [4]=$CARDS4 [6]=$CARDS6)
mkdir -p results/alt logs/alt
echo "$(date -u +%T) start"
for k in 2 4 6; do
  CARDS=${CARDSET[$k]} TO=1500 ./run_probe2.sh results/alt/${TAG}${k}_t --world $k --phase T --layers 48 --iters 100 \
    --reps 2 --modes $M --tgraphs 1 --tns 1,4,16 --tcpus 0,100 --tcols 0,8192 > logs/alt/${TAG}${k}_t.log 2>&1
  echo "$(date -u +%T) T$k exit $?"
done
echo "$(date -u +%T) end"
