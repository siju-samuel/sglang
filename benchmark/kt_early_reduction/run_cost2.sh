#!/bin/bash
# Host-core cost and parallel-delivery variants (mc_probe_cost.py). Usage: run_cost2.sh TAG N CARDS PHASE [probe args]
#   M      modes (default below); MC_EP  parallel-delivery variants "name:mode:wait:place:W,..." (see mc_probe_cost.py)
#   MC_ATTN_AR=1  stand-in for the attention block's all-reduce at the start of every layer; MC_V_N  tokens in phase V
cd "$(dirname "$0")"
ulimit -c 0
TAG=$1; K=$2; CARDS=$3; PH=$4; shift 4
export MC_PROBE=mc_probe_cost.py
export MC_EP=${MC_EP:-sA:static:spin:s0:A,cA:claim:spin:s0:A,c2:claim:spin:s0:2,c1:claim:spin:s0:1,u2:claim:umwait:s0:2,a2:claim:arm:s0:2,aA:claim:arm:s0:A}
M=${M:-gi_ccl,early_ccl,earlypar_ccl,fused_push,ep_sA,ep_cA,ep_c2,ep_c1,ep_u2,ep_a2,ep_aA}
mkdir -p results logs
echo "$(date -u +%T) start $TAG: load $(cut -d' ' -f1-3 /proc/loadavg)"
CARDS=$CARDS TO=${TO:-1200} ./run_probe2.sh results/${TAG} --world $K --phase $PH --layers 48 --modes $M "$@" > logs/${TAG}.log 2>&1
echo "exit $?"
echo "$(date -u +%T) end $TAG: load $(cut -d' ' -f1-3 /proc/loadavg)"
