#!/bin/bash
# Session H: where today's order stands. SGLang's default host-orchestrated kt hand-off (no GPU-initiated path,
# SGLANG_KT_GPU_INITIATED_MAX_TOKENS=0, breakable decode graphs: the CPU experts' submit and sync run as eager breaks)
# against today's order through the join (TPJOIN=3, full graphs), Qwen3-30B-A3B, 24 GPU experts, on two GPUs (3, 4)
# and four (1, 3, 4, 5) of the Xeon 6980P host, one launch per arm and configuration in ABBA order.
cd "$(dirname "$0")"; MC=$(pwd)
ulimit -c 0
TAG=${TAG:-h1}
R=$MC/e2e/results L=$MC/e2e/logs
export PYTHONNOUSERSITE=1  # run inside the Python environment of PyTorch XPU
P=${PYTHON:-python}
cd e2e
COMMON="KT_SITE_DIR=${KT_SITE_DIR:?} KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0 MC_SITE=${MC_SITE:?} KT_MC_VEC_COPY=1 NGPU=24"
WARM=120,121,122,123,248,249,250,251
J2="TP=2 CARDS=3,4 KT_MC_PROXY_CPU=124,252 KT_MC_KEEPWARM_CPUS=$WARM"
J4="TP=4 CARDS=1,3,4,5 KT_MC_PROXY_CPU=124,116,252,244 KT_MC_KEEPWARM_CPUS=$WARM"
one() {  # one TAG ENV...
  local t=$1; shift
  [ -e $MC/STOP ] && { echo "$(date -u +%T) STOP file: not launching $t"; exit 0; }
  CONC="2 4 8 16" timeout 1500 ./measure_d.sh $t 31250 0 env "$@" "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $($P -I -c "import json;d=json.load(open('$R/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:40], d.get('error',''))" 2>&1)"
}
echo "$(date -u +%T) start"
one ${TAG}_tp2_ctlv_1 GI=64 GRAPH=full TPJOIN=3 $COMMON $J2 KT_MC_STATS_FILE=$L/stats_${TAG}_tp2_ctlv_1
one ${TAG}_tp2_host_1 GI=0 GRAPH=breakable TPJOIN=0 $COMMON $J2
one ${TAG}_tp4_host_1 GI=0 GRAPH=breakable TPJOIN=0 $COMMON $J4
one ${TAG}_tp4_ctlv_1 GI=64 GRAPH=full TPJOIN=3 $COMMON $J4 KT_MC_STATS_FILE=$L/stats_${TAG}_tp4_ctlv_1
echo "$(date -u +%T) end"
