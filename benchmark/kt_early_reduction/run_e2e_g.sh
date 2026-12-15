#!/bin/bash
# Session G: four GPUs, Qwen3-30B-A3B. All arms run through the join (rank 0's proxy on 124, same keep-warm helpers
# and CPU-step timer):
#   A tp4_ctl     today's order (TPJOIN=3: rank 0 adds the CPU output, then the all-reduce), element-wise copies
#   B tp4_ctlv    the same with 16-byte copies (KT_MC_VEC_COPY=1)
#   C tp4_earlyv  early reduction with 16-byte copies
#   D tp4_ctlarv  B plus a discarded all-reduce of the same size during the CPU step (TPJOIN=4)
# One discarded warm launch, then a 4x4 Williams square (each arm in each position once, each ordered pair once).
# Per launch: batch-1 TPOT, batch-8 and batch-16 decode step (CONC). No GSM8K.
# Environment: as e2e/serve_mc.sh (MODEL, SGLANG_ROOT, KT_SITE_DIR, MC_SITE, ONECCL_ROOT); CARDS (four cards, two per
# socket). Touch ./STOP to stop before the next launch.
cd "$(dirname "$0")"
ulimit -c 0
TAG=${TAG:-g}
CARDS=${CARDS:-0,1,2,3}
log() { echo "$(date -u +%T) $1: load $(cut -d' ' -f1-3 /proc/loadavg)"; }
cd e2e
mkdir -p results logs
COMMON="GI=64 GRAPH=full KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0"
WARM=120,121,122,123,248,249,250,251
JOIN4="KT_MC_PROXY_CPU=124,116,252,244 KT_MC_KEEPWARM_CPUS=$WARM"
one() {  # one TAG GSM8K_N ENV...
  local t=$1 g=$2; shift 2
  [ -e ../STOP ] && { echo "$(date -u +%T) STOP file: not launching $t"; exit 0; }
  CONC="8 16" timeout 1500 ./measure_d.sh $t 31250 $g env "$@" "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $(python3 -c "import json;d=json.load(open('results/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:50], d.get('error',''))" 2>&1)"
}
arm() {  # arm NAME ROUND
  local a=$1 r=$2 t=${TAG}_$1_$2
  case $a in
    tp4_ctl)    one $t 0 TP=4 CARDS=$CARDS TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
    tp4_ctlv)   one $t 0 TP=4 CARDS=$CARDS TPJOIN=3 KT_MC_VEC_COPY=1 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
    tp4_earlyv) one $t 0 TP=4 CARDS=$CARDS TPJOIN=2 KT_MC_VEC_COPY=1 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
    tp4_ctlarv) one $t 0 TP=4 CARDS=$CARDS TPJOIN=4 KT_MC_VEC_COPY=1 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
  esac
  log "after $t"
}
log start
A=tp4_ctl; B=tp4_ctlv; C=tp4_earlyv; D=tp4_ctlarv
arm $D 0                      # warm launch, discarded
arm $A 1; arm $B 1; arm $D 1; arm $C 1
arm $B 2; arm $C 2; arm $A 2; arm $D 2
arm $C 3; arm $D 3; arm $B 3; arm $A 3
arm $D 4; arm $A 4; arm $C 4; arm $B 4
log end
