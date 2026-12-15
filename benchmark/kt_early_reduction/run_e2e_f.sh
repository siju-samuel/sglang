#!/bin/bash
# Session F: four GPUs, Qwen3-30B-A3B. Arms: today's path (GPU-initiated mailbox + all-reduce), early reduction (proxy
# alone), and the control: today's order through the join's proxy (TPJOIN=3: rank 0's hand-off by kt_mc_join kGi,
# then the all-reduce), same proxies and placement as early reduction.
# Per launch: batch-1 TPOT, batch-8 and batch-16 decode step (CONC). Six rounds in a Williams order (each arm in each
# position twice, each arm after each other arm equally often). No GSM8K.
# Environment: as e2e/serve_mc.sh (MODEL, SGLANG_ROOT, KT_SITE_DIR, GI_SITE_DIR, MC_SITE, ONECCL_ROOT); CARDS (four
# cards, two per socket). Core placement below is for two 128-core sockets (kt-kernel on 0-59 and 128-187).
# Touch ./STOP to stop before the next launch.
cd "$(dirname "$0")"
ulimit -c 0
TAG=${TAG:-f}
CARDS=${CARDS:-0,1,2,3}
log() { echo "$(date -u +%T) $1: load $(cut -d' ' -f1-3 /proc/loadavg)"; }
cd e2e
mkdir -p results logs
COMMON="GI=64 GRAPH=full KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0"
WARM=120,121,122,123,248,249,250,251
GIENV="KT_GI_DONE=device KT_GI_PROXY_CPU=124 KT_GI_KEEPWARM_CPUS=$WARM"
JOIN4="KT_MC_PROXY_CPU=124,116,252,244 KT_MC_KEEPWARM_CPUS=$WARM"
one() {  # one TAG GSM8K_N ENV...
  local t=$1 g=$2; shift 2
  [ -e ../STOP ] && { echo "$(date -u +%T) STOP file: not launching $t"; exit 0; }
  CONC="8 16" timeout 1500 ./measure_d.sh $t 31250 $g env "$@" "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $(python3 -c "import json;d=json.load(open('results/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:50], d.get('gsm8k',{}).get('score') if d.get('gsm8k') else '', d.get('error',''))" 2>&1)"
}
arm() {  # arm NAME ROUND GSM8K_N
  local a=$1 r=$2 g=$3 t=${TAG}_$1_$2
  case $a in
    tp4_giar)   one $t $g TP=4 CARDS=$CARDS TPJOIN=0 $COMMON $GIENV KT_GI_STATS_FILE=$PWD/logs/gistats_$t ;;
    tp4_early)  one $t $g TP=4 CARDS=$CARDS TPJOIN=2 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
    tp4_gictl)  one $t $g TP=4 CARDS=$CARDS TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$PWD/logs/stats_$t ;;
  esac
  log "after $t"
}
log start
A=tp4_giar; B=tp4_early; C=tp4_gictl
arm $C 1 0; arm $A 1 0; arm $B 1 0
arm $A 2 0; arm $B 2 0; arm $C 2 0
arm $B 3 0; arm $C 3 0; arm $A 3 0
arm $B 4 0; arm $A 4 0; arm $C 4 0
arm $C 5 0; arm $B 5 0; arm $A 5 0
arm $A 6 0; arm $C 6 0; arm $B 6 0
log end
