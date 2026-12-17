#!/bin/bash
# Session X8: the adaptive switch with threshold EARLYMAX=8 against today's order and early reduction, four GPUs
# (cards 0,3,4,5 as in session V), 24 GPU experts, three rounds of a Latin square, run with ONLY=... TAG=x8 EARLYMAX=8.
# Session X: session S replicated on the Xeon 8592+ host. Same arms and order; cards 1,3 (socket 0) and 4,5
# (socket 1), rank 0 on card 1; kt-kernel 96 threads in 4 pools (one per NUMA node, cores 0-23, 32-55, 64-87, 96-119).
# Session S: the main end-to-end comparison, Qwen3-30B-A3B, build site_adapt2 (v19), all arms through
# the join with rank 0's proxy and 16-byte copies (KT_MC_VEC_COPY=1):
#   ctlv   today's order (TPJOIN=3: rank 0 adds the CPU output, then the all-reduce), the tuned baseline
#   earlyv early reduction (TPJOIN=2)
#   adapt  early reduction up to EARLYMAX (4) tokens, today's order through the early join above (TPJOIN=6)
#   noar   ctlv without the MoE all-reduce (TPJOIN=5, wrong outputs): the all-reduce's cost on the critical path
# Configurations: four GPUs (cards 1,3,4,5, two per socket) with 24 and 96 of the 128 experts per layer on the GPUs
# (NGPU; the CPU step shrinks), two GPUs (cards 1,4, one per socket) with 24 (ctlv and earlyv only). One discarded
# warm launch, then six rounds: the three blocks rotate by one per round; in a four-GPU block the three arms take the
# six orders of a Williams design over the rounds, the two-GPU pair alternates; noar follows the 24-expert block in
# rounds 1, 3, 5 and the 96-expert block in rounds 2, 4, 6.
# Per launch: batch-1 TPOT (two prompts), decode step with 2, 4, 8, 16 concurrent requests. No GSM8K.
# A host sampler logs core and uncore clocks, other GPU holders and the busy share of cores we do not use. Before a
# launch the script waits (up to 30 min) until no other process holds a GPU; a launch that overlapped another GPU
# holder is re-run once at the end. Touch $MC/STOP to stop before the next launch.
cd "$(dirname "$0")"; MC=$(pwd)
ulimit -c 0
TAG=${TAG:-x}
R=$MC/e2e/results L=$MC/e2e/logs
SAMP=$L/sampler_$TAG.jsonl
export PYTHONNOUSERSITE=1  # run inside the Python environment of PyTorch XPU
P=${PYTHON:-python}
export SAMPLER_KT_CORES=0-23,32-55,64-87,96-119 SAMPLER_OWN_CORES=24-28,60,88-93 SAMPLER_PROXY_CORE=28
$P -I e2e/host_sampler.py $SAMP "KT_MC_STATS_FILE=$L/stats_${TAG}_" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
cd e2e
COMMON="GI=64 GRAPH=full KT_SITE_DIR=${KT_SITE_DIR:?} KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0 MC_SITE=${MC_SITE:?} KT_MC_VEC_COPY=1 THREADS=96 POOLS=4"
WARM=24,25,26,27,88,89,90,91
JOIN4="KT_MC_PROXY_CPU=28,60,92,93 KT_MC_KEEPWARM_CPUS=$WARM"
JOIN2="KT_MC_PROXY_CPU=28,92 KT_MC_KEEPWARM_CPUS=$WARM"
state() { echo "$(date -u +%T) $1: load $(cut -d' ' -f1-3 /proc/loadavg)"; }
others_now() { tail -1 $SAMP 2>/dev/null | $P -I -c "import json,sys;d=json.loads(sys.stdin.read() or '{}');print(len(d.get('gpu_others',[])))" 2>/dev/null || echo 0; }
gate() {  # wait until no other process holds a GPU (sampler), at most 30 min
  local w=0
  while [ "$(others_now)" != 0 ] && [ $w -lt 1800 ]; do sleep 20; w=$((w + 20)); done
  [ $w -gt 0 ] && echo "$(date -u +%T) gate: waited ${w}s for other GPU holders"
}
overlapped() {  # 1 if another GPU holder was seen in 3 or more samples during the launch's measured windows
  $P -I - "$R/$1.json" "$SAMP" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1])); w = list((d.get("windows") or {}).values())
lo, hi = (min(a for a, _ in w), max(b for _, b in w)) if w else (0, 0)
n = sum(1 for l in open(sys.argv[2]) for s in [json.loads(l)] if lo <= s["t"] <= hi and s["gpu_others"])
print(1 if n >= 3 else 0)  # three or more samples (s): a device-count probe takes one
EOF
}
one() {  # one TAG ENV...
  local t=$1; shift
  [ -e $MC/STOP ] && { echo "$(date -u +%T) STOP file: not launching $t"; exit 0; }
  gate
  CONC="2 4 8 16" timeout 1500 ./measure_d.sh $t 31250 0 env "$@" "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $($P -I -c "import json;d=json.load(open('$R/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:40], d.get('error',''))" 2>&1)"
}
REDO=()
arm() {  # arm NAME ROUND
  local a=$1 r=$2 t=${TAG}_$1_$2
  case $a in
    tp4_ctlv_e24)   one $t TP=4 CARDS=0,3,4,5 NGPU=24 TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_earlyv_e24) one $t TP=4 CARDS=0,3,4,5 NGPU=24 TPJOIN=2 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_noar_e24)   one $t TP=4 CARDS=0,3,4,5 NGPU=24 TPJOIN=5 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_ctlv_e64)   one $t TP=4 CARDS=0,3,4,5 NGPU=64 TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_earlyv_e64) one $t TP=4 CARDS=0,3,4,5 NGPU=64 TPJOIN=2 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_ctlv_e96)   one $t TP=4 CARDS=0,3,4,5 NGPU=96 TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_earlyv_e96) one $t TP=4 CARDS=0,3,4,5 NGPU=96 TPJOIN=2 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_noar_e96)   one $t TP=4 CARDS=0,3,4,5 NGPU=96 TPJOIN=5 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_adapt_e24)  one $t TP=4 CARDS=0,3,4,5 NGPU=24 TPJOIN=6 EARLYMAX=${EARLYMAX:-4} $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_adapt_e96)  one $t TP=4 CARDS=0,3,4,5 NGPU=96 TPJOIN=6 EARLYMAX=${EARLYMAX:-4} $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp2_ctlv_e24)   one $t TP=2 CARDS=1,4 NGPU=24 TPJOIN=3 $COMMON $JOIN2 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp2_earlyv_e24) one $t TP=2 CARDS=1,4 NGPU=24 TPJOIN=2 $COMMON $JOIN2 KT_MC_STATS_FILE=$L/stats_$t ;;
  esac
  state "after $t"
  if [ -f $R/$t.json ] && [ "$(overlapped $t)" = 1 ]; then echo "$(date -u +%T) $t overlapped another GPU holder: re-run at the end"; REDO+=("$a $r"); fi
}
PERM=(xyz yzx zxy zyx xzy yxz)  # three arms: the six orders (a Williams design over six rounds)
block() {  # block e24|e96|tp2 ROUND
  local b=$1 r=$2 x y z o c
  case $b in e24) x=tp4_ctlv_e24 y=tp4_earlyv_e24 z=tp4_adapt_e24 ;; e96) x=tp4_ctlv_e96 y=tp4_earlyv_e96 z=tp4_adapt_e96 ;;
             tp2) x=tp2_ctlv_e24 y=tp2_earlyv_e24 z= ;; esac
  if [ -z "$z" ]; then
    if [ $((r % 2)) = 1 ]; then arm $x $r; arm $y $r; else arm $y $r; arm $x $r; fi
  else
    o=${PERM[$(( (r - 1) % 6 ))]}
    for c in $(echo $o | fold -w1); do case $c in x) arm $x $r ;; y) arm $y $r ;; z) arm $z $r ;; esac; done
  fi
  [ $b = e24 ] && [ $((r % 2)) = 1 ] && arm tp4_noar_e24 $r
  [ $b = e96 ] && [ $((r % 2)) = 0 ] && arm tp4_noar_e96 $r
  return 0
}
state start
if [ -n "${ONLY:-}" ]; then  # ONLY="arm:round ...": these launches in this order (to resume), then the re-runs
  for x in $ONLY; do arm ${x%:*} ${x#*:}; done
  for x in "${REDO[@]}"; do set -- $x; arm $1 ${2}b; done
  state end; exit 0
fi
B=(e24 e96 tp2)
[ -z "${SKIPWARM:-}" ] && arm tp4_adapt_e24 0   # warm launch, discarded (also checks the adaptive arm)
for r in $(seq ${R0:-1} ${R1:-6}); do
  for k in 0 1 2; do block ${B[$(( (k + r - 1) % 3 ))]} $r; done
done
for x in "${REDO[@]}"; do set -- $x; arm $1 ${2}b; done
state end
