#!/bin/bash
# Session R: Qwen3-235B-A22B-Instruct-2507 in FP8 on four GPUs with NGPU (default 40) of 128 experts per layer
# on the GPUs and the router's expert choices replayed from one recorded table in every
# arm (SGLANG_TEST_KT_REPLAY_ROUTING), so that every arm does the same CPU and GPU expert work, including the arm
# without the MoE all-reduce. Cards 0,3,4,5 of the Xeon 8592+ host, build site_adapt2 (v19), 16-byte copies.
# Arms: ctlv (today's order), earlyv (early reduction), adapt8 (the switch at 8 tokens), noar (no MoE all-reduce).
# Table: recorded once in an eager launch (16 concurrent requests, 1024 decode rows per layer) if missing.
# RPX=SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST=1 (session R, TAG r2) takes row (position + a hash of the request's
# prompt) mod rows, so that a token's experts do not depend on its place in the batch, at every batch size.
# A discarded warm launch, then four rounds of a Williams square (each arm once in each position, and each arm
# directly after each other arm once). Per launch: batch-1 TPOT (two prompts), decode step at 2, 4, 8, 16 requests.
cd "$(dirname "$0")"; MC=$(pwd)
ulimit -c 0
TAG=${TAG:-r1}
NGPU=${NGPU:-40}
MEMFRAC=${MEMFRAC:-0.9}
R=$MC/e2e/results L=$MC/e2e/logs
SAMP=$L/sampler_$TAG.jsonl
TABLE=${TABLE:-$MC/e2e/routing/qwen3_235b_fp8.pt}
mkdir -p "$(dirname "$TABLE")"
export PYTHONNOUSERSITE=1  # run inside the Python environment of PyTorch XPU
P=${PYTHON:-python}
export SAMPLER_KT_CORES=0-23,32-55,64-87,96-119 SAMPLER_OWN_CORES=24-28,60,88-93 SAMPLER_PROXY_CORE=28
$P -I e2e/host_sampler.py $SAMP "KT_MC_STATS_FILE=$L/stats_${TAG}_" &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT
cd e2e
COMMON="GI=64 KT_SITE_DIR=${KT_SITE_DIR:?} KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0 MC_SITE=${MC_SITE:?} KT_MC_VEC_COPY=1 THREADS=96 POOLS=4 METHOD=FP8 MODEL=${BIGMODEL:?} TP=4 CARDS=0,3,4,5 NGPU=$NGPU"
WARM=24,25,26,27,88,89,90,91
JOIN4="KT_MC_PROXY_CPU=28,60,92,93 KT_MC_KEEPWARM_CPUS=$WARM"
EXTRA_ARGS="--attention-backend intel_xpu --mem-fraction-static $MEMFRAC"
state() { echo "$(date -u +%T) $1: load $(cut -d' ' -f1-3 /proc/loadavg)"; }
others_now() { tail -1 $SAMP 2>/dev/null | $P -I -c "import json,sys;d=json.loads(sys.stdin.read() or '{}');print(len(d.get('gpu_others',[])))" 2>/dev/null || echo 0; }
gate() {  # wait until no other process holds a GPU (sampler), at most 30 min
  local w=0
  while [ "$(others_now)" != 0 ] && [ $w -lt 1800 ]; do sleep 20; w=$((w + 20)); done
  [ $w -gt 0 ] && echo "$(date -u +%T) gate: waited ${w}s for other GPU holders"
}
overlapped() {  # 1 if another GPU holder was seen in 3 or more samples during the launch's measured windows
  $P -I - "$R/$1.json" "$SAMP" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); w = list((d.get("windows") or {}).values())
lo, hi = (min(a for a, _ in w), max(b for _, b in w)) if w else (0, 0)
n = sum(1 for l in open(sys.argv[2]) for s in [json.loads(l)] if lo <= s["t"] <= hi and s["gpu_others"])
print(1 if n >= 3 else 0)  # three or more samples (s): a device-count probe takes one
PYEOF
}
record() {  # the routing table: an eager launch of today's order, 16 concurrent requests of 80 tokens
  local l=$L/serve_${TAG}_record.log s spid i
  gate
  env $COMMON GRAPH=eager TPJOIN=3 $JOIN4 SGLANG_TEST_KT_RECORD_ROUTING=$TABLE "EXTRA=$EXTRA_ARGS" PORT=31250 \
    timeout 1800 ./serve_mc.sh > $l 2>&1 &
  s=$!
  until grep -q -E "fired up|Traceback|server exit|error:" $l 2>/dev/null || ! kill -0 $s 2>/dev/null; do sleep 2; done
  grep -q "fired up" $l || { echo "$(date -u +%T) record: server did not start, see $l"; exit 1; }
  $P -I conc_probe.py 31250 16 80 > /dev/null
  sleep 2
  echo "$(date -u +%T) $(grep -h "KT routing" $l | tail -1)"
  spid=$(ps -u $USER -o pid,args | awk '/[s]glang.launch_server/ && /--port 31250/ {print $1}' | head -1)
  [ -n "$spid" ] && kill $spid
  wait $s 2>/dev/null
  for i in $(seq 1 90); do [ -z "$spid" ] || ! kill -0 $spid 2>/dev/null && break; sleep 1; done
  [ -f "$TABLE" ] || { echo "$(date -u +%T) record: no table written"; exit 1; }
}
one() {  # one TAG ENV...
  local t=$1; shift
  [ -e $MC/STOP ] && { echo "$(date -u +%T) STOP file: not launching $t"; exit 0; }
  gate
  CONC="2 4 8 16" timeout ${LAUNCH_TIMEOUT:-3600} ./measure_d.sh $t 31250 0 env "$@" "EXTRA=$EXTRA_ARGS" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $($P -I -c "import json;d=json.load(open('$R/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:40], d.get('error',''))" 2>&1)"
}
REDO=()
arm() {  # arm NAME ROUND
  local a=$1 r=$2 t=${TAG}_$1_$2 rp="SGLANG_TEST_KT_REPLAY_ROUTING=$TABLE ${RPX:-}"
  case $a in
    ctlv)   one $t GRAPH=full TPJOIN=3 $COMMON $JOIN4 $rp KT_MC_STATS_FILE=$L/stats_$t ;;
    earlyv) one $t GRAPH=full TPJOIN=2 $COMMON $JOIN4 $rp KT_MC_STATS_FILE=$L/stats_$t ;;
    adapt8) one $t GRAPH=full TPJOIN=6 EARLYMAX=8 $COMMON $JOIN4 $rp KT_MC_STATS_FILE=$L/stats_$t ;;
    noar)   one $t GRAPH=full TPJOIN=5 $COMMON $JOIN4 $rp KT_MC_STATS_FILE=$L/stats_$t ;;
  esac
  state "after $t"
  if [ -f $R/$t.json ] && [ "$(overlapped $t)" = 1 ]; then echo "$(date -u +%T) $t overlapped another GPU holder: re-run at the end"; REDO+=("$a $r"); fi
}
# Williams square for four arms: A ctlv, B earlyv, C adapt8, D noar
ORDER=("ctlv earlyv noar adapt8" "earlyv adapt8 ctlv noar" "adapt8 noar earlyv ctlv" "noar ctlv adapt8 earlyv")
state start
[ -f "$TABLE" ] || record
if [ -n "${ONLY:-}" ]; then  # ONLY="arm:round ...": these launches in this order (to resume), then the re-runs
  for x in $ONLY; do arm ${x%:*} ${x#*:}; done
else
  [ -z "${SKIPWARM:-}" ] && arm earlyv 0w   # warm launch, discarded
  for r in $(seq ${R0:-1} ${R1:-4}); do
    for a in ${ORDER[$((r - 1))]}; do arm $a $r; done
  done
fi
for x in "${REDO[@]}"; do set -- $x; arm $1 ${2}b; done
state end
