#!/bin/bash
# GSM8K (200 problems, sgl-eval 0.1.3) on the session-S build (site_adapt2, v19, 16-byte copies): four GPUs with 24
# GPU experts, today's order (ctlv) against early reduction (earlyv) and the adaptive switch (adapt), back to back,
# with the session's gate and sampler. Xeon 8592+ host, settings of session X. Batch-1 probes as in session S; no decode-step probes.
cd "$(dirname "$0")"; MC=$(pwd)
ulimit -c 0
TAG=${TAG:-g2}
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
  timeout 2400 ./measure_d.sh $t 31250 ${GSM8K_N:-200} env "$@" "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $($P -I -c "import json;d=json.load(open('$R/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:40], d.get('error',''))" 2>&1)"
}
state start
for a in ${ARMS:-tp4_earlyv_e24 tp4_ctlv_e24 tp4_adapt_e24}; do
  t=${TAG}_$a
  case $a in
    tp4_ctlv_e24)   one $t TP=4 CARDS=1,3,4,5 NGPU=24 TPJOIN=3 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_earlyv_e24) one $t TP=4 CARDS=1,3,4,5 NGPU=24 TPJOIN=2 $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
    tp4_adapt_e24)  one $t TP=4 CARDS=1,3,4,5 NGPU=24 TPJOIN=6 EARLYMAX=${EARLYMAX:-4} $COMMON $JOIN4 KT_MC_STATS_FILE=$L/stats_$t ;;
  esac
  echo "$(date -u +%T) $t gsm8k $($P -I -c "import json;d=json.load(open('$R/$t.json'));g=d.get('gsm8k') or {};print(g.get('score'), g.get('tput_c16'), g.get('truncated'))" 2>&1)"
  state "after $t"
done
state end
