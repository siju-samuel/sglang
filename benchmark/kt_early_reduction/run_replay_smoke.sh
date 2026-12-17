#!/bin/bash
# Routing replay smoke test on two cards of the first host (Qwen3-30B-A3B): record the router's choices in an
# eager launch (16 concurrent requests), then replay them in today's order and in early reduction (full graph).
cd "$(dirname "$0")/e2e"
ulimit -c 0
export PYTHONNOUSERSITE=1  # run inside the Python environment of PyTorch XPU
P=${PYTHON:-python}
CARDS=${CARDS:-3,4}
TABLE=${TABLE:-routing/qwen3_30b.pt}
mkdir -p routing
COMMON="GI=64 KT_SITE_DIR=${KT_SITE_DIR:?} KT_DECODE_N_SPLIT=64 KT_DECODE_N_SPLIT_DOWN=0 MC_SITE=${MC_SITE:?} KT_MC_VEC_COPY=1 TP=2 CARDS=$CARDS NGPU=24 KT_MC_PROXY_CPU=124,252 KT_MC_KEEPWARM_CPUS=120,121,122,123,248,249,250,251"
if [ ! -f $TABLE ]; then
  L=logs/serve_rt_record.log
  env $COMMON GRAPH=eager TPJOIN=3 SGLANG_TEST_KT_RECORD_ROUTING=$TABLE "EXTRA=--attention-backend intel_xpu" PORT=31250 timeout 900 ./serve_mc.sh > $L 2>&1 &
  S=$!
  until grep -q -E "fired up|Traceback|error:" $L 2>/dev/null || ! kill -0 $S 2>/dev/null; do sleep 2; done
  grep -q "fired up" $L || { echo "record: server did not start"; tail -5 $L; exit 1; }
  $P -I conc_probe.py 31250 16 80
  sleep 2; grep "KT routing" $L
  SPID=$(ps -u $USER -o pid,args | awk '/[s]glang.launch_server/ && /--port 31250/ {print $1}' | head -1)
  [ -n "$SPID" ] && kill $SPID; wait $S 2>/dev/null
  for i in $(seq 1 60); do [ -z "$SPID" ] || ! kill -0 $SPID 2>/dev/null && break; sleep 1; done
  ls -la $TABLE || exit 1
fi
for arm in ${ARMS:-ctlv earlyv}; do
  case $arm in ctlv) J=3 ;; earlyv) J=2 ;; noar) J=5 ;; esac
  t=rt_${arm}${SUF:-}
  CONC="2 16" PROBE_N=64 timeout 1200 ./measure_d.sh $t 31250 0 env $COMMON GRAPH=full TPJOIN=$J SGLANG_TEST_KT_REPLAY_ROUTING=$TABLE "EXTRA=--attention-backend intel_xpu" PORT=31250 ./serve_mc.sh > /dev/null 2>&1
  echo "$(date -u +%T) $t $($P -I -c "import json;d=json.load(open('results/$t.json'));c=d.get('conc') or {};print(d.get('bs1_math',{}).get('tpot_ms'), d.get('bs1_general',{}).get('tpot_ms'), {k:v.get('step_ms') for k,v in c.items()}, repr(d.get('greedy_text',''))[:60], d.get('error',''))" 2>&1)"
done
