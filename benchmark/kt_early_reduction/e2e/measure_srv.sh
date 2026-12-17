#!/bin/bash
# measure_d.sh plus a serving benchmark (session V): SERVE_RATES="0.5 2" runs sglang.benchmark.serving at these
# request rates after the decode probes (needs MODEL and SGLANG_ROOT, as serve_mc.sh). As measure_d.sh, it starts the
# server command given after the arguments, waits until it is ready, measures, stops it,
# and writes results/TAG.json. Measurements: greedy text (24 tokens), batch-1 TPOT (tpot_probe.py, math and general
# prompts, 128 tokens), the decode step at each batch size in CONC (conc_probe.py) and, if GSM8K_N > 0, GSM8K with
# sgl-eval. Wall-clock windows of every phase are recorded so that sampler or statistics data can be cut per phase.
#   IDLE_S=n   wait n s with the server idle before the probes (window "idle")
#   CONC="8 16"  batch sizes for conc_probe.py
#   SGL_EVAL   sgl-eval executable (own virtualenv) for GSM8K_N > 0
# Usage: measure_d.sh TAG PORT GSM8K_N <server command...>
set -u
TAG=$1 PORT=$2 GSM8K_N=$3
shift 3
G=$(cd "$(dirname "$0")" && pwd) R=$G/results L=$G/logs/serve_$TAG.log
mkdir -p $R $G/logs $G/evals
"$@" > $L 2>&1 &
LAUNCH_PID=$!
until grep -q -E "fired up|Traceback|server exit|error:" $L 2>/dev/null || ! kill -0 $LAUNCH_PID 2>/dev/null; do sleep 2; done
if ! grep -q "fired up" $L; then
  echo "{\"tag\": \"$TAG\", \"error\": \"server did not start, see $L\"}" > $R/$TAG.json
  kill $LAUNCH_PID 2>/dev/null; wait $LAUNCH_PID 2>/dev/null
  cat $R/$TAG.json; exit 1
fi
P=${PYTHON:-python}
ts() { date +%s.%N | cut -c1-14; }
curl -s -m 600 http://127.0.0.1:$PORT/generate -H 'Content-Type: application/json' \
  -d '{"text":"warm up","sampling_params":{"max_new_tokens":4}}' > /dev/null
LOAD=$(cut -d' ' -f1 /proc/loadavg)
IDLE="null"
if [ "${IDLE_S:-0}" != 0 ]; then a=$(ts); sleep $IDLE_S; IDLE="[$a, $(ts)]"; fi
TEXT=$(curl -s -m 600 http://127.0.0.1:$PORT/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":24}}' \
  | $P -I -c "import json,sys;print(json.dumps(json.load(sys.stdin)['text']))")
N=${PROBE_N:-128}
a=$(ts); MATH=$($P -I $G/tpot_probe.py $PORT $N math); b=$(ts)
GEN=$($P -I $G/tpot_probe.py $PORT $N general); c=$(ts)
WIN="{\"math\": [$a, $b], \"general\": [$b, $c]"
CONC_J="null"  # decode step time at these batch sizes (after the batch-1 probes, before GSM8K)
if [ -n "${CONC:-}" ]; then
  CONC_J="{"; sep=""
  for bb in $CONC; do a=$(ts); r=$($P -I $G/conc_probe.py $PORT $bb $N); b=$(ts); CONC_J="$CONC_J$sep\"$bb\": $r"; sep=", "; WIN="$WIN, \"conc$bb\": [$a, $b]"; done
  CONC_J="$CONC_J}"
fi
SRV_J="null"  # SERVE_RATES="0.5 2": serving benchmark (random token ids, SERVE_IN input tokens, 128 output) at these request rates
if [ -n "${SERVE_RATES:-}" ]; then
  SRV_J="{"; sep=""
  for rr in $SERVE_RATES; do
    a=$(ts)
    PYTHONPATH=$SGLANG_ROOT/python $P -m sglang.benchmark.serving \
      --backend sglang --host 127.0.0.1 --port $PORT --model $MODEL --tokenizer $MODEL --dataset-name random-ids \
      --random-input-len ${SERVE_IN:-2048} --random-output-len 128 --random-range-ratio 0.5 --num-prompts ${SERVE_N:-48} \
      --request-rate $rr --seed ${SERVE_SEED:-1} --disable-tqdm --output-file $R/${TAG}_serve_$rr.jsonl > $G/logs/serve_${TAG}_$rr.log 2>&1
    b=$(ts)
    m=$($P -I -c "import json,sys;l=[json.loads(x) for x in open('$R/${TAG}_serve_$rr.jsonl') if x.strip()];d=l[-1];print(json.dumps({k:d.get(k) for k in ('completed','request_throughput','output_throughput','mean_ttft_ms','median_ttft_ms','p99_ttft_ms','mean_tpot_ms','median_tpot_ms','p99_tpot_ms','median_itl_ms','p99_itl_ms','median_e2e_latency_ms','duration')}))" 2>/dev/null || echo null)
    SRV_J="$SRV_J$sep\"$rr\": $m"; sep=", "; WIN="$WIN, \"serve$rr\": [$a, $b]"
  done
  SRV_J="$SRV_J}"
fi
WIN="$WIN}"
GSM="null"
if [ "$GSM8K_N" != 0 ]; then
  a=$(ts)
  ${SGL_EVAL:-sgl-eval} run gsm8k --base-url http://127.0.0.1:$PORT/v1 --num-examples $GSM8K_N --num-threads 16 \
    --max-tokens 1024 --temperature 0.7 --top-p 0.8 --seed ${GSM_SEED:-0} --chat-template-kwarg enable_thinking=false \
    --out-dir $G/evals/$TAG > $G/logs/gsm8k_$TAG.log 2>&1
  b=$(ts)
  M=$(ls -t $G/evals/$TAG/*/metrics.json 2>/dev/null | head -1)
  [ -n "$M" ] && GSM=$($P -I -c "import json;d=json.load(open('$M'));print(json.dumps({'n':d['num_examples'],'score':d['aggregate']['score'],'truncated':d['aggregate']['truncated_rate'],'tput_c16':round(d['output_throughput_tps'],1),'seconds':round(d['latency_seconds'],1),'window':[$a,$b]}))")
fi
cat > $R/$TAG.json <<EOT
{"tag": "$TAG", "date": "$(date -u +%FT%TZ)", "load_avg_start": $LOAD, "greedy_text": $TEXT, "idle_window": $IDLE,
 "windows": $WIN, "bs1_math": $MATH, "bs1_general": $GEN, "conc": $CONC_J, "serve": $SRV_J, "gsm8k": $GSM, "cmd": "$*"}
EOT
cat $R/$TAG.json
SPID=$(ps -eo pid,args | awk -v p="--port $PORT" '/[s]glang.launch_server/ && index($0, p) {print $1}' | head -1)
[ -n "$SPID" ] && kill $SPID
wait $LAUNCH_PID 2>/dev/null
for i in $(seq 1 60); do [ -z "$SPID" ] || ! kill -0 $SPID 2>/dev/null && break; sleep 1; done
