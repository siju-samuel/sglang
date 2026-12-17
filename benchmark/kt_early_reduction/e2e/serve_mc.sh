#!/bin/bash
# Hybrid server on CARDS with TP ranks; Xeon kt-kernel CPU experts on TP rank 0.
#   TPJOIN=0  today's path: GPU-initiated hand-off on rank 0 (kt_gi_mailbox) + GPU all-reduce after the layer
#   TPJOIN=1  fold the MoE output sum into the CPU join (kt_mc_join, SGLANG_KT_ENABLE_TP_JOIN)
#   TPJOIN=2  early reduction: the GPUs reduce their partials during the CPU step; the host writes only the CPU output
#   TPJOIN=3  control: today's order (rank 0 adds the CPU output, then the all-reduce) through the join's proxy
#   TPJOIN=4  control plus a discarded all-reduce of the same size during the CPU step (cost of a concurrent all-reduce)
#   TPJOIN=5  control without the MoE all-reduce (wrong outputs; times the all-reduce on the critical path)
#   TPJOIN=6  adaptive switch: early reduction up to EARLYMAX tokens (default 8, as both hosts called for), today's order above
#   NGPU GPU experts per layer; METHOD kt-kernel's CPU-expert method (BF16 for Qwen3-30B-A3B, FP8 for the FP8 checkpoint).
#   GI=<max tokens> decode steps up to this many tokens use the GPU-initiated path. GRAPH=full|breakable|eager.
# Environment (no defaults for paths):
#   MODEL        checkpoint directory, also the CPU experts' weight path (Qwen3-30B-A3B in BF16, or
#                Qwen3-235B-A22B-Instruct-2507-FP8 with METHOD=FP8 for sessions Q and R)
#   SGLANG_ROOT  this SGLang tree (its python/ directory goes on PYTHONPATH)
#   KT_SITE_DIR  kt-kernel build (kt_kernel package)
#   GI_SITE_DIR  directory with kt_gi_mailbox (TPJOIN=0)
#   MC_SITE      directory with kt_mc_join (TPJOIN >= 1)
#   ONECCL_ROOT  oneCCL 2022.1.2 (lib/libccl.so.*), preloaded for TP > 1 so that the all-reduce records into XPU graphs
set -u
: "${MODEL:?set MODEL}" "${SGLANG_ROOT:?set SGLANG_ROOT}" "${KT_SITE_DIR:?set KT_SITE_DIR}"
export PYTHONNOUSERSITE=1 RenderCompressedBuffersEnabled=0
export PYTHONPATH=$SGLANG_ROOT/python:$KT_SITE_DIR:${GI_SITE_DIR:-}:${MC_SITE:-}
# kt-kernel's stream bridge for steps above GI tokens, and its hand-off threads' spin before they park.
export KT_XPU_BRIDGE=${KT_XPU_BRIDGE:-l0} KT_HANDOFF_SPIN_US=${KT_HANDOFF_SPIN_US:-2000}
CARDS=${CARDS:-0,1} TP=${TP:-2} NGPU=${NGPU:-24} METHOD=${METHOD:-BF16} PORT=${PORT:-31250} THREADS=${THREADS:-120}
GRAPH=${GRAPH:-full} GI=${GI:-64} TPJOIN=${TPJOIN:-0}
if [ "$GRAPH" = breakable ]; then
  GRAPH_ARGS="--cuda-graph-backend-decode breakable --cuda-graph-bs-decode 1 2 4 8 16 --disable-prefill-cuda-graph"
elif [ "$GRAPH" = full ]; then
  GRAPH_ARGS="--cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16 --disable-prefill-cuda-graph"
else
  GRAPH_ARGS="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
fi
export ZE_AFFINITY_MASK=$CARDS SGLANG_KT_GPU_INITIATED_MAX_TOKENS=$GI
[ "$TPJOIN" = 1 ] && export SGLANG_KT_ENABLE_TP_JOIN=1
[ "$TPJOIN" = 2 ] && export SGLANG_KT_ENABLE_TP_JOIN=1 SGLANG_KT_USE_EARLY_ALL_REDUCE=1 SGLANG_KT_EARLY_ALL_REDUCE_MAX_TOKENS=0
[ "$TPJOIN" = 3 ] && export SGLANG_KT_ENABLE_TP_JOIN=1 SGLANG_KT_USE_TP_JOIN_HANDOFF=1
[ "$TPJOIN" = 4 ] && export SGLANG_KT_ENABLE_TP_JOIN=1 SGLANG_KT_USE_TP_JOIN_HANDOFF=1 SGLANG_TEST_KT_CONCURRENT_ALL_REDUCE=1
[ "$TPJOIN" = 5 ] && export SGLANG_KT_ENABLE_TP_JOIN=1 SGLANG_KT_USE_TP_JOIN_HANDOFF=1 SGLANG_TEST_KT_SKIP_MOE_ALL_REDUCE=1
[ "$TPJOIN" = 6 ] && export SGLANG_KT_ENABLE_TP_JOIN=1 SGLANG_KT_USE_EARLY_ALL_REDUCE=1 SGLANG_KT_EARLY_ALL_REDUCE_MAX_TOKENS=${EARLYMAX:-8}
if [ "$TP" -gt 1 ]; then
  : "${ONECCL_ROOT:?set ONECCL_ROOT}"
  export LD_PRELOAD=$ONECCL_ROOT/lib/libccl.so.2:$ONECCL_ROOT/lib/libccl.so.1:$ONECCL_ROOT/lib/libccl_legacy.so CCL_ROOT=$ONECCL_ROOT
fi
ulimit -c 0
exec python -m sglang.launch_server --model-path "$MODEL" --device xpu --tp $TP --host 127.0.0.1 --port $PORT \
  --kt-method $METHOD --kt-weight-path "$MODEL" --kt-num-gpu-experts $NGPU \
  --kt-cpuinfer $THREADS --kt-threadpool-count ${POOLS:-2} \
  $GRAPH_ARGS --context-length 8192 --max-running-requests 16 --trust-remote-code ${EXTRA:-}
