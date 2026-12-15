#!/bin/bash
# Run one microbenchmark probe on CARDS (ZE_AFFINITY_MASK; world 1 runs on the first card).
# Usage: run_probe2.sh OUT_PREFIX [probe args...]
#   MC_SITE   directory with the kt_mc_join build (build.sh)
#   MC_PROBE  mc_probe.py (default), mc_probe_par.py or mc_probe_cost.py
#   ONECCL_ROOT  oneCCL 2022.1.2, preloaded so that the all-reduce records into XPU graphs
#   TO        timeout in seconds (default 1500)
cd "$(dirname "$0")"
: "${MC_SITE:?set MC_SITE}" "${ONECCL_ROOT:?set ONECCL_ROOT}"
export PYTHONPATH=$MC_SITE PYTHONNOUSERSITE=1 RenderCompressedBuffersEnabled=0
export ZE_AFFINITY_MASK=${CARDS:-0,1}
C=$ONECCL_ROOT
ulimit -c 0
exec timeout -s KILL ${TO:-1500} env LD_PRELOAD=$C/lib/libccl.so.2:$C/lib/libccl.so.1:$C/lib/libccl_legacy.so CCL_ROOT=$C \
  python ${MC_PROBE:-mc_probe.py} "$@"
