#!/bin/bash
# Build kt_mc_join (SYCL, icpx) as a PyTorch XPU extension. Usage: build.sh [SITE_DIR]   (default ./site)
# Needs the oneAPI DPC++ compiler (icpx) on PATH (e.g. source <oneAPI>/setvars.sh), PyTorch with XPU, and the
# Level Zero loader (-lze_loader). Put SITE_DIR on PYTHONPATH (MC_SITE in the run scripts).
set -eo pipefail
cd "$(dirname "$0")"
export CXX=icpx CC=icx
SITE=$(realpath -m "${1:-${MC_SITE:-./site}}")
mkdir -p "$SITE"
python - "$SITE" "$PWD/kt_mc_join.sycl" <<'PY'
import glob, os, shutil, sys
from torch.utils.cpp_extension import load
site, src = sys.argv[1], sys.argv[2]
bd = os.path.join(site, "_build")
shutil.rmtree(bd, ignore_errors=True)
os.makedirs(bd)
load(name="kt_mc_join", sources=[src], build_directory=bd, extra_cflags=["-O2"], extra_ldflags=["-lze_loader", "-lrt"], verbose=False)
so = glob.glob(os.path.join(bd, "kt_mc_join*.so"))[0]
shutil.copy(so, os.path.join(site, "kt_mc_join.so"))
print("built", os.path.join(site, "kt_mc_join.so"))
PY
