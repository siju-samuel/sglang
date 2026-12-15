# Early reduction for tensor-parallel hybrid MoE on Intel XPU

Supplementary code for "Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU
Tensor-Parallel Hybrid Inference". With TP > 1 and the CPU experts on a Xeon (kt-kernel), the GPUs all-reduce their
partial MoE outputs while the CPU experts run. Rank 0's proxy thread then writes only the CPU output, and a done word
after it, into every GPU's memory through the mapped BAR, and each GPU adds that output from its own memory. The
all-reduce no longer waits for the CPU step.

This is a research prototype. It runs on Intel Arc Pro B60 GPUs with a two-socket Xeon host, PyTorch XPU, oneCCL
2022.1.2 and oneAPI 2026.1.

## Files

| File | What it is |
|---|---|
| `kt_mc_join.sycl` | The extension (`kt_mc_join`): the CPU proxy, the hand-off kernels, host reduction (kFused), early reduction (`early_ar`), parallel delivery helpers, keep-warm threads, statistics, and bit-exact test kernels (`gen_partial`, `verify`). |
| `build.sh` | Builds the extension with icpx through `torch.utils.cpp_extension` into a site directory. |
| `mc_probe.py` | Microbenchmark: every design per layer over 48 layers (phase V is bit-exact verification, T is the regime grid, X is the crossover sweep). |
| `mc_probe_par.py` | Same, plus parallel delivery (`earlypar_*`: one writer thread per other GPU). |
| `mc_probe_cost.py` | Same, plus the host-core cost of the delivery variants (`ep_*`, from `MC_EP`) and the stand-in for the attention all-reduce (`MC_ATTN_AR=1`). |
| `symm/one_shot_all_reduce.py` | Triton one-shot all-reduce over XPU symmetric memory, as in SGLang PR #43060 (the `*_symm` modes). |
| `run_probe2.sh`, `run_cost2.sh`, `run_par.sh` | Run the probes (preload oneCCL, pin cards, apply a timeout). |
| `e2e/serve_mc.sh` | Launches the SGLang server with the hybrid MoE path that `TPJOIN` selects (see the switches below). |
| `e2e/measure_d.sh` | One end-to-end launch: greedy text, batch-1 TPOT, the decode step at batch 8 and 16, optional GSM8K. |
| `e2e/tpot_probe.py`, `e2e/conc_probe.py` | Batch-1 TPOT and batch-B decode step against a running server. |
| `run_e2e_f.sh`, `run_e2e_g.sh` | End-to-end sessions F and G (Williams-ordered rounds of the arms described in each script). |

The SGLang side of this branch adds the following, under `python/sglang/srt/`:
- `environ.py`: the switches.
- `layers/moe/kt_ep_wrapper.py`: the GPU-initiated hand-off, the TP join, early reduction and the control.
- `models/qwen3_moe.py`: skips the layer's all-reduce when the join has already reduced the output.
- `model_executor/runner_backend/breakable_cuda_graph_backend.py`: dataclass outputs in breakable graphs, with a
  unit test.

## Dependencies

- **kt-kernel** with the XPU backend and the direct entry point (`forward_entry`) from kvcache-ai/ktransformers pull
  request 2251, branch `feat/kt-kernel-xpu-backend`. The measurements used commit `4fc5ba5`. The branch is being split
  into smaller pull requests, so build from that commit. The decode split (`KT_DECODE_N_SPLIT=64`,
  `KT_DECODE_N_SPLIT_DOWN=0`) and the hand-off spin (`KT_HANDOFF_SPIN_US`) come from the same commit.
- **GPU-initiated hand-off** (today's path in session F, `TPJOIN=0`): the `kt_gi_mailbox` module and SGLang's
  `SGLANG_KT_GPU_INITIATED_*` path, as in SGLang pull request 54308.
- **oneCCL 2022.1.2**, preloaded through `ONECCL_ROOT` for TP > 1, so that the all-reduce records into XPU graphs.
- Qwen3-30B-A3B (BF16) as the model and the CPU experts' weight path.

## Build

```bash
source <oneAPI>/setvars.sh          # icpx, Level Zero loader
./build.sh /path/to/mc_site         # writes /path/to/mc_site/kt_mc_join.so
export MC_SITE=/path/to/mc_site
```

## Switches

SGLang (environment, `sglang.srt.environ.envs`):

| Variable | Effect |
|---|---|
| `SGLANG_KT_GPU_INITIATED_MAX_TOKENS` | GPU-initiated hand-off for every batch of up to this many tokens (64 in the paper; 0, the default, keeps the host-orchestrated bridge). |
| `SGLANG_KT_GPU_INITIATED_MAX_POLLS` | Bound on the GPU's wait (default 4,000,000 polls, which the paper's runs used). |
| `SGLANG_KT_ENABLE_TP_JOIN` | TP > 1: the MoE output goes through `kt_mc_join` (host reduction). |
| `SGLANG_KT_USE_EARLY_ALL_REDUCE` | With the join: early reduction. |
| `SGLANG_KT_USE_TP_JOIN_HANDOFF` | With the join: the control (today's order through the join's proxy: rank 0 adds the CPU output, then the all-reduce). |
| `SGLANG_TEST_KT_CONCURRENT_ALL_REDUCE` | Test only, with the control: also all-reduce a copy of the GPU partial during the CPU step and discard it. |

The extension (environment, read at `create` or at load):

| Variable | Effect |
|---|---|
| `KT_MC_PROXY_CPU` | Proxy core per rank (comma list, one entry per rank). |
| `KT_MC_REDUCER_CPU` | Host reduction's reducer core (default: the proxy's core plus 2). `KT_MC_NO_REDUCER` disables the reducer. |
| `KT_MC_KEEPWARM_CPUS`, `KT_MC_KEEPWARM_PAUSE_US` | Keep-warm helper cores and their pause. |
| `KT_MC_WRITER_CPUS` | Parallel delivery's helper cores (none by default). |
| `KT_MC_WRITER_MODE` | `claim` (helpers claim GPUs per layer) or static owners. |
| `KT_MC_WRITER_WAIT` | `spin` (default), `umwait`, `arm` or `predict` (`arm` and `predict` need `claim`). |
| `KT_MC_WRITER_NAP_US`, `KT_MC_WRITER_MARGIN_US`, `KT_MC_WRITER_IDLE_US`, `KT_MC_WRITER_MIN_TOKENS` | Sleeping helpers' timing (defaults 20, 15, 1000, 2). |
| `KT_MC_VEC_COPY` | 16-byte copies in the dispatch kernel and today's add (1), the dispatch kernel only (2) or the add only (3); unset or 0 means element-wise. |
| `KT_MC_PLAIN_STORES=1` | Ablation: cached stores instead of non-temporal ones. |
| `KT_MC_SPIN_US`, `KT_MC_STANDIN_TOUCH_MB`, `KT_MC_DEBUG` | Proxy spin before it waits; the stand-in's memory touch; the copy-time breakdown. |
| `KT_MC_STATS_FILE` | Writes per-rank statistics (`.rankN`) at shutdown. |

## Microbenchmarks

```bash
export MC_SITE=... ONECCL_ROOT=...
# bit-exact check of every design on two GPUs, 16 tokens
MC_V_N=16 CARDS=0,1 ./run_probe2.sh results/v2 --world 2 --phase V --layers 48 --viters 100
# host-core cost of the delivery variants on four GPUs, with the attention stand-in
MC_ATTN_AR=1 ./run_cost2.sh q4 4 0,1,2,3 T --tns 1,4,16 --tcpus 100,170 --tgraphs 1
# scaling with parallel delivery on 2, 4 and 6 GPUs
CARDS2=0,1 CARDS4=0,1,4,5 CARDS6=0,1,2,4,5,6 ./run_par.sh
```

Each probe writes `OUT.rankN.jsonl`, one JSON line per configuration and mode, holding the layer and step times, the
checked results (`bad`) and timeouts (`to`), and the join's statistics.

## End to end

```bash
export MODEL=/path/to/Qwen3-30B-A3B SGLANG_ROOT=/path/to/this/sglang KT_SITE_DIR=/path/to/kt_kernel_site \
       GI_SITE_DIR=/path/to/kt_gi_mailbox_site MC_SITE=... ONECCL_ROOT=...
CARDS=0,1,4,5 ./run_e2e_f.sh     # today's path, early reduction, control: six Williams-ordered rounds
CARDS=0,1,4,5 ./run_e2e_g.sh     # control, control + 16-byte copies, early + 16-byte copies, control + concurrent all-reduce
```

Every launch writes `e2e/results/TAG.json` and the join's statistics to `e2e/logs/stats_TAG.rank0`. The core
placement in the scripts assumes two 128-core sockets: kt-kernel's 120 threads run on 0–59 and 128–187, the proxies
on 124, 116, 252 and 244, and the keep-warm helpers on 120–123 and 248–251. Touch `STOP` to end a session before the
next launch.
