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
| `mc_probe_alt.py` | Same, plus the two simpler deliveries: a broadcast of the CPU output by a second all-reduce (`bcast_*`), and a lower bound on a pull, every GPU reading the CPU output from its own process's host memory (`pullemu_ccl`). |
| `pullcopy/pullcopy.c`, `pullcopy/run.sh` | CPU only: the copy of the CPU output into the other processes' memory that a pull needs on this stack. |
| `run_probe2.sh`, `run_cost2.sh`, `run_par.sh`, `run_alt.sh` | Run the probes (preload oneCCL, pin cards, apply a timeout); `run_alt.sh` is session Y. |
| `e2e/serve_mc.sh` | Launches the SGLang server with the hybrid MoE path that `TPJOIN` selects (see the switches below). |
| `e2e/measure_d.sh` | One end-to-end launch: greedy text, batch-1 TPOT, the decode step at batch 8 and 16, optional GSM8K. |
| `e2e/tpot_probe.py`, `e2e/conc_probe.py` | Batch-1 TPOT and batch-B decode step against a running server. |
| `run_e2e_f.sh`, `run_e2e_g.sh` | End-to-end sessions F and G (Williams-ordered rounds of the arms described in each script). |
| `run_e2e_s.sh`, `run_e2e_x.sh` | Sessions S and X, the paper's main comparison on the two hosts (six balanced rounds; today's order, early reduction, the adaptive switch and the arm without the MoE all-reduce on two and four GPUs). |
| `run_e2e_x8.sh` | Session X8: the adaptive switch with a threshold of 8 tokens (`EARLYMAX=8`). |
| `run_e2e_q.sh` | Session Q: Qwen3-235B-A22B-Instruct-2507 in FP8 (`BIGMODEL`, kt-kernel `METHOD=FP8`), a model that needs the CPU on four GPUs. |
| `run_e2e_r.sh` | Session R: the same model with 40 GPU experts per layer (`NGPU`, `--mem-fraction-static 0.9`) and the router's expert choices replayed from one recorded table in every arm (records the table first if it is missing); today's order, early reduction, the switch at 8 tokens and the arm without the MoE all-reduce in a four-round Williams square. |
| `run_replay_smoke.sh` | The routing replay's smoke test: records a Qwen3-30B-A3B table in an eager launch on two GPUs, then replays it in today's order and early reduction. |
| `run_e2e_h.sh` | Session H: SGLang's default host-orchestrated kt hand-off (`GI=0`, breakable graphs) against today's order through the join, one launch each on two and four GPUs. |
| `run_srv_x3.sh`, `e2e/measure_srv.sh` | Session V: serving at 0.5 and 2 requests per second and GSM8K, three rounds of a Latin square. |
| `run_gsm_x.sh` | The single GSM8K runs on four GPUs with the sessions' build. |
| `e2e/host_sampler.py` | Logs once a second the expert, proxy and uncore clocks, other processes that hold a GPU and the load of the cores the run does not use. |
| `paper/make_*.py` | Turn the result files into the paper's numbers and tables (`MC_DATA` points at the measurement tree; `make_numbers.py` runs the others). |

The SGLang side of this branch adds the following, under `python/sglang/srt/`:
- `environ.py`: the switches.
- `layers/moe/kt_ep_wrapper.py`: the GPU-initiated hand-off, the TP join, early reduction and the control.
- `model_executor/forward_batch_info.py`: at prefill, registers each request's prompt-hash offset for the routing
  replay (`SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST`, test only).
- `models/qwen3_moe.py`: skips the layer's all-reduce when the join has already reduced the output (the same
  change in `models/mixtral.py` was not used in the paper).
- `layers/moe/fused_moe_triton/layer.py`: does not load the CPU experts' weights onto the GPUs (kt-kernel loads them
  from the checkpoint).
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
- Qwen3-30B-A3B (BF16) as the model and the CPU experts' weight path (sessions S, X, V, H, S8, X8 and the
  microbenchmarks).
- Qwen3-235B-A22B-Instruct-2507-FP8 (128x128 blocks) and kt-kernel's FP8 method for its CPU experts (sessions Q and
  R).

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
| `SGLANG_KT_EARLY_ALL_REDUCE_MAX_TOKENS` | With early reduction: batches above this many tokens take today's order, chosen when each batch size's graph is captured (the adaptive switch; default 8, which the end-to-end sessions support; 0: early reduction for every batch the path takes, as the paper's early-reduction arm `TPJOIN=2` sets). |
| `SGLANG_TEST_KT_CONCURRENT_ALL_REDUCE` | Test only, with the control: also all-reduce a copy of the GPU partial during the CPU step and discard it. |
| `SGLANG_TEST_KT_SKIP_MOE_ALL_REDUCE` | Test only, with the control: skip the MoE all-reduce (wrong outputs), to time it on the critical path. |
| `SGLANG_TEST_KT_RECORD_ROUTING` | Test only (eager decode, TP rank 0): write the router's expert choices of the first `SGLANG_TEST_KT_RECORD_ROUTING_ROWS` (1024) tokens of forwards of up to 64 tokens (almost all decode steps) of every MoE layer to this file, a `[layers, rows, top-k]` int32 tensor. |
| `SGLANG_TEST_KT_REPLAY_ROUTING` | Test only: replace the router's expert choices with that table's, row (position + 977 x token index) mod rows, so that every arm does the same expert work at batch size 1 (the first run of session R, TAG r1); the outputs are then not the model's. |
| `SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST` | Test only, with the above: take row (position + a hash of the request's prompt) mod rows instead, so that a token's experts do not depend on the order of the requests in the batch and every arm does the same expert work at every batch size (session R, TAG r2). |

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
# session Y: the two simpler deliveries (broadcast, pull lower bound) with the attention stand-in and sleeping helpers
CARDS2=0,4 CARDS4=0,1,4,5 CARDS6=0,1,4,5,6,7 ./run_alt.sh
pullcopy/run.sh 2.0 > results/alt/pullcopy.txt   # the copy a pull needs (CPU only; argument: TSC frequency in GHz)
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

The final sessions use build v19 of the extension (this `kt_mc_join.sycl`) with `KT_MC_VEC_COPY=1`:

```bash
export SGLANG_ROOT=... KT_SITE_DIR=... MC_SITE=... ONECCL_ROOT=... MODEL=/path/to/Qwen3-30B-A3B PYTHON=python
TAG=s2 ./run_e2e_s.sh                        # session S (Xeon 6980P core layout)
TAG=x2 ./run_e2e_x.sh                        # session X (Xeon 8592+ core layout, four NUMA nodes)
TAG=x8 EARLYMAX=8 ONLY="tp4_adapt_e24:0w tp4_ctlv_e24:1 tp4_earlyv_e24:1 tp4_adapt_e24:1 tp4_earlyv_e24:2 tp4_adapt_e24:2 tp4_ctlv_e24:2 tp4_adapt_e24:3 tp4_ctlv_e24:3 tp4_earlyv_e24:3" ./run_e2e_x8.sh  # session X8, as run
TAG=v3 ./run_srv_x3.sh                       # session V
BIGMODEL=/path/to/Qwen3-235B-A22B-Instruct-2507-FP8 TAG=b1 ONLY="..." ./run_e2e_q.sh   # session Q
BIGMODEL=/path/to/Qwen3-235B-A22B-Instruct-2507-FP8 TAG=r2 NGPU=40 RPX=SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST=1 ./run_e2e_r.sh  # session R (records e2e/routing/qwen3_235b_fp8.pt if missing)
BIGMODEL=/path/to/Qwen3-235B-A22B-Instruct-2507-FP8 TAG=r1 NGPU=40 ./run_e2e_r.sh  # its first run, replay by index in the batch (R_TAG=r1 for make_numbers.py)
TAG=h1 ./run_e2e_h.sh                        # session H (Xeon 6980P core layout)
MC_DATA=$PWD python paper/make_numbers.py    # the paper's numbers from e2e/results and e2e/logs
```

Every launch writes `e2e/results/TAG.json` and the join's statistics to `e2e/logs/stats_TAG.rank0`. The core
placement in the scripts assumes two 128-core sockets: kt-kernel's 120 threads run on 0–59 and 128–187, the proxies
on 124, 116, 252 and 244, and the keep-warm helpers on 120–123 and 248–251 (Xeon 6980P: sessions S, H, S8 and the
microbenchmarks). The scripts of sessions X, V, X8, Q and R use the Xeon 8592+ layout given in each script's header
(two 64-core sockets, four NUMA nodes). Touch `STOP` to end a session before the
next launch.

### The paper's data

`data/measurements.tar.xz` holds the measurements behind every table and figure: the microbenchmark results
(`results/`), and for both hosts the end-to-end results (`e2e/results`, `e2e_emr/results`), the join's statistics and the
host sampler's logs (`e2e/logs`, `e2e_emr/logs`, `e2e_emr/diag`). Local paths and host names are replaced by `<local>`
and `<host>`, the sampler's records of other processes that held a GPU keep only their render nodes, and the generated text
in the result files is replaced by its hash (with the replayed routing, or without the all-reduce, the outputs are not
the model's; the generators only compare them), except the diagnostic launches' generated token ids (`e2e_emr/diag`),
which the generators compare. Server and run logs are not included. To regenerate the paper's numbers and tables from it:

```bash
mkdir measurements && tar -C measurements -xJf data/measurements.tar.xz
MC_DATA=$PWD/measurements B_MIN_ROUNDS=6 R_MIN_ROUNDS=4 python paper/make_numbers.py --final
```
