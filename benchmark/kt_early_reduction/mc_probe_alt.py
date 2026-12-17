#!/usr/bin/env python
"""Multi-card hybrid MoE join microbenchmark: the two simpler deliveries, against today's order and early
reduction (research prototype; derived from mc_probe_cost.py, for the final build).

  bcast_ccl / bcast_symm : early all-reduce of the GPU partials while the CPU step runs; then rank 0's GPU waits for
                           the CPU and reads its output from host memory as today's add does, and a second
                           all-reduce (rank 0: c, others: zeros) broadcasts it; every rank adds it.
  pullemu_ccl            : early all-reduce first; then EVERY rank's GPU waits for a CPU output in its own
                           process's host memory and adds it, as today's add does. Each rank has its own proxy and
                           stand-in CPU step, so the CPU output is already in each rank's host memory: a lower bound
                           on a pull design, without the cost of getting c from the CPU-expert process to the others.
No kernel here reads host memory other than the process's own USM host allocations (no imported memory).


ep_<name> modes: early reduction with a parallel-delivery variant from MC_EP="name:mode:wait:place:W,..." (mode static or
claim; wait spin, umwait or arm; place s0 = writers next to the proxy on socket 0, from MC_EP_CORES; W a count or A =
world - 1). Every join reports its threads' busy cores (thread CPU time / wall time) over the timed loop.


Each "step" is L MoE layers. Per layer and mode:
  ccl_only / symm_only : GPU work -> partial -> all-reduce (oneCCL / symmetric-memory one-shot). No CPU experts.
  gi_ccl / gi_symm     : today's design. Rank 0 hands the layer to the CPU proxy (dispatch), GPU work, partial,
                         waits for the CPU and adds its output (combine_add); then the all-reduce.
  gidev_ccl            : today's order (rank 0 adds the CPU output, then the all-reduce), but the CPU output is read
                         from device memory, where early reduction's proxy writes it (isolates t_d).
  fused_push / _pull   : rank 0 dispatches; every rank: GPU work, partial, publish_partial, wait_result. The CPU
                         proxy of rank 0 sums all partials + CPU output; every rank's proxy delivers the sum to its
                         card through the BAR (push) or host USM (pull).
  gi1 / fused1         : world 1 references (one card).
CPU expert work is a known pattern plus a spin of cpu_us; the GPU writes known partials, so `verify` checks every
element of every result bit-exactly (correctness phase).

Run:  ZE_AFFINITY_MASK=3,4 LD_PRELOAD=<oneCCL 2022.1.2 libs> python mc_probe.py OUT_PREFIX [--world 2] [--phase V|T|both]
"""
import argparse
import json
import os
import sys
import time

H = 2048
K = 8
MAXT = 16
MAX_POLLS = 1 << 23  # ~2 s: a missing done word becomes a counted timeout instead of an unbounded wait
def _card_numa():
    """NUMA node of each rank's card: ZE_AFFINITY_MASK indexes the xe devices in PCI order."""
    devs = sorted(os.listdir("/sys/bus/pci/drivers/xe"))
    devs = [d for d in devs if d.startswith("0000:")]
    mask = [int(c) for c in os.environ.get("ZE_AFFINITY_MASK", ",".join(map(str, range(len(devs))))).split(",")]
    return [int(open(f"/sys/bus/pci/drivers/xe/{devs[c]}/numa_node").read()) for c in mask]


# rank -> (main thread, proxy thread). The k-th rank on socket s gets main core BASE[s] - 20 k and its joins' proxies
# (and reducers) in the 18 cores above it, so the first rank of each socket keeps the cores of the two-card runs
# (100/102 and 228/230). Each socket has 128 cores (0-127, 128-255).
_BASE = {0: 100, 1: 228}
CPUS = {}
_seen = {0: 0, 1: 0}
for _r, _s in enumerate(_card_numa()):
    _c = _BASE[_s] - 20 * _seen[_s]
    _seen[_s] += 1
    CPUS[_r] = (_c, _c + 2)
# One core per join's proxy (and the reducer at proxy + 2), so idle joins never share a core with the active one.
PROXY = {"gi": 0, "push": 4, "paired": 8, "pullemu": 10, "early": 12, "earlypar": 16}


def _parse_ep():
    """MC_EP variants; cores on socket 0 handed out in order from MC_EP_CORES (default 20-79): proxy, then W writers."""
    lo, hi = (int(v) for v in os.environ.get("MC_EP_CORES", "20-79").split("-"))
    free = list(range(lo, hi + 1))
    out = []
    for spec in [s for s in os.environ.get("MC_EP", "").split(",") if s]:
        name, mode, wait, place, w = spec.split(":")
        nw = 7 if w == "A" else int(w)
        v = {"name": name, "mode": mode, "wait": wait, "place": place, "w": w, "proxy": free.pop(0)}
        v["wcpus"] = [free.pop(0) for _ in range(nw)]
        out.append(v)
    return out


EP = _parse_ep()
EP_BY = {f"ep_{v['name']}": v for v in EP}


def worker(rank, world, args, port):
    os.sched_setaffinity(0, {CPUS[rank][0]})
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "symm"))
    import kt_mc_join as mj
    from one_shot_all_reduce import one_shot_all_reduce, stage

    dev = torch.device(f"xpu:{rank}")
    torch.xpu.set_device(dev)
    if world > 1:
        dist.init_process_group(
            "xccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world, device_id=dev
        )

    def barrier():
        if world > 1:
            dist.barrier()
            torch.xpu.synchronize()

    def q():
        return torch.xpu.current_stream().sycl_queue

    tag = f"/ktmc_{port}"
    # Joins. kGi: rank 0 proxy runs CPU work; on rank 1 a counter-only join (no proxy).
    # MC_GI_PROXY (placement control): today's proxy on this core instead of its default one.
    gi_core = int(os.environ["MC_GI_PROXY"]) if (rank == 0 and os.environ.get("MC_GI_PROXY")) else CPUS[rank][1] + PROXY["gi"]
    j_gi = mj.create(q(), MAXT, H, K, rank, world, 0, rank == 0, "", False, True, gi_core, False)
    fused = {}
    if world > 1:
        # push / pull: direct (GPUs write partials into the segment; rank 0's proxy writes every card).
        # paired: v1, one proxy per rank meeting in the segment (CPU-to-CPU copies across sockets).
        # early: direct, no host reduction; the GPUs all-reduce their partials while the CPU step runs.
        want = args.modes.split(",")
        joins = []
        if any(m.startswith("fused") for m in want):
            joins.append(("push", True, True))
        if any(m.startswith("paired") for m in want):
            joins.append(("paired", True, False))
        if any(m.startswith("early_") or m == "gidev_ccl" for m in want):
            joins.append(("early", True, True))
        if any(m.startswith("earlypar") for m in want):
            joins.append(("earlypar", True, True))
        joins += [(f"ep_{v['name']}", True, True) for v in EP if f"ep_{v['name']}" in want]
        for name, push, direct in joins:
            shm = f"{tag}_{name}"
            early = name in ("early", "earlypar") or name.startswith("ep_")
            env = {}
            if name.startswith("ep_"):
                v = EP_BY[name]
                env = {"KT_MC_WRITER_CPUS": ",".join(map(str, v["wcpus"][: world - 1])), "KT_MC_WRITER_MODE": v["mode"],
                       "KT_MC_WRITER_WAIT": v["wait"]}
                pcore = v["proxy"]
            else:
                pcore = CPUS[0][1] + PROXY[name]
            if rank == 0:
                # Parallel delivery: one writer per other card, on that card's socket (core main + 19 of its rank).
                wcpus = os.environ.get("MC_WRITER_CPUS") or ",".join(str(CPUS[r][0] + 19) for r in range(1, world))
                if name == "earlypar":
                    env = {"KT_MC_WRITER_CPUS": wcpus}
                os.environ.update(env)
                fused[name] = mj.create(q(), MAXT, H, K, 0, world, 1, True, shm, True, push, pcore, direct, early)
                for k in ("KT_MC_WRITER_CPUS", "KT_MC_WRITER_MODE", "KT_MC_WRITER_WAIT"):
                    os.environ.pop(k, None)
            barrier()
            if rank != 0:
                fused[name] = mj.create(q(), MAXT, H, K, rank, world, 1, False, shm, False, push,
                                        CPUS[rank][1] + PROXY.get(name, 16), direct, early)
            barrier()
            if rank == 0:
                mj.connect(fused[name])
            barrier()
    else:
        fused["push"] = mj.create(q(), MAXT, H, K, 0, 1, 1, True, "", False, True, CPUS[0][1], False)
        fused["pull"] = mj.create(q(), MAXT, H, K, 0, 1, 1, True, "", False, False, CPUS[0][1], False)

    # Pull emulation: a world-1 hand-off join with its own proxy on every rank (own USM host memory only).
    j_pl = None
    if world > 1 and any(m.startswith("pullemu") for m in args.modes.split(",")):
        j_pl = mj.create(q(), MAXT, H, K, 0, 1, 0, True, "", False, True, CPUS[rank][1] + PROXY["pullemu"], False)
        barrier()

    # Symmetric-memory one-shot all-reduce (as in PR #43060).
    symm_ar = None
    if world > 1:
        import torch.distributed._symmetric_memory as symm

        nbytes = 2 * MAXT * H * 2
        sbuf = symm.empty(nbytes, dtype=torch.uint8, device=dev)
        hdl = symm.rendezvous(sbuf, dist.group.WORLD.group_name)
        peer_ptrs = torch.tensor([p - (1 << 64) if p >= (1 << 63) else p for p in hdl.buffer_ptrs],
                                 dtype=torch.int64, device=dev)
        s_counter = torch.zeros(1, dtype=torch.int32, device=dev)
        s_snap = torch.zeros(1, dtype=torch.int32, device=dev)
        staging = sbuf.view(torch.bfloat16)

        def symm_ar(t):
            flat = t.view(-1)
            stage(inp=flat, staging=staging, counter=s_counter, snapshot=s_snap)
            hdl.barrier()
            one_shot_all_reduce(
                peer_ptrs=peer_ptrs, out=flat, world_size=world, half_numel=staging.numel() // 2,
                counter=s_counter, snapshot=s_snap,
            )

    def ccl_ar(t):
        dist.all_reduce(t)



    gen = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn(MAXT, H, generator=gen).to(torch.bfloat16).to(dev)
    ids = torch.randint(0, 128, (MAXT, K), generator=gen).to(dev)
    wts = torch.rand(MAXT, K, generator=gen).to(dev)
    all_cols = {4096, 8192} | {int(v) for v in (args.tcols + "," + args.cols).split(",") if v and int(v) > 0}
    wg = {c: (torch.randn(H, c, generator=gen) * 0.01).to(torch.bfloat16).to(dev) for c in sorted(all_cols)}
    scratch = {c: torch.empty(MAXT, c, dtype=torch.bfloat16, device=dev) for c in sorted(all_cols)}
    yp = torch.empty(MAXT, H, dtype=torch.bfloat16, device=dev)
    yo = torch.empty(MAXT, H, dtype=torch.bfloat16, device=dev)
    # MC_ATTN_AR=1: every layer starts with an all-reduce that stands in for the attention block's (zeros, so the sum
    # stays zero); as in the model, the next layer's dispatch then waits until every rank has added this layer's
    # CPU output, so a design is charged for its LAST GPU's delivery, not rank 0's.
    attn_ar = os.environ.get("MC_ATTN_AR", "0") == "1" and world > 1
    ya = torch.zeros(MAXT, H, dtype=torch.bfloat16, device=dev)
    zb = torch.zeros(MAXT, H, dtype=torch.bfloat16, device=dev)  # broadcast buffer of bcast_*

    def make_step(mode, n, cols, check):
        yp_n, yo_n = yp[:n], yo[:n]
        if mode.startswith("ep_"):
            ar = ccl_ar
        else:
          ar = {"ccl_only": ccl_ar, "gi_ccl": ccl_ar, "early_ccl": ccl_ar, "gidev_ccl": ccl_ar, "earlypar_ccl": ccl_ar, "bcast_ccl": ccl_ar,
              "pullemu_ccl": ccl_ar}.get(mode, symm_ar)

        def work():
            if cols:
                torch.matmul(x[:n], wg[cols], out=scratch[cols][:n])

        def layer(l):
            if attn_ar:
                ccl_ar(ya[:n])
            if mode == "noar":  # timing reference: GPU work and partial, no communication at all
                mj.bump(q(), j_gi, 6)
                work()
                mj.gen_partial(q(), j_gi, yp_n.data_ptr(), n, l, rank, 6, 0)
            elif mode == "gi_noar":  # timing reference: today's hand-off without the all-reduce (wrong sum)
                if rank == 0:
                    mj.dispatch(q(), j_gi, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                else:
                    mj.bump(q(), j_gi, 0)
                work()
                mj.gen_partial(q(), j_gi, yp_n.data_ptr(), n, l, rank, 0, 0)
                if rank == 0:
                    mj.combine_add(q(), j_gi, yp_n.data_ptr(), n, MAX_POLLS)
            elif mode in ("ccl_only", "symm_only"):
                # Own counter (6): counter 0 is the CPU-request sequence the rank-0 proxy follows.
                mj.bump(q(), j_gi, 6)
                work()
                mj.gen_partial(q(), j_gi, yp_n.data_ptr(), n, l, rank, 6, 0)
                ar(yp_n)
                if check:
                    mj.verify(q(), j_gi, yp_n.data_ptr(), n, l, world, 2, 6, False)
            elif mode in ("gi_ccl", "gi_symm", "gi1"):
                if rank == 0:
                    mj.dispatch(q(), j_gi, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                else:
                    mj.bump(q(), j_gi, 0)
                work()
                mj.gen_partial(q(), j_gi, yp_n.data_ptr(), n, l, rank, 0, 0)
                if rank == 0:
                    mj.combine_add(q(), j_gi, yp_n.data_ptr(), n, MAX_POLLS)
                if world > 1:
                    ar(yp_n)
                if check:
                    mj.verify(q(), j_gi, yp_n.data_ptr(), n, l, world, 1, 0, True)
            elif mode in ("bcast_ccl", "bcast_symm"):
                # Early all-reduce, then rank 0 reads c from host memory (today's wait and add, into zeros) and a
                # second all-reduce broadcasts it (the other ranks contribute zeros); every rank adds it.
                if rank == 0:
                    mj.dispatch(q(), j_gi, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                else:
                    mj.bump(q(), j_gi, 0)
                work()
                mj.gen_partial(q(), j_gi, yp_n.data_ptr(), n, l, rank, 0, 0)
                ar(yp_n)
                zb_n = zb[:n]
                zb_n.zero_()
                if rank == 0:
                    mj.combine_add(q(), j_gi, zb_n.data_ptr(), n, MAX_POLLS)
                ar(zb_n)
                yp_n.add_(zb_n)
                if check:
                    mj.verify(q(), j_gi, yp_n.data_ptr(), n, l, world, 3, 0, True)
            elif mode == "pullemu_ccl":
                # Early all-reduce, then every rank waits for its own proxy's c in its own host memory and adds it.
                mj.dispatch(q(), j_pl, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                work()
                mj.gen_partial(q(), j_pl, yp_n.data_ptr(), n, l, rank, 0, 0)
                ar(yp_n)
                mj.combine_add(q(), j_pl, yp_n.data_ptr(), n, MAX_POLLS)
                if check:
                    mj.verify(q(), j_pl, yp_n.data_ptr(), n, l, world, 3, 0, True)
            elif mode == "gidev_ccl":
                j = fused["early"]
                mj.bump(q(), j, 3)
                if rank == 0:
                    mj.dispatch(q(), j, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                work()
                mj.gen_partial(q(), j, yp_n.data_ptr(), n, l, rank, 3, 0)
                if rank == 0:
                    mj.early_add(q(), j, yp_n.data_ptr(), n, MAX_POLLS)
                ar(yp_n)
                if check:
                    mj.verify(q(), j, yp_n.data_ptr(), n, l, world, 1, 3, True)
            elif mode in ("early_ccl", "early_symm", "earlypar_ccl", "earlypar_symm") or mode.startswith("ep_"):
                # All-reduce the GPU partials while the CPU step runs; then wait for this rank's done word and add the
                # CPU output that rank 0's proxy wrote into this rank's device memory.
                j = fused[mode] if mode.startswith("ep_") else fused["earlypar" if mode.startswith("earlypar") else "early"]
                mj.bump(q(), j, 3)
                if rank == 0:
                    mj.dispatch(q(), j, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                work()
                mj.gen_partial(q(), j, yp_n.data_ptr(), n, l, rank, 3, 0)
                ar(yp_n)
                mj.early_add(q(), j, yp_n.data_ptr(), n, MAX_POLLS)
                if check:
                    mj.verify(q(), j, yp_n.data_ptr(), n, l, world, 3, 3, True)
            else:  # fused_push / fused_pull / paired_push / fused1_push / fused1_pull
                j = join_of(mode)
                if rank == 0:
                    mj.dispatch(q(), j, l, x.data_ptr(), ids.data_ptr(), 64, wts.data_ptr(), n)
                work()
                mj.gen_partial(q(), j, yp_n.data_ptr(), n, l, rank, 3, 1)
                mj.publish_partial(q(), j, l, yp_n.data_ptr(), n)
                mj.wait_result(q(), j, yo_n.data_ptr(), n, MAX_POLLS)
                if check:
                    mj.verify(q(), j, yo_n.data_ptr(), n, l, world, 0, 3, True)

        def step():
            for l in range(args.layers):
                layer(l)

        return step

    def join_of(mode):
        if mode.startswith("ep_"):
            return fused[mode]
        if mode.startswith("paired"):
            return fused["paired"]
        if mode.startswith("earlypar"):
            return fused["earlypar"]
        if mode.startswith("pullemu"):
            return j_pl
        if mode.startswith("early") or mode == "gidev_ccl":
            return fused["early"]
        if mode.startswith("fused"):
            return fused["push" if mode.endswith("push") else "pull"]
        return j_gi

    def run(mode, n, cpu_us, cols, graph, iters, check):
        check = check and mode not in ("noar", "gi_noar")
        j = join_of(mode)
        for jj in [j_gi] + list(fused.values()) + ([j_pl] if j_pl is not None else []):
            mj.set_work(jj, 2, int(cpu_us * 1000))
        step = make_step(mode, n, cols, check)
        for _ in range(3):
            step()
        torch.xpu.synchronize()
        barrier()
        g = None
        if graph:
            g = torch.xpu.XPUGraph()
            with torch.xpu.graph(g):
                step()
            fn = g.replay
        else:
            fn = step
        for _ in range(5):
            fn()
        torch.xpu.synchronize()
        barrier()
        mj.reset_stats(j)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.xpu.synchronize()
            times.append(time.perf_counter() - t0)
        barrier()
        st = mj.stats(j)
        del g
        times.sort()
        med = times[len(times) // 2]
        return {
            "mode": mode, "n": n, "cpu_us": cpu_us, "cols": cols, "graph": graph, "iters": iters, "check": check,
            "rank": rank, "world": world, "cards": os.environ.get("ZE_AFFINITY_MASK", ""),
            "cpus": list(CPUS[rank]), "step_med_ms": med * 1e3, "step_p10_ms": times[len(times) // 10] * 1e3,
            "step_p90_ms": times[(9 * len(times)) // 10] * 1e3, "layer_med_us": med * 1e6 / args.layers,
            "stats": st, "ep": EP_BY.get(mode), "attn_ar": attn_ar,
        }

    EAGER_ONLY = ()
    GRAPH_ONLY = tuple(m for m in os.environ.get("MC_GRAPH_ONLY", "").split(",") if m)
    modes = (["noar", "ccl_only", "symm_only", "gi_noar", "gi_ccl", "gi_symm",
              "fused_push", "paired_push", "early_ccl", "early_symm", "gidev_ccl", "earlypar_ccl", "earlypar_symm", "bcast_ccl", "bcast_symm",
              "pullemu_ccl"]
             + [f"ep_{v['name']}" for v in EP] if world > 1
             else ["gi1", "fused1_push", "fused1_pull"])
    if args.modes:
        modes = [m for m in modes if m in args.modes.split(",")]
    results = []
    out = f"{args.out}.rank{rank}.jsonl"
    fh = open(out, "a")

    def emit(r):
        results.append(r)
        fh.write(json.dumps(r) + "\n")
        fh.flush()
        if rank == 0:
            s = r["stats"]
            print(f"{r['mode']:11s} n={r['n']:2d} cpu={r['cpu_us']:4d} cols={r['cols']:4d} g={r['graph']} "
                  f"chk={int(r['check'])} layer={r['layer_med_us']:7.1f}us step={r['step_med_ms']:6.2f}ms "
                  f"bad={s['bad']}/{s['checked']} to={s['dev_timeouts']}", flush=True)

    if args.phase in ("V", "both"):
        for graph in (1, 0):
            for mode in modes:
                if (graph and mode in EAGER_ONLY) or (not graph and mode in GRAPH_ONLY):
                    continue
                for cpu_us in (0, 50):
                    emit(run(mode, int(os.environ.get("MC_V_N", "4")), cpu_us, 4096, graph, args.viters, True))
    if args.phase in ("T", "both"):
        ints = lambda s: [int(v) for v in s.split(",") if v != ""]  # noqa: E731
        grid = [(m, n, c, cols, g) for g in ints(args.tgraphs) for n in ints(args.tns) for c in ints(args.tcpus)
                for cols in ints(args.tcols)
                for m in modes if not (g and m in EAGER_ONLY) and not (not g and m in GRAPH_ONLY)]
        for rep in range(args.reps):
            order = grid if rep % 2 == 0 else list(reversed(grid))
            for (m, n, c, cols, g) in order:
                r = run(m, n, c, cols, g, args.iters if g else max(10, args.iters // 4), False)
                r["rep"] = rep
                emit(r)
    if args.phase == "X":  # crossover: CPU step swept across the GPU work, graph only, mirrored reps
        grid = [(m, n, c, cols) for n in [int(v) for v in args.ns.split(",")]
                for cols in [int(v) for v in args.cols.split(",")]
                for c in [int(v) for v in args.cpus.split(",")] for m in modes if m not in EAGER_ONLY]
        for rep in range(args.reps):
            order = grid if rep % 2 == 0 else list(reversed(grid))
            for (m, n, c, cols) in order:
                r = run(m, n, c, cols, 1, args.iters, False)
                r["rep"] = rep
                emit(r)
    if args.phase == "I":  # idle cost: after a short active run of each design, its threads' busy cores over 2 s idle
        for mode in modes:
            r = run(mode, 4, 100, 0, 1, 20, False)
            j = join_of(mode)
            time.sleep(0.05)
            mj.reset_stats(j)
            time.sleep(2.0)
            st = mj.stats(j)
            emit({"mode": mode, "n": 4, "cpu_us": 100, "cols": 0, "graph": 1, "iters": 20, "check": False, "rank": rank,
                  "world": world, "cards": os.environ.get("ZE_AFFINITY_MASK", ""), "phase": "I", "stats": st,
                  "layer_med_us": r["layer_med_us"], "step_med_ms": r["step_med_ms"], "ep": EP_BY.get(mode),
                  "attn_ar": attn_ar})
            barrier()
    fh.close()
    barrier()
    mj.shutdown()  # (also stops the proxy threads)
    if world > 1:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--phase", default="both")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--viters", type=int, default=100)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--modes", default="")
    ap.add_argument("--ns", default="4")
    ap.add_argument("--cols", default="8192")
    ap.add_argument("--cpus", default="0,50,75,90,100,110,125,150,200")
    # T grid (defaults = the two-card paper grid)
    ap.add_argument("--tgraphs", default="1,0")
    ap.add_argument("--tns", default="1,4,16")
    ap.add_argument("--tcpus", default="0,25,100")
    ap.add_argument("--tcols", default="0,8192")
    args = ap.parse_args()
    import torch.multiprocessing as mp

    port = 29000 + os.getpid() % 2000
    if args.world == 1:
        worker(0, 1, args, port)
    else:
        mp.spawn(worker, args=(args.world, args, port), nprocs=args.world, join=True)


if __name__ == "__main__":
    main()
