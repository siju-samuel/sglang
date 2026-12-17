#!/usr/bin/env python3
"""Generate numbers.tex and the tab_*.tex / fig_*.tex inputs of the paper from the measurement files.

Sources (all under $MC_DATA):
  results/{G}_t.rank0.jsonl          regime grid, every mode in one session (graph + eager, mirrored reps)
  results/{G}_x.rank0.jsonl          crossover sweep (graph)
  results/{G}_v.rank{0,1}.jsonl      verification + design steps (graph + eager, n=4)
  results/{M}_t / {M}_v* .jsonl      model check: today's order reading c from device memory (gidev_ccl), eager early_ccl
  results/{A}_v_noreducer / _v_plain design-step variants that need a different build switch
  results/v5 / v6.rank0.jsonl        shared proxy core (before the fix) / one core per proxy
  e2e/results/{EA}_tp*_N.json        end-to-end session A (TP1, TP2 + all-reduce, TP2 join), stats from round 5 on
  e2e/results/{EB}_tp*_N.json        end-to-end session B (TP2 early, TP2 + all-reduce, TP2 join), all with stats
  e2e/results/f_*.json               GSM8K
Missing inputs print as ?? so that a draft still builds. --final clears the draft note.
"""
import argparse
import collections
import glob
import json
import os
import statistics as st

B = os.environ["MC_DATA"]  # the measurement tree: e2e/, e2e_emr/ and the microbenchmark results
P = os.path.dirname(os.path.abspath(__file__))
_T_START = __import__("time").time() - 1
ap = argparse.ArgumentParser()
ap.add_argument("--g", default="u", help="session of the grid, crossover and verification runs (final build)")
ap.add_argument("--a", default="u", help="session of the build-switch design steps (falls back to q2)")
ap.add_argument("--ea", default="q")
ap.add_argument("--eb", default="c")
ap.add_argument("--m", default="w", help="session of the model check (t_d) and of eager early reduction with oneCCL")
ap.add_argument("--p", default="p", help="scaling sessions <p>2, <p>4, <p>6 (all modes, one build)")
ap.add_argument("--q", default="qb", help="delivery-variant sessions <q>2, <q>4, <q>6 (with the attention all-reduce)")
ap.add_argument("--qf", default="qa", help="as --q, first claimed build (a fence per GPU, helpers at every size)")
ap.add_argument("--qc", default="qc", help="final build, one token (<qc>6)")
ap.add_argument("--q0", default="q", help="delivery-variant session without the attention all-reduce (<q0>6)")
ap.add_argument("--ec", default="k", help="end-to-end session with two and four GPUs")
ap.add_argument("--final", action="store_true")
args = ap.parse_args()
N = {}
L = 48


def load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def table(rows):
    t = collections.defaultdict(list)
    for r in rows:
        t[(r["graph"], r["n"], r["cpu_us"], r["cols"], r["mode"])].append(r["layer_med_us"])
    return {k: st.mean(v) for k, v in t.items()}


def f1(x):
    return "??" if x is None else f"{x:.1f}"


def f0(x):
    return "??" if x is None else f"{x:.0f}"


def pct(a, b):
    return 100 * (a - b) / b


def pcell(x, bold):
    v = f"{x:.1f}" if abs(x) < 1 else f"{x:.0f}"
    v = ("$-$" + v.lstrip("-")) if x < 0 else ("$+$" + v)
    v += r"\%"
    return r"\textbf{" + v + "}" if bold else v


G = args.g
T = table(load(f"{B}/results/{G}_t.rank0.jsonl"))


def g(gr, n, c, cols, m):
    return T.get((gr, n, c, cols, m))


def best(gr, n, c, cols, ms):
    v = [g(gr, n, c, cols, m) for m in ms]
    v = [x for x in v if x is not None]
    return min(v) if v else None


AR = ("gi_ccl", "gi_symm")
EARLY = ("early_ccl", "early_symm")


def tr(n):  # the join's host reduction on the GPU branch: join minus hand-off only, no CPU step, 8192-column GPU
    # work, plus t_d (the hand-off's add reads c from host memory, the join's from device memory)
    return g(1, n, 0, 8192, "fused_push") - g(1, n, 0, 8192, "gi_noar") + TD[n]


cpu_step = lambda x: x["cpu_ns"] / x["cpu_n"] / 1e3  # the proxy's CPU step (stand-in), per layer
host_after = lambda x: (x["total_ns"] - x["cpu_ns"]) / x["total_n"] / 1e3  # t_o: the proxy's work after it


class Sess:  # one microbenchmark session's grid (layer times and proxy statistics of rank 0)
    def __init__(self, tag):
        rows = load(f"{B}/results/{tag}_t.rank0.jsonl")
        self.T = table(rows)
        self.R = collections.defaultdict(list)  # per-run layer times, in file order
        for r in rows:
            self.R[(r["graph"], r["n"], r["cpu_us"], r["cols"], r["mode"])].append(r["layer_med_us"])
        self.S = collections.defaultdict(list)
        for r in rows:
            self.S[(r["graph"], r["n"], r["cpu_us"], r["cols"], r["mode"])].append(r["stats"])

    def g(self, gr, n, c, cols, m):
        return self.T.get((gr, n, c, cols, m))

    def s(self, gr, n, c, cols, m, f):
        v = [f(x) for x in self.S.get((gr, n, c, cols, m), [])]
        return st.mean(v) if v else None

    def floor0(self, n):
        return self.g(1, n, 0, 0, "noar")

    def ta(self, n):  # the all-reduce in a graph: oneCCL alone minus the floor, median of the six runs without GPU
        # work (the CPU step does not touch either mode, so c in {0, 25, 100} x two repetitions measure the same thing)
        rows = collections.defaultdict(list)
        for m in ("ccl_only", "noar"):
            for c in (0, 25, 100):
                rows[m] += self.R.get((1, n, c, 0, m), [])
        return st.median(a - b for a, b in zip(rows["ccl_only"], rows["noar"]))

    def to_at(self, n, c, cols):  # t_o in this configuration, from early reduction's own run
        return self.s(1, n, c, cols, "early_ccl", host_after)

    def stand(self, n):  # the stand-in's shortest CPU step: writing the known output
        return self.s(1, n, 0, 0, "gi_noar", cpu_step)

    def rt(self, n):  # the hand-off's round trip: hand-off only minus the floor minus the CPU step, no GPU work
        return self.g(1, n, 0, 0, "gi_noar") - self.floor0(n) - self.stand(n)

    def hgpu(self, n):  # the hand-off's cost with the GPU branch longer: hand-off only minus the floor
        return st.mean(self.g(1, n, c, 8192, "gi_noar") - self.g(1, n, c, 8192, "noar") for c in (0, 25))

    def td(self, n):  # today's add reading c from host memory instead of device memory, GPU branch longer
        return st.mean(self.g(1, n, c, 8192, "gi_ccl") - self.g(1, n, c, 8192, "gidev_ccl") for c in (0, 25))

    def to(self, n):
        return st.mean(self.s(1, n, 100, cols, "early_ccl", host_after) for cols in (0, 8192))

    def tg(self, n, c, cols):
        return self.g(1, n, c, cols, "noar") - self.floor0(n)

    def cpu_branch(self, n, c):  # t_c of the model: the CPU step (the stand-in writes its output, then spins)
        return max(c, self.stand(n))


U = Sess(G)
W = Sess(args.m)
TD = {n: W.td(n) for n in (1, 4, 16)}


def ta(n):
    return U.ta(n)


def early_cpu(n, c, cols):  # early reduction's CPU branch is the longer one: t_c + t_o >= t_g + t_a
    return U.cpu_branch(n, c) + U.to_at(n, c, cols) >= U.tg(n, c, cols) + U.ta(n)


def join_hidden(n, c, cols):  # the CPU branch also hides the host's sum: t_c + t_o >= t_g + max(t_a, t_r)
    return U.cpu_branch(n, c) + U.to_at(n, c, cols) >= U.tg(n, c, cols) + max(U.ta(n), tr(n))


CFG = [(n, c, cols) for n in (1, 4, 16) for c in (0, 25, 100) for cols in (0, 8192)]
ec = [k for k in CFG if early_cpu(*k)]
eg = [k for k in CFG if not early_cpu(*k)]
jh = [k for k in CFG if join_hidden(*k)]
jx = [k for k in CFG if not join_hidden(*k)]
assert set(jh) <= set(ec), (jh, ec)
bar = {k: best(1, *k, AR) for k in CFG}
ear = {k: best(1, *k, EARLY) for k in CFG}
jn = {k: g(1, *k, "fused_push") for k in CFG}
hd = {k: g(1, *k, "gi_noar") for k in CFG}
N["WinMin"] = f0(min(-pct(jn[k], bar[k]) for k in jh))
N["WinMax"] = f0(max(-pct(jn[k], bar[k]) for k in jh))
N["LoseMax"] = f0(max(pct(jn[k], bar[k]) for k in jx))
N["FloorGapMax"] = f1(max(jn[k] - hd[k] for k in jh))
N["EarlyWinMin"] = f0(min(-pct(ear[k], bar[k]) for k in ec))
N["EarlyWinMax"] = f0(max(-pct(ear[k], bar[k]) for k in ec))
N["EarlyCpuUsMin"] = f1(min(bar[k] - ear[k] for k in ec))
N["EarlyCpuUsMax"] = f1(max(bar[k] - ear[k] for k in ec))
N["EarlyWorkWinMin"] = f1(min(-pct(ear[k], bar[k]) for k in ec if k[2] == 8192))
N["EarlyWorkWinMax"] = f1(max(-pct(ear[k], bar[k]) for k in ec if k[2] == 8192))
N["EarlyGapMax"] = f1(max(ear[k] - hd[k] for k in ec))
N["EarlyJoinGapMax"] = f1(max(abs(ear[k] - jn[k]) for k in jh))
ew_all = [pct(ear[k], bar[k]) for k in CFG]
N["EarlyWorstPct"] = f"{max(ew_all):+.0f}"
N["EarlyWorstUs"] = f1(max(ear[k] - bar[k] for k in CFG))
egw = [k for k in eg if k[2] == 8192]  # the stand-in GPU work is the longer branch
ega = [k for k in eg if k[2] == 0]  # no GPU work, and the all-reduce is longer than the CPU step
assert ega and all(k[1] == 0 for k in ega), ega
N["NumArBound"] = {1: "one", 2: "two", 3: "three"}[len(ega)]
N["ArBoundTokens"] = " and ".join(str(k[0]) for k in ega)
N["EarlyGpuWinMin"] = f1(min(-pct(ear[k], bar[k]) for k in egw))
N["EarlyGpuWinMax"] = f1(max(-pct(ear[k], bar[k]) for k in egw))
N["EarlyGpuUsMin"] = f1(min(bar[k] - ear[k] for k in egw))
N["EarlyGpuUsMax"] = f1(max(bar[k] - ear[k] for k in egw))
N["EarlyGpuTdErrMax"] = f1(max(abs(bar[k] - ear[k] - TD[k[0]]) for k in egw))  # against t_d of the model session
N["EarlyArUsMin"] = f1(min(bar[k] - ear[k] for k in ega))
N["EarlyArUsMax"] = f1(max(bar[k] - ear[k] for k in ega))
N["EarlyArPctMax"] = f0(max(-pct(ear[k], bar[k]) for k in ega))
N["EarlyAllWinMin"] = f1(min(-pct(ear[k], bar[k]) for k in CFG))
N["EarlyAllWinMax"] = f0(max(-pct(ear[k], bar[k]) for k in CFG))
N["JoinOverEarlyMax"] = f0(max(pct(jn[k], ear[k]) for k in jx))
N["NumCfg"], N["NumEarlyCpu"], N["NumJoinHidden"] = str(len(CFG)), str(len(ec)), str(len(jh))
ar_g = [g(1, n, 0, 0, m) - g(1, n, 0, 0, "noar") for n in (1, 4, 16) for m in ("ccl_only", "symm_only")]
ar_e = [g(0, n, 0, 0, m) - g(0, n, 0, 0, "noar") for n in (1, 4, 16) for m in ("ccl_only", "symm_only")]
N["ArGraphMin"], N["ArGraphMax"] = f0(min(ar_g)), f0(max(ar_g))
N["ArEagerMin"], N["ArEagerMax"] = f0(min(ar_e)), f0(max(ar_e))
d = [g(1, n, 100, cols, "gi_ccl") - g(1, n, 100, cols, "gi_noar") for n in (1, 4, 16) for cols in (0, 8192)]
N["GiArOverGiUs"] = f"{min(d):.0f}--{max(d):.0f}"
N["TrOne"], N["TrFour"], N["TrSixteen"] = f0(tr(1)), f0(tr(4)), f0(tr(16))
N["TaOne"], N["TaFour"], N["TaSixteen"] = f0(ta(1)), f0(ta(4)), f0(ta(16))
# no CPU step, no GPU work: the early all-reduce overlaps the hand-off's own round trip
N["NoWorkEarly"], N["NoWorkToday"], N["NoWorkHand"] = (f1(best(1, 4, 0, 0, EARLY)), f1(best(1, 4, 0, 0, AR)),
                                                      f1(g(1, 4, 0, 0, "gi_noar")))
# eager
EG = ("gi_ccl", "gi_symm")
ew, ee = [], []
for k in CFG:
    if join_hidden(*k):
        b = best(0, *k, EG)
        ew.append(-pct(g(0, *k, "fused_push"), b))
        if g(0, *k, "early_symm") is not None:
            ee.append(-pct(g(0, *k, "early_symm"), b))
N["EagerWinMin"], N["EagerWinMax"] = f0(min(ew)), f0(max(ew))
N["EagerEarlyWinMin"], N["EagerEarlyWinMax"] = (f0(min(ee)), f0(max(ee))) if ee else ("??", "??")
N["EagerEarlyZero"] = f1(g(0, 4, 0, 0, "early_symm"))
N["EagerTodayZero"] = f1(best(0, 4, 0, 0, EG))

# tab_floor
lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\caption{The all-reduce alone: 48 layers with no CPU step and no stand-in GPU work, \us{} per layer (median of",
         r"100 graph replays or 25 eager runs, mean of two repetitions). Floor: no hand-off and no communication.}", r"\label{tab:floor}",
         r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{graph} & \multicolumn{3}{c}{eager}\\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"tokens & 1 & 4 & 16 & 1 & 4 & 16\\", r"\midrule"]
for m, lab in (("noar", "floor"), ("ccl_only", "oneCCL"), ("symm_only", "symm.")):
    cells = [f1(g(gr, n, 0, 0, m)) for gr in (1, 0) for n in (1, 4, 16)]
    lines.append(lab + " & " + " & ".join(cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_floor.tex", "w").write("\n".join(lines) + "\n")

# tab_grid
lines = [r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4.5pt}",
         r"\caption{Recorded graphs, 48 layers, \us{} per layer (mean of two mirrored repetitions of the median of 100",
         r"replays, all modes in one session). $t_c$: CPU step, never shorter than the stand-in's write of its output (\StandOne, \StandFour{} and \StandSixteen\us{} for 1, 4 and 16 tokens); GPU work: stand-in matrix product ($n=8192$) or none.",
         r"Best AR: the faster of hand-off + oneCCL and hand-off + symm. Early: the faster of the two early reductions.",
         r"Bold, early: its CPU branch is the longer one ($t_c+t_o\ge t_g+t_a$); host: host reduction, bold: the CPU branch also hides the",
         r"host's sum ($t_c+t_o\ge t_g+\max(t_a,t_r)$); terms of Section~\ref{sec:model} from this session, $t_o$ from each",
         r"configuration's early run, $t_d$ from Table~\ref{tab:model}.}",
         r"\label{tab:grid}", r"\begin{tabular}{@{}rrlrrrrrrrrr@{}}", r"\toprule",
         r" & & & & & \multicolumn{2}{c}{today's order} & \multicolumn{2}{c}{early} & & \multicolumn{2}{c}{vs best AR}\\",
         r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){11-12}",
         r"tokens & $t_c$ & GPU work & floor & hand-off only & oneCCL & symm & oneCCL & symm & host & early & host\\",
         r"\midrule"]
for n in (1, 4, 16):
    for c in (0, 25, 100):
        for cols in (0, 8192):
            k = (n, c, cols)
            be_, bj_ = early_cpu(*k), join_hidden(*k)
            lines.append(f"{n} & {c} & {'yes' if cols else 'none'} & {f1(g(1, *k, 'noar'))} & {f1(hd[k])} & "
                         f"{f1(g(1, *k, 'gi_ccl'))} & {f1(g(1, *k, 'gi_symm'))} & {f1(g(1, *k, 'early_ccl'))} & "
                         f"{f1(g(1, *k, 'early_symm'))} & {f1(jn[k])} & {pcell(pct(ear[k], bar[k]), be_)} & "
                         f"{pcell(pct(jn[k], bar[k]), bj_)}\\\\")
    if n != 16:
        lines.append(r"\addlinespace")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{P}/tab_grid.tex", "w").write("\n".join(lines) + "\n")

# tab_eager
lines = [r"\begin{table}[t]\centering\small",
         r"\caption{Eager execution, 4 tokens, no stand-in GPU work, \us{} per layer (median of 25 runs, mean of two",
         r"repetitions).}",
         r"\label{tab:eager}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"$t_c$ (\textmu s) & 0 & 25 & 100\\", r"\midrule"]
for m, lab in (("gi_noar", "hand-off only"), ("gi_ccl", "+ oneCCL"), ("gi_symm", "+ symm. one-shot"),
               ("early_symm", "early (symm.)"),
               ("fused_push", "join")):
    lines.append(lab + " & " + " & ".join(f1(g(0, 4, c, 0, m)) for c in (0, 25, 100)) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_eager.tex", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- model check (session M: t_d measured directly)
lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{2.8pt}",
         r"\caption{The model's terms and early reduction's saving over today's order, both with oneCCL, recorded graphs,",
         r"\us{} per layer, one session (mean of two mirrored repetitions). Hand-off: hand-off only minus the floor,",
         r"(a) without GPU work, less the stand-in's CPU step, and (b) with the GPU branch longer; $t_a$: oneCCL alone",
         r"minus the floor; $t_o$: the proxy's work after the CPU step; $t_d$: today's order minus the same path with $c$",
         r"read from device memory, GPU branch longer. CPU longer: $t_c=100$\us, predicted $t_a+t_d-t_o$. GPU longer:",
         r"8192-column GPU work, $t_c\in\{0,25\}$\us, predicted $t_d$.}",
         r"\label{tab:model}", r"\begin{tabular}{@{}rrrrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{hand-off} & & & & \multicolumn{2}{c}{CPU longer} & \multicolumn{2}{c}{GPU longer}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"tokens & (a) & (b) & $t_a$ & $t_o$ & $t_d$ & pred. & meas. & pred. & meas.\\", r"\midrule"]
err_c, err_g, margin = [], [], []
for n, nm in ((1, "One"), (4, "Four"), (16, "Sixteen")):
    td = TD[n]
    pc_ = W.ta(n) + td - W.to(n)
    mc_ = st.mean(W.g(1, n, 100, cols, "gi_ccl") - W.g(1, n, 100, cols, "early_ccl") for cols in (0, 8192))
    mg_ = st.mean(W.g(1, n, c, 8192, "gi_ccl") - W.g(1, n, c, 8192, "early_ccl") for c in (0, 25))
    err_c.append(abs(pc_ - mc_))
    err_g.append(abs(td - mg_))
    margin.append(pc_)
    N["Rt" + nm], N["To" + nm], N["Td" + nm], N["TaM" + nm] = f1(W.rt(n)), f1(W.to(n)), f1(td), f1(W.ta(n))
    N["Hgpu" + nm] = f1(W.hgpu(n))
    N["Pred" + nm + "Us"] = f1(pc_)
    lines.append(f"{n} & {f1(W.rt(n))} & {f1(W.hgpu(n))} & {f1(W.ta(n))} & {f1(W.to(n))} & {f1(td)} & {f1(pc_)} & "
                 f"{f1(mc_)} & "
                 f"{f1(td)} & {f1(mg_)}\\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_model.tex", "w").write("\n".join(lines) + "\n")
N["ModelCpuErrMax"], N["ModelGpuErrMax"] = f1(max(err_c)), f1(max(err_g))
# the model's saving max(t_c,t_g)+t_d+t_a - max(t_c+t_o, t_g+t_a) in every grid configuration of session M
errs = []
for (n, c, cols) in CFG:
    tc_, tg_ = W.cpu_branch(n, c), W.tg(n, c, cols)
    pred = max(tc_, tg_) + TD[n] + W.ta(n) - max(tc_ + W.to(n), tg_ + W.ta(n))
    errs.append(abs(pred - (W.g(1, n, c, cols, "gi_ccl") - W.g(1, n, c, cols, "early_ccl"))))
N["ModelAllErrMax"] = f1(max(errs))
N["ToMarginMin"] = f1(min(margin))
N["StandOne"], N["StandFour"], N["StandSixteen"] = f1(W.stand(1)), f1(W.stand(4)), f1(W.stand(16))
N["TrMinusTaOne"], N["TrMinusTaFour"], N["TrMinusTaSixteen"] = (f0(tr(1) - ta(1)), f0(tr(4) - ta(4)),
                                                               f0(tr(16) - ta(16)))
# eager early reduction against today's order, both with oneCCL (session M)
ed = {k: W.g(0, *k, "early_ccl") - W.g(0, *k, "gi_ccl") for k in CFG}
slow = [v for v in ed.values() if v > 0]
fast = [-v for v in ed.values() if v <= 0]
assert all(k[0] in (1, 4) and k[1] in (0, 25) for k, v in ed.items() if v > 0)  # the text says where it is slower
N["EagerCclSlowN"], N["EagerCclFastN"] = str(len(slow)), str(len(fast))
N["EagerCclSlowMin"], N["EagerCclSlowMax"] = f1(min(slow)), f1(max(slow))
N["EagerCclFastMin"], N["EagerCclFastMax"] = f1(min(fast)), f1(max(fast))
N["EagerCclPrefillMs"] = f1(max(slow) * L / 1e3)
assert all(W.g(0, 16, c, cols, "early_ccl") < W.g(0, 16, c, cols, "gi_ccl") for c in (0, 25, 100) for cols in (0, 8192))
chk2 = to2 = 0
for f in sorted(glob.glob(f"{B}/results/{args.m}_v*.rank*.jsonl")):
    for r in load(f):
        if r["mode"] == "gidev_ccl" and r["stats"].get("checked", 0) == 0:
            continue  # first run reported the wrong join's counters; rerun in {M}_v2
        chk2 += r["stats"].get("checked", 0)
        to2 += r["stats"].get("dev_timeouts", 0)
        assert r["stats"].get("bad", 0) == 0, (f, r["mode"])
assert to2 == 0
N["CheckSecond"] = f"{chk2:,}".replace(",", "{,}")

# ---------------------------------------------------------------- shared core (v5 -> v6)
def vrow(path, mode):
    for r in load(path):
        if r["mode"] == mode and r["graph"] == 1 and r["cpu_us"] == 50:
            return r
    return None


a, b = vrow(f"{B}/results/v5.rank0.jsonl", "fused_push"), vrow(f"{B}/results/v6.rank0.jsonl", "fused_push")
ga, gb_ = vrow(f"{B}/results/v5.rank0.jsonl", "gi_ccl"), vrow(f"{B}/results/v6.rank0.jsonl", "gi_ccl")
N["SharedCoreCpuUs"] = f1(a["stats"]["cpu_ns"] / a["stats"]["cpu_n"] / 1e3 - b["stats"]["cpu_ns"] / b["stats"]["cpu_n"] / 1e3)
N["SharedCoreJoinUs"], N["SepCoreJoinUs"] = f1(a["layer_med_us"]), f1(b["layer_med_us"])
N["SharedCoreGiUs"], N["SepCoreGiUs"] = f1(ga["layer_med_us"]), f1(gb_["layer_med_us"])

# ---------------------------------------------------------------- verification + design steps
checked = timeouts = 0
for f in sorted(glob.glob(f"{B}/results/{G}_v*.rank*.jsonl")):
    for r in load(f):
        checked += r["stats"].get("checked", 0)
        timeouts += r["stats"].get("dev_timeouts", 0)
        assert r["stats"].get("bad", 0) == 0, (f, r["mode"])
assert timeouts == 0, timeouts
N["CheckTotal"] = f"{checked:,}".replace(",", "{,}")
early_checked = sum(r["stats"].get("checked", 0) for f in glob.glob(f"{B}/results/{G}_v.rank*.jsonl") for r in load(f)
                    if r["mode"].startswith("early"))
N["CheckEarly"] = f"{early_checked:,}".replace(",", "{,}")
A = args.a if os.path.exists(f"{B}/results/{args.a}_v_noreducer.rank0.jsonl") else "q2"
N["AblSession"] = "same" if A == G else "other"


def qv(sess, name, mode, rank=0, c=50, gr=1):
    for r in load(f"{B}/results/{sess}_{name}.rank{rank}.jsonl"):
        if r["mode"] == mode and r["cpu_us"] == c and r["graph"] == gr:
            return r
    return None


def stat_us(r, k):
    if r is None or not r["stats"].get(k + "_n"):
        return None
    return r["stats"][k + "_ns"] / r["stats"][k + "_n"] / 1e3


N["NtCopyUs"] = f1(stat_us(qv(A, "v", "fused_push", 1), "copy"))
N["PlainCopyUs"] = f1(stat_us(qv(A, "v_plain", "fused_push", 1), "copy"))
rows = [("hand-off + oneCCL (today)", G, "v", "gi_ccl"), ("hand-off + symm.", G, "v", "gi_symm"),
        ("host: two proxies via shared memory", G, "v", "paired_push"),
        ("host: reduce after the CPU experts", A, "v_noreducer", "fused_push"),
        ("host reduction (reducer thread)", G, "v", "fused_push"),
        ("host reduction, ordinary stores", A, "v_plain", "fused_push"),
        ("early, oneCCL", G, "v", "early_ccl"), ("early, symm.", G, "v", "early_symm"),
        ("hand-off only (reference)", G, "v", "gi_noar")]
lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}",
         r"\caption{Design steps: recorded graphs, 4 tokens, 4096-column stand-in GPU work, \us{} per layer (median of",
         r"100 replays, one run, with the device check of every layer on, except in the hand-off-only reference). Last",
         r"column: rank 1's cross-socket copy of its 16\,KB partial.}",
         r"\label{tab:ablate}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r" & $t_c=0$ & $t_c=50$ & copy\\", r"\midrule"]
for lab, sess, src, mode in rows:
    r0, r50 = qv(sess, src, mode, 0, 0, 1), qv(sess, src, mode, 0, 50, 1)
    cp = stat_us(qv(sess, src, mode, 1, 50, 1), "copy") if mode in ("fused_push", "paired_push") else None
    lines.append(f"{lab} & {f1(r0['layer_med_us'] if r0 else None)} & {f1(r50['layer_med_us'] if r50 else None)} & "
                 f"{f1(cp) if cp is not None else '--'}\\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_ablate.tex", "w").write("\n".join(lines) + "\n")
for k, (sess, src, mode, c) in {
        "AblTodayZero": (G, "v", "gi_ccl", 0), "AblJoinZero": (G, "v", "fused_push", 0),
        "AblPlainZero": (A, "v_plain", "fused_push", 0), "AblNoRedZero": (A, "v_noreducer", "fused_push", 0),
        "AblNoRedFifty": (A, "v_noreducer", "fused_push", 50), "AblJoinFifty": (G, "v", "fused_push", 50),
        "AblTodayFifty": (G, "v", "gi_ccl", 50), "AblPairedFifty": (G, "v", "paired_push", 50),
        "AblEarlyZero": (G, "v", "early_ccl", 0), "AblEarlyFifty": (G, "v", "early_ccl", 50),
        "AblHandZero": (G, "v", "gi_noar", 0), "AblHandFifty": (G, "v", "gi_noar", 50)}.items():
    r = qv(sess, src, mode, 0, c, 1)
    N[k] = f1(r["layer_med_us"] if r else None)


def vdict(tag):
    d = {}
    for r in load(f"{B}/results/{tag}_v.rank0.jsonl"):
        d[(r["mode"], r["cpu_us"], r["graph"])] = r["layer_med_us"]
    return d


va, vb = vdict("r"), vdict(G)
diffs = {k: abs(vb[k] - va[k]) / va[k] * 100 for k in va if k in vb and k[2] == 1}
N["RepeatMaxPct"] = f0(max(v for k, v in diffs.items() if k[0] != "paired_push"))
N["RepeatPairedPct"] = f0(max(v for k, v in diffs.items() if k[0] == "paired_push"))

# ---------------------------------------------------------------- crossover
X2 = collections.defaultdict(list)
XW = collections.defaultdict(list)  # the proxy's write of the CPU output into every GPU (direct modes)
for r in load(f"{B}/results/{G}_x.rank0.jsonl"):
    X2[(r["n"], r["cpu_us"], r["mode"])].append(r["layer_med_us"])
    if r["stats"].get("reduce_n"):
        XW[(r["n"], r["cpu_us"], r["mode"])].append(r["stats"]["reduce_ns"] / r["stats"]["reduce_n"] / 1e3)
xm = lambda n, c, mode: st.mean(X2[(n, c, mode)]) if X2.get((n, c, mode)) else None
cpus = sorted({k[1] for k in X2 if k[0] == 4})
N["CrossGpuUs"] = f0(U.tg(4, 0, 8192))  # t_g: the stand-in GPU work without the floor
plot = [r"\begin{figure}[t]\centering", r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.92\columnwidth, height=5.2cm, xlabel={CPU step $t_c$ (\textmu s)}, ylabel={saving over today's order (\textmu s per layer)},",
        r"  legend style={at={(0.98,0.02)},anchor=south east,font=\scriptsize,draw=none,fill=none},",
        r"  xlabel style={font=\footnotesize}, ylabel style={font=\footnotesize}, ticklabel style={font=\footnotesize}]",
        r"\addplot[gray,thin,mark=none,forget plot] coordinates {(0,0) (200,0)};"]
style = {"gi_symm": "color=gpu!50,mark=triangle*",
         "fused_push": "color=cpu,mark=*", "early_ccl": "color=ok,mark=diamond*,thick",
         "gi_noar": "color=host,dashed,mark=none"}
lab = {"gi_symm": "today (symm.)", "fused_push": "host reduction",
       "early_ccl": "early reduction (oneCCL)", "gi_noar": "hand-off only (bound)"}
for m in ("gi_noar", "early_ccl", "gi_symm", "fused_push"):  # saving = today (oneCCL) - design
    pts = " ".join(f"({c},{xm(4, c, 'gi_ccl') - xm(4, c, m):.1f})" for c in cpus
                   if xm(4, c, m) is not None and xm(4, c, "gi_ccl") is not None) or "(0,0)"
    plot.append(rf"\addplot[{style[m]}, mark size=1.3pt] coordinates {{{pts}}};")
    plot.append(rf"\addlegendentry{{{lab[m]}}}")
plot += [r"\end{axis}", r"\end{tikzpicture}",
         r"\caption{CPU step swept across \CrossGpuUs\us{} of stand-in GPU work, 4 tokens, recorded graphs, 48 layers (mean",
         r"of two mirrored repetitions): each design's saving over today's order with oneCCL (above zero: faster). The",
         r"hand-off-only reference, which skips the all-reduce, bounds any reordering. Early reduction saves $t_d$ while the",
         r"GPU branch is the longer one and comes within $t_o$ of the bound once the CPU step is; the host reduction loses until",
         r"$t_c+t_o\ge t_g+t_r$.}",
         r"\label{fig:cross}", r"\end{figure}"]
open(f"{P}/fig_cross.tex", "w").write("\n".join(plot) + "\n")
lines = [r"\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}",
         r"\caption{Sweep of Figure~\ref{fig:cross} for 1, 4 and 16 tokens (8192-column stand-in GPU work, \us; $t_g$: floor with it minus floor without it).",
         r"Host reduction: its crossover with today's order, predicted ($t_g+t_r-t_a-t_d$, $t_d$ from Table~\ref{tab:model}) and measured (between the last swept CPU step at which the",
         r"host reduction is slower than the better all-reduce and the first at which it is faster; linear interpolation in parentheses).",
         r"Early: its gain over the",
         r"better all-reduce, the smallest over the sweep and the range at $t_c\ge150$.}",
         r"\label{tab:cross}", r"\begin{tabular}{@{}rrrrrrr@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{host-reduction crossover} & \multicolumn{2}{c}{early}\\",
         r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"tokens & $t_g$ & $t_r$ & predicted & measured & least & $t_c\ge150$\\", r"\midrule"]
gains_j, gains_e, worst_e, over = [], [], [], []
for n in (1, 4, 16):
    cs = sorted({k[1] for k in X2 if k[0] == n})
    bm = {c: min(xm(n, c, "gi_ccl"), xm(n, c, "gi_symm")) for c in cs}
    em = {c: min(v for v in (xm(n, c, "early_ccl"), xm(n, c, "early_symm")) if v is not None) for c in cs}
    win = [c for c in cs if xm(n, c, "fused_push") < bm[c]]
    first = min(win) if win else None
    prev = max([c for c in cs if first is not None and c < first], default=None)
    meas = f"{prev}--{first}" if first is not None and prev is not None else "??"
    dj = {c: xm(n, c, "fused_push") - bm[c] for c in cs}
    interp = prev + (first - prev) * dj[prev] / (dj[prev] - dj[first])
    pred_x = U.tg(n, 0, 8192) + tr(n) - U.ta(n) - TD[n]
    over.append(pred_x - interp)
    gt = g(1, n, 0, 8192, "noar")
    w = min(bm[c] - em[c] for c in cs)
    ge = [bm[c] - em[c] for c in cs if c >= 150]
    gains_e += ge
    gains_j += [bm[c] - xm(n, c, "fused_push") for c in cs if c >= 150]
    worst_e.append(w)
    lines.append(f"{n} & {f0(U.tg(n, 0, 8192))} & {f0(tr(n))} & {f0(pred_x)} & {meas} ({interp:.0f}) & {w:.1f} & "
                 f"{min(ge):.1f}--{max(ge):.1f}\\\\")
    N[{1: "CrossOne", 4: "CrossFour", 16: "CrossSixteen"}[n]] = meas
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_cross.tex", "w").write("\n".join(lines) + "\n")
N["CrossGainMin"], N["CrossGainMax"] = f1(min(gains_j)), f1(max(gains_j))
N["CrossEarlyGainMin"], N["CrossEarlyGainMax"] = f1(min(gains_e)), f1(max(gains_e))
one = [min(xm(1, c, "gi_ccl"), xm(1, c, "gi_symm")) - min(xm(1, c, "early_ccl"), xm(1, c, "early_symm"))
       for c in sorted({k[1] for k in X2 if k[0] == 1}) if c >= 150]
N["MicroOneMin"], N["MicroOneMax"] = f1(min(one)), f1(max(one))
N["CrossEarlyLeast"] = f1(min(worst_e))
behind = max(((min(v for v in (xm(n, c, "early_ccl"), xm(n, c, "early_symm")) if v is not None) - xm(n, c, "fused_push"), n, c)
              for n in (1, 4, 16) for c in sorted({k[1] for k in X2 if k[0] == n})))
assert behind[1] == 16, behind
N["CrossBehindUs"], N["CrossBehindCpu"] = f1(behind[0]), str(behind[2])
N["CrossRuleErrMax"] = f0(max(abs(x) for x in over))
xw = lambda n, c, m: st.mean(XW[(n, c, m)])
others = [xw(16, c, "early_ccl") for c in sorted({k[1] for k in XW if k[0] == 16}) if c != behind[2]]
N["CrossBehindWriteUs"] = f1(xw(16, behind[2], "early_ccl"))
N["CrossNormWriteMin"], N["CrossNormWriteMax"] = f1(min(others)), f1(max(others))
N["CrossJoinWriteUs"] = f1(xw(16, behind[2], "fused_push"))
assert all(st.mean(XW[(n, c, "early_ccl")]) < 1.2 * st.mean(XW[(n, 0, "early_ccl")])
           for n in (1, 4) for c in sorted({k[1] for k in XW if k[0] == n}))


# ---------------------------------------------------------------- end to end
def mc_windows(path):
    rows = [json.loads(l) for l in open(path, errors="replace") if l.strip().startswith("{")] if os.path.exists(path) else []
    out = []
    for p, d in zip(rows, rows[1:]):
        dn = d["served"] - p["served"]
        if dn == 128 * L:
            out.append((d["cpu_us"] * d["served"] - p["cpu_us"] * p["served"]) / dn)
    return out


def gi_windows(path):
    rows = [json.loads(l) for l in open(path, errors="replace") if l.strip().startswith("{")] if os.path.exists(path) else []
    out = []
    for p, d in zip(rows, rows[1:]):
        dn = d["served"] - p["served"]
        if dn == 128 * L:
            out.append((d["cpu_ns"] - p["cpu_ns"]) / dn / 1e3)
    return out


def session(tag):
    E = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{B}/e2e/results/{tag}_tp*_*.json")):
        d = json.load(open(f))
        if "error" in d:
            continue
        arm, rnd = d["tag"][len(tag) + 1:].rsplit("_", 1)
        tpot = (d["bs1_math"]["tpot_ms"] + d["bs1_general"]["tpot_ms"]) / 2
        w = (mc_windows(f"{B}/e2e/logs/stats_{d['tag']}.rank0") if arm.endswith(("join", "early"))
             else gi_windows(f"{B}/e2e/logs/gistats_{d['tag']}"))
        cpu = st.mean(w) if w else None
        E[arm].append({"r": int(rnd), "tpot": tpot, "cpu": cpu, "rest": tpot - L * cpu / 1e3 if cpu else None})
    return E


EA, EB = session(args.ea), session(args.eb)


def med(E, arm, key, only_stats=False):
    v = [x[key] for x in E.get(arm, []) if x[key] is not None and (not only_stats or x["cpu"] is not None)]
    return (st.median(v), min(v), max(v), len(v)) if v else (None, None, None, 0)


ARMS = (("tp1_gi", "1 GPU, hand-off"), ("tp2_giar", "today's order"),
        ("tp2_join", "host reduction"), ("tp2_early", "early reduction"))
lines = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{1.8pt}",
         r"\caption{Qwen3-30B-A3B, batch size 1: ms per output token (mean of a math and a general prompt, 128 tokens",
         r"each), median and range over $n$ interleaved launches; CPU: the CPU expert step per MoE layer (\textmu s); rest: the",
         r"token time minus 48 CPU steps (ms), median and range over the launches with proxy statistics (all in sessions B and C;",
         r"in session A, 4 of the 8 for the hand-off configurations). In sessions A and B all but the first row use two GPUs.",
         r"The text's percentages and per-layer differences come from the unrounded medians.}",
         r"\label{tab:e2e}",
         r"\begin{tabular}{@{}lrrr@{\hspace{4pt}}rr@{}}", r"\toprule",
         r"configuration & $n$ & ms/token & range & CPU & rest\\"]
for tag, E, title in ((args.eb, EB, "session B"), (args.ea, EA, "session A")):
    present = [(a_, l_) for a_, l_ in ARMS if E.get(a_)]
    if not present:
        continue
    lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{title}}}}}\\")
    for arm, labx in present:
        m, lo, hi, k = med(E, arm, "tpot")
        c = med(E, arm, "cpu")
        rr = med(E, arm, "rest")
        lines.append(f"{labx} & {k} & {m:.2f} & {lo:.2f}--{hi:.2f} & "
                     f"{'--' if c[0] is None else f'{c[0]:.0f}'} & "
                     f"{'--' if rr[0] is None else f'{rr[0]:.2f} ({rr[1]:.2f}--{rr[2]:.2f})'}\\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_e2e.tex", "w").write("\n".join(lines) + "\n")


def put(prefix, E, arm):
    m = med(E, arm, "tpot")[0]
    r = med(E, arm, "rest")[0]
    N[prefix + "Ms"] = "??" if m is None else f"{m:.2f}"
    N[prefix + "Rest"] = "??" if r is None else f"{r:.2f}"
    return m, r


bj, bjr = put("EBJoin", EB, "tp2_join")
bg, bgr = put("EBGiar", EB, "tp2_giar")
be, ber = put("EBEarly", EB, "tp2_early")
aj, ajr = put("EAJoin", EA, "tp2_join")
ag, agr = put("EAGiar", EA, "tp2_giar")
a1, a1r = put("EATpOne", EA, "tp1_gi")
N["EBRounds"] = str(min((len(EB[a_]) for a_ in ("tp2_join", "tp2_giar", "tp2_early") if EB.get(a_)), default=0))
N["EARounds"] = str(min((len(EA[a_]) for a_ in ("tp2_join", "tp2_giar", "tp1_gi") if EA.get(a_)), default=0))
N["EAStatRounds"] = str(min((med(EA, a_, "rest")[3] for a_ in ("tp2_join", "tp2_giar", "tp1_gi")), default=0))
us = lambda x, y: "??" if None in (x, y) else f"{(x - y) * 1000 / L:.1f}"
pc = lambda x, y: "??" if None in (x, y) else f"{100 * (x - y) / x:.1f}"
N["EBEarlyRestUs"], N["EBJoinRestUs"], N["EARestUs"] = us(bgr, ber), us(bgr, bjr), us(agr, ajr)
rg = {x["r"]: x["rest"] for x in EB.get("tp2_giar", []) if x["rest"] is not None}
rounds = [(rg[x["r"]] - x["rest"]) * 1000 / L for x in EB.get("tp2_early", []) if x["rest"] is not None and x["r"] in rg]
N["EBRoundMin"], N["EBRoundMax"] = (f1(min(rounds)), f1(max(rounds))) if rounds else ("??", "??")
N["EBEarlyPct"], N["EBJoinPct"], N["EAJoinPct"] = pc(bg, be), pc(bg, bj), pc(ag, aj)
N["EATwoGpuPct"] = pc(a1, ag)
cpus_all = [x["cpu"] for E in (EA, EB) for v in E.values() for x in v if x["cpu"] is not None]
N["ECpuMin"], N["ECpuMax"] = (f0(min(cpus_all)), f0(max(cpus_all))) if cpus_all else ("??", "??")
tp_all = [x["tpot"] for E in (EA, EB) for a_ in ("tp2_giar",) for x in E.get(a_, [])]
N["EGiarSpreadPct"] = f0(100 * (max(tp_all) - min(tp_all)) / min(tp_all)) if tp_all else "??"
acc = {}
for t in ("f_join", "f_giar", "f_early"):
    p = f"{B}/e2e/results/{t}.json"
    if os.path.exists(p):
        gsm = json.load(open(p)).get("gsm8k")
        if gsm:
            acc[t] = 100 * gsm["score"]
N["AccJoin"] = f"{acc['f_join']:.1f}" if "f_join" in acc else "??"
N["AccGiar"] = f"{acc['f_giar']:.1f}" if "f_giar" in acc else "??"
N["AccEarly"] = f"{acc['f_early']:.1f}" if "f_early" in acc else "??"
for t, nm in (("f_early_b", "AccEarlyPrev"), ("f_join_a", "AccJoinPrev"), ("f_giar_a", "AccGiarPrev")):  # earlier builds
    gsm = json.load(open(f"{B}/e2e/results/{t}.json")).get("gsm8k")
    N[nm] = f"{100 * gsm['score']:.1f}" if gsm else "??"
tput = {t: json.load(open(f"{B}/e2e/results/{t}.json"))["gsm8k"]["tput_c16"] for t in acc}
N["TputEarly"], N["TputJoin"], N["TputGiar"] = (f"{tput[t]:.0f}" if t in tput else "??"
                                                for t in ("f_early", "f_join", "f_giar"))
N["TputMin"], N["TputMax"] = (f"{min(tput.values()):.0f}", f"{max(tput.values()):.0f}") if tput else ("??", "??")
share = [L * x["cpu"] / 1e3 / x["tpot"] for E in (EA, EB) for a_, v in E.items() if a_.startswith("tp2")
         for x in v if x["cpu"] is not None]
N["ECpuSharePct"] = f0(100 * st.median(share)) if share else "??"
# the per-launch "rest" ranges of today's order and of each new design must not overlap (text says so)
for E in (EA, EB):
    gr_ = [x["rest"] for x in E.get("tp2_giar", []) if x["rest"] is not None]
    for a_ in ("tp2_join", "tp2_early"):
        nr_ = [x["rest"] for x in E.get(a_, []) if x["rest"] is not None]
        if gr_ and nr_:
            assert max(nr_) < min(gr_), (a_, nr_, gr_)

exec(open(os.path.join(P, "make_scale.py")).read())
exec(open(os.path.join(P, "make_s.py")).read())  # sessions S and X (end to end, two hosts)
exec(open(os.path.join(P, "make_v.py")).read())  # session V (serving and accuracy, second host)
exec(open(os.path.join(P, "make_x8.py")).read())  # session X8 (adaptive switch with threshold 8, second host)
exec(open(os.path.join(P, "make_b.py")).read())  # session Q (Qwen3-235B-A22B FP8, needs the CPU on four GPUs, second host)
exec(open(os.path.join(P, "make_r.py")).read())  # session R (Qwen3-235B-A22B FP8, 40 GPU experts, routing replayed)
exec(open(os.path.join(P, "make_alt.py")).read())  # session Y (the two simpler deliveries, first host)
# session M (Mixtral-8x7B) was dropped: make_m.py is no longer run

# end to end against the microbenchmark and the model (from the printed, rounded values, so a reader can check them)
_n = lambda k: float(N[k])
N["EBOverMicroMin"] = f1(_n("EBEarlyRestUs") - _n("MicroOneMax"))
N["EBOverMicroMax"] = f1(_n("EBEarlyRestUs") - _n("MicroOneMin"))
N["EBOverModel"] = f1(_n("EBEarlyRestUs") - _n("PredOneUs"))
N["TaTdOne"] = f1(_n("TaMOne") + _n("TdOne"))
_ec = [_n("ECEarlyTwoRestUs") - _n("ScSaveTwoOneMax"), _n("ECEarlyTwoRestUs") - _n("ScSaveTwoOneMin"),
       _n("ECEarlyFourRestUs") - _n("ScSaveFourOneMax"), _n("ECEarlyFourRestUs") - _n("ScSaveFourOneMin")]
N["ECOverMicroMin"], N["ECOverMicroMax"] = f1(min(_ec)), f1(max(_ec))
assert min(_ec) > 0 and _n("EBOverMicroMin") > 0 and _n("ECEarlyTwoRestUs") > _n("TaTdOne")
assert _n("ECRoundTwoMin") > _n("TaTdOne")  # "in every round"
assert _n("ECRoundFourMin") < _n("ScSaveFourOneMin") or _n("ECRoundFourMax") > _n("ScSaveFourOneMax")  # "span"
assert _n("EBRoundMin") < _n("PredOneUs") and _n("EBRoundMax") > _n("MicroOneMax")  # "the rounds span both"

# ---------------------------------------------------------------- the hand-off's copies (sessions vc: one build, two GPUs
# on socket 0, element-wise kernels in vc_a0/vc_b0 and 16-byte copies in vc_a1/vc_b1, ABBA order, two mirrored reps each)
def _vc_load(tag):
    T_, S_ = collections.defaultdict(list), collections.defaultdict(list)
    for r in load(f"{B}/results/{tag}.rank0.jsonl"):
        k = (r["n"], r["cpu_us"], r["cols"], r["mode"])
        T_[k].append(r["layer_med_us"])
        S_[k].append(r["stats"])
    return T_, S_


VC = {t: _vc_load(t) for t in ("vc_a0", "vc_b0", "vc_a1", "vc_b1")}
VCT = {0: ("vc_a0", "vc_b0"), 1: ("vc_a1", "vc_b1")}
vg = lambda v, k: st.mean(x for t in VCT[v] for x in VC[t][0][k])  # noqa: E731
vcpu = lambda v, k: st.mean(x["cpu_ns"] / x["cpu_n"] / 1e3 for t in VCT[v] for x in VC[t][1][k])  # noqa: E731
for n, nm in ((1, "One"), (4, "Four"), (16, "Sixteen")):
    for v, w in ((0, "E"), (1, "V")):
        N[f"VcHand{nm}{w}"] = f1(vg(v, (n, 0, 0, "gi_noar")) - vg(v, (n, 0, 0, "noar")) - vcpu(v, (n, 0, 0, "gi_noar")))
gain16 = [vg(0, (16, 100, cols, m)) - vg(1, (16, 100, cols, m)) for cols in (0, 8192) for m in ("gi_noar", "gi_ccl", "early_ccl")]
N["VcSixteenGainMin"], N["VcSixteenGainMax"] = f0(min(gain16)), f0(max(gain16))
N["VcTodaySixteenE"], N["VcTodaySixteenV"] = f1(vg(0, (16, 100, 8192, "gi_ccl"))), f1(vg(1, (16, 100, 8192, "gi_ccl")))
sv = {(v, n): [vg(v, (n, 100, cols, "gi_ccl")) - vg(v, (n, 100, cols, "early_ccl")) for cols in (0, 8192)]
      for v in (0, 1) for n in (1, 4, 16)}
N["VcEarlySaveEMin"], N["VcEarlySaveEMax"] = f1(min(sv[(0, 16)])), f1(max(sv[(0, 16)]))
N["VcEarlySaveVMin"], N["VcEarlySaveVMax"] = f1(min(sv[(1, 16)])), f1(max(sv[(1, 16)]))
assert all(min(sv[(1, n)]) >= min(sv[(0, n)]) - 0.5 for n in (1, 4)), sv  # "at 1 and 4 tokens it does not shrink"
# the proxy's writes of the CPU output (early reduction, 16 tokens, 100 us), unchanged by the build, per width
vwr = {v: [x["reduce_ns"] / x["reduce_n"] / 1e3 for t in VCT[v] for cols in (0, 8192) for x in VC[t][1][(16, 100, cols, "early_ccl")]]
       for v in (0, 1)}
N["VcWrSixteenE"] = f1(st.mean(vwr[0]))
N["VcWrSixteenVMin"], N["VcWrSixteenVMax"] = f1(min(vwr[1])), f1(max(vwr[1]))
assert min(vwr[1]) > max(vwr[0]) + 4, vwr  # "took ... instead of ..."
N["VcEarlySixteenE"], N["VcEarlySixteenV"] = f1(vg(0, (16, 100, 8192, "early_ccl"))), f1(vg(1, (16, 100, 8192, "early_ccl")))
# sessions vd: the same GPUs and grid for 16 tokens, a build that switches the two kernels apart:
# element-wise (0), 16-byte dispatch only (2), 16-byte add only (3), both (1), in the order 0 2 3 1 1 3 2 0
VDT = {"E": ("vd_a0", "vd_b0"), "D": ("vd_a2", "vd_b2"), "A": ("vd_a3", "vd_b3"), "V": ("vd_a1", "vd_b1")}
if all(os.path.exists(f"{B}/results/{t}.rank0.jsonl") for v in VDT.values() for t in v):
    VD = {t: _vc_load(t) for v in VDT.values() for t in v}
    dg = lambda w, k: st.mean(x for t in VDT[w] for x in VD[t][0][k])  # noqa: E731
    for w in VDT:
        N[f"VdToday{w}"] = f1(st.mean(dg(w, (16, 100, c, "gi_ccl")) for c in (0, 8192)))
        N[f"VdEarly{w}"] = f1(st.mean(dg(w, (16, 100, c, "early_ccl")) for c in (0, 8192)))
        N[f"VdWr{w}"] = f1(st.mean(x["reduce_ns"] / x["reduce_n"] / 1e3 for t in VDT[w] for c in (0, 8192)
                                   for x in VD[t][1][(16, 100, c, "early_ccl")]))
        sv_ = [dg(w, (16, 100, c, "gi_ccl")) - dg(w, (16, 100, c, "early_ccl")) for c in (0, 8192)]
        N[f"VdSave{w}Min"], N[f"VdSave{w}Max"] = f1(min(sv_)), f1(max(sv_))
    _vdr = [abs(st.mean(VD[a_][0][k]) - st.mean(VD[b_][0][k])) for a_, b_ in VDT.values() for k in VD[a_][0]]
    N["VdRepMed"], N["VdRepMax"] = f"{st.median(_vdr):.2f}", f1(max(_vdr))
    # text: the dispatch kernel carries both the layer gain and the longer writes; the add's width changes neither
    assert abs(_n("VdTodayA") - _n("VdTodayE")) < 1.5 and abs(_n("VdTodayD") - _n("VdTodayV")) < 1.5
    assert abs(_n("VdWrA") - _n("VdWrE")) < 1 and _n("VdWrD") > _n("VdWrE") + 4
vrep = [abs(st.mean(VC[a_][0][k]) - st.mean(VC[b_][0][k])) for a_, b_ in VCT.values() for k in VC[a_][0]]
N["VcRepMed"], N["VcRepMax"] = f"{st.median(vrep):.2f}", f1(max(vrep))
vchk = [r["stats"] for f in glob.glob(f"{B}/results/vc_v*.rank*.jsonl") for r in load(f)]
assert vchk and all(x["bad"] == 0 and x["dev_timeouts"] == 0 for x in vchk)
N["VcCheck"] = f"{sum(x['checked'] for x in vchk):,}"

# ---------------------------------------------------------------- setup table
open(f"{P}/tab_setup.tex", "w").write(r"""\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Platforms (measured 14 to 17 December 2026). The second host ran the end-to-end sessions X, V, X8, Q and R, the
diagnostics and the accuracy runs on four GPUs other than session D's (Section~\ref{sec:e2e}), the first everything else. The software row
is the same on both hosts: the two hosts' Python environments have different names but the same package versions,
and the same oneCCL is preloaded; OS and driver differ.}
\label{tab:setup}
\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.37\columnwidth}>{\raggedright\arraybackslash}p{0.37\columnwidth}@{}}
\toprule
& first host & second host\\
\midrule
CPU & 2$\times$ Xeon 6980P, 128 cores each, SMT on, 2 NUMA nodes, powersave governor & 2$\times$ Xeon 8592+, 64 cores each, SMT on, 4 NUMA nodes, schedutil governor\\
Memory & 512\,GB, 16$\times$32\,GB DDR5-6400 & 1\,TB, 16$\times$64\,GB DDR5-5600\\
GPUs & 8$\times$ Arc Pro B60 (24\,GB), PCIe~5.0 x8; up to 6 used & 8$\times$ Arc Pro B60 (24\,GB), PCIe~5.0 x8; 4 used\\
OS, driver & Linux 6.17, compute runtime 26.27.39122, Level Zero loader 1.28 & Linux 6.14, compute runtime 26.18.38308, Level Zero loader 1.34\\
\midrule
Software & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.76\columnwidth}@{}}{PyTorch 2.14 (XPU), oneCCL 2022.1.2, oneAPI DPC++ 2026.1.1, SGLang main (commit 0fde035, 25 November 2026) with our changes, kt-kernel 0.7.2 (AMX BF16, and its FP8 method for sessions Q and R; ktransformers pull request 2251, commit 4fc5ba5) with a finer decode task split}\\
Model & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.76\columnwidth}@{}}{Qwen3-30B-A3B, BF16; 24 of 128 experts per layer on the GPUs (96 in some end-to-end configurations). Sessions Q and R: Qwen3-235B-A22B-Instruct-2507, FP8 (128$\times$128 blocks), 24 and 40 of 128 on four GPUs}\\
Placement & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.76\columnwidth}@{}}{two GPUs one per socket, four two per socket, six two on socket 0 and four on socket 1; rank 0 on socket 0}\\
\bottomrule
\end{tabular}
\end{table}
""")


N["DraftNote"] = "" if args.final else r" \textemdash{} DRAFT"
with open(f"{P}/numbers.tex", "w") as fh:
    for k, v in sorted(N.items()):
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
missing = [k for k, v in N.items() if "??" in str(v)]
print("numbers:", len(N), "missing:", missing)
if args.final and missing:
    raise SystemExit("--final with missing numbers: " + ", ".join(missing))
# --final: every macro the paper uses must be a number (no ?? or nan), and the end-to-end sessions must be complete
_src = "".join(open(f).read() for f in [f"{P}/main.tex"] + sorted(glob.glob(f"{P}/tab_*.tex")) + sorted(glob.glob(f"{P}/fig_*.tex")))
_used = set(_re.findall(r"\\([A-Za-z]+)", _src)) & set(N)
_bad = sorted(k for k in _used if "??" in str(N[k]) or "nan" in str(N[k]).lower())
if args.final and (_bad or os.environ.get("S_MIN_ROUNDS", "6") != "6"):
    raise SystemExit("--final: S_MIN_ROUNDS must be 6 and no used macro may be ?? or nan: " + ", ".join(_bad))
# --final: session Q complete (six rounds, tab_b.tex written in this run) and session Y present (tab_alt.tex)
if args.final and (N.get("BigRounds") != "6" or os.environ.get("B_MIN_ROUNDS", "6") != "6"
                   or os.path.getmtime(f"{P}/tab_b.tex") < _T_START or not _ALTOK
                   or os.path.getmtime(f"{P}/tab_alt.tex") < _T_START):
    raise SystemExit("--final: session Q needs six rounds (tab_b.tex rewritten now) and session Y its table")
# --final: session R complete (four rounds, tab_r.tex written in this run)
if args.final and (N.get("RepRounds") != "4" or os.environ.get("R_MIN_ROUNDS", "4") != "4"
                   or not os.path.exists(f"{P}/tab_r.tex") or os.path.getmtime(f"{P}/tab_r.tex") < _T_START):
    raise SystemExit("--final: session R needs four rounds (tab_r.tex rewritten now)")
