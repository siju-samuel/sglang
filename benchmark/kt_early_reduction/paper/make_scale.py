import math
# Executed by make_numbers.py (shares its namespace: N, B, P, L, args, Sess, load, f0, f1, host_after, cpu_step, ...).
# Scaling to 2, 4 and 6 GPUs (session args.p: <p>2, <p>4, <p>6, all modes in one build per GPU count), the host-core
# cost of the delivery variants (session args.q: <q>4, <q>6) and the four-GPU end-to-end session (args.ec).

# ---------------------------------------------------------------- scaling: terms and savings per GPU count
NG = (2, 4, 6)
WORD = {2: "Two", 4: "Four", 6: "Six"}
TOK = {1: "One", 4: "Four", 16: "Sixteen"}
SC = {k: Sess(f"{args.p}{k}") for k in NG}
for k, S in SC.items():
    assert S.T, f"no data for session {args.p}{k}"
    S.world = k
    S.cols = sorted({key[3] for key in S.T})
def f2(x):
    return f"{x:.2f}"


def rng(lo, hi, d=1):  # a range for a table cell; negative ends as $-$x, then "to" instead of an en dash
    neg = lo < 0 or hi < 0
    fm = lambda x: (f"$-${-x:.{d}f}" if x < 0 else f"{x:.{d}f}")
    return f"{fm(lo)} to {fm(hi)}" if neg else f"{lo:.{d}f}--{hi:.{d}f}"


def sgn(x, d=1):  # a single signed table cell
    return f"$-${-x:.{d}f}" if round(x, d) < 0 else f"{abs(x):.{d}f}"  # no "-0.0"


STRONG = {2: 8192, 4: 4096, 6: 2731}  # 16384 / N columns: the same total GPU work on every GPU count


def sc_to(S, n):  # t_o: the proxy's work after the CPU step, early reduction, 100 us CPU step, mean over the columns
    return st.mean(S.s(1, n, 100, cols, "early_ccl", host_after) for cols in S.cols)


def sc_tr(S, n):  # the host reduction on the GPU branch (as tr() for two GPUs): join - hand-off only + t_d
    return S.g(1, n, 0, 8192, "fused_push") - S.g(1, n, 0, 8192, "gi_noar") + S.td(n)


def sc_save(S, n, c, m="early_ccl"):  # today minus the design, per column count
    return [S.g(1, n, c, cols, "gi_ccl") - S.g(1, n, c, cols, m) for cols in S.cols]


sc_err, sc_cfg = [], 0
for k, S in SC.items():
    for n in (1, 4, 16):
        for c in (0, 25, 100):
            for cols in S.cols:
                tc = S.cpu_branch(n, c)
                tg = S.tg(n, c, cols)
                to = S.to_at(n, c, cols)
                pred = max(tc, tg) + S.td(n) + S.ta(n) - max(tc + to, tg + S.ta(n))
                meas = S.g(1, n, c, cols, "gi_ccl") - S.g(1, n, c, cols, "early_ccl")
                sc_err.append(abs(pred - meas))
                sc_cfg += 1
N["ScModelErr"] = f1(max(sc_err))
sc_err_fixed, sc_fixed_cfg = [], []
for k, S in SC.items():
    for n in (1, 4, 16):
        for c in (0, 25, 100):
            for cols in S.cols:
                tc, tg = S.cpu_branch(n, c), S.tg(n, c, cols)
                pred = max(tc, tg) + S.td(n) + S.ta(n) - max(tc + sc_to(S, n), tg + S.ta(n))
                _meas = S.g(1, n, c, cols, "gi_ccl") - S.g(1, n, c, cols, "early_ccl")
                sc_err_fixed.append(abs(pred - _meas))
                sc_fixed_cfg.append((abs(pred - _meas), _meas, k, n, c))
N["ScModelErrFixed"] = f1(max(sc_err_fixed))
# the error as a share of the measured saving: median over all configurations, and the saving where the error is largest
_rel = [100 * e / abs(m) for e, m, *_ in sc_fixed_cfg if abs(m) > 0]
N["ScModelErrRelMed"] = f0(st.median(_rel))
_worst = max(sc_fixed_cfg)
N["ScModelErrFixedSave"] = f1(_worst[1])
print("model error, worst config (err, meas, gpus, tokens, cpu):", _worst)
N["ScModelErrFixedN"] = str(sum(e > max(sc_err) for e in sc_err_fixed))
N["ScNumCfg"] = str(sc_cfg)
# early reduction is never slower than today's order in any scaling configuration (text says so)
sc_worst = max(S.g(1, n, c, cols, "early_ccl") - S.g(1, n, c, cols, "gi_ccl")
               for S in SC.values() for n in (1, 4, 16) for c in (0, 25, 100) for cols in S.cols)
N["ScEarlyWorst"] = f1(sc_worst)
assert sc_worst < 0.5, sc_worst

rows = [r"\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Scaling to more GPUs (recorded graphs, oneCCL, one session per GPU count, \us{} per layer): the",
        r"model's terms; early reduction's saving over today's order with a 100\us{} CPU step, where the CPU branch",
        r"is the longer one, and with no CPU step (range over the GPU work); and the host reduction's largest loss",
        r"against today's order in the session. These sessions ran without the stand-in attention all-reduce; all times",
        r"are rank 0's layer times.}",
        r"\label{tab:scale}",
        r"\begin{tabular}{@{}rrrrrrccr@{}}", r"\toprule",
        r"&&&&&& \multicolumn{2}{c}{early saves} & host\\ \cmidrule(lr){7-8}",
        r"GPUs & $T$ & $t_a$ & $t_d$ & $t_o$ & $t_r$ & CPU 100 & CPU 0 & loses\\", r"\midrule"]
for k in NG:
    S = SC[k]
    for n in (1, 4, 16):
        sv, pv = sc_save(S, n, 100), sc_save(S, n, 100, "earlypar_ccl")
        jl = max(S.g(1, n, c, cols, "fused_push") - S.g(1, n, c, cols, "gi_ccl") for c in (0, 25, 100) for cols in S.cols)
        zv = sc_save(S, n, 0)
        jl_s = "0" if abs(jl) < 0.5 else (f"+{jl:.0f}" if jl > 0 else f"$-${-jl:.0f}")
        rows.append(f"{k if n == 1 else ''} & {n} & {S.ta(n):.1f} & {S.td(n):.1f} & {sc_to(S, n):.1f} & {sc_tr(S, n):.0f} & "
                    f"{rng(min(sv), max(sv))} & {rng(min(zv), max(zv))} & {jl_s}\\\\")
        tag = WORD[k] + TOK[n]
        N[f"ScTa{tag}"], N[f"ScTo{tag}"], N[f"ScTr{tag}"] = f1(S.ta(n)), f1(sc_to(S, n)), f0(sc_tr(S, n))
        N[f"ScSave{tag}Min"], N[f"ScSave{tag}Max"] = f1(min(sv)), f1(max(sv))
        N[f"ScPar{tag}Min"], N[f"ScPar{tag}Max"] = f1(min(pv)), f1(max(pv))
        N[f"ScJoinLoss{tag}"] = "0" if abs(jl) < 0.5 else f0(jl)
    if k != NG[-1]:
        rows.append(r"\addlinespace")
rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(f"{P}/tab_scale.tex", "w").write("\n".join(rows) + "\n")

# one core's writes: t_o = a + N t_w (least squares over N = 2, 4, 6)
for n in (1, 4, 16):
    xs, ys = list(NG), [sc_to(SC[k], n) for k in NG]
    mx, my = st.mean(xs), st.mean(ys)
    tw = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    N[f"ScTw{TOK[n]}"] = f1(tw)
    N[f"ScToZero{TOK[n]}"] = f1(my - tw * mx)
def _fit(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


_a0, _a1 = _fit(list(NG), [SC[k].ta(16) + SC[k].td(16) for k in NG])
_o0, _o1 = _fit(list(NG), [sc_to(SC[k], 16) for k in NG])
N["ScBreakEven"] = f1((_a0 - _o0) / (_o1 - _a1))
N["ScBreakEvenNext"] = ("two three four five six seven eight nine ten".split())[math.ceil((_a0 - _o0) / (_o1 - _a1)) - 2]
N["ScTwSixteenGBs"] = f0(2 * 16 * 2048 / (float(N["ScTwSixteen"]) * 1e-6) / 1e9)
N["ScJoinLossMax"] = f0(max(float(N[f"ScJoinLoss{WORD[k]}{TOK[n]}"]) for k in NG for n in (1, 4, 16)))
# strong scaling: same total GPU work, 1 token, 100 us CPU step
for k in NG:
    S = SC[k]
    N[f"ScStrongToday{WORD[k]}"] = f1(S.g(1, 1, 100, STRONG[k], "gi_ccl"))
    N[f"ScStrongEarly{WORD[k]}"] = f1(S.g(1, 1, 100, STRONG[k], "early_ccl"))
    N[f"ScStrongPar{WORD[k]}"] = f1(S.g(1, 16, 100, STRONG[k], "earlypar_ccl"))
    N[f"ScStrongTodaySixteen{WORD[k]}"] = f1(S.g(1, 16, 100, STRONG[k], "gi_ccl"))
    N[f"ScStrongEarlySixteen{WORD[k]}"] = f1(S.g(1, 16, 100, STRONG[k], "early_ccl"))
# parallel delivery with no CPU step, 16 tokens, no GPU work: where it costs
N["ScParNoCpuTwo"] = f1(SC[2].g(1, 16, 0, 0, "earlypar_ccl") - SC[2].g(1, 16, 0, 0, "gi_ccl"))
N["ScParNoCpuSix"] = f1(SC[6].g(1, 16, 0, 0, "earlypar_ccl") - SC[6].g(1, 16, 0, 0, "gi_ccl"))
N["ScParNoCpuSerialTwo"] = f1(SC[2].g(1, 16, 0, 0, "early_ccl") - SC[2].g(1, 16, 0, 0, "gi_ccl"))
# hand-off-only reference at 16 tokens, 6 GPUs, 100 us: how close parallel delivery gets
hv = [SC[6].g(1, 16, 100, cols, "gi_ccl") - SC[6].g(1, 16, 100, cols, "gi_noar") for cols in SC[6].cols]
N["ScHandSixteenSixMin"], N["ScHandSixteenSixMax"] = f1(min(hv)), f1(max(hv))

# verification of the scaling sessions: every layer result of every rank, all modes
sc_checked = sc_to_ = 0
for k in NG:
    for f in sorted(glob.glob(f"{B}/results/{args.p}{k}_v.rank*.jsonl")):
        for r in load(f):
            sc_checked += r["stats"].get("checked", 0)
            sc_to_ += r["stats"].get("dev_timeouts", 0)
            assert r["stats"].get("bad", 0) == 0, (f, r["mode"])
assert sc_to_ == 0
N["ScCheckTotal"] = f"{sc_checked:,}".replace(",", "{,}")


# ---------------------------------------------------------------- four GPUs end to end (session args.ec)
EC = session(args.ec)
ARMS4 = (("tp2_giar", "today's order", 2), ("tp2_early", "early reduction", 2),
         ("tp4_giar", "today's order", 4), ("tp4_join", "host reduction", 4), ("tp4_early", "early reduction", 4))
present = [a_ for a_ in ARMS4 if EC.get(a_[0])]
if present:
    lines = open(f"{P}/tab_e2e.tex").read().split("\n")
    end = lines.index(r"\bottomrule")
    add, last_k = [r"\midrule"], None
    for arm, labx, k in present:
        if k != last_k:
            add.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{session C, {('two', 'four')[k == 4]} GPUs}}}}\\")
            last_k = k
        m, lo, hi, cnt = med(EC, arm, "tpot")
        c = med(EC, arm, "cpu")
        rr = med(EC, arm, "rest")
        add.append(f"{labx} & {cnt} & {m:.2f} & {lo:.2f}--{hi:.2f} & "
                   f"{'--' if c[0] is None else f'{c[0]:.0f}'} & "
                   f"{'--' if rr[0] is None else f'{rr[0]:.2f} ({rr[1]:.2f}--{rr[2]:.2f})'}\\\\")
    lines[end:end] = add
    open(f"{P}/tab_e2e.tex", "w").write("\n".join(lines))
for arm, pre_ in (("tp2_giar", "ECGiarTwo"), ("tp2_early", "ECEarlyTwo"), ("tp4_giar", "ECGiarFour"),
                  ("tp4_join", "ECJoinFour"), ("tp4_early", "ECEarlyFour")):
    put(pre_, EC, arm)
N["ECRounds"] = str(min((len(EC[a_]) for a_, _, _ in ARMS4 if EC.get(a_)), default=0))
for k, w_ in ((2, "Two"), (4, "Four")):
    g_, e_ = med(EC, f"tp{k}_giar", "rest")[0], med(EC, f"tp{k}_early", "rest")[0]
    N[f"ECEarly{w_}RestUs"] = us(g_, e_)
    N[f"ECEarly{w_}Pct"] = pc(med(EC, f"tp{k}_giar", "tpot")[0], med(EC, f"tp{k}_early", "tpot")[0])
    rg_ = {x["r"]: x["rest"] for x in EC.get(f"tp{k}_giar", []) if x["rest"] is not None}
    rr_ = [(rg_[x["r"]] - x["rest"]) * 1000 / L for x in EC.get(f"tp{k}_early", []) if x["r"] in rg_ and x["rest"]]
    N[f"ECRound{w_}Min"], N[f"ECRound{w_}Max"] = (f1(min(rr_)), f1(max(rr_))) if rr_ else ("??", "??")
    gr_ = [x["rest"] for x in EC.get(f"tp{k}_giar", []) if x["rest"] is not None]
    nr_ = [x["rest"] for x in EC.get(f"tp{k}_early", []) if x["rest"] is not None]
    assert gr_ and nr_ and max(nr_) < min(gr_), (k, nr_, gr_)
for arm, pre_ in (("tp4_giar", "ECGiarFourCpu"), ("tp4_join", "ECJoinFourCpu"), ("tp4_early", "ECEarlyFourCpu"),
                  ("tp2_giar", "ECGiarTwoCpu"), ("tp2_early", "ECEarlyTwoCpu")):
    v_ = [x["cpu"] for x in EC.get(arm, []) if x["cpu"] is not None]
    N[f"{pre_}Min"], N[f"{pre_}Max"] = f1(min(v_)), f1(max(v_))
_g4 = [x["cpu"] for x in EC["tp4_giar"] if x["cpu"] is not None]
_j4 = [x["cpu"] for x in EC["tp4_join"] if x["cpu"] is not None]
_e4 = [x["cpu"] for x in EC["tp4_early"] if x["cpu"] is not None]
assert max(_j4) < min(_g4), (_j4, _g4)  # the text: host reduction's CPU step was shorter in every launch
_NUM = "none one two three four five six seven eight".split()
N["ECEarlyFourCpuShorterN"] = _NUM[sum(x < min(_g4) for x in _e4)]
N["ECEarlyFourLaunches"] = _NUM[len(_e4)]
for k, w_ in ((2, "Two"), (4, "Four")):
    g_, e_, t_ = med(EC, f"tp{k}_giar", "rest")[0], med(EC, f"tp{k}_early", "rest")[0], med(EC, f"tp{k}_giar", "tpot")[0]
    N[f"ECEarly{w_}RestPct"] = f1(100 * (g_ - e_) / t_)
N["ECJoinFourRestUs"] = us(med(EC, "tp4_giar", "rest")[0], med(EC, "tp4_join", "rest")[0])
N["ECFourOverTwoPct"] = pc(med(EC, "tp2_early", "tpot")[0], med(EC, "tp4_early", "tpot")[0])
cpus_all = [x["cpu"] for E in (EA, EB, EC) for v in E.values() for x in v if x["cpu"] is not None]
N["ECpuMin"], N["ECpuMax"] = f0(min(cpus_all)), f0(max(cpus_all))
cpus_c = [x["cpu"] for v in EC.values() for x in v if x["cpu"] is not None]
N["ECCpuMin"], N["ECCpuMax"] = f0(min(cpus_c)), f0(max(cpus_c))

# ---------------------------------------------------------------- delivery variants and host cores (sessions args.q)
class QS:  # a delivery-variant session: layer times of rank 0, busy cores summed over every rank's threads
    def __init__(self, tag, suffix="_t"):
        self.T = collections.defaultdict(list)
        self.W = collections.defaultdict(list)  # rank 0's write time after the CPU step (proxy alone, us)
        self.C = collections.defaultdict(list)
        self.attn = None
        busy = collections.defaultdict(float)
        for f in sorted(glob.glob(f"{B}/results/{tag}{suffix}.rank*.jsonl")):
            rank = int(f.rsplit("rank", 1)[1].split(".")[0])
            for r in load(f):
                s = r["stats"]
                k = (r["n"], r["cpu_us"], r["cols"], r["mode"])
                busy[k + (r.get("rep", 0),)] += (s.get("busy_proxy_ppm", 0) + s.get("busy_reducer_ppm", 0)
                                                 + s.get("busy_writers_ppm", 0)) / 1e6
                if rank == 0:
                    self.T[k].append(r["layer_med_us"])
                    if s.get("reduce_n"):
                        self.W[k].append(s["reduce_ns"] / s["reduce_n"] / 1e3)
                    self.attn = r.get("attn_ar")
        for k, v in busy.items():
            self.C[k[:4]].append(v)
        self.cols = sorted({k[2] for k in self.T})

    def lay(self, n, c, cols, m):
        return st.mean(self.T[(n, c, cols, m)])

    def save(self, n, c, m):  # today minus the design, per column count
        return [self.lay(n, c, cols, "gi_ccl") - self.lay(n, c, cols, m) for cols in self.cols]

    def wr(self, n, c, m="early_ccl"):  # rank 0's writes after the CPU step, mean over the GPU work and repetitions
        return st.mean(x for cols in self.cols for x in self.W[(n, c, cols, m)])

    def busy_n(self, n, c, m):  # busy cores for one token count, mean over the GPU work
        return st.mean(st.mean(self.C[(n, c, cols, m)]) for cols in self.cols)

    def busy(self, c, m):  # busy cores with CPU step c, mean over tokens and GPU work
        return st.mean(st.mean(self.C[(n, c, cols, m)]) for n in (1, 4, 16) for cols in self.cols)


def _complete(S):  # a session still running has only part of its grid: leave it out
    return S.cols and all(S.T.get((n, c, cols, m)) for n in (1, 4, 16) for c in (100, 170) for cols in S.cols
                          for m in ("gi_ccl", "early_ccl", "ep_pA"))


QA = {k: QS(f"{args.q}{k}") for k in NG if glob.glob(f"{B}/results/{args.q}{k}_t.rank0.jsonl")}
QA = {k: S for k, S in QA.items() if _complete(S)}
for k, S in QA.items():
    assert S.attn, f"session {args.q}{k} ran without the attention all-reduce"
Q6 = QA[6]
CB = 100  # as Table tab:scale; with the stand-in, the writes for 16 tokens are slower after 170 us steps (Longer CPU steps)
CL = 170  # the CPU step closest to the end-to-end one: busy cores of the sleeping helpers
VAR = (("gi_ccl", "today's order", "1", "--"),
       ("early_ccl", "early, proxy alone", "1", "--"),
       ("earlypar_ccl", "static, GPUs' sockets", "1+5", "spin"),
       ("ep_sA", "static, proxy socket", "1+5", "spin"),
       ("ep_cA", "claimed", "1+5", "spin"),
       ("ep_c2", "claimed", "1+2", "spin"),
       ("ep_c1", "claimed", "1+1", "spin"),
       ("ep_pA", "claimed", "1+5", "sleep"),
       ("ep_p2", "claimed", "1+2", "sleep"),
       ("ep_p1", "claimed", "1+1", "sleep"),
       ("fused_push", "host reduction", "1+1+5", "spin"))
rows = [r"\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
        rf"\caption{{Delivery variants on six GPUs with a stand-in attention all-reduce per layer (recorded graphs,",
        rf"oneCCL, one session): host threads (proxy + helpers, or proxy + reducer + peers), how they wait, their busy",
        rf"cores with a {CB}\us{{}} CPU step (CPU time over wall time, mean over the tokens and the GPU work), and the",
        rf"saving over today's order in \us{{}} per layer with a {CB}\us{{}} CPU step (range over the GPU work) and,",
        rf"for 16 tokens, with no CPU step and no GPU work. For one token the claimed helpers take no GPU but still wake for every",
        rf"CPU step (Section~\ref{{sec:scale}}).}}",
        r"\label{tab:cost}",
        r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
        rf"&&& & \multicolumn{{2}}{{c}}{{CPU {CB}\us, $T$ =}} & CPU 0\\ \cmidrule(lr){{5-6}}",
        r"design & threads & wait & cores & 4 & 16 & 16\\", r"\midrule"]
for m, labx, th, wt in VAR:
    b = Q6.busy(CB, m)
    cells = []
    for n in (4, 16):
        v = Q6.save(n, CB, m)
        cells.append("--" if m == "gi_ccl" else rng(min(v), max(v)) if max(v) - min(v) >= 0.05 else sgn(min(v)))
    z = Q6.lay(16, 0, 0, "gi_ccl") - Q6.lay(16, 0, 0, m)
    rows.append(f"{labx} & {th} & {wt} & {b:.2f} & " + " & ".join(cells) + f" & {'--' if m == 'gi_ccl' else sgn(z)}\\\\")
rows += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
open(f"{P}/tab_cost.tex", "w").write("\n".join(rows) + "\n")

KEY = {"early_ccl": "Serial", "earlypar_ccl": "StaticCard", "ep_sA": "StaticSock", "ep_cA": "SpinA", "ep_c2": "SpinTwo",
       "ep_c1": "SpinOne", "ep_pA": "SleepA", "ep_p2": "SleepTwo", "ep_p1": "SleepOne", "fused_push": "Join",
       "gi_ccl": "Today"}
for k, S in QA.items():
    for m, nm in KEY.items():
        if (16, CB, 0, m) not in S.T:
            continue
        b = S.busy(CB, m)
        N[f"Co{WORD[k]}{nm}Cores"] = f"{b:.2f}"
        N[f"Co{WORD[k]}{nm}CoresSixteen"] = f"{S.busy_n(16, CB, m):.2f}"  # the token count of the quoted savings
        for n in (1, 4, 16):
            v = S.save(n, CB, m)
            N[f"Co{WORD[k]}{nm}{TOK[n]}Min"], N[f"Co{WORD[k]}{nm}{TOK[n]}Max"] = f1(min(v)), f1(max(v))
        N[f"Co{WORD[k]}{nm}NoCpu"] = f1(S.lay(16, 0, 0, "gi_ccl") - S.lay(16, 0, 0, m))
    if (16, CL, 0, "ep_pA") in S.T:
        N[f"Co{WORD[k]}SleepACoresLong"] = f"{S.busy(CL, 'ep_pA'):.2f}"
        N[f"Co{WORD[k]}SleepHelperLongPct"] = f0(100 * (S.busy(CL, "ep_pA") - S.busy(CL, "early_ccl")) / (k - 1))
    if (16, CB, 0, "ep_pA") in S.T:  # one sleeping helper's busy share, CPU-bound and with no CPU step
        N[f"Co{WORD[k]}SleepHelperPct"] = f0(100 * (S.busy(CB, "ep_pA") - S.busy(CB, "early_ccl")) / (k - 1))
        N[f"Co{WORD[k]}SleepHelperNoCpuPct"] = f0(100 * (S.busy(0, "ep_pA") - S.busy(0, "early_ccl")) / (k - 1))
        N[f"Co{WORD[k]}SpinHelperPct"] = f0(100 * (S.busy(CB, "ep_cA") - S.busy(CB, "early_ccl")) / (k - 1))
# long stand-in CPU steps: one core's writes after a 170 us pause-spin are slower for 16 tokens
for k, S in QA.items():
    W_ = WORD[k]
    for n in (4, 16):
        N[f"Co{W_}Wr{TOK[n]}"], N[f"Co{W_}Wr{TOK[n]}Long"] = f1(S.wr(n, CB)), f1(S.wr(n, CL))
    for m, nm in (("early_ccl", "Serial"), ("ep_pA", "SleepA"), ("ep_cA", "SpinA")):
        v = S.save(16, CL, m)
        N[f"Co{W_}{nm}SixteenLongMin"], N[f"Co{W_}{nm}SixteenLongMax"] = f1(min(v)), f1(max(v))
    v = [-x for x in S.save(16, CL, "early_ccl")]
    N[f"Co{W_}SerialSixteenLongLossMin"], N[f"Co{W_}SerialSixteenLongLossMax"] = f1(min(v)), f1(max(v))
N["CoWrLongRatioMax"] = f1(max([S.wr(16, CL) / S.wr(16, CB) for k, S in QA.items() if k >= 4]
                               + [QS(t).wr(16, CL) / QS(t).wr(16, CB) for t in ("qd6", "qd4")
                                  if glob.glob(f"{B}/results/{t}_t.rank0.jsonl")]))
# session qt6: the same, with a stand-in that streams memory during its CPU step (touch) and without (spin)
for sfx, nm in (("touch", "Touch"), ("spin", "Spin")):
    if glob.glob(f"{B}/results/qt6_{sfx}.rank0.jsonl"):
        S = QS(f"qt6_{sfx}", suffix="")
        if not all(S.T.get((16, c, cols, m)) for c in (CB, CL) for cols in S.cols for m in ("gi_ccl", "early_ccl")):
            continue
        N[f"CoSt{nm}WrSixteen"], N[f"CoSt{nm}WrSixteenLong"] = f1(S.wr(16, CB)), f1(S.wr(16, CL))
        N[f"CoSt{nm}WrFourLong"] = f1(S.wr(4, CL))
        for m, mn in (("early_ccl", "Serial"), ("ep_pA", "SleepA")):
            v = S.save(16, CL, m)
            N[f"CoSt{nm}{mn}SixteenLongMin"], N[f"CoSt{nm}{mn}SixteenLongMax"] = f1(min(v)), f1(max(v))

# the helper estimate of Section sec:model: with W = R-1 helpers the writes take about t_w instead of R t_w, so the saving
# would grow by the serial writes times (1 - 1/R); how far below that the measured savings stay
gap_ = []
for k, S in QA.items():
    for n in (4, 16):
        w_ = S.wr(n, CB)
        for m in ("ep_pA", "ep_cA"):
            est = st.mean(S.save(n, CB, "early_ccl")) + w_ * (1 - 1 / k)
            gap_.append(est - st.mean(S.save(n, CB, m)))
N["CoParGapMin"], N["CoParGapMax"] = f1(min(gap_)), f1(max(gap_))


def checked(tag, modes):  # layer results verified over all ranks for the given modes; none wrong, no timeouts
    n_ = 0
    for f in sorted(glob.glob(f"{B}/results/{tag}.rank*.jsonl")):
        for r in load(f):
            assert r["stats"].get("bad", 0) == 0 and r["stats"].get("dev_timeouts", 0) == 0, (f, r["mode"])
            if modes(r["mode"]):
                n_ += r["stats"].get("checked", 0)
    return f"{n_:,}".replace(",", "{,}")


N["CoCheckDeliv"] = checked(f"{args.q}6_v", lambda m: m == "earlypar_ccl" or m.startswith("ep_"))
N["CoCheckFinal"] = checked(f"{args.qc}6_v", lambda m: m.startswith("ep_"))


def rep_diffs(files, keep=lambda r: True):  # |rep 0 - rep 1| of rank 0's layer medians, per configuration
    R_ = collections.defaultdict(dict)
    for f in files:
        for r in load(f):
            if keep(r):
                R_[(f, r["mode"], r["n"], r["cpu_us"], r["cols"], r.get("graph", 1))][r.get("rep", 0)] = r["layer_med_us"]
    return [abs(v[0] - v[1]) for v in R_.values() if 0 in v and 1 in v]


def q_(v, p_):
    v = sorted(v)
    return v[min(len(v) - 1, int(p_ * len(v)))]


_sp = rep_diffs([f"{B}/results/{args.p}{k}_t.rank0.jsonl" for k in NG])
_sq = rep_diffs([f"{B}/results/{args.q}{k}_t.rank0.jsonl" for k in QA])
_sql = rep_diffs([f"{B}/results/{args.q}{k}_t.rank0.jsonl" for k in QA], lambda r: r["n"] == 16 and r["cpu_us"] == CL)
N["ScRepMed"], N["ScRepPninety"] = f2(st.median(_sp)), f1(q_(_sp, 0.9))
N["CoRepMed"], N["CoRepPninety"] = f2(st.median(_sq)), f1(q_(_sq, 0.9))
N["CoRepMax"] = f1(max(_sql))
_sg = rep_diffs([f"{B}/results/{args.g}_t.rank0.jsonl", f"{B}/results/{args.m}_t.rank0.jsonl"])
N["GRepMed"], N["GRepPninety"], N["GRepMax"] = f2(st.median(_sg)), f1(q_(_sg, 0.9)), f1(max(_sg))
assert max(_sq) == max(_sql), "the largest repetition difference is not at 16 tokens with the long CPU step"

# one token, where the writes are short: first claimed build (args.qf: a fence per GPU, helpers at every size), the
# timed build (args.q: one fence per thread, but a locked claim per GPU), the final build (args.qc: serial path)
CLAIMED = ("ep_cA", "ep_c2", "ep_c1", "ep_pA", "ep_p2", "ep_p1")


def one_loss(S):  # how much less the claimed variants save than the proxy alone, one token, CPU steps 100 and 170
    d = [a - b for c in (CB, CL) for m in CLAIMED if (1, c, 0, m) in S.T
         for a, b in zip(S.save(1, c, "early_ccl"), S.save(1, c, m))]
    return d


for tag_, nm in ((args.qf, "Fence"), (args.q, "Lock"), (args.qc, "Final")):
    if glob.glob(f"{B}/results/{tag_}6_t.rank0.jsonl"):
        S_ = QS(f"{tag_}6")
        if not all(S_.T.get((1, c, cols, m)) for c in (CB, CL) for cols in (0, 8192)
                   for m in ("gi_ccl", "early_ccl") + tuple(x for x in CLAIMED if any(k[3] == x for k in S_.T))):
            continue  # still running
        d = one_loss(S_)
        if nm == "Final":  # the claimed helpers take no GPU below two tokens but still wake for every CPU step
            N["CoFinalSleepAOneCores"] = f2(S_.busy_n(1, CB, "ep_pA"))
            N["CoFinalSpinAOneCores"] = f2(S_.busy_n(1, CB, "ep_cA"))
        N[f"Co{nm}OneLossMin"], N[f"Co{nm}OneLossMax"] = f1(min(d)), f1(max(d))
        N[f"Co{nm}OneAbsMax"] = f1(max(abs(x) for x in d))
# without the attention all-reduce (session args.q0), rank 0 runs ahead once its own GPU has c: one helper suffices
if glob.glob(f"{B}/results/{args.q0}6_t.rank0.jsonl"):
    Q0 = QS(f"{args.q0}6")
    assert not Q0.attn
    for m, nm in (("ep_c1", "SpinOne"), ("ep_cA", "SpinA"), ("early_ccl", "Serial")):
        v = Q0.save(16, CB, m)
        N[f"CoNoAttn{nm}SixteenMin"], N[f"CoNoAttn{nm}SixteenMax"] = f1(min(v)), f1(max(v))

# figure: saving per GPU count, CPU step CB, serial and with sleeping helpers (one per other GPU)
fig = [r"\begin{figure}[t]\centering",
       r"\begin{tikzpicture}",
       r"\begin{axis}[width=0.98\columnwidth,height=4.6cm,xlabel={GPUs},ylabel={saving per layer (\textmu s)},",
       r"  xtick={2,4,6},xmin=1.7,xmax=6.3,ymin=0,ymax=36,legend style={font=\scriptsize,at={(0.01,0.99)},anchor=north west,",
       r"  legend columns=2},tick label style={font=\scriptsize},label style={font=\footnotesize},",
       r"  every axis plot/.append style={thick,mark size=1.6pt}]"]
ks = sorted(QA)
for n, col, mk in ((1, "gpu", "*"), (4, "ok", "square*"), (16, "cpu", "triangle*")):
    pts = " ".join(f"({k},{st.mean(QA[k].save(n, CB, 'early_ccl')):.2f})" for k in ks)
    fig.append(rf"\addplot[color={col},mark={mk}] coordinates {{{pts}}}; \addlegendentry{{{n} tok, proxy alone}}")
for n, col, mk in ((4, "ok", "square"), (16, "cpu", "triangle")):
    pts = " ".join(f"({k},{st.mean(QA[k].save(n, CB, 'ep_pA')):.2f})" for k in ks)
    fig.append(rf"\addplot[color={col},dashed,mark={mk}] coordinates {{{pts}}}; \addlegendentry{{{n} tok, helpers}}")
fig += [r"\end{axis}", r"\end{tikzpicture}",
        rf"\caption{{Early reduction's saving over today's order per GPU count with a {CB}\us{{}} CPU step and a stand-in",
        r"attention all-reduce (mean over the GPU work): the proxy alone writing every GPU (solid) and with one",
        r"sleeping helper per other GPU (dashed).}",
        r"\label{fig:scale}", r"\end{figure}"]
open(f"{P}/fig_scale.tex", "w").write("\n".join(fig) + "\n")

# ---------------------------------------------------------------- idle cost (sessions qi6_old: 20 us naps, qi6: backoff)
def idle_busy(tag):
    out = collections.defaultdict(float)
    for f in sorted(glob.glob(f"{B}/results/{tag}.rank*.jsonl")):
        for r in load(f):
            if r.get("phase") != "I":
                continue
            s = r["stats"]
            out[r["mode"]] += (s.get("busy_proxy_ppm", 0) + s.get("busy_reducer_ppm", 0) + s.get("busy_writers_ppm", 0)) / 1e6
    return out


IO, IN_ = idle_busy("qi6_old"), idle_busy("qi6")
if IO and IN_:
    for m, nm in KEY.items():
        if m in IN_:
            N[f"CoIdle{nm}"] = f"{IN_[m]:.2f}"
        if m in IO:
            N[f"CoIdleOld{nm}"] = f"{IO[m]:.2f}"

# ---------------------------------------------------------------- sessions on the final build (qd/qp)
# qd6_t, qd4_t: 16 tokens, CPU 100 and 170, four mirrored repetitions; savings per run (repetition x GPU work)
def per_run(S, n, c, m):  # today minus the design, per repetition and GPU work (rows of one key are in rep order)
    return [a - b for cols in S.cols for a, b in zip(S.T[(n, c, cols, "gi_ccl")], S.T[(n, c, cols, m)])]


for k_, tag_ in ((6, "qd6"), (4, "qd4")):
    if not glob.glob(f"{B}/results/{tag_}_t.rank0.jsonl"):
        continue
    S_ = QS(tag_)
    W_ = WORD[k_]
    N[f"CoRp{W_}Runs"] = str(len(per_run(S_, 16, CB, "early_ccl")))
    for c_, sfx in ((CB, ""), (CL, "Long")):
        for m, nm in (("early_ccl", "Serial"), ("ep_pA", "SleepA"), ("ep_cA", "SpinA")):
            v = per_run(S_, 16, c_, m)
            N[f"CoRp{W_}{nm}{sfx}Min"], N[f"CoRp{W_}{nm}{sfx}Max"] = f1(min(v)), f1(max(v))
        N[f"CoRp{W_}Wr{sfx}"] = f1(S_.wr(16, c_))
        N[f"CoRp{W_}WrSleep{sfx}"] = f1(S_.wr(16, c_, "ep_pA"))  # the proxy's own share with sleeping helpers
    v = [-x for x in per_run(S_, 16, CL, "early_ccl")]
    assert min(v) > 0, "serial early reduction was not slower in every run with the long CPU step"
    N[f"CoRp{W_}SerialLongLossMin"], N[f"CoRp{W_}SerialLongLossMax"] = f1(min(v)), f1(max(v))
    assert min(per_run(S_, 16, CL, "ep_pA")) > 0 and min(per_run(S_, 16, CB, "early_ccl")) > 0
    # the sleeping helpers' own delivery (end of the CPU step to their last word) and the GPUs they took per layer
    for c_, sfx in ((CB, ""), (CL, "Long")):
        _h = [r["stats"] for r in load(f"{B}/results/{tag_}_t.rank0.jsonl") if r["n"] == 16 and r["mode"] == "ep_pA"
              and r["cpu_us"] == c_]
        N[f"CoRp{W_}HelpWr{sfx}"] = f1(st.mean(x["wr_ns"] / x["wr_n"] / 1e3 for x in _h))
        assert min(x["wr_cards"] / x["cpu_n"] for x in _h) >= k_ - 1.01, "text: the helpers took every other GPU"
N["CoCheckSixteen"] = checked("qd6_v", lambda m: True)
# qe4_v16, qe4_v4: the final build's claimed delivery without the attention stand-in, four GPUs, graph and eager
_qe = [x for t in ("qe4_v16", "qe4_v4") for x in [checked(t, lambda m: True)] if glob.glob(f"{B}/results/{t}.rank0.jsonl")]
N["CoCheckNoAttn"] = f"{sum(int(x.replace('{,}', '')) for x in _qe):,}".replace(",", "{,}") if len(_qe) == 2 else "??"
# qa4_n*, qa4_s*: the same checks on a build that counts the GPU waits that found a later layer's completion word
# (dev_ahead, cumulative per join and rank: differenced in execution order, i.e. file order), without (n) and with (s)
# the attention stand-in
def ahead(tag):
    tot = {"g": 0, "e": 0, "waits": 0, "serial": 0, "claimed": 0}
    for f in sorted(glob.glob(f"{B}/results/{tag}.rank*.jsonl")):
        prev = collections.defaultdict(int)
        for r in load(f):
            s_ = r["stats"]
            assert s_["bad"] == 0 and s_["dev_timeouts"] == 0, (f, r["mode"])
            d_ = s_["dev_ahead"] - prev[r["mode"]]
            prev[r["mode"]] = s_["dev_ahead"]
            tot["g" if r["graph"] else "e"] += d_
            tot["serial" if r["mode"] == "early_ccl" else "claimed"] += d_
            tot["waits"] += s_["checked"]
    return tot


if all(glob.glob(f"{B}/results/qa4_{t}.rank0.jsonl") for t in ("n16", "n4", "s16", "s4")):
    AN = {t: ahead(f"qa4_{t}") for t in ("n16", "n4", "s16", "s4")}
    for t, nm in (("n16", "NoAttnSixteen"), ("n4", "NoAttnFour"), ("s16", "AttnSixteen"), ("s4", "AttnFour")):
        N[f"CoAhead{nm}"] = str(AN[t]["g"] + AN[t]["e"])
        N[f"CoAhead{nm}Graph"] = str(AN[t]["g"])
    N["CoAheadWaits"] = f"{AN['n16']['waits']:,}".replace(",", "{,}")
    N["CoAheadSerial"] = str(AN["n16"]["serial"] + AN["n4"]["serial"])
    N["CoAheadClaimed"] = str(AN["n16"]["claimed"] + AN["n4"]["claimed"])
    assert len({AN[t]["waits"] for t in AN}) == 1, "the same number of checked layers in every qa4 session"

# qp6_t: placement control, the proxy alone on core 20 (ep_s0: no helpers, so the serial path) next to the helper
# variants' proxy cores, against early_ccl on core 114 in the same session; today's proxy on core 29 against core 102
# in qd6_t, with early_ccl (core 114 in both) as the anchor between the two sessions
if glob.glob(f"{B}/results/qp6_t.rank0.jsonl") and glob.glob(f"{B}/results/qd6_t.rank0.jsonl"):
    SP, SD = QS("qp6"), QS("qd6")
    for c_, sfx in ((CB, ""), (CL, "Long")):
        d = [abs(SP.lay(n, c_, cols, "ep_s0") - SP.lay(n, c_, cols, "early_ccl")) for n in (1, 4, 16) for cols in SP.cols]
        N[f"CoPlSerial{sfx}Max"] = f1(max(d))
        g = [abs(SP.lay(16, c_, cols, "gi_ccl") - SD.lay(16, c_, cols, "gi_ccl")) for cols in SP.cols]
        a = [abs(SP.lay(16, c_, cols, "early_ccl") - SD.lay(16, c_, cols, "early_ccl")) for cols in SP.cols]
        N[f"CoPlToday{sfx}Max"], N[f"CoPlAnchor{sfx}Max"] = f1(max(g)), f1(max(a))

# ---------------------------------------------------------------- session D: four GPUs (two per socket), final build;
# today's order, early reduction (proxy alone) and early reduction with three sleeping claimed helpers; per launch the
# batch-1 probes (6 windows of 128 tokens), then 3 waves of 8 and 3 of 16 concurrent requests (one window each);
# GSM8K-200 in round 1 for today's order and early reduction
def field_windows(path, total):  # per served MoE layer, over the windows of exactly 128 tokens of every layer
    rows = [json.loads(l) for l in open(path, errors="replace") if l.strip().startswith("{")] if os.path.exists(path) else []
    return [(total(d) - total(p)) / (d["served"] - p["served"]) for p, d in zip(rows, rows[1:])
            if d["served"] - p["served"] == 128 * L]


def d_session(tag="d"):
    E = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{B}/e2e/results/{tag}_tp4_*.json")):
        d = json.load(open(f))
        if "error" in d:
            continue
        arm, rnd = d["tag"][len(tag) + 1:].rsplit("_", 1)
        gi = arm.endswith("giar")
        w = gi_windows(f"{B}/e2e/logs/gistats_{d['tag']}") if gi else mc_windows(f"{B}/e2e/logs/stats_{d['tag']}.rank0")
        assert len(w) >= 12, (d["tag"], len(w))
        x = {"r": int(rnd), "gsm": d["gsm8k"]}
        sf = f"{B}/e2e/logs/stats_{d['tag']}.rank0"
        # the proxy's own writes of the CPU output; with claimed helpers, its wait for the previous layer's claimed
        # writes (inside cpu_us) and the GPUs the helpers delivered, per layer (logged from session E on)
        # wrw: the same with the completion words (total - cpu = t4 - t1 on every path; with claimed helpers "wr"
        # already includes the proxy's words, the proxy alone logs them apart)
        ww = {} if gi else {"wr": field_windows(sf, lambda r: r["cpu_out_push_us"] * r["served"]),
                            "wrw": field_windows(sf, lambda r: (r["total_us"] - r["cpu_us"]) * r["served"]),
                            "wait": field_windows(sf, lambda r: r.get("wr_wait_us", 0) * r.get("wr_wait_n", 0)),
                            "cards": field_windows(sf, lambda r: r.get("wr_cards", 0))}
        for b_, t_, sl in ((1, (d["bs1_math"]["tpot_ms"] + d["bs1_general"]["tpot_ms"]) / 2, slice(0, 6)),
                           (8, d["conc"]["8"]["step_ms"], slice(6, 9)), (16, d["conc"]["16"]["step_ms"], slice(9, 12))):
            x[f"t{b_}"], x[f"c{b_}"] = t_, st.median(w[sl])  # median: one wave's window can hold a stall
            x[f"r{b_}"] = t_ - L * x[f"c{b_}"] / 1e3
            for k_, v_ in ww.items():
                x[f"{k_}{b_}"] = st.median(v_[sl]) if len(v_) >= 12 else None
        E[arm].append(x)
    return E


ED = d_session()
DARMS = (("tp4_giar", "Giar", "today"), ("tp4_early", "Early", "early"),
         ("tp4_earlyh", "EarlyH", "+ helpers, 15"))
if all(ED.get(a_) for a_, _, _ in DARMS):
    mm = lambda arm, k: st.median(x[k] for x in ED[arm])  # noqa: E731
    N["EDRounds"] = str(min(len(ED[a_]) for a_, _, _ in DARMS))
    assert N["EDRounds"] == "2", "the text says two rounds"
    rows = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{1.5pt}",
            r"\caption{Sessions D to F, four GPUs, final build: time per output token at batch size 1 and per decode",
            r"step with 8 and 16 concurrent requests (ms), the CPU expert step per MoE layer (\textmu s) and the rest of",
            r"the token or step (ms; CPU: median of the launch's 128-token windows), median over the launches (one per",
            r"round); each column is its own median, so rest is not ms minus 48 $\times$ CPU. Today: today's order;",
            r"early: early reduction; + helpers: early reduction with three sleeping claimed helpers that write the CPU",
            r"output with the proxy, waking 15 or 40\,\textmu s before the predicted end of the CPU step; control: today's",
            r"order through early reduction's proxies. With helpers, the CPU column also holds the proxy's wait for the",
            r"previous layer's claimed writes, which is timed with the CPU step.}",
            r"\label{tab:batch}",
            r"\begin{tabular}{@{}lrrr@{\hspace{5pt}}rrr@{\hspace{5pt}}rrr@{}}", r"\toprule",
            r"& \multicolumn{3}{c}{batch 1} & \multicolumn{3}{c}{batch 8} & \multicolumn{3}{c}{batch 16}\\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
            r"& ms & CPU & rest & ms & CPU & rest & ms & CPU & rest\\", r"\midrule",
            r"\multicolumn{10}{@{}l}{\emph{session D, two rounds}}\\"]
    for arm, nm, labx in DARMS:
        rows.append(labx + "".join(f" & {mm(arm, f't{b_}'):.2f} & {mm(arm, f'c{b_}'):.0f} & {mm(arm, f'r{b_}'):.2f}"
                                   for b_ in (1, 8, 16)) + r"\\")
        for b_, bw in ((1, "One"), (8, "Eight"), (16, "Sixteen")):
            N[f"ED{nm}{bw}Ms"], N[f"ED{nm}{bw}Rest"] = f"{mm(arm, f't{b_}'):.2f}", f"{mm(arm, f'r{b_}'):.2f}"
            N[f"ED{nm}{bw}Cpu"] = f0(mm(arm, f"c{b_}"))
            v = [x[f"c{b_}"] for x in ED[arm]]
            N[f"ED{nm}{bw}CpuMin"], N[f"ED{nm}{bw}CpuMax"] = f0(min(v)), f0(max(v))
    for b_, bw in ((1, "One"), (8, "Eight"), (16, "Sixteen")):
        for arm, nm, _ in DARMS[1:]:
            N[f"ED{nm}{bw}Pct"] = pc(mm("tp4_giar", f"t{b_}"), mm(arm, f"t{b_}"))
            N[f"ED{nm}{bw}RestUs"] = us(mm("tp4_giar", f"r{b_}"), mm(arm, f"r{b_}"))
            rg_ = {x["r"]: x[f"r{b_}"] for x in ED["tp4_giar"]}
            rr_ = [(rg_[x["r"]] - x[f"r{b_}"]) * 1000 / L for x in ED[arm] if x["r"] in rg_]
            N[f"ED{nm}{bw}RoundMin"], N[f"ED{nm}{bw}RoundMax"] = f1(min(rr_)), f1(max(rr_))
    t16 = {a_: mm(a_, "t16") for a_, _, _ in DARMS}
    N["EDEarlyHSixteenSlowPct"] = f1(100 * (t16["tp4_earlyh"] - t16["tp4_giar"]) / t16["tp4_giar"])
    # text: early reduction not slower in either round for 16 requests; with helpers the CPU step was longer in every
    # launch than in every launch without them
    assert float(N["EDEarlySixteenRoundMin"]) > 0 and float(N["EDEarlyHSixteenSlowPct"]) > 0
    assert min(x["c16"] for x in ED["tp4_earlyh"]) > max(x["c16"] for a_ in ("tp4_giar", "tp4_early") for x in ED[a_])
    # batch 1 as the control: the final build gives the helpers no GPU below 2 tokens, so "early" and "+ helpers"
    # deliver alike there; their rests per round show what two launches resolve
    r1 = {x["r"]: x["r1"] for x in ED["tp4_early"]}
    ctl = [abs(x["r1"] - r1[x["r"]]) * 1000 / L for x in ED["tp4_earlyh"] if x["r"] in r1]
    N["EDCtrlOneMin"], N["EDCtrlOneMax"] = f1(min(ctl)), f1(max(ctl))
    for arm, nm in (("tp4_early", ""), ("tp4_earlyh", "H")):
        for b_, bw in ((8, "Eight"), (16, "Sixteen")):
            N[f"EDWr{nm}{bw}"] = f1(st.median(x[f"wr{b_}"] for x in ED[arm]))
    N["EDWrWSixteen"] = f1(st.median(x["wrw16"] for x in ED["tp4_early"]))
    for b_, bw in ((1, "One"), (8, "Eight")):  # the part of the gain outside the CPU step, in % of today's time
        N[f"EDEarly{bw}RestPct"] = f1(float(N[f"EDEarly{bw}RestUs"]) * L / 10 / mm("tp4_giar", f"t{b_}"))
    gs = {arm: next(x["gsm"] for x in ED[arm] if x["gsm"]) for arm in ("tp4_giar", "tp4_early")
          if any(x["gsm"] for x in ED[arm])}
    for arm, nm in (("tp4_giar", "Giar"), ("tp4_early", "Early")):
        N[f"AccFour{nm}"] = f"{100 * gs[arm]['score']:.1f}" if arm in gs else "??"
        N[f"TputFour{nm}"] = f"{gs[arm]['tput_c16']:.0f}" if arm in gs else "??"
        N[f"TruncFour{nm}"] = f"{100 * gs[arm]['truncated']:.1f}" if arm in gs else "??"

# ---------------------------------------------------------------- session E: as D (cards, build) with the proxy's wait
# and the helpers' GPUs logged, three rounds whose order rotates by one arm, and helpers waking 15 or 40 us early
EE = d_session("e")
EARMS = DARMS + (("tp4_earlyhm", "EarlyHM", "+ helpers, 40"),)
if ED and all(len(EE.get(a_, [])) == 3 for a_, _, _ in EARMS):
    me = lambda arm, k: st.median(x[k] for x in EE[arm])  # noqa: E731
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{@{}l}{\emph{session E, three rounds}}\\")
    for arm, nm, labx in EARMS:
        rows.append(labx)
        rows[-1] += "".join(f" & {me(arm, f't{b_}'):.2f} & {me(arm, f'c{b_}'):.0f} & {me(arm, f'r{b_}'):.2f}"
                            for b_ in (1, 8, 16)) + r"\\"
        for b_, bw in ((1, "One"), (8, "Eight"), (16, "Sixteen")):
            N[f"EE{nm}{bw}Ms"], N[f"EE{nm}{bw}Rest"] = f"{me(arm, f't{b_}'):.2f}", f"{me(arm, f'r{b_}'):.2f}"
            v = [x[f"c{b_}"] for x in EE[arm]]
            N[f"EE{nm}{bw}Cpu"], N[f"EE{nm}{bw}CpuMin"], N[f"EE{nm}{bw}CpuMax"] = f0(st.median(v)), f0(min(v)), f0(max(v))
            if nm == "Giar":
                continue
            N[f"EE{nm}{bw}Pct"] = pc(me("tp4_giar", f"t{b_}"), me(arm, f"t{b_}"))
            N[f"EE{nm}{bw}RestUs"] = us(me("tp4_giar", f"r{b_}"), me(arm, f"r{b_}"))
            rg_ = {x["r"]: x[f"r{b_}"] for x in EE["tp4_giar"]}
            rr_ = [(rg_[x["r"]] - x[f"r{b_}"]) * 1000 / L for x in EE[arm]]
            N[f"EE{nm}{bw}RoundMin"], N[f"EE{nm}{bw}RoundMax"] = f1(min(rr_)), f1(max(rr_))
            N[f"EE{nm}{bw}Wr"] = f1(st.median(x[f"wr{b_}"] for x in EE[arm]))
            N[f"EE{nm}{bw}WrW"] = f1(st.median(x[f"wrw{b_}"] for x in EE[arm]))
            N[f"EE{nm}{bw}Cards"] = f"{st.median(x[f'cards{b_}'] for x in EE[arm]):.1f}"
            N[f"EE{nm}{bw}WaitMax"] = f1(max(x[f"wait{b_}"] for x in EE[arm]))
    N["EEWaitMax"] = f1(max(x[f"wait{b_}"] for arm in ("tp4_earlyh", "tp4_earlyhm") for x in EE[arm] for b_ in (1, 8, 16)))
    r1e = {x["r"]: x["r1"] for x in EE["tp4_early"]}
    ctl = [abs(x["r1"] - r1e[x["r"]]) * 1000 / L for arm in ("tp4_earlyh", "tp4_earlyhm") for x in EE[arm]]
    N["EECtrlOneMin"], N["EECtrlOneMax"] = f1(min(ctl)), f1(max(ctl))
    # with helpers, CPU step against the proxy alone and today's order at batch 16 (session D showed it longer)
    hc = [x["c16"] for x in EE["tp4_earlyh"]] + [x["c16"] for x in EE["tp4_earlyhm"]]
    oc = [x["c16"] for a_ in ("tp4_giar", "tp4_early") for x in EE[a_]]
    N["EEHelpCpuSixteenMin"], N["EEHelpCpuSixteenMax"] = f0(min(hc)), f0(max(hc))
    N["EEOtherCpuSixteenMin"], N["EEOtherCpuSixteenMax"] = f0(min(oc)), f0(max(oc))
    # batch 16: the per-round differences of all three early-reduction configurations against today's order
    rg16 = {x["r"]: x["r16"] for x in EE["tp4_giar"]}
    d16 = [(rg16[x["r"]] - x["r16"]) * 1000 / L for a_ in ("tp4_early", "tp4_earlyh", "tp4_earlyhm") for x in EE[a_]]
    N["EESixteenRoundMin"], N["EESixteenRoundMax"] = sgn(min(d16)), sgn(max(d16))
    assert max(hc) < max(oc), "text: with helpers the CPU step was not longer"
    N["EEEarlyHMEightStepPct"] = N["EEEarlyHMEightPct"]
# ---------------------------------------------------------------- session F: as D and E (cards, build), six rounds in a
# Williams order of today's order, early reduction (proxy alone) and the control: today's order (rank 0's hand-off,
# then the all-reduce) through the extension's kGi join with early reduction's proxies and placement (TPJOIN=3)
EF = d_session("f")
FARMS = (("tp4_giar", "Giar", "today"), ("tp4_early", "Early", "early"), ("tp4_gictl", "Ctl", "control"))
BW = ((1, "One"), (8, "Eight"), (16, "Sixteen"))
if ED and all(len(EF.get(a_, [])) == 6 for a_, _, _ in FARMS):
    mf = lambda arm, k: st.median(x[k] for x in EF[arm])  # noqa: E731
    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{@{}l}{\emph{session F, six rounds}}\\")
    for arm, nm, labx in FARMS:
        rows.append(labx + "".join(f" & {mf(arm, f't{b_}'):.2f} & {mf(arm, f'c{b_}'):.0f} & {mf(arm, f'r{b_}'):.2f}"
                                   for b_ in (1, 8, 16)) + r"\\")
    rnd = lambda E, arm, k: {x["r"]: x[k] for x in E[arm]}  # noqa: E731

    def paired(E, a_, b_, k, scale):  # per round: a_ minus b_ (same round), times scale
        A_, B_ = rnd(E, a_, k), rnd(E, b_, k)
        return [(A_[r] - B_[r]) * scale for r in sorted(A_) if r in B_]

    for b_, bw in BW:
        # the whole step: % shorter with early reduction than today's order in the same round
        g_, e_ = rnd(EF, "tp4_giar", f"t{b_}"), rnd(EF, "tp4_early", f"t{b_}")
        v = [100 * (g_[r] - e_[r]) / g_[r] for r in sorted(g_)]
        N[f"EFStep{bw}Med"], N[f"EFStep{bw}Min"], N[f"EFStep{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        N[f"EFStep{bw}Shorter"] = str(sum(1 for x in v if x > 0))
        c_ = rnd(EF, "tp4_gictl", f"t{b_}")  # the same against the control (same proxies and CPU-step boundaries)
        v = [100 * (c_[r] - e_[r]) / c_[r] for r in sorted(c_)]
        N[f"EFStepCtl{bw}Med"], N[f"EFStepCtl{bw}Min"], N[f"EFStepCtl{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        N[f"EFStepCtl{bw}Shorter"] = str(sum(1 for x in v if x > 0))
        v = [100 * (c_[r] - g_[r]) / g_[r] for r in sorted(c_)]  # the control against today's order: % longer
        N[f"EFStepCtlGiar{bw}Med"], N[f"EFStepCtlGiar{bw}Min"], N[f"EFStepCtlGiar{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        # outside the CPU step, us per layer, positive = shorter than the reference
        for a_, ref, nm in (("tp4_early", "tp4_giar", "Early"), ("tp4_gictl", "tp4_giar", "Ctl"),
                            ("tp4_early", "tp4_gictl", "EarlyCtl")):
            v = paired(EF, ref, a_, f"r{b_}", 1000 / L)
            N[f"EFRest{nm}{bw}Med"], N[f"EFRest{nm}{bw}Min"], N[f"EFRest{nm}{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
            # the CPU step, us per layer, positive = longer than the reference
            v = paired(EF, a_, ref, f"c{b_}", 1)
            N[f"EFCpu{nm}{bw}Med"], N[f"EFCpu{nm}{bw}Min"], N[f"EFCpu{nm}{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
            N[f"EFCpu{nm}{bw}Longer"] = str(sum(1 for x in v if x > 0))
        for arm, nm, _ in FARMS:
            v = [x[f"c{b_}"] for x in EF[arm]]
            N[f"EF{nm}{bw}Cpu"], N[f"EF{nm}{bw}CpuMin"], N[f"EF{nm}{bw}CpuMax"] = f0(st.median(v)), f0(min(v)), f0(max(v))
            N[f"EF{nm}{bw}Ms"], N[f"EF{nm}{bw}Rest"] = f"{mf(arm, f't{b_}'):.2f}", f"{mf(arm, f'r{b_}'):.2f}"
    N["EFGreedySame"] = "yes" if len({json.load(open(f))["greedy_text"] for f in glob.glob(f"{B}/e2e/results/f_tp4_gi*.json")}) == 1 else "no"
    # sessions D to F: early reduction alone against today's order, whole step per round (% shorter), and the largest
    # range of one configuration's CPU step over the launches of one session at batch 8 or 16
    for b_, bw in BW:
        v = []
        for E in (ED, EE, EF):
            g_ = rnd(E, "tp4_giar", f"t{b_}")
            v += [100 * (g_[x["r"]] - x[f"t{b_}"]) / g_[x["r"]] for x in E["tp4_early"] if x["r"] in g_]
        N[f"EDEStep{bw}Min"], N[f"EDEStep{bw}Max"] = sgn(min(v)), sgn(max(v))
        N[f"EDEStep{bw}N"] = str(len(v))
        N[f"EDEStep{bw}Shorter"], N[f"EDEStep{bw}Med"] = str(sum(1 for x in v if x > 0)), sgn(st.median(v))
    _f = lambda k: float(N[k].replace("$-$", "-"))  # noqa: E731
    # text of "Six rounds and a control" and the summary after it
    assert N["EFGreedySame"] == "yes" and N["EFStepOneShorter"] == "6" and N["EFCpuEarlyEightLonger"] == "6"
    assert _f("EFRestEarlyCtlEightMin") > 0 and _f("EFRestEarlyCtlOneMin") > 0 and abs(_f("EFRestEarlyCtlSixteenMed")) < 2
    assert N["EDEStepOneShorter"] == N["EDEStepOneN"] and 2 * int(N["EDEStepEightShorter"]) > int(N["EDEStepEightN"])
    assert 2 * int(N["EDEStepSixteenShorter"]) <= int(N["EDEStepSixteenN"])
    for b_, bw in ((8, "Eight"), (16, "Sixteen")):  # early reduction's CPU step against today's, per round, D to F
        v = []
        for E in (ED, EE, EF):
            g_ = rnd(E, "tp4_giar", f"c{b_}")
            v += [x[f"c{b_}"] - g_[x["r"]] for x in E["tp4_early"] if x["r"] in g_]
        N[f"EDECpu{bw}Longer"], N[f"EDECpu{bw}N"] = str(sum(1 for x in v if x > 0)), str(len(v))
    # the control against today's order after the session's first launch (round 1 started with the control)
    cc_ = [d for r, d in zip(sorted(rnd(EF, "tp4_gictl", "c8")), paired(EF, "tp4_gictl", "tp4_giar", "c8", 1)) if r > 1]
    N["EFCpuCtlEightMaxLater"] = f1(max(cc_))
    assert EF["tp4_gictl"][0]["r"] == 1 and max(cc_) < 4
    # batch 8: rest shorter and CPU step longer per layer give about the whole step's median gain
    _est = (_f("EFRestEarlyEightMed") - _f("EFCpuEarlyEightMed")) * L / 1000 / mf("tp4_giar", "t8") * 100
    assert abs(_est - _f("EFStepEightMed")) < 0.3, _est
    N["EFEarlyEightRestUs"] = us(mf("tp4_giar", "r8"), mf("tp4_early", "r8"))
    _r8 = [_f(k) for k in ("EDEarlyEightRestUs", "EEEarlyEightRestUs", "EFEarlyEightRestUs")]
    N["ERestEightMin"], N["ERestEightMax"] = f1(min(_r8)), f1(max(_r8))
    N["EDECpuSpreadMax"] = f0(max(max(x[f"c{b_}"] for x in E[a_]) - min(x[f"c{b_}"] for x in E[a_])
                                  for E in (ED, EE, EF) for a_ in E for b_ in (8, 16)))
    assert _f("EDECpuSpreadMax") > max(_f("EFRestEarlyEightMed"), _f("EDEarlyEightRestUs"), _f("EEEarlyEightRestUs"))
# ---------------------------------------------------------------- session G: four GPUs (two per socket, other cards),
# site_cost7, all arms through the join with rank 0's proxy: today's order with element-wise copies (ctl) and with
# 16-byte copies (ctlv), early reduction with 16-byte copies (earlyv), and ctlv plus a discarded all-reduce of the same
# size during the CPU step (ctlarv); one discarded warm launch (round 0), then a 4x4 Williams square
EG = {a_: [x for x in v if 1 <= x["r"] <= 3] for a_, v in d_session("g").items()}  # rounds 1-3 (three rows of the square)
GARMS = (("tp4_ctl", "Ctl", "today"), ("tp4_ctlv", "CtlV", "16-byte"),
         ("tp4_earlyv", "EarlyV", "early"), ("tp4_ctlarv", "ArV", "16-byte + AR"))
if all(len(EG.get(a_, [])) == 3 for a_, _, _ in GARMS):
    mg = lambda arm, k: st.median(x[k] for x in EG[arm])  # noqa: E731
    rg = lambda arm, k: {x["r"]: x[k] for x in EG[arm]}  # noqa: E731
    gr = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{1.5pt}",
          r"\caption{Session G, four GPUs, three rounds (the first three rows of a Williams square, so positions are not balanced) after a discarded warm launch, every arm",
          r"through the extension with rank 0's proxy: time per output token at batch size 1 and per decode step with 8",
          r"and 16 concurrent requests (ms), the CPU expert step per MoE layer (\textmu s) and the rest (ms), medians",
          r"over the rounds as in Table~\ref{tab:batch}. Today: today's order, rank 0 adds the CPU output, then the",
          r"all-reduce; 16-byte: the same with 16-byte copies in the hand-off's kernels; 16-byte + AR: 16-byte plus an",
          r"all-reduce of the same size during the CPU step, discarded. The session's early-reduction arm is not shown:",
          r"another job used part of the host during its launches.}",
          r"\label{tab:vec}",
          r"\begin{tabular}{@{}lrrr@{\hspace{4pt}}rrr@{\hspace{4pt}}rrr@{}}", r"\toprule",
          r"& \multicolumn{3}{c}{batch 1} & \multicolumn{3}{c}{batch 8} & \multicolumn{3}{c}{batch 16}\\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
          r"& ms & CPU & rest & ms & CPU & rest & ms & CPU & rest\\", r"\midrule"]
    for arm, nm, labx in GARMS:
        if labx.strip().startswith("early"):
            continue  # excluded in the text (another job on the host during its launches)
        gr.append(labx + "".join(f" & {mg(arm, f't{b_}'):.2f} & {mg(arm, f'c{b_}'):.0f} & {mg(arm, f'r{b_}'):.2f}"
                                 for b_ in (1, 8, 16)) + r"\\")
    gr += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_vec.tex", "w").write("\n".join(gr) + "\n")

    def gpair(a_, b_, k, scale):  # per round: a_ minus b_, times scale
        A_, B_ = rg(a_, k), rg(b_, k)
        return [(A_[r] - B_[r]) * scale for r in sorted(A_) if r in B_]

    def gset(name, v, cnt=True):
        N[f"{name}Med"], N[f"{name}Min"], N[f"{name}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        if cnt:
            N[f"{name}Pos"] = str(sum(1 for x in v if x > 0))

    for b_, bw in BW:
        for arm, nm, _ in GARMS:
            v = [x[f"c{b_}"] for x in EG[arm]]
            N[f"EG{nm}{bw}Cpu"], N[f"EG{nm}{bw}CpuMin"], N[f"EG{nm}{bw}CpuMax"] = f0(st.median(v)), f0(min(v)), f0(max(v))
            N[f"EG{nm}{bw}Ms"], N[f"EG{nm}{bw}Rest"] = f"{mg(arm, f't{b_}'):.2f}", f"{mg(arm, f'r{b_}'):.2f}"
        # whole step, % shorter than the reference in the same round (Pos = rounds shorter)
        for a_, ref, nm in (("tp4_ctlv", "tp4_ctl", "Vec"), ("tp4_earlyv", "tp4_ctlv", "Early"),
                            ("tp4_earlyv", "tp4_ctl", "Both"), ("tp4_ctlarv", "tp4_ctlv", "Ar")):
            R_, A_ = rg(ref, f"t{b_}"), rg(a_, f"t{b_}")
            gset(f"EGStep{nm}{bw}", [100 * (R_[r] - A_[r]) / R_[r] for r in sorted(R_)])
            gset(f"EGRest{nm}{bw}", gpair(ref, a_, f"r{b_}", 1000 / L))  # us per layer outside the CPU step, + = shorter
            gset(f"EGCpu{nm}{bw}", gpair(a_, ref, f"c{b_}", 1))  # CPU step us per layer, + = longer
        gset(f"EGCpuEarlyAr{bw}", gpair("tp4_earlyv", "tp4_ctlarv", f"c{b_}", 1))
    # another job (two of the host's other GPUs, 56 cores of socket 1) ran during part of the session; seconds of each
    # launch's measured windows that overlap it (results/g_peer_windows.txt, UTC clock times on 15 December)
    import datetime
    _pw = []
    for ln in open(f"{B}/e2e/results/g_peer_windows.txt"):
        a0, b0 = ln.split()[0].split("-")
        _pw.append(tuple(datetime.datetime.strptime(f"2026-12-15 {t_}", "%Y-%m-%d %H:%M:%S").replace(
            tzinfo=datetime.timezone.utc).timestamp() for t_ in (a0, b0)))

    def g_shared(arm, r, phases):  # True if any of the phases' windows overlaps the other job
        w_ = json.load(open(f"{B}/e2e/results/g_{arm}_{r}.json"))["windows"]
        return any(min(w_[ph][1], y) > max(w_[ph][0], x) for ph in phases for x, y in _pw)

    _sh = {(a_, r): g_shared(a_, r, ("math", "general", "conc8")) for a_, _, _ in GARMS for r in (1, 2, 3)}
    assert all(_sh[("tp4_earlyv", r)] for r in (1, 2, 3)) and not any(_sh[("tp4_ctlv", r)] for r in (1, 2, 3))
    assert [r for r in (1, 2, 3) if _sh[("tp4_ctlarv", r)]] == [r for r in (1, 2, 3) if _sh[("tp4_ctl", r)]] == [2]
    _ea = dict(zip((1, 2, 3), gpair("tp4_earlyv", "tp4_ctlarv", "c8", 1)))
    N["EGCpuEarlyArEightShared"] = sgn(_ea[2])
    N["EGCpuEarlyArEightAloneMin"], N["EGCpuEarlyArEightAloneMax"] = sgn(min(_ea[1], _ea[3])), sgn(max(_ea[1], _ea[3]))
    assert _ea[2] < 5 < min(_ea[1], _ea[3])
    # today's order with either copy width and with the concurrent all-reduce: one greedy text, the same as session
    # F's today and control; early reduction (reordered bf16 sum): one text of its own, the same as in session F
    _gt = lambda pat: {json.load(open(f))["greedy_text"] for f in glob.glob(f"{B}/e2e/results/{pat}.json")}  # noqa: E731
    _tod = _gt("g_tp4_ctl*_[1-3]") | _gt("f_tp4_gi*_[1-6]")
    _ear = _gt("g_tp4_earlyv_[1-3]") | _gt("f_tp4_early_[1-6]")
    N["EGGreedySame"] = "yes" if len(_tod) == 1 and len(_ear) == 1 else "no"
    assert N["EGGreedySame"] == "yes"
    N["EGRounds"] = "3"
    _g = lambda k: float(N[k].replace("$-$", "-"))  # noqa: E731
    # text of "16-byte copies and a concurrent all-reduce"
    assert N["EGStepVecEightPos"] == N["EGStepVecSixteenPos"] == N["EGStepEarlyOnePos"] == "3"
    assert all(N[f"EGStepBoth{bw}Pos"] == "3" for _, bw in BW) and N["EGCpuEarlyArEightPos"] == "3"
    assert _g("EGRestEarlyEightMin") > 0 and _g("EGCpuEarlyEightMin") > 0 and _g("EGRestEarlySixteenMed") < 0
    assert abs(_g("EGCpuArEightMed")) < 2 and _g("EGCpuEarlyArEightMin") > 0
# ---------------------------------------------------------------- session H: Mixtral-8x7B (32 MoE layers, 8 experts,
# top 2, hidden 4096, 4 of 8 experts per layer on the GPUs), the cards of session G; today's order (GI mailbox + AR)
# against early reduction (proxy alone), warm launch (round 0) discarded, rounds AB BA AB
def h_session(tag="h", layers=32):
    global L
    L0, L = L, layers  # mc_windows / gi_windows / field_windows read the layer count
    try:
        E = collections.defaultdict(list)
        for f in sorted(glob.glob(f"{B}/e2e/results/{tag}_mx4_*.json")):
            d = json.load(open(f))
            if "error" in d:
                continue
            arm, rnd_ = d["tag"][len(tag) + 1:].rsplit("_", 1)
            if int(rnd_) < 1:
                continue
            gi = arm.endswith("giar")
            w = gi_windows(f"{B}/e2e/logs/gistats_{d['tag']}") if gi else mc_windows(f"{B}/e2e/logs/stats_{d['tag']}.rank0")
            assert len(w) >= 12, (d["tag"], len(w))
            x = {"r": int(rnd_), "text": d.get("greedy_text")}
            for b_, t_, sl in ((1, (d["bs1_math"]["tpot_ms"] + d["bs1_general"]["tpot_ms"]) / 2, slice(0, 6)),
                               (8, d["conc"]["8"]["step_ms"], slice(6, 9)), (16, d["conc"]["16"]["step_ms"], slice(9, 12))):
                x[f"t{b_}"], x[f"c{b_}"] = t_, st.median(w[sl])
                x[f"r{b_}"] = t_ - L * x[f"c{b_}"] / 1e3
            E[arm].append(x)
        return E
    finally:
        L = L0


EH = h_session()
HARMS = (("mx4_giar", "Giar", "today"), ("mx4_early", "Early", "early"))
if all(len(EH.get(a_, [])) == 3 for a_, _, _ in HARMS):
    LH = 32
    mh = lambda arm, k: st.median(x[k] for x in EH[arm])  # noqa: E731
    rh = lambda arm, k: {x["r"]: x[k] for x in EH[arm]}  # noqa: E731
    hr = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{1.5pt}",
          r"\caption{Session H, Mixtral-8x7B (BF16, 32 MoE layers, 8 experts of which 2 per token, hidden size 4096;",
          r"4 of 8 experts per layer on the GPUs), four GPUs, three rounds after a discarded warm launch: columns as",
          r"in Table~\ref{tab:batch}, medians over the rounds.}",
          r"\label{tab:mixtral}",
          r"\begin{tabular}{@{}lrrr@{\hspace{5pt}}rrr@{\hspace{5pt}}rrr@{}}", r"\toprule",
          r"& \multicolumn{3}{c}{batch 1} & \multicolumn{3}{c}{batch 8} & \multicolumn{3}{c}{batch 16}\\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
          r"& ms & CPU & rest & ms & CPU & rest & ms & CPU & rest\\", r"\midrule"]
    for arm, nm, labx in HARMS:
        hr.append(labx + "".join(f" & {mh(arm, f't{b_}'):.2f} & {mh(arm, f'c{b_}'):.0f} & {mh(arm, f'r{b_}'):.2f}"
                                 for b_ in (1, 8, 16)) + r"\\")
    hr += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_mixtral.tex", "w").write("\n".join(hr) + "\n")
    for b_, bw in BW:
        for arm, nm, _ in HARMS:
            v = [x[f"c{b_}"] for x in EH[arm]]
            N[f"EH{nm}{bw}Cpu"], N[f"EH{nm}{bw}CpuMin"], N[f"EH{nm}{bw}CpuMax"] = f0(st.median(v)), f0(min(v)), f0(max(v))
            N[f"EH{nm}{bw}Ms"], N[f"EH{nm}{bw}Rest"] = f"{mh(arm, f't{b_}'):.2f}", f"{mh(arm, f'r{b_}'):.2f}"
        G_, E_ = rh("mx4_giar", f"t{b_}"), rh("mx4_early", f"t{b_}")
        v = [100 * (G_[r] - E_[r]) / G_[r] for r in sorted(G_) if r in E_]
        N[f"EHStep{bw}Med"], N[f"EHStep{bw}Min"], N[f"EHStep{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        N[f"EHStep{bw}Shorter"] = str(sum(1 for x in v if x > 0))
        G_, E_ = rh("mx4_giar", f"r{b_}"), rh("mx4_early", f"r{b_}")
        v = [(G_[r] - E_[r]) * 1000 / LH for r in sorted(G_) if r in E_]
        N[f"EHRest{bw}Med"], N[f"EHRest{bw}Min"], N[f"EHRest{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        G_, E_ = rh("mx4_giar", f"c{b_}"), rh("mx4_early", f"c{b_}")
        v = [E_[r] - G_[r] for r in sorted(G_) if r in E_]
        N[f"EHCpu{bw}Med"], N[f"EHCpu{bw}Min"], N[f"EHCpu{bw}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
        N[f"EHCpu{bw}Longer"] = str(sum(1 for x in v if x > 0))
    N["EHGreedySame"] = "yes" if len({x["text"] for a_, _, _ in HARMS for x in EH[a_]}) == 1 else "no"
    N["EHRounds"] = "3"
if ED:
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_batch.tex", "w").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- sessions qv4: four GPUs (two per socket), stand-in
# attention all-reduce, element-wise (a0, b0) against 16-byte copies (a1, b1) in ABBA order, same build
if all(glob.glob(f"{B}/results/qv4_{t}.rank0.jsonl") for t in ("a0", "b0", "a1", "b1")):
    QV = {t: QS(f"qv4_{t}", suffix="") for t in ("a0", "b0", "a1", "b1")}
    for v, tags in (("E", ("a0", "b0")), ("V", ("a1", "b1"))):
        for n in (4, 16):
            for c_, sfx in ((CB, ""), (CL, "Long")):
                for m, nm in (("early_ccl", "Serial"), ("ep_cA", "SpinA"), ("ep_pA", "SleepA")):
                    sv = [x for t in tags for x in QV[t].save(n, c_, m)]
                    N[f"CoVq{v}{nm}{TOK[n]}{sfx}Min"], N[f"CoVq{v}{nm}{TOK[n]}{sfx}Max"] = f1(min(sv)), f1(max(sv))
        N[f"CoVq{v}TodaySixteen"] = f1(st.mean(QV[t].lay(16, CB, cols, "gi_ccl") for t in tags for cols in QV[t].cols))
    _vr = [abs(st.mean(QV[a_].T[k]) - st.mean(QV[b_].T[k])) for a_, b_ in (("a0", "b0"), ("a1", "b1")) for k in QV[a_].T]
    N["CoVqRepMed"], N["CoVqRepMax"] = f2(st.median(_vr)), f1(max(_vr))
    assert float(N["CoVqVSerialSixteenMax"]) < 0 < float(N["CoVqVSleepASixteenMin"]), "text: proxy alone slower, helpers save"
    N["CoVqVSerialSixteenLossMin"], N["CoVqVSerialSixteenLossMax"] = f1(-float(N["CoVqVSerialSixteenMax"])), f1(-float(N["CoVqVSerialSixteenMin"]))
    # the proxy's own writes for 16 tokens (proxy alone), per kernel width after 100 us steps and for both after 170
    N["CoVqEWrSixteen"] = f1(st.mean(QV[t].wr(16, CB) for t in ("a0", "b0")))
    N["CoVqVWrSixteen"] = f1(st.mean(QV[t].wr(16, CB) for t in ("a1", "b1")))
    N["CoVqWrSixteenLong"] = f1(st.mean(QV[t].wr(16, CL) for t in ("a0", "b0", "a1", "b1")))
    assert float(N["CoVqVWrSixteen"]) > float(N["CoVqEWrSixteen"]) + 5, "text: longer writes with 16-byte copies"

# every new macro the paper uses must exist (missing sessions -> "??", which --final refuses)
import re as _re
for _name in sorted(set(_re.findall(r"\\((?:Co|Sc|EC|ED|EE|EF|EG|EH|AccFour|TputFour|TruncFour)[A-Za-z]+)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")

# The threshold, re-analysed (r14 A6): early reduction's saving t_a + t_d - t_o on four GPUs, from the terms of
# Table tab:scale, linearly interpolated between the sampled 4 and 16 tokens; at 16 tokens either with the writes
# after 100 us CPU steps or with the writes after 170 us steps (the repeats of Table tab:anom, the end-to-end regime).
_S4 = SC[4]
_sv4 = _S4.ta(4) + _S4.td(4) - sc_to(_S4, 4)
_sv16 = _S4.ta(16) + _S4.td(16) - sc_to(_S4, 16)
_sv16l = _sv16 - (float(N["CoRpFourWrLong"]) - float(N["CoRpFourWr"]))
N["ThrSaveFour"], N["ThrSaveSixteen"], N["ThrSaveSixteenLong"] = f1(_sv4), f1(_sv16), sgn(_sv16l)
assert _sv4 > 0 and _sv16 > 0 and _sv16l < 0, (_sv4, _sv16, _sv16l)
N["ThrCrossLong"] = f0(4 + 12 * _sv4 / (_sv4 - _sv16l))
print("threshold re-analysis: saving 4 tok %.1f, 16 tok %.1f (100 us), %.1f (170 us writes), crossover %.1f tokens"
      % (_sv4, _sv16, _sv16l, 4 + 12 * _sv4 / (_sv4 - _sv16l)))
