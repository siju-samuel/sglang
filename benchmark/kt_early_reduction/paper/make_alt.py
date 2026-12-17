# Executed by make_numbers.py after make_b.py (shares its namespace). Session Y (Xeon 6980P host, run_alt.sh, TAG alt):
# the two simpler deliveries against today's order and early reduction (proxy alone), on 2, 4 and 6 GPUs, final build,
# recorded graphs, two mirrored repetitions (mc_probe_alt.py):
#   bcast_ccl   early all-reduce, then rank 0 reads c from host memory and a second all-reduce broadcasts it;
#   pullemu_ccl early all-reduce, then every GPU reads c from its own process's host memory (each rank has its own
#               stand-in CPU step): a lower bound on a pull design, without getting c to the other processes.
# plus the CPU-only cost of that missing step (pullcopy.c: the CPU output copied from the CPU-expert process into the
# other processes' own memory, release to the last copier's done word, median of 19,000; the cheaper of a cached and
# a non-temporal writer).
import re as _re2

_AW = (2, 4, 6)
_AN = (1, 4, 16)
_AWORD = {1: "One", 4: "Four", 16: "Sixteen", 2: "Two", 6: "Six"}
_AMODES = ("gi_ccl", "early_ccl", "ep_pA", "bcast_ccl", "pullemu_ccl")
_ATAG = "alta"  # with a stand-in attention all-reduce per layer and claimed delivery with sleeping helpers


def _m1(x):
    v = f"{x:.1f}"
    return ("$-$" + v.lstrip("-")) if v.startswith("-") and v != "-0.0" else v.replace("-0.0", "0.0")


_ALT = {}
for k_ in _AW:
    p_ = f"{B}/results/alt/{_ATAG}{k_}_t.rank0.jsonl"
    if not os.path.exists(p_):
        continue
    t_ = collections.defaultdict(list)
    to_ = 0
    for l_ in open(p_):
        r_ = json.loads(l_)
        t_[(r_["n"], r_["cpu_us"], r_["cols"], r_["mode"])].append(r_["layer_med_us"])
        to_ += r_["stats"].get("dev_timeouts", 0)
    assert to_ == 0, (p_, to_)
    _ALT[k_] = {kk: st.mean(v) for kk, v in t_.items()}
# copy cost: copiers = GPUs - 1, one per other GPU next to it (2 GPUs: the other socket)
_COPY = {}
_cfg = None
_pc = f"{B}/results/alt/pullcopy.txt"
if os.path.exists(_pc):
    for l_ in open(_pc):
        m_ = _re2.match(r"copiers (\S+)", l_)
        if m_:
            _cfg = m_.group(1)
            continue
        m_ = _re2.match(r"bytes=(\d+) copiers=(\d+) med_ns=(\d+)", l_)
        if m_ and _cfg is not None:
            nb, nk, ns = int(m_.group(1)), int(m_.group(2)), int(m_.group(3))
            if nk == 1 and _cfg != "240":
                continue  # the same-socket single copier is reported in the text only
            _COPY.setdefault((nk + 1, nb), []).append(ns / 1000)
_ALTOK = len(_ALT) == 3 and len(_COPY) == 9
if _ALTOK:
    rows_ = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{2.4pt}",
             r"\caption{The two simpler deliveries (session Y, first host, recorded graphs, oneCCL, a stand-in attention",
             r"all-reduce per layer, mean of two mirrored repetitions): CPU step longer ($t_c=100$\us, no GPU work), \us{}",
             r"per layer. Today: today's order; the other columns are savings against it. Early: early reduction, proxy",
             r"alone; helpers: with claimed delivery and one sleeping helper per other GPU. Broadcast: early all-reduce, then rank~0",
             r"reads $c$ from host memory and a second all-reduce broadcasts it. Pull: every GPU reads $c$ from its own",
             r"process's host memory after the early all-reduce, each with its own stand-in CPU step, a lower bound. Copy:",
             r"getting $c$ from the CPU-expert process into the other processes' memory on the CPU (one copier per other GPU,",
             r"release to the last copier's word, median). Pull + copy: the pull bound less the copy.}",
             r"\label{tab:alt}",
             r"\begin{tabular}{@{}rrrrrrrrr@{}}", r"\toprule",
             r"& & & \multicolumn{2}{c}{early} & & & &\\", r"\cmidrule(lr){4-5}",
             r"GPUs & tok. & today & proxy & helpers & bcast & pull & copy & pull+copy\\", r"\midrule"]
    bsave, pe1, pcs, pch = [], [], {}, []
    for k_ in _AW:
        for n_ in _AN:
            g_ = lambda m: _ALT[k_][(n_, 100, 0, m)]  # noqa: E731
            today, early, hp, bc, pl = (g_(m) for m in _AMODES)
            cp = min(_COPY[(k_, 2 * n_ * 2048)])
            se, sh, sb, sp, spc = today - early, today - hp, today - bc, today - pl, today - pl - cp
            N[f"Alt{_AWORD[k_]}{_AWORD[n_]}HelpSave"] = _m1(sh)
            N[f"Alt{_AWORD[k_]}{_AWORD[n_]}PullCopyOverHelp"] = _m1(spc - max(se, sh))
            bsave.append(sb)
            nm = f"Alt{_AWORD[k_]}{_AWORD[n_]}"
            N[f"{nm}Today"], N[f"{nm}EarlySave"], N[f"{nm}BcastSave"] = f1(today), _m1(se), _m1(sb)
            N[f"{nm}PullSave"], N[f"{nm}Copy"], N[f"{nm}PullCopySave"] = _m1(sp), f1(cp), _m1(spc)
            N[f"{nm}PullOverEarly"], N[f"{nm}PullCopyOverEarly"] = _m1(sp - se), _m1(spc - se)
            pcs[(k_, n_)] = spc - se
            if n_ == 1:
                pe1.append(sp - se)
            rows_.append(f"{k_} & {n_} & {f1(today)} & {_m1(se)} & {_m1(sh)} & {_m1(sb)} & {_m1(sp)} & {f1(cp)} & {_m1(spc)}\\\\")
            pch.append(spc - max(se, sh))
        if k_ != _AW[-1]:
            rows_.append(r"\addlinespace")
    rows_ += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_alt.tex", "w").write("\n".join(rows_) + "\n")
    N["AltBcastSaveMin"], N["AltBcastSaveMax"] = _m1(min(bsave)), _m1(max(bsave))
    for n_ in _AN:
        _c = [min(_COPY[(k_, 2 * n_ * 2048)]) for k_ in _AW]
        N[f"AltCopy{_AWORD[n_]}Min"], N[f"AltCopy{_AWORD[n_]}Max"] = f1(min(_c)), f1(max(_c))
    N["AltPullOverEarlyOneMin"], N["AltPullOverEarlyOneMax"] = _m1(min(pe1)), _m1(max(pe1))
    # where pull + copy beats early reduction (proxy alone)
    _win = [kn for kn, v in pcs.items() if v > 0]
    N["AltPullCopyWins"] = str(len(_win))
    N["AltPullCopyWinsHelp"] = str(sum(1 for v in pch if v > 0))  # pull + copy against the better push
    # the run without the attention all-reduce (TAG alt): same ordering?
    _o = {}
    for k_ in _AW:
        p_ = f"{B}/results/alt/alt{k_}_t.rank0.jsonl"
        if os.path.exists(p_):
            t_ = collections.defaultdict(list)
            for l_ in open(p_):
                r_ = json.loads(l_)
                t_[(r_["n"], r_["cpu_us"], r_["cols"], r_["mode"])].append(r_["layer_med_us"])
            _o[k_] = {kk: st.mean(v) for kk, v in t_.items()}
    if len(_o) == 3:
        _ob = [_o[k_][(n_, 100, 0, "gi_ccl")] - _o[k_][(n_, 100, 0, "bcast_ccl")] for k_ in _AW for n_ in _AN]
        N["AltNoAttnBcastSaveMin"], N["AltNoAttnBcastSaveMax"] = _m1(min(_ob)), _m1(max(_ob))
        _op = [(_o[k_][(n_, 100, 0, "early_ccl")] - _o[k_][(n_, 100, 0, "pullemu_ccl")]) for k_ in _AW for n_ in (1,)]
        N["AltNoAttnPullOverEarlyOneMin"], N["AltNoAttnPullOverEarlyOneMax"] = _m1(min(_op)), _m1(max(_op))
    # broadcast with the GPU branch longer (8192 columns, no CPU step): extra time against today's order
    _bg = [_ALT[k_][(n_, 0, 8192, "bcast_ccl")] - _ALT[k_][(n_, 0, 8192, "gi_ccl")] for k_ in _AW for n_ in _AN]
    N["AltBcastGpuLongMin"], N["AltBcastGpuLongMax"] = f1(min(_bg)), f1(max(_bg))
    # same-socket single copier (2 GPUs on one socket), for the text
    _ss = {}
    _cfg = None
    for l_ in open(_pc):
        m_ = _re2.match(r"copiers (\S+)", l_)
        if m_:
            _cfg = m_.group(1)
            continue
        m_ = _re2.match(r"bytes=(\d+) copiers=1 med_ns=(\d+)", l_)
        if m_ and _cfg == "92":
            _ss.setdefault(int(m_.group(1)), []).append(int(m_.group(2)) / 1000)
    for nb, nw in ((4096, "One"), (65536, "Sixteen")):
        N[f"AltCopySameSocket{nw}"] = f1(min(_ss[nb])) if nb in _ss else "??"
for _name in sorted(set(_re2.findall(r"\\(Alt[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")
