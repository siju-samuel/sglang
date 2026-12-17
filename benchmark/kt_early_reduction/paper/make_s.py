# Executed by make_numbers.py after make_scale.py (shares its namespace: N, B, P, L, f0, f1, f2, sgn, st, json, glob,
# os). Sessions S (Xeon 6980P host, run_e2e_s.sh) and X (Xeon 8592+ host, run_e2e_x.sh, the same design): end to end
# with Qwen3-30B-A3B on four GPUs (two per socket) with 24 and 96 of the 128 experts per layer on the GPUs and on two
# GPUs (one per socket) with 24; every arm through the join with rank 0's proxy and 16-byte copies:
#   ctlv   today's order (rank 0 adds the CPU output, then the all-reduce), the baseline
#   earlyv early reduction
#   adapt  early reduction up to 4 tokens, today's order above (four GPUs only)
#   noar   ctlv without the MoE all-reduce (wrong outputs; three rounds per four-GPU configuration)
# Six rounds after a discarded warm launch; the three four-GPU arms take the six orders of a Williams design, the
# two-GPU pair alternates. Per launch: batch 1 (two 128-token prompts) and decode steps with 2, 4, 8 and 16 requests.
SBS = (1, 2, 4, 8, 16)
SWORD = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen"}
SSL = {1: slice(0, 6), 2: slice(6, 9), 4: slice(9, 12), 8: slice(12, 15), 16: slice(15, 18)}
SCFG = (("tp4", "e24", "FourLow"), ("tp4", "e96", "FourHigh"), ("tp2", "e24", "Two"))
SHOST = (("s2", f"{B}/e2e", "ES", "Xeon 6980P"), ("x2", f"{B}/e2e_emr", "EX", "Xeon 8592+"))  # v19 build
T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}  # t quantiles (two-sided 95%) by degrees of freedom


def s_windows(path, key="cpu_us", counts=False):  # CPU step (or another per-layer mean, key) per window of 128 decode steps of every layer (us); see s_explore.py for the merge
    rows = [json.loads(l_) for l_ in open(path, errors="replace") if l_.strip().startswith("{")] if os.path.exists(path) else []
    out, cn, i = [], [], 0
    while i + 1 < len(rows):
        p_, d_ = rows[i], rows[i + 1]
        n_ = d_["served"] - p_["served"]
        if 128 * L <= n_ <= 130 * L and n_ % L == 0:  # a row can land a decode step late: the mean is exact for any count
            out.append((d_[key] * d_["served"] - p_[key] * p_["served"]) / n_); cn.append(n_ // L); i += 1; continue
        if (i + 2 < len(rows) and rows[i + 2]["served"] - p_["served"] == 128 * L
                and min(d_["served"] - p_["served"], rows[i + 2]["served"] - d_["served"]) >= 2 * L):
            e_ = rows[i + 2]
            out.append((e_[key] * e_["served"] - p_[key] * p_["served"]) / (128 * L)); cn.append(128); i += 2; continue
        # a window split by up to five rows (the proxy can write a few rows within one window): the cumulative means
        # give the window's mean exactly when the rows add up to 128 decode steps of every layer
        j_ = next((j for j in range(i + 3, min(i + 7, len(rows))) if rows[j]["served"] - p_["served"] == 128 * L
                   and d_["served"] - p_["served"] >= 2 * L and rows[j]["served"] - rows[j - 1]["served"] >= 2 * L), None)
        if j_ is not None:
            e_ = rows[j_]
            out.append((e_[key] * e_["served"] - p_[key] * p_["served"]) / (128 * L)); cn.append(128); i = j_; continue
        i += 1
    return (out, cn) if counts else out


def s_pick(w_, n_, sl, pf):  # the windows of one batch size that form the CPU step (see s_session)
    v_, c_ = w_[sl], n_[sl]
    if not pf:
        return v_
    if pf[sl.start] == "dec":
        return [x for x, k in zip(v_, c_) if k == 128]  # decode only
    return [x for x, k in zip(v_, c_) if k > 128]  # each holds one short prefill forward


def s_pf_modes(launches):
    """Sessions Q and R: one forward in 129 of some windows is a short prefill. Per batch size, take the windows
    without one if every launch of the session has such a window, and otherwise the windows with one (every launch then
    has one), so that every launch's CPU step has the same composition."""
    modes = {}
    for b_ in SBS:
        sl = SSL[b_]
        cs = [wn_[sl] for wn_ in launches]
        if all(any(k == 128 for k in c) for c in cs):
            modes[sl.start] = "dec"
        else:
            assert all(any(k > 128 for k in c) for c in cs), ("no common window composition", b_)
            modes[sl.start] = "pre"
    return modes


def s_session(tag, e2e, pat="_tp*", pf=False):  # {arm: {round: {batch: {t, c, r, kt, px, unc, oth, gpu}}}}
    samp = [json.loads(l_) for l_ in open(f"{e2e}/logs/sampler_{tag}.jsonl")] if os.path.exists(f"{e2e}/logs/sampler_{tag}.jsonl") else []
    E_ = {}
    _L = []
    for f_ in sorted(glob.glob(f"{e2e}/results/{tag}{pat}.json")):
        d_ = json.load(open(f_))
        if "error" in d_ or not d_.get("conc"):
            continue
        w_, wn_ = s_windows(f"{e2e}/logs/stats_{d_['tag']}.rank0", counts=True)
        if len(w_) == 18:
            _L.append((d_, w_, wn_))
    if pf:
        pf = s_pf_modes([wn_ for _, _, wn_ in _L])
        S_PFMODES[tag] = pf
    for d_, w_, wn_ in _L:
        arm, rnd = d_["tag"][len(tag) + 1:].rsplit("_", 1)
        W_, x_ = d_["windows"], {"text": d_["greedy_text"]}
        wo_ = s_windows(f"{e2e}/logs/stats_{d_['tag']}.rank0", "cpu_out_push_us")  # the proxy's writes of the CPU output
        for b_ in SBS:
            t_ = (d_["bs1_math"]["tpot_ms"] + d_["bs1_general"]["tpot_ms"]) / 2 if b_ == 1 else d_["conc"][str(b_)]["step_ms"]
            # in sessions Q and R (pf) one forward in 129 of some windows is a short prefill: s_pf_modes picks, per batch
            # size, the composition that every launch of the session has, decode only where possible
            wsel = s_pick(w_, wn_, SSL[b_], pf)
            assert wsel, (d_["tag"], b_)
            c_ = st.median(wsel)
            lo, hi = (W_["math"][0], W_["general"][1]) if b_ == 1 else W_[f"conc{b_}"]
            sm = [q for q in samp if lo <= q["t"] <= hi]
            x_[b_] = {"t": t_, "c": c_, "r": t_ - L * c_ / 1e3, "rm": t_ - L * st.mean(wsel) / 1e3, "o": st.median(s_pick(wo_, wn_, SSL[b_], pf)) if len(wo_) == 18 else None,
                      "kt": st.mean(q["kt_mhz"] for q in sm) if sm else None,
                      "px": st.mean(q["proxy_mhz"] for q in sm) if sm else None,
                      "unc": st.mean(st.mean(q["uncore_mhz"]) for q in sm) if sm and sm[0]["uncore_mhz"] else None,
                      "oth": max((q["other_busy"] for q in sm), default=None),
                      "gpu": sum(1 for q in sm if q["gpu_others"])}
        E_.setdefault(arm, {})[rnd] = x_
    for arm in E_:  # a launch repeated at the end of the session ("3b": it overlapped another GPU holder) replaces the first
        for rnd in [k for k in E_[arm] if k.endswith("b")]:
            E_[arm][rnd[:-1]] = E_[arm].pop(rnd)
            S_REPEATED.append(f"{tag}_{arm}_{rnd}")
    return E_


S_REPEATED = []
S_PFMODES = {}  # session tag: {window slice start: 'dec' or 'pre'}
S_RESTMEAN, S_RESTMEAN1 = [], []  # |median rest % with the windows' mean CPU step - with their median|, per cell


def s_ci(v):  # mean and half-width of a two-sided 95% t interval
    n_ = len(v)
    if n_ < 2:
        return st.mean(v), float("nan")
    return st.mean(v), (T95[n_ - 1] * st.stdev(v) / math.sqrt(n_) if n_ - 1 in T95 else float("nan"))


def s_put(name, v, pos=True):
    N[f"{name}Med"], N[f"{name}Min"], N[f"{name}Max"] = sgn(st.median(v)), sgn(min(v)), sgn(max(v))
    m_, h_ = s_ci(v)
    N[f"{name}Mean"], N[f"{name}Ci"] = sgn(m_), f1(h_)
    if pos:
        N[f"{name}Pos"] = str(sum(1 for x in v if x > 0))


SDATA = {}
for tag_, e2e_, pre, cpu_ in SHOST:
    E_ = s_session(tag_, e2e_)
    rounds = [str(r) for r in range(1, 7)]
    SDATA[pre] = {}
    for tp_, e_, cw in SCFG:
        A_, Ev, D_, Z_ = (E_.get(f"{tp_}_{a_}_{e_}", {}) for a_ in ("ctlv", "earlyv", "adapt", "noar"))
        rr = [r for r in rounds if r in A_ and r in Ev]
        if len(rr) < int(os.environ.get("S_MIN_ROUNDS", "6")):  # S_MIN_ROUNDS=1: try the code on a running session
            continue
        cell = SDATA[pre][cw] = {"rounds": rr}
        for b_ in SBS:
            bw = SWORD[b_]
            k_ = f"{pre}{cw}{bw}"
            N[f"{k_}TodayMs"] = f2(st.median(A_[r][b_]["t"] for r in rr))
            N[f"{k_}EarlyMs"] = f2(st.median(Ev[r][b_]["t"] for r in rr))
            ge = [100 * (A_[r][b_]["t"] - Ev[r][b_]["t"]) / A_[r][b_]["t"] for r in rr]
            s_put(f"{k_}Early", ge)
            s_put(f"{k_}EarlyRest", [1000 * (A_[r][b_]["r"] - Ev[r][b_]["r"]) / L for r in rr])  # us per layer, + = shorter
            _rp = [100 * (A_[r][b_]["r"] - Ev[r][b_]["r"]) / A_[r][b_]["t"] for r in rr]  # outside the CPU step, % of today
            s_put(f"{k_}EarlyRestPctR", _rp)
            # check: the mean of the windows' CPU steps instead of their median (points of today's step)
            _rpm = [100 * (A_[r][b_]["rm"] - Ev[r][b_]["rm"]) / A_[r][b_]["t"] for r in rr]
            S_RESTMEAN.append(abs(st.median(_rpm) - st.median(_rp)))
            if b_ == 1:
                S_RESTMEAN1.append(abs(st.median(_rpm) - st.median(_rp)))
            s_put(f"{k_}EarlyCpu", [Ev[r][b_]["c"] - A_[r][b_]["c"] for r in rr])  # us per layer, + = longer
            s_put(f"{k_}EarlyCpuShort", [A_[r][b_]["c"] - Ev[r][b_]["c"] for r in rr])  # the same, + = shorter
            N[f"{k_}TodayCpu"] = f0(st.median(A_[r][b_]["c"] for r in rr))
            _wo = [Ev[r][b_]["o"] for r in rr if Ev[r][b_]["o"] is not None]
            if _wo:  # early reduction: the proxy's writes of the CPU output into every GPU per layer (us, median)
                N[f"{k_}EarlyPushUs"] = f1(st.median(_wo))
            cell[b_] = {"early": ge, "rest_pct": _rp}
            ra = [r for r in rr if r in D_]
            if ra and len(ra) == len(rr):
                ga = [100 * (A_[r][b_]["t"] - D_[r][b_]["t"]) / A_[r][b_]["t"] for r in ra]
                s_put(f"{k_}Adapt", ga)
                N[f"{k_}AdaptMs"] = f2(st.median(D_[r][b_]["t"] for r in ra))
                cell[b_]["adapt"] = ga
                gra = [100 * (A_[r][b_]["r"] - D_[r][b_]["r"]) / A_[r][b_]["t"] for r in ra]  # outside the CPU step, % of today
                s_put(f"{k_}AdaptRestPctR", gra)
                cell[b_]["adapt_rest"] = gra
                s_put(f"{k_}AdaptCpu", [D_[r][b_]["c"] - A_[r][b_]["c"] for r in ra])  # us per layer, + = longer than today's
                if b_ <= 4:  # the same code as early reduction up to 4 tokens: launch-to-launch variation (A/A)
                    aa = [100 * (Ev[r][b_]["t"] - D_[r][b_]["t"]) / Ev[r][b_]["t"] for r in ra]
                    s_put(f"{k_}AaDiff", aa)
                    cell[b_]["aa"] = aa
                    cell[b_]["aa_rest"] = [100 * (Ev[r][b_]["r"] - D_[r][b_]["r"]) / Ev[r][b_]["t"] for r in ra]
            rz = [r for r in rr if r in Z_]
            if rz:  # the all-reduce's cost on the critical path (today minus no all-reduce, outside the CPU step)
                az = [1000 * (A_[r][b_]["r"] - Z_[r][b_]["r"]) / L for r in rz]
                s_put(f"{k_}ArCost", az, pos=False)
                cell[b_]["ar"] = az
                # its share of today's time per token or step (48 MoE layers, %)
                N[f"{k_}ArSharePct"] = f1(100 * st.median(az) * L / 1e3 / st.median(A_[r][b_]["t"] for r in rr))
                # share of that cost early reduction recovers (ratio of the medians, %)
                er = st.median(1000 * (A_[r][b_]["r"] - Ev[r][b_]["r"]) / L for r in rr)
                N[f"{k_}RecoverPct"] = f0(100 * er / st.median(az)) if st.median(az) > 0 else "--"
                _pr = [100 * (A_[r][b_]["r"] - Ev[r][b_]["r"]) / (A_[r][b_]["r"] - Z_[r][b_]["r"]) for r in rz
                       if r in Ev and A_[r][b_]["r"] - Z_[r][b_]["r"] > 0]  # paired per round (%)
                if _pr:
                    N[f"{k_}RecoverPairMed"], N[f"{k_}RecoverPairMin"], N[f"{k_}RecoverPairMax"] = sgn(st.median(_pr), 0), sgn(min(_pr), 0), sgn(max(_pr), 0)
                    N[f"{k_}RecoverPairN"] = str(len(_pr))
            # clocks: arm means over the rounds (MHz)
            for a_, nm in (("ctlv", "Today"), ("earlyv", "Early")):
                X_ = A_ if a_ == "ctlv" else Ev
                for q_, qn in (("kt", "Kt"), ("px", "Px"), ("unc", "Unc")):
                    v_ = [X_[r][b_][q_] for r in rr if X_[r][b_][q_] is not None]
                    N[f"{k_}{nm}{qn}Mhz"] = f0(st.mean(v_)) if v_ else "??"
                    cell[b_][f"{a_}_{q_}"] = st.mean(v_) if v_ else None
            cell[b_]["dpx"] = [(Ev[r][b_]["px"] - A_[r][b_]["px"], 1000 * (A_[r][b_]["r"] - Ev[r][b_]["r"]) / L) for r in rr
                               if Ev[r][b_]["px"] is not None and A_[r][b_]["px"] is not None]
            # expert-core clock difference (early - today, MHz) against the CPU-step difference (early - today, us per layer)
            cell[b_]["dkt"] = [(Ev[r][b_]["kt"] - A_[r][b_]["kt"], Ev[r][b_]["c"] - A_[r][b_]["c"]) for r in rr
                               if Ev[r][b_]["kt"] is not None and A_[r][b_]["kt"] is not None]
            # today's CPU step: spread over the rounds (us per layer); early's rest saving as a share of today's time (%)
            tc_ = [A_[r][b_]["c"] for r in rr]
            N[f"{k_}TodayCpuSpread"] = f0(max(tc_) - min(tc_))
            N[f"{k_}EarlyRestPct"] = f1(100 * st.median(A_[r][b_]["r"] - Ev[r][b_]["r"] for r in rr) / st.median(A_[r][b_]["t"] for r in rr))
            cell[b_]["cpu_spread"] = max(tc_) - min(tc_)
        # an idealized two-micro-batch pipeline of today's order: each half-batch's CPU
        # step overlaps the other half's work outside it, so a step takes at least max(2 CPU(b/2), 2 rest(b/2)), against
        # today's CPU(b) + rest(b); % shorter than today's step, from the medians (+ = the pipeline could be shorter)
        for b_ in (2, 4, 8, 16):
            h_ = b_ // 2
            if h_ in SBS:
                c_h = st.median(A_[r][h_]["c"] for r in rr) * L / 1e3; r_h = st.median(A_[r][h_]["r"] for r in rr)
                t_b = st.median(A_[r][b_]["t"] for r in rr)
                cell.setdefault("pipe", {})[b_] = 100 * (t_b - max(2 * c_h, 2 * r_h)) / t_b
        # overlaps with other GPU holders during the measured windows (launches of this configuration)
        # launches with another GPU holder in >= 3 samples of the measured windows (the session's repeat rule), and with 1-2
        _g = [sum(X_[r][b_]["gpu"] for b_ in SBS) for X_ in (A_, Ev, D_, Z_) for r in X_]
        N[f"{pre}{cw}Overlap"], N[f"{pre}{cw}Brief"] = str(sum(1 for g_ in _g if g_ >= 3)), str(sum(1 for g_ in _g if 0 < g_ < 3))
    # largest difference of the arms' mean clocks (early minus today) over configurations and batch sizes (MHz)
    for q_, qn in (("kt", "Kt"), ("unc", "Unc"), ("px", "Px")):
        _d = [abs(c_[b_][f"earlyv_{q_}"] - c_[b_][f"ctlv_{q_}"]) for c_ in SDATA[pre].values() for b_ in SBS
              if isinstance(c_.get(b_), dict) and c_[b_].get(f"earlyv_{q_}") is not None and c_[b_].get(f"ctlv_{q_}") is not None]
        if _d:
            N[f"{pre}Clk{qn}DiffMax"] = f0(max(_d))
    _sp = [c_[b_]["cpu_spread"] for c_ in SDATA[pre].values() for b_ in (8, 16) if isinstance(c_.get(b_), dict)]
    if _sp:
        N[f"{pre}CpuSpreadBigMin"], N[f"{pre}CpuSpreadBigMax"] = f0(min(_sp)), f0(max(_sp))
    _xy = [p_ for cw_, c_ in SDATA[pre].items() for b_ in SBS if isinstance(c_.get(b_), dict) for p_ in c_[b_]["dpx"]]
    if len(_xy) > 2:  # Pearson r: proxy clock difference (early - today) against the rest saving, over cells and rounds
        _mx, _my = st.mean(x for x, _ in _xy), st.mean(y for _, y in _xy)
        _sxy = sum((x - _mx) * (y - _my) for x, y in _xy); _sx = math.sqrt(sum((x - _mx) ** 2 for x, _ in _xy))
        _sy = math.sqrt(sum((y - _my) ** 2 for _, y in _xy))
        N[f"{pre}PxCorr"] = sgn(_sxy / (_sx * _sy), 2) if _sx and _sy else "--"
        N[f"{pre}PxCorrN"] = str(len(_xy))
    _xk = [p_ for cw_, c_ in SDATA[pre].items() for b_ in SBS if isinstance(c_.get(b_), dict) for p_ in c_[b_].get("dkt", [])]
    if len(_xk) > 2:  # Pearson r: expert-core clock difference against the CPU-step difference, over cells and rounds
        _mx, _my = st.mean(x for x, _ in _xk), st.mean(y for _, y in _xk)
        _sxy = sum((x - _mx) * (y - _my) for x, y in _xk); _sx = math.sqrt(sum((x - _mx) ** 2 for x, _ in _xk))
        _sy = math.sqrt(sum((y - _my) ** 2 for _, y in _xk))
        N[f"{pre}KtCorr"] = sgn(_sxy / (_sx * _sy), 2) if _sx and _sy else "--"
        N[f"{pre}KtCorrN"] = str(len(_xk))
    _af = [(st.median(SDATA[pre][cw_][b_]["adapt"]), sum(1 for x in SDATA[pre][cw_][b_]["adapt"] if x > 0), len(SDATA[pre][cw_][b_]["adapt"]))
           for cw_ in ("FourLow", "FourHigh") if cw_ in SDATA[pre] for b_ in (8, 16) if "adapt" in SDATA[pre][cw_][b_]]
    if _af:  # the adaptive switch above its threshold (today's order through the early join): medians and faster rounds
        N[f"{pre}AdaptFallMin"], N[f"{pre}AdaptFallMax"] = sgn(min(m_ for m_, _, _ in _af)), sgn(max(m_ for m_, _, _ in _af))
        N[f"{pre}AdaptFallPos"], N[f"{pre}AdaptFallN"] = str(sum(p_ for _, p_, _ in _af)), str(sum(n_ for _, _, n_ in _af))
        N[f"{pre}AdaptFallCostMax"] = f1(max(0.0, -min(m_ for m_, _, _ in _af)))  # largest median loss against today (%)
    _pp = [(cw_, b_, v_) for cw_, c_ in SDATA[pre].items() for b_, v_ in c_.get("pipe", {}).items()]
    if _pp:
        N[f"{pre}PipeTwoMax"] = sgn(max(v_ for cw_, b_, v_ in _pp if b_ == 2), 0)
        N[f"{pre}PipeBigMax"] = sgn(max(v_ for cw_, b_, v_ in _pp if b_ >= 4), 0)
        N[f"{pre}PipeBigN"] = str(sum(1 for cw_, b_, v_ in _pp if b_ >= 4))
        N[f"{pre}PipeBigSmallN"] = str(sum(1 for cw_, b_, v_ in _pp if b_ >= 4 and v_ <= 4))
        for cw_, b_, v_ in _pp:
            N[f"{pre}{cw_}{SWORD[b_]}PipeBound"] = sgn(v_, 0)
    _afr = [st.median(SDATA[pre][cw_][b_]["adapt_rest"]) for cw_ in ("FourLow", "FourHigh") if cw_ in SDATA[pre]
            for b_ in (8, 16) if "adapt_rest" in SDATA[pre][cw_][b_]]
    if _afr:  # the fallback outside the CPU step (%, + = shorter than today's)
        N[f"{pre}AdaptFallRestMin"], N[f"{pre}AdaptFallRestMax"] = sgn(min(_afr), 2), sgn(max(_afr), 2)
        N[f"{pre}AdaptFallRestCostMax"] = f2(max(0.0, -min(_afr)))
        _e8 = [st.median(SDATA[pre][cw_][8]["rest_pct"]) for cw_ in ("FourLow", "FourHigh") if cw_ in SDATA[pre]]
        N[f"{pre}EightRestMin"], N[f"{pre}EightRestMax"] = f1(min(_e8)), f1(max(_e8))  # early reduction at 8 requests, rest
    _acl = []
    for cw_ in ("FourLow", "FourHigh"):
        for b_ in (8, 16):
            kk = f"{pre}{cw_}{SWORD[b_]}AdaptCpuMed"
            if kk in N:
                _acl.append(float(N[kk].replace("$-$", "-")))
    if _acl:  # the adaptive arm's CPU step against today's above the threshold (us per layer, + = longer)
        N[f"{pre}AdaptCpuLongMin"], N[f"{pre}AdaptCpuLongMax"] = sgn(min(_acl)), sgn(max(_acl))
    _aar = [abs(x) for c_ in SDATA[pre].values() for b_ in SBS if isinstance(c_.get(b_), dict) for x in c_[b_].get("aa_rest", [])]
    if _aar:  # |early - adaptive| outside the CPU step, up to 4 tokens (% of early's time)
        N[f"{pre}AaRestAbsMed"], N[f"{pre}AaRestAbsMax"] = f2(st.median(_aar)), f1(max(_aar))
        _aar2 = sorted(_aar)
        N[f"{pre}AaRestAbsSecond"] = f1(_aar2[-2]) if len(_aar2) > 1 else "??"  # the largest without the largest pair
        N[f"{pre}AaRestAbsOverOne"] = str(sum(1 for x in _aar if x > 1.0))
    _aa = [abs(x) for c_ in SDATA[pre].values() for b_ in SBS if isinstance(c_.get(b_), dict) for x in c_[b_].get("aa", [])]
    if _aa:  # |early - adaptive| up to 4 tokens, every four-GPU configuration and round (%)
        N[f"{pre}AaAbsMed"], N[f"{pre}AaAbsMax"], N[f"{pre}AaN"] = f1(st.median(_aa)), f1(max(_aa)), str(len(_aa))

# launches repeated at the end of each session (the repeat replaces the launch), as a phrase for the text
for tag_, _, pre, _ in SHOST:
    _n = sum(1 for t_ in S_REPEATED if t_.startswith(tag_ + "_"))
    N[f"{pre}RepeatText"] = "no launch" if _n == 0 else ("one launch" if _n == 1 else
                            f"{('two', 'three', 'four', 'five', 'six')[_n - 2] if _n < 7 else _n} launches")

# both hosts: early reduction's gain with 1 to 4 tokens on four GPUs (medians, %), and rounds in which it was shorter
_sm = [(st.median(SDATA[h_][cw][b_]["early"]), sum(1 for x in SDATA[h_][cw][b_]["early"] if x > 0), len(SDATA[h_][cw][b_]["early"]))
       for h_ in ("ES", "EX") if SDATA.get(h_) for cw in ("FourLow", "FourHigh") if cw in SDATA[h_] for b_ in (1, 2, 4)]
if _sm and len(SDATA.get("ES", {})) and len(SDATA.get("EX", {})):
    N["SAllSmallMin"], N["SAllSmallMax"] = f1(min(m_ for m_, _, _ in _sm)), f1(max(m_ for m_, _, _ in _sm))
    N["SAllSmallPos"], N["SAllSmallN"] = str(sum(p_ for _, p_, _ in _sm)), str(sum(n_ for _, _, n_ in _sm))
    _cells = [SDATA[h_][cw][b_] for h_ in ("ES", "EX") for cw in ("FourLow", "FourHigh") if cw in SDATA[h_] for b_ in (1, 2, 4)]
    _rs = [st.median(c_["rest_pct"]) for c_ in _cells]
    N["SAllSmallRestMin"], N["SAllSmallRestMax"] = f1(min(_rs)), f1(max(_rs))
    N["SAllSmallRestPos"] = str(sum(1 for c_ in _cells for x in c_["rest_pct"] if x > 0))
    N["SAllSmallRestPairsPosMin"] = str(min(sum(sum(1 for x in SDATA[h_][cw][b_]["rest_pct"] if x > 0) for h_ in ("ES", "EX")
                                                for cw in ("FourLow", "FourHigh") if cw in SDATA[h_]) for b_ in (1, 2, 4)))
    # launch pairs (one launch gives batch sizes 1, 2 and 4) and the fewest pairs shorter at any one batch size
    N["SAllSmallPairs"] = str(sum(len(SDATA[h_][cw]["rounds"]) for h_ in ("ES", "EX") for cw in ("FourLow", "FourHigh") if cw in SDATA[h_]))
    N["SAllSmallPairsPosMin"] = str(min(sum(sum(1 for x in SDATA[h_][cw][b_]["early"] if x > 0) for h_ in ("ES", "EX")
                                            for cw in ("FourLow", "FourHigh") if cw in SDATA[h_]) for b_ in (1, 2, 4)))
    _big = [SDATA[h_][cw][b_] for h_ in ("ES", "EX") for cw in ("FourLow", "FourHigh") if cw in SDATA[h_] for b_ in (8, 16)]
    N["SAllBigMax"] = f1(max(st.median(c_["early"]) for c_ in _big))
    N["SAllBigRestMax"] = f1(max(st.median(c_["rest_pct"]) for c_ in _big))
    N["SAllBigRestMin"] = sgn(min(st.median(c_["rest_pct"]) for c_ in _big))

# ---------------------------------------------------------------- table: both hosts, every configuration and batch
if SDATA.get("ES"):
    rows_ = [r"\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{End to end, Qwen3-30B-A3B: today's order (rank 0 adds the CPU output, then the all-reduce) against",
             r"early reduction and the adaptive switch (early reduction up to 4 tokens, today's order above), all with",
             r"16-byte copies in the hand-off's kernels. Today: ms per output token at batch 1 (mean of a math and a general",
             r"prompt, 128 tokens each) and per decode step with 2 to 16 concurrent requests, median of six rounds. Early,",
             r"adaptive: how much shorter than today in the same round (\%), median, with the number of rounds out of six in",
             r"which it was shorter. Rest: the part of the early gain outside the CPU expert step (today's minus early",
             r"reduction's time outside 48 CPU steps, \% of today's time), the part we count as its gain. CPU: the CPU",
             r"expert step per MoE layer under today's order (\textmu s). AR: the MoE",
             r"all-reduce's cost on the critical path, today minus today without it (\textmu s per layer outside the CPU step,",
             r"median of three rounds; not given with 96 GPU experts at batch 1 on the second host, where the CPU step is",
             r"about as long as the GPU branch and that arm's other routing changes the GPU work). 24 or 96: GPU experts per",
             r"layer, of 128.}",
             r"\label{tab:s}",
             r"\begin{tabular}{@{}ll" + "r" * 5 + r"@{\hspace{8pt}}" + "r" * 5 + "@{}}", r"\toprule",
             r"& & \multicolumn{5}{c}{" + SHOST[0][3] + r"} & \multicolumn{5}{c}{" + SHOST[1][3] + r"}\\",
             r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
             r"configuration & & " + " & ".join(f"{b_}" for b_ in SBS) + " & " + " & ".join(f"{b_}" for b_ in SBS) + r"\\",
             r"\midrule"]
    lab = {"FourLow": "4 GPUs, 24", "FourHigh": "4 GPUs, 96", "Two": "2 GPUs, 24"}

    def cellv(pre, cw, b_, what):
        k_ = f"{pre}{cw}{SWORD[b_]}"
        if what == "today":
            return N.get(f"{k_}TodayMs", "--")
        if what == "cpu":
            return N.get(f"{k_}TodayCpu", "--")
        if what == "ar":
            return "--" if (pre == "EX" and cw == "FourHigh" and b_ == 1) else N.get(f"{k_}ArCostMed", "--")  # CPU ~ GPU branch: excluded
        if f"{k_}{what}Med" not in N:
            return "--"
        return f"{N[f'{k_}{what}Med']} ({N[f'{k_}{what}Pos']})"

    for _, _, cw in SCFG:
        if not any(cw in SDATA.get(pre, {}) for pre in ("ES", "EX")):
            continue
        for what, wl in (("today", "today, ms"), ("Early", "early, \\%"), ("EarlyRestPctR", "early, rest, \\%"), ("Adapt", "adaptive, \\%"), ("AdaptRestPctR", "adaptive, rest, \\%"), ("cpu", "CPU, \\textmu s"), ("ar", "AR, \\textmu s")):
            if what in ("Adapt", "AdaptRestPctR", "ar") and cw == "Two":
                continue
            first = lab[cw] if what == "today" else ""
            rows_.append(f"{first} & {wl} & " + " & ".join(cellv(pre, cw, b_, what) for pre in ("ES", "EX") for b_ in SBS) + r"\\")
        rows_.append(r"\addlinespace")
    rows_[-1] = r"\bottomrule"
    rows_ += [r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tab_s.tex", "w").write("\n".join(rows_) + "\n")

    # figure: early reduction's gain per batch size, median and range over the rounds, per host and configuration
    col = {"FourLow": "gpu", "FourHigh": "cpu", "Two": "ok"}
    mk = {"FourLow": "*", "FourHigh": "square*", "Two": "triangle*"}
    fig = [r"\begin{figure*}[t]\centering"]
    first_ = True
    for pre, _, _, hostn in [(p_, None, None, h_) for _, _, p_, h_ in SHOST]:
        if not SDATA.get(pre):
            continue
        fig += [r"\begin{tikzpicture}",
                r"\begin{axis}[width=0.47\textwidth,height=4.8cm,xmode=log,log basis x=2,xtick={1,2,4,8,16},"
                r"xticklabels={1,2,4,8,16},xlabel={requests per decode step},ylabel={shorter than today (\%)},"
                r"title={" + hostn + r"},title style={font=\footnotesize},ymin=-4,ymax=11,"
                + (r"legend to name=sleg,legend columns=2,legend style={font=\scriptsize,/tikz/every even column/.append style={column sep=8pt}}," if first_ else "")
                + r"tick label style={font=\scriptsize},"
                r"label style={font=\footnotesize},every axis plot/.append style={thick,mark size=1.6pt}]",
                r"\addplot[gray,thin,forget plot] coordinates {(0.8,0) (20,0)};"]
        for _, _, cw in SCFG:
            c_ = SDATA[pre].get(cw)
            if not c_:
                continue
            pts = " ".join(f"({b_},{st.median(c_[b_]['early']):.2f}) +- (0,0) -= (0,{st.median(c_[b_]['early']) - min(c_[b_]['early']):.2f}) += (0,{max(c_[b_]['early']) - st.median(c_[b_]['early']):.2f})"
                           for b_ in SBS)
            fig.append(f"\\addplot[color={col[cw]},mark={mk[cw]},error bars/.cd,y dir=both,y explicit] coordinates {{{pts}}};"
                       + (f" \\addlegendentry{{early, {lab[cw]}}}" if first_ else ""))
            pa = " ".join(f"({b_},{st.median(c_[b_]['rest_pct']):.2f})" for b_ in SBS)  # outside the CPU step only
            fig.append(f"\\addplot[color={col[cw]},dashed,mark={mk[cw].replace('*', '') or 'o'}] coordinates {{{pa}}};"
                       + (f" \\addlegendentry{{outside CPU step, {lab[cw]}}}" if first_ else ""))
        fig += [r"\end{axis}", r"\end{tikzpicture}"]
        first_ = False
    fig += [r"\\[2pt]\ref{sleg}"]
    fig += [r"\caption{How much shorter than today's order early reduction makes the time per token or decode step",
            r"(solid; median, bars: range over six rounds), and the part of it outside the CPU expert step (dashed;",
            r"median), per host and configuration (GPUs, GPU experts per layer of 128). Where the two differ, early",
            r"reduction's CPU step differed from today's; we count only the dashed part as its gain.}", r"\label{fig:s}", r"\end{figure*}"]
    open(f"{P}/fig_s.tex", "w").write("\n".join(fig) + "\n")

for _name in sorted(set(_re.findall(r"\\((?:ES|EX)[A-Za-z]+)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")

# ---------------------------------------------------------------- diagnostics on the second host (run_diag_x.sh, run_diag_t.sh)
# d2: today, early, early, today with DRAM and PCIe counters once a second (perf, uncore); d3: the same arms in the order
# A B A B, with the greedy token ids of the 16 concurrent requests. Window: decode with 16 requests (conc16).
_DD = f"{B}/e2e_emr/diag"
if os.path.exists(f"{_DD}/perf_start_d2.txt"):
    _st = {l_.split()[0]: float(l_.split()[2]) for l_ in open(f"{_DD}/perf_start_d2.txt")}
    _rd, _cpu = {"ctlv": [], "earlyv": []}, {"ctlv": [], "earlyv": []}
    _pci = {"ctlv": [], "earlyv": []}
    for t_ in sorted(_st):
        d_ = json.load(open(f"{_DD}/{t_}.json")); a_, b_ = d_["windows"]["conc16"]
        per = {}
        for r_ in (l_.strip().split(",") for l_ in open(f"{_DD}/perf_{t_}.csv") if l_[:1].isdigit()):
            if a_ <= _st[t_] + float(r_[0]) - 1.0 and _st[t_] + float(r_[0]) <= b_:
                per.setdefault(r_[0], {})[r_[3]] = float(r_[1])
        arm = "ctlv" if "_ctlv_" in t_ else "earlyv"
        _rd[arm].append(st.median(v_["unc_m_cas_count.rd"] * 64 / 1e9 for v_ in per.values()))  # GB/s, decode seconds
        _pci[arm].append(st.median(v_["unc_iio_data_req_of_cpu.mem_read.all_parts"] * 4 / 1e6 for v_ in per.values()))
        _cpu[arm].append(st.median(s_windows(f"{_DD}/stats_{t_}.rank0")[-3:]))
    _all = _rd["ctlv"] + _rd["earlyv"]
    N["DiagRdMin"], N["DiagRdMax"] = f0(min(_all)), f0(max(_all))
    N["DiagTodayCpuMin"], N["DiagTodayCpuMax"] = f0(min(_cpu["ctlv"])), f0(max(_cpu["ctlv"]))
    N["DiagEarlyCpuMin"], N["DiagEarlyCpuMax"] = f0(min(_cpu["earlyv"])), f0(max(_cpu["earlyv"]))
    N["DiagPciToday"], N["DiagPciEarly"] = f0(st.mean(_pci["ctlv"])), f1(st.mean(_pci["earlyv"]))
    _ids = {t_: json.load(open(f"{_DD}/d3_tp4_{t_}_text.json"))["ids"] for t_ in ("ctlv_e24_1", "ctlv_e24_2", "earlyv_e24_1", "earlyv_e24_2")}
    _ndiff = lambda x_, y_: sum(1 for p_, q_ in zip(_ids[x_], _ids[y_]) if p_ != q_)
    _w = [_ndiff("ctlv_e24_1", "ctlv_e24_2"), _ndiff("earlyv_e24_1", "earlyv_e24_2")]
    _x = [_ndiff(a_, b_) for a_ in ("ctlv_e24_1", "ctlv_e24_2") for b_ in ("earlyv_e24_1", "earlyv_e24_2")]
    N["DiagWithinDiffMin"], N["DiagWithinDiffMax"] = str(min(_w)), str(max(_w))
    N["DiagCrossDiffMin"], N["DiagCrossDiffMax"] = str(min(_x)), str(max(_x))

# ---------------------------------------------------------------- GSM8K on the session-S build (run_gsm_s.sh, TAG g2)
for a_, nm in (("earlyv", "Early"), ("ctlv", "Today"), ("adapt", "Adapt")):
    p_ = f"{B}/e2e_emr/results/g2_tp4_{a_}_e24.json"  # run on the second host (run_gsm_x.sh)
    g_ = json.load(open(p_)).get("gsm8k") if os.path.exists(p_) else None
    N[f"AccS{nm}"] = f1(100 * g_["score"]) if g_ else "??"
    N[f"TputS{nm}"] = f0(g_["tput_c16"]) if g_ else "??"

# a CPU step longer with early reduction, as a positive number for the text (from the signed "shorter" medians)
for k_ in [k_ for k_ in list(N) if k_.endswith("EarlyCpuShortMed")]:
    try:
        N[k_.replace("CpuShort", "CpuLong")] = sgn(-float(N[k_].replace("$-$", "-")))
    except ValueError:
        pass

# "in all 24 pairs" or "in at least 22 of the 24 pairs" (pairs of launches in which the saving outside the CPU step was positive)
if "SAllSmallRestPairsPosMin" in N and "SAllSmallPairs" in N:
    N["SAllSmallRestPairsText"] = (f"all {N['SAllSmallPairs']}" if N["SAllSmallRestPairsPosMin"] == N["SAllSmallPairs"]
                                   else f"at least {N['SAllSmallRestPairsPosMin']} of the {N['SAllSmallPairs']}")

# early reduction's gain with 2 requests over every configuration on both hosts (medians, %), for the micro-batch bound
_t2 = [st.median(SDATA[h_][cw][2]["early"]) for h_ in ("ES", "EX") if SDATA.get(h_) for cw in SDATA[h_] if 2 in SDATA[h_][cw]]
if _t2:
    N["SAllTwoEarlyMin"], N["SAllTwoEarlyMax"] = f1(min(_t2)), f1(max(_t2))

# appendix: mean and 95% t interval (half-width) over the six rounds for every cell of Table tab:s, whole step and rest (%)
if SDATA.get("ES") and SDATA.get("EX"):
    _cn = {"FourLow": "4, 24", "FourHigh": "4, 96", "Two": "2, 24"}
    _ci = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
           r"\caption{Early reduction against today's order in sessions S and X (Table~\ref{tab:s}): mean over the six "
           r"rounds $\pm$ the half-width of its 95\% $t$ interval, in \% of today's step, for the whole step and "
           r"outside the CPU step (rest); configurations by GPU count and GPU experts per layer.}",
           r"\label{tab:ci}",
           r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
           r" & & \multicolumn{2}{c}{first host (S)} & \multicolumn{2}{c}{second host (X)}\\",
           r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
           r"GPUs, exp. & batch & whole & rest & whole & rest\\", r"\midrule"]
    for cw in ("FourLow", "FourHigh", "Two"):
        for i_, b_ in enumerate(SBS):
            cells_ = []
            for h_ in ("ES", "EX"):
                k_ = f"{h_}{cw}{SWORD[b_]}"
                cells_ += [f"{N[k_ + 'EarlyMean']}\\,$\\pm$\\,{N[k_ + 'EarlyCi']}",
                           f"{N[k_ + 'EarlyRestPctRMean']}\\,$\\pm$\\,{N[k_ + 'EarlyRestPctRCi']}"]
            _ci.append(f"{_cn[cw] if i_ == 0 else ''} & {b_} & " + " & ".join(cells_) + r"\\")
        if cw != "Two":
            _ci.append(r"\addlinespace")
    _ci += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_ci.tex", "w").write("\n".join(_ci) + "\n")

# check of the rest metric: the windows' mean CPU step instead of their median, sessions S and X, every cell
if S_RESTMEAN:
    N["RestMeanDiffMax"] = f"{max(S_RESTMEAN):.2f}"
    N["RestMeanDiffOneMax"] = f"{max(S_RESTMEAN1):.2f}"
    N["RestMeanCells"] = str(len(S_RESTMEAN))
