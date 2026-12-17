# Executed by make_numbers.py after make_b.py (shares its namespace). Session R (Xeon 8592+ host, run_e2e_r.sh, TAG r1):
# Qwen3-235B-A22B-Instruct-2507 in FP8 on four GPUs (0, 3, 4, 5) with 40 of 128 experts per
# layer on the GPUs (a key-value cache of 58,368 tokens per GPU at 0.9), and the router's expert choices replayed from
# one recorded table in every arm (SGLANG_TEST_KT_REPLAY_ROUTING), so that every arm does the same expert work and the
# whole step compares. Arms ctlv (today's order), earlyv (early reduction), adapt8 (the switch at 8 tokens) and noar
# (no MoE all-reduce), four rounds of a Williams square after a discarded warm launch. Paired by round; + = shorter.
import glob as _glob, json as _json
_L_SAVE = L
L = 94
# R_TAG: r2 (default) replays row (position + a hash of the request's prompt) mod 1024
# (SGLANG_TEST_KT_REPLAY_ROUTING_BY_REQUEST), so a token's experts do not depend on the order of the requests in the
# batch and the whole step compares at every batch size; r1 took row (position + 977 x index in the batch), which
# fixes the experts only at batch size 1.
_RTAG = os.environ.get("R_TAG", "r2")
_RG = s_session(_RTAG, f"{B}/e2e_emr", pat="_*", pf=True)  # prefill-aware CPU-step windows (make_s.s_pick)
_RA, _RE, _RD, _RZ = (_RG.get(a_, {}) for a_ in ("ctlv", "earlyv", "adapt8", "noar"))
_rr = sorted(r for r in _RA if r in _RE and r.isdigit())
N["RepRounds"] = str(len(_rr))
N["RepRoundsWord"] = ("no", "one", "two", "three", "four", "five", "six")[len(_rr)] if len(_rr) < 7 else str(len(_rr))
N["RepGpuExperts"] = "40"
_cpud = []  # |CPU-step difference| of each arm against today's order, us per layer, per batch size and arm
if _rr:
    for b_ in SBS:
        bw = SWORD[b_]
        k_ = f"Rep{bw}"
        for X_, nm in ((_RE, "Early"), (_RD, "Adapt"), (_RZ, "Noar")):
            rx = [r for r in _rr if r in X_]
            if not rx:
                continue
            s_put(f"{k_}{nm}", [100 * (_RA[r][b_]["t"] - X_[r][b_]["t"]) / _RA[r][b_]["t"] for r in rx])
            s_put(f"{k_}{nm}RestPctR", [100 * (_RA[r][b_]["r"] - X_[r][b_]["r"]) / _RA[r][b_]["t"] for r in rx])
            s_put(f"{k_}{nm}Us", [1000 * (_RA[r][b_]["t"] - X_[r][b_]["t"]) / L for r in rx])  # whole step, us per layer
            s_put(f"{k_}{nm}RestUs", [1000 * (_RA[r][b_]["r"] - X_[r][b_]["r"]) / L for r in rx])  # outside the CPU step
            _dc = [X_[r][b_]["c"] - _RA[r][b_]["c"] for r in rx]  # + = this arm's CPU step longer
            s_put(f"{k_}{nm}Cpu", _dc, pos=False)
            N[f"{k_}{nm}CpuAbsMax"] = f1(max(abs(x) for x in _dc))
            _cpud += [(abs(st.median(_dc)), b_, nm)]
        N[f"{k_}TodayMs"] = f2(st.median(_RA[r][b_]["t"] for r in _rr))
        N[f"{k_}EarlyMs"] = f2(st.median(_RE[r][b_]["t"] for r in _rr))
        N[f"{k_}TodayCpu"] = f0(st.median(_RA[r][b_]["c"] for r in _rr))
        N[f"{k_}CpuSharePct"] = f0(100 * st.median(L * _RA[r][b_]["c"] / 1e3 / _RA[r][b_]["t"] for r in _rr))
        _wo = [_RE[r][b_]["o"] for r in _rr if _RE[r][b_]["o"] is not None]
        if _wo:
            N[f"{k_}EarlyPushUs"] = f1(st.median(_wo))
        rz = [r for r in _rr if r in _RZ]
        if rz:
            # the all-reduce's cost and the share early reduction recovers, outside the CPU step (as in sessions S, X
            # and Q: the table) and on the whole step (batch size 1, where the replay fixes every token's experts)
            for q_, sfx in (("r", ""), ("t", "Whole")):
                az = [1000 * (_RA[r][b_][q_] - _RZ[r][b_][q_]) / L for r in rz]
                s_put(f"{k_}ArCost{sfx}", az, pos=False)
                N[f"{k_}ArSharePct{sfx}"] = f1(100 * st.median(az) * L / 1e3 / st.median(_RA[r][b_]["t"] for r in _rr))
                _pr = [100 * (_RA[r][b_][q_] - _RE[r][b_][q_]) / (_RA[r][b_][q_] - _RZ[r][b_][q_]) for r in rz
                       if _RA[r][b_][q_] - _RZ[r][b_][q_] > 0]
                if _pr:
                    N[f"{k_}RecoverPair{sfx}Med"], N[f"{k_}RecoverPair{sfx}Min"], N[f"{k_}RecoverPair{sfx}Max"] = (
                        sgn(st.median(_pr), 0), sgn(min(_pr), 0), sgn(max(_pr), 0))
                    N[f"{k_}RecoverPair{sfx}N"] = str(len(_pr))
        for X_, nm in ((_RA, "Today"), (_RE, "Early")):
            for q_, qn in (("kt", "Kt"), ("px", "Px"), ("unc", "Unc")):
                v_ = [X_[r][b_][q_] for r in _rr if X_[r][b_][q_] is not None]
                N[f"{k_}{nm}{qn}Mhz"] = f0(st.mean(v_)) if v_ else "??"
    for q_ in ("Kt", "Unc", "Px"):
        _d = [abs(float(N[f"Rep{SWORD[b_]}Early{q_}Mhz"]) - float(N[f"Rep{SWORD[b_]}Today{q_}Mhz"])) for b_ in SBS
              if "??" not in (N.get(f"Rep{SWORD[b_]}Early{q_}Mhz", "??"), N.get(f"Rep{SWORD[b_]}Today{q_}Mhz", "??"))]
        N[f"RepClk{q_}DiffMax"] = f0(max(_d)) if _d else "??"
    # at batch size 1, the part of the all-reduce's cost (whole step) that early reduction does not recover, us per
    # layer, to compare with the proxy's writes of the CPU output (t_o in the model's saving t_a + t_d - t_o)
    N["RepOneUnrecoveredUs"] = f1(float(N["RepOneArCostWholeMed"]) - float(N["RepOneEarlyUsMed"]))
    for b_ in SBS:  # the same outside the CPU step, paired by round, at every batch size (the model: t_o - t_d)
        k_ = f"Rep{SWORD[b_]}"
        _ur = [1000 * (_RE[r][b_]["r"] - _RZ[r][b_]["r"]) / L for r in _rr if r in _RZ]
        if _ur:
            N[f"{k_}UnrecRestUs"] = sgn(st.median(_ur), 1)
    # which batch sizes' CPU-step windows hold one short prefill in every launch (make_s.s_pf_modes)
    _pre = [b_ for b_ in SBS if S_PFMODES.get(_RTAG, {}).get(SSL[b_].start) == "pre"]
    N["RepPrefillBatches"] = " and ".join(str(b_) for b_ in _pre) if _pre else "none"
    # the CPU step: largest median difference of any arm from today's order, us per layer, at batch size 1 (where the
    # replay fixes every token's experts) and over all batch sizes (above 1 a token's row also depends on its index in
    # the batch, which follows the requests' arrival order)
    _w = max(_cpud) if _cpud else (0, 0, "")
    N["RepCpuDiffMax"] = f1(_w[0])
    N["RepCpuDiffOneMax"] = f1(max((d for d, b_, _ in _cpud if b_ == 1), default=0))
    # early reduction's largest median CPU-step difference from today's over the batch sizes (Appendix C: with the
    # routing fixed the two arms' CPU steps agree), and the switch's largest gap from early reduction up to its threshold
    # of 8, where it runs early reduction's code (the variation between launches)
    N["RepEarlyCpuDiffAbsMax"] = f1(max(abs(float(N[f"Rep{SWORD[b_]}EarlyCpuMed"].replace("$-$", "-"))) for b_ in SBS))
    N["RepSixteenAdaptCpuShort"] = f1(-float(N["RepSixteenAdaptCpuMed"].replace("$-$", "-")))  # + = shorter
    N["RepAdaptEarlyGapMax"] = f1(max(abs(float(N[f"Rep{SWORD[b_]}AdaptMed"].replace("$-$", "-"))
                                          - float(N[f"Rep{SWORD[b_]}EarlyMed"].replace("$-$", "-"))) for b_ in SBS if b_ <= 8))
    print("session R: largest median CPU-step difference (us/layer, batch, arm):", _w, "window modes:", S_PFMODES)
    # the CPU step with 40 against 24 GPU experts at batch size 1 (sessions R and Q, today's order)
    if _rb:
        N["RepOneCpuVsBig"] = f0(100 * (1 - st.median(_RA[r][1]["c"] for r in _rr) / st.median(_BA[r][1]["c"] for r in _rb)))
# the same comparison in session Q (no replay, 24 GPU experts): its largest median CPU-step difference
if _rb:
    N["BigCpuDiffMax"] = f1(max(abs(st.median(_BE[r][b_]["c"] - _BA[r][b_]["c"] for r in _rb)) for b_ in SBS))
# the proxy core's mean clock reading at batch size 1, per launch (sessions Q and R; repeats replace the first launch):
# it settles low or high in a launch, in every arm
_pxall = []
for _tg, _nm, _arms in (("b1", "Big", (("tp4_ctlv_e24", "Today"), ("tp4_earlyv_e24", "Early"))),
                        (_RTAG, "Rep", (("ctlv", "Today"), ("earlyv", "Early")))):
    _samp = [_json.loads(l_) for l_ in open(f"{B}/e2e_emr/logs/sampler_{_tg}.jsonl")]
    def _px1(f_):
        d_ = _json.load(open(f_))
        lo, hi = d_["windows"]["math"][0], d_["windows"]["general"][1]
        v_ = [q["proxy_mhz"] for q in _samp if lo <= q["t"] <= hi]
        return st.mean(v_) if v_ else None
    for _a, _an in _arms:
        _v = {}
        for f_ in sorted(_glob.glob(f"{B}/e2e_emr/results/{_tg}_{_a}_*.json")):
            r_ = f_.rsplit("_", 1)[1][:-5]
            if r_.rstrip("b").isdigit():
                _v[r_.rstrip("b")] = _px1(f_)  # sorted: "6b" after "6"
        _v = [x for x in _v.values() if x is not None]
        _pxall += _v
        N[f"{_nm}PxLow{_an}"] = str(sum(1 for x in _v if x < 2200))
        N[f"{_nm}PxN{_an}"] = str(len(_v))
N["PxOneMin"], N["PxOneMax"] = f0(min(_pxall)), f0(max(_pxall))
for _nm in ("Big", "Rep"):  # early reduction's mean proxy clock at batch size 1 less today's, MHz
    if f"{_nm}OneEarlyPxMhz" in N and "??" not in (N[f"{_nm}OneEarlyPxMhz"], N[f"{_nm}OneTodayPxMhz"]):
        N[f"{_nm}OnePxDiff"] = sgn(float(N[f"{_nm}OneEarlyPxMhz"]) - float(N[f"{_nm}OneTodayPxMhz"]), 0)

# the proxy's statistics of every launch of sessions Q and R: no errors and no host-side wait that timed out
for _tg, _nm in (("b1", "Big"), (_RTAG, "Rep")):
    _fs = sorted(_glob.glob(f"{B}/e2e_emr/logs/stats_{_tg}_*.rank0"))
    _bad = 0
    for _f in _fs:
        for _ln in open(_f, errors="replace"):
            _ln = _ln.strip().strip("\x00")
            if _ln.startswith("{"):
                try:
                    _d = _json.loads(_ln)
                except ValueError:
                    continue
                _bad += _d.get("errors", 0) + _d.get("timeouts", 0)
    assert _bad == 0, (_tg, _bad)
    N[f"{_nm}StatsLaunches"] = str(len(_fs))
    print(f"session {_tg}: {len(_fs)} launches' proxy statistics, no errors or timeouts")
L = _L_SAVE
for _name in sorted(set(_re.findall(r"\\(Rep[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")

# Table tab:r (session R): rows by batch size, as in tab:b. With r2's replay every arm computes the same experts at
# every batch size, so the all-reduce's cost and the share recovered are taken on the whole step.
_WHOLE = _RTAG != "r1"
if _rr and len(_rr) >= int(os.environ.get("R_MIN_ROUNDS", "4")):
    def _cellr(name, b_, pos=True):
        v_ = N.get(f"Rep{SWORD[b_]}{name}Med", "??")
        return f"{v_} ({N[f'Rep{SWORD[b_]}{name}Pos']})" if pos and f"Rep{SWORD[b_]}{name}Pos" in N else v_
    _rz = [r for r in _rr if r in _RZ]
    _sx = "Whole" if _WHOLE else ""
    _rows = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{End to end with the routing fixed: Qwen3-235B-A22B-Instruct-2507 in FP8 (session R, second host, "
             r"four GPUs, 40 of 128 experts per layer on the GPUs) with one recorded table of the router's expert choices "
             + (r"replayed in every arm, a request's row following its position and its prompt; "
                if _WHOLE else r"replayed in every arm; ")
             + f"{N['RepRoundsWord']} rounds of a Williams square. Today: today's order, ms per token "
             r"(batch size 1) or per decode step; early, switch (threshold 8), no AR: whole-step saving over today's order, "
             r"\%, median (rounds shorter); CPU: today's CPU step, \textmu s per layer, including at "
             + f"{N['RepPrefillBatches']} requests one short "
             r"prefill per window of 128 decode steps (Section~\ref{sec:e2e}); CPU diff.: early reduction's CPU step less "
             r"today's, \textmu s per layer, median; "
             + (r"AR: today minus the arm without the MoE all-reduce, \textmu s per layer; recovered: early reduction's "
                r"saving as a share of that cost, median over the rounds; unrecovered: early reduction less the arm without "
                r"the all-reduce outside the CPU step, the part of the all-reduce's cost it does not recover there, median "
                r"over the rounds; writes: the proxy's writes of the CPU output into the four GPUs, \textmu s per layer.}"
                if _WHOLE else
                r"early, rest: the saving outside the 94 CPU steps, \% of today's step; AR: today minus the arm without "
                r"the MoE all-reduce, \textmu s per layer outside the CPU step; recovered: early reduction's saving "
                r"outside the CPU step as a share of that cost, median over the rounds.}"),
             r"\label{tab:r}",
             r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"requests & 1 & 2 & 4 & 8 & 16\\", r"\midrule"]
    _rows.append("today, ms & " + " & ".join(N[f"Rep{SWORD[b_]}TodayMs"] for b_ in SBS) + r"\\")
    _rows.append(r"early, \% & " + " & ".join(_cellr("Early", b_) for b_ in SBS) + r"\\")
    if not _WHOLE:
        _rows.append(r"early, rest, \% & " + " & ".join(_cellr("EarlyRestPctR", b_) for b_ in SBS) + r"\\")
    _rows.append(r"switch, \% & " + " & ".join(_cellr("Adapt", b_) for b_ in SBS) + r"\\")
    _rows.append(r"no AR, \% & " + " & ".join(_cellr("Noar", b_) for b_ in SBS) + r"\\")
    _rows.append(r"CPU, \textmu s & " + " & ".join(N[f"Rep{SWORD[b_]}TodayCpu"] for b_ in SBS) + r"\\")
    _rows.append(r"CPU diff., \textmu s & " + " & ".join(N.get(f"Rep{SWORD[b_]}EarlyCpuMed", "--") for b_ in SBS) + r"\\")
    if _rz:
        _rows.append(r"AR, \textmu s & " + " & ".join(N.get(f"Rep{SWORD[b_]}ArCost{_sx}Med", "--") for b_ in SBS) + r"\\")
        _rows.append(r"recovered, \% & " + " & ".join(N.get(f"Rep{SWORD[b_]}RecoverPair{_sx}Med", "--") for b_ in SBS)
                     + r"\\")
        if _WHOLE:
            _rows.append(r"unrecovered, \textmu s & " + " & ".join(N.get(f"Rep{SWORD[b_]}UnrecRestUs", "--") for b_ in SBS)
                         + r"\\")
            _rows.append(r"writes, \textmu s & " + " & ".join(N.get(f"Rep{SWORD[b_]}EarlyPushUs", "--") for b_ in SBS)
                         + r"\\")
    _rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_r.tex", "w").write("\n".join(_rows) + "\n")
    _TABR_WRITTEN = True

# The first run of session R (TAG r1), whose replay fixed the experts only at batch size 1: its batch-1 numbers
# (RepPrev* macros, for the appendix), when session R is r2
if _RTAG != "r1" and _glob.glob(f"{B}/e2e_emr/results/r1_ctlv_*.json"):
    L = 94
    _PG = s_session("r1", f"{B}/e2e_emr", pat="_*", pf=True)
    _PA, _PE, _PZ = (_PG.get(a_, {}) for a_ in ("ctlv", "earlyv", "noar"))
    _pr1 = sorted(r for r in _PA if r in _PE and r.isdigit())
    if _pr1:
        s_put("RepPrevOneEarly", [100 * (_PA[r][1]["t"] - _PE[r][1]["t"]) / _PA[r][1]["t"] for r in _pr1])
        _pz = [r for r in _pr1 if r in _PZ and _PA[r][1]["t"] > _PZ[r][1]["t"]]
        _pp = [100 * (_PA[r][1]["t"] - _PE[r][1]["t"]) / (_PA[r][1]["t"] - _PZ[r][1]["t"]) for r in _pz]
        if _pp:
            N["RepPrevOneRecoverMed"] = sgn(st.median(_pp), 0)
        N["RepPrevRounds"] = str(len(_pr1))
    L = _L_SAVE
for _name in ("RepPrevOneEarlyMed", "RepPrevOneEarlyPos", "RepPrevOneRecoverMed", "RepPrevRounds"):
    N.setdefault(_name, "??")

# Session H (Xeon 6980P host, run_e2e_h.sh, TAG h1): SGLang's default host-orchestrated kt hand-off
# (breakable graphs) against today's order through the join (full graphs), Qwen3-30B-A3B, 24 GPU experts, one launch each.
_H = {}
for _f in glob.glob(f"{B}/e2e/results/h1_tp*_1.json"):
    _d = json.load(open(_f))
    if "error" in _d or not _d.get("conc"):
        continue
    _tp, _arm = _d["tag"].split("_")[1:3]
    _H[(_tp, _arm)] = _d
for _tp, _tw in (("tp2", "Two"), ("tp4", "Four")):
    if (_tp, "host") in _H and (_tp, "ctlv") in _H:
        _h, _c = _H[(_tp, "host")], _H[(_tp, "ctlv")]
        _hm = (_h["bs1_math"]["tpot_ms"] + _h["bs1_general"]["tpot_ms"]) / 2
        _cm = (_c["bs1_math"]["tpot_ms"] + _c["bs1_general"]["tpot_ms"]) / 2
        N[f"H{_tw}HostMs"], N[f"H{_tw}TodayMs"] = f1(_hm), f1(_cm)
        N[f"H{_tw}TodayFasterPct"] = f0(100 * (_hm - _cm) / _hm)
        _h16, _c16 = _h["conc"]["16"]["step_ms"], _c["conc"]["16"]["step_ms"]
        N[f"H{_tw}HostSixteenMs"], N[f"H{_tw}TodaySixteenMs"] = f1(_h16), f1(_c16)
# Table tab:h (session H): ms per token at batch size 1, per decode step above; default path / today's order
if all((t_, a_) in _H for t_ in ("tp2", "tp4") for a_ in ("host", "ctlv")):
    def _hv(d, b_):
        return (d["bs1_math"]["tpot_ms"] + d["bs1_general"]["tpot_ms"]) / 2 if b_ == 1 else d["conc"][str(b_)]["step_ms"]
    _rows = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{SGLang's default host-orchestrated hand-off (breakable graphs) against today's order through the join "
             r"(full graphs), Qwen3-30B-A3B with 24 GPU experts on the first host, one launch per arm (session H): ms per "
             r"token at batch size 1 and per decode step with 2 to 16 requests, and the default path's time over today's.}",
             r"\label{tab:h}", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"GPUs & & 1 & 2 & 4 & 8 & 16\\", r"\midrule"]
    _hr = []
    for t_, tw in (("tp2", "2"), ("tp4", "4")):
        h_, c_ = _H[(t_, "host")], _H[(t_, "ctlv")]
        _rows.append(f"{tw} & default, ms & " + " & ".join(f1(_hv(h_, b_)) for b_ in SBS) + r"\\")
        _rows.append(r" & today, ms & " + " & ".join(f1(_hv(c_, b_)) for b_ in SBS) + r"\\")
        _rows.append(r" & ratio & " + " & ".join(f2(_hv(h_, b_) / _hv(c_, b_)) for b_ in SBS) + r"\\")
        _hr += [_hv(h_, b_) / _hv(c_, b_) for b_ in SBS[1:]]
        N[f"H{SWORD[int(tw)]}HostTwoMs"] = f1(_hv(h_, 2))
        N[f"H{SWORD[int(tw)]}HostMathMs"], N[f"H{SWORD[int(tw)]}HostGenMs"] = (
            f1(h_["bs1_math"]["tpot_ms"]), f1(h_["bs1_general"]["tpot_ms"]))
    _rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_h.tex", "w").write("\n".join(_rows) + "\n")
    N["HRatioMin"], N["HRatioMax"] = f2(min(_hr)), f2(max(_hr))
for _name in sorted(set(_re.findall(r"\\(H(?:Two|Four)[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")

# The replay's own cost (smoke test, first host, two GPUs, Qwen3-30B-A3B): today's order with the 30B table replayed
# (e2e/results/rt_ctlv.json) against session S's today's order on the same cards (median over its rounds), ms per token.
_rt = f"{B}/e2e/results/rt_ctlv.json"
_sf = sorted(glob.glob(f"{B}/e2e/results/s2_tp2_ctlv_e24_*.json"))
if os.path.exists(_rt) and _sf:
    _tp = lambda d: (d["bs1_math"]["tpot_ms"] + d["bs1_general"]["tpot_ms"]) / 2
    _sm = st.median(_tp(json.load(open(f))) for f in _sf)
    N["RepSmokeDiffMs"] = f2(abs(_tp(json.load(open(_rt))) - _sm))
    N["RepSmokeMs"], N["RepSmokeSMs"] = f2(_tp(json.load(open(_rt)))), f2(_sm)
    _rtq = f"{B}/e2e/results/rt_ctlvq.json"  # the same smoke test with the replay by request (r2's)
    if os.path.exists(_rtq):
        N["RepSmokeQMs"] = f2(_tp(json.load(open(_rtq))))
for _name in ("RepSmokeDiffMs", "RepSmokeMs", "RepSmokeSMs", "RepSmokeQMs"):
    N.setdefault(_name, "??")
