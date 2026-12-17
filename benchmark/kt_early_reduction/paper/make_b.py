# Executed by make_numbers.py after make_x8.py (shares its namespace). Session Q (Xeon 8592+ host, run_e2e_q.sh, TAG b1,
# a model that needs the CPU on four GPUs, Qwen3-235B-A22B-Instruct-2507 in FP8 (94 layers,
# hidden 4096), 24 of 128 experts per layer on four GPUs (0, 3, 4, 5), CPU experts in kt-kernel's FP8 method.
# Arms ctlv (today's order), earlyv (early reduction) and noar (no MoE all-reduce, wrong outputs), six rounds (each
# order of the three arms once) after a discarded warm launch. Paired by round; + = shorter than today's order.
# "Rest": outside the 94 CPU steps, % of today's whole step. L is switched to 94 while the session is read.
_L_SAVE = L
L = 94
_BG = s_session("b1", f"{B}/e2e_emr", pf=True)  # prefill-aware CPU-step windows (make_s.s_pick)
_BA, _BE, _BZ = (_BG.get(f"tp4_{a_}_e24", {}) for a_ in ("ctlv", "earlyv", "noar"))
_rb = sorted(r for r in _BA if r in _BE and r.isdigit())
N["BigRounds"] = str(len(_rb))
N["BigRoundsWord"] = ("no", "one", "two", "three", "four", "five", "six")[len(_rb)] if len(_rb) < 7 else str(len(_rb))
BIGDATA = {}
if _rb:
    for b_ in SBS:
        bw = SWORD[b_]
        k_ = f"Big{bw}"
        tot = [100 * (_BA[r][b_]["t"] - _BE[r][b_]["t"]) / _BA[r][b_]["t"] for r in _rb]
        rst = [100 * (_BA[r][b_]["r"] - _BE[r][b_]["r"]) / _BA[r][b_]["t"] for r in _rb]
        rus = [1000 * (_BA[r][b_]["r"] - _BE[r][b_]["r"]) / L for r in _rb]  # us per MoE layer
        s_put(f"{k_}Early", tot)
        s_put(f"{k_}EarlyRestPctR", rst)
        s_put(f"{k_}EarlyRest", rus)
        s_put(f"{k_}EarlyCpu", [_BE[r][b_]["c"] - _BA[r][b_]["c"] for r in _rb])  # + = early's CPU step longer
        N[f"{k_}TodayMs"] = f2(st.median(_BA[r][b_]["t"] for r in _rb))
        N[f"{k_}EarlyMs"] = f2(st.median(_BE[r][b_]["t"] for r in _rb))
        N[f"{k_}TodayCpu"] = f0(st.median(_BA[r][b_]["c"] for r in _rb))
        N[f"{k_}TodayRestMs"] = f2(st.median(_BA[r][b_]["r"] for r in _rb))
        N[f"{k_}CpuSharePct"] = f0(100 * st.median(L * _BA[r][b_]["c"] / 1e3 / _BA[r][b_]["t"] for r in _rb))
        _wo = [_BE[r][b_]["o"] for r in _rb if _BE[r][b_]["o"] is not None]
        if _wo:
            N[f"{k_}EarlyPushUs"] = f1(st.median(_wo))
        BIGDATA[b_] = {"early": tot, "rest_pct": rst}
        rz = [r for r in _rb if r in _BZ]
        if rz:
            az = [1000 * (_BA[r][b_]["r"] - _BZ[r][b_]["r"]) / L for r in rz]
            s_put(f"{k_}ArCost", az, pos=False)
            N[f"{k_}ArSharePct"] = f1(100 * st.median(az) * L / 1e3 / st.median(_BA[r][b_]["t"] for r in _rb))
            _pr = [100 * (_BA[r][b_]["r"] - _BE[r][b_]["r"]) / (_BA[r][b_]["r"] - _BZ[r][b_]["r"]) for r in rz
                   if _BA[r][b_]["r"] - _BZ[r][b_]["r"] > 0]
            if _pr:
                N[f"{k_}RecoverPairMed"], N[f"{k_}RecoverPairMin"], N[f"{k_}RecoverPairMax"] = (
                    sgn(st.median(_pr), 0), sgn(min(_pr), 0), sgn(max(_pr), 0))
                N[f"{k_}RecoverPairN"] = str(len(_pr))
        for X_, nm in ((_BA, "Today"), (_BE, "Early")):
            for q_, qn in (("kt", "Kt"), ("px", "Px"), ("unc", "Unc")):
                v_ = [X_[r][b_][q_] for r in _rb if X_[r][b_][q_] is not None]
                N[f"{k_}{nm}{qn}Mhz"] = f0(st.mean(v_)) if v_ else "??"
    # clocks: largest difference of the arms' mean clocks over the batch sizes (MHz)
    for q_, qn in (("Kt", "Kt"), ("Unc", "Unc"), ("Px", "Px")):
        _d = [abs(float(N[f"Big{SWORD[b_]}Early{q_}Mhz"]) - float(N[f"Big{SWORD[b_]}Today{q_}Mhz"])) for b_ in SBS
              if N.get(f"Big{SWORD[b_]}Early{q_}Mhz", "??") != "??" and N.get(f"Big{SWORD[b_]}Today{q_}Mhz", "??") != "??"]
        N[f"BigClk{qn}DiffMax"] = f0(max(_d)) if _d else "??"
    # greedy text: the same in today's order and early reduction in every round (24 tokens, temperature 0)?
    _tx = [(_BA[r]["text"], _BE[r]["text"]) for r in _rb]
    N["BigGreedySame"] = str(sum(1 for a_, e_ in _tx if a_ == e_))
L = _L_SAVE
for _name in sorted(set(_re.findall(r"\\(Big[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")

# Table tab:b (session Q): rows by batch size, as in tab:s
if _rb and len(_rb) >= int(os.environ.get("B_MIN_ROUNDS", "6")):
    _nr = len(_rb)
    _rz = [r for r in _rb if r in _BZ]
    def _cellb(name, b_, pos=True):
        v_ = N.get(f"Big{SWORD[b_]}{name}Med", "??")
        return f"{v_} ({N[f'Big{SWORD[b_]}{name}Pos']})" if pos and f"Big{SWORD[b_]}{name}Pos" in N else v_
    _rows = [r"\begin{table}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{End to end, Qwen3-235B-A22B-Instruct-2507 in FP8 (session Q, second host, four GPUs, 24 of 128 "
             r"experts per layer on the GPUs, the rest on the CPU in kt-kernel's FP8 method): today's order against early "
             f"reduction, {N['BigRoundsWord']} rounds, entries as in Table~\\ref{{tab:s}} (94 MoE layers; rest: outside the "
             f"94 CPU steps). AR: today minus the arm without the MoE all-reduce, \\textmu s per layer outside the CPU step, "
             f"median of {len(_rz)} rounds; recovered: early reduction's saving outside the CPU step as a share of that "
             r"cost, median over the paired rounds. The CPU step at "
             + " and ".join(str(b_) for b_ in SBS if S_PFMODES.get("b1", {}).get(SSL[b_].start) == "pre")
             + r" requests includes one short prefill per window of 128 decode steps (Section~\ref{sec:e2e}).}",
             r"\label{tab:b}",
             r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"requests & 1 & 2 & 4 & 8 & 16\\", r"\midrule"]
    _rows.append("today, ms & " + " & ".join(N[f"Big{SWORD[b_]}TodayMs"] for b_ in SBS) + r"\\")
    _rows.append(r"early, \% & " + " & ".join(_cellb("Early", b_) for b_ in SBS) + r"\\")
    _rows.append(r"early, rest, \% & " + " & ".join(_cellb("EarlyRestPctR", b_) for b_ in SBS) + r"\\")
    _rows.append(r"CPU, \textmu s & " + " & ".join(N[f"Big{SWORD[b_]}TodayCpu"] for b_ in SBS) + r"\\")
    _rows.append(r"CPU share, \% & " + " & ".join(N[f"Big{SWORD[b_]}CpuSharePct"] for b_ in SBS) + r"\\")
    if _rz:
        _rows.append(r"AR, \textmu s & " + " & ".join(N.get(f"Big{SWORD[b_]}ArCostMed", "--") for b_ in SBS) + r"\\")
        _rows.append(r"recovered, \% & " + " & ".join(N.get(f"Big{SWORD[b_]}RecoverPairMed", "--") for b_ in SBS) + r"\\")
    _rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(f"{P}/tab_b.tex", "w").write("\n".join(_rows) + "\n")
