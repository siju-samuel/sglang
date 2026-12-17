# Executed by make_numbers.py after make_s.py (shares its namespace). Session V (Xeon 8592+ host, run_srv_x3.sh, TAG v3):
# serving and accuracy on four GPUs with 24 GPU experts, today's order (ctlv), early reduction (earlyv) and the adaptive
# switch (adapt), three rounds of a Latin square. Per launch: a serving benchmark (random token ids, 1024 to 2048 input
# and 128 output tokens, 48 requests at 0.5 and at 2 requests per second, seed = round) and GSM8K 200 (16 concurrent,
# seed = round). Medians over the rounds; differences are paired by round (+ = early reduction better).
VARMS = (("ctlv", "Today", "today's order"), ("earlyv", "Early", "early reduction"), ("adapt", "Adapt", "adaptive switch"))
VRATES = (("0.5", "Low"), ("2", "Mid"))
VMET = (("median_ttft_ms", "Ttft", 0), ("median_tpot_ms", "Tpot", 1), ("median_itl_ms", "Itl", 1), ("p99_itl_ms", "ItlP", 0),
        ("output_throughput", "Tput", 0))
_VD = f"{B}/e2e_emr/results"
VDATA = {}
for a_, nm, _ in VARMS:
    for r_ in (1, 2, 3):
        p_ = f"{_VD}/v3_tp4_{a_}_e24_{r_}.json"
        if not os.path.exists(p_):
            continue
        d_ = json.load(open(p_))
        if "error" in d_ or not d_.get("serve") or not d_.get("gsm8k"):
            continue
        VDATA.setdefault(a_, {})[r_] = d_
_vr = sorted(set.intersection(*(set(VDATA.get(a_, {})) for a_, _, _ in VARMS))) if all(a_ in VDATA for a_, _, _ in VARMS) else []
N["VRounds"] = str(len(_vr))
N["VRoundsWord"] = ("no", "one", "two", "three", "four", "five", "six")[len(_vr)] if len(_vr) < 7 else str(len(_vr))
if _vr:
    for a_, nm, _ in VARMS:
        X_ = VDATA[a_]
        sc = [100 * X_[r]["gsm8k"]["score"] for r in _vr]
        N[f"VAcc{nm}"], N[f"VAcc{nm}Min"], N[f"VAcc{nm}Max"] = f1(st.mean(sc)), f1(min(sc)), f1(max(sc))
        N[f"VGsmTput{nm}"] = f0(st.median(X_[r]["gsm8k"]["tput_c16"] for r in _vr))
        for rate, rw in VRATES:
            for k_, kn, dd in VMET:
                v_ = [X_[r]["serve"][rate][k_] for r in _vr]
                N[f"V{rw}{kn}{nm}"] = (f1 if dd else f0)(st.median(v_))
    for a_, nm, _ in VARMS[1:]:
        X_, T_ = VDATA[a_], VDATA["ctlv"]
        g_ = [100 * (X_[r]["gsm8k"]["tput_c16"] - T_[r]["gsm8k"]["tput_c16"]) / T_[r]["gsm8k"]["tput_c16"] for r in _vr]
        N[f"VGsmTput{nm}DiffMed"], N[f"VGsmTput{nm}DiffMin"], N[f"VGsmTput{nm}DiffMax"] = sgn(st.median(g_)), sgn(min(g_)), sgn(max(g_))
        N[f"VAcc{nm}DiffMean"] = sgn(st.mean(100 * (X_[r]["gsm8k"]["score"] - T_[r]["gsm8k"]["score"]) for r in _vr))
        for rate, rw in VRATES:
            for k_, kn, _ in VMET:
                sign = 1 if kn == "Tput" else -1  # + = better: higher throughput, shorter latency
                dv = [sign * 100 * (X_[r]["serve"][rate][k_] - T_[r]["serve"][rate][k_]) / T_[r]["serve"][rate][k_] for r in _vr]
                N[f"V{rw}{kn}{nm}DiffMed"], N[f"V{rw}{kn}{nm}DiffMin"], N[f"V{rw}{kn}{nm}DiffMax"] = sgn(st.median(dv)), sgn(min(dv)), sgn(max(dv))
                N[f"V{rw}{kn}{nm}DiffPos"] = str(sum(1 for x in dv if x > 0))
                # how much longer (positive numbers) when the arm was slower in every round
                N[f"V{rw}{kn}{nm}LongerMed"], N[f"V{rw}{kn}{nm}LongerMin"], N[f"V{rw}{kn}{nm}LongerMax"] = f"{-st.median(dv):.1f}", f"{-max(dv):.1f}", f"{-min(dv):.1f}"
    # requests in flight on average under today's order (Little's law: rate x (TTFT + 127 TPOT))
    for rate, rw in VRATES:
        N[f"V{rw}Inflight"] = f0(float(rate) * (float(N[f"V{rw}TtftToday"]) + 127 * float(N[f"V{rw}TpotToday"])) / 1000)
    # GSM8K: standard error of one run of 200 problems at today's mean score (points)
    _p = st.mean(VDATA["ctlv"][r]["gsm8k"]["score"] for r in _vr)
    N["VAccSe"] = f1(100 * math.sqrt(_p * (1 - _p) / 200))
    rows_ = [r"\begin{table*}[t]\centering\footnotesize\setlength{\tabcolsep}{3pt}",
             r"\caption{Serving and accuracy (session V, Xeon 8592+ host, four GPUs, 24 GPU experts): 48 requests of 1024",
             r"to 2048 random input tokens and 128 output tokens at 0.5 and 2 requests per second, then GSM8K (200 problems,",
             r"16 concurrent). Medians over " + N["VRounds"] + r" rounds (TTFT, time to first token; TPOT, time per output",
             r"token after the first; ITL, inter-token latency, median and 99th percentile; ms), GSM8K score (\%, mean) and its output tokens per second;",
             r"in parentheses, the median of the paired per-round differences from today's order (\%, + = better), which can",
             r"differ in sign from the difference of the medians.}",
             r"\label{tab:v}",
             r"\begin{tabular}{@{}l" + "r" * 4 + r"@{\hspace{6pt}}" + "r" * 4 + r"@{\hspace{6pt}}rr@{}}", r"\toprule",
             r"& \multicolumn{4}{c}{0.5 requests/s} & \multicolumn{4}{c}{2 requests/s} & \multicolumn{2}{c}{GSM8K}\\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-11}",
             r"& TTFT & TPOT & ITL & p99 ITL & TTFT & TPOT & ITL & p99 ITL & score & tok/s\\", r"\midrule"]
    for a_, nm, lab_ in VARMS:
        cells = []
        for rate, rw in VRATES:
            for kn in ("Ttft", "Tpot", "Itl", "ItlP"):
                c_ = N[f"V{rw}{kn}{nm}"]
                if nm != "Today":
                    c_ += f" ({N[f'V{rw}{kn}{nm}DiffMed']})"
                cells.append(c_)
        cells.append(N[f"VAcc{nm}"])
        cells.append(N[f"VGsmTput{nm}"] + ("" if nm == "Today" else f" ({N[f'VGsmTput{nm}DiffMed']})"))
        rows_.append(lab_ + " & " + " & ".join(cells) + r"\\")
    rows_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(f"{P}/tab_v.tex", "w").write("\n".join(rows_) + "\n")

for _name in sorted(set(_re.findall(r"\\(V(?:Low|Mid|Acc|GsmTput|Rounds)[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")
