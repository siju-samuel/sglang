# Executed by make_numbers.py after make_s.py (shares its namespace). Session X8 (Xeon 8592+ host, run_e2e_x8.sh, TAG x8,
# the adaptive switch with a threshold of 8 tokens (EARLYMAX=8) against today's order and early
# reduction, four GPUs (0, 3, 4, 5), 24 GPU experts, three rounds of a Latin square after a discarded warm launch.
# Session S8 (Xeon 6980P host, run_e2e_s.sh with TAG s8, EARLYMAX=8, cards 1, 3, 4, 5, round 12 X4): the same design.
# Paired by round; + = shorter than today's order. "Rest": outside the 48 CPU steps, % of today's time.
for _tag, _dir, _pre in (("x8", f"{B}/e2e_emr", "XEight"), ("s8", f"{B}/e2e", "SEight")):
    _X8 = s_session(_tag, _dir)
    _A8, _E8, _D8 = (_X8.get(f"tp4_{a_}_e24", {}) for a_ in ("ctlv", "earlyv", "adapt"))
    _r8 = sorted(r for r in _A8 if r in _E8 and r in _D8 and r.isdigit())
    N[f"{_pre}Rounds"] = str(len(_r8))
    if _r8:
        for b_ in SBS:
            bw = SWORD[b_]
            for X_, nm in ((_E8, "Early"), (_D8, "Adapt")):
                tot = [100 * (_A8[r][b_]["t"] - X_[r][b_]["t"]) / _A8[r][b_]["t"] for r in _r8]
                rst = [100 * (_A8[r][b_]["r"] - X_[r][b_]["r"]) / _A8[r][b_]["t"] for r in _r8]
                N[f"{_pre}{bw}{nm}Med"], N[f"{_pre}{bw}{nm}Min"], N[f"{_pre}{bw}{nm}Max"] = sgn(st.median(tot)), sgn(min(tot)), sgn(max(tot))
                N[f"{_pre}{bw}{nm}RestMed"], N[f"{_pre}{bw}{nm}RestMin"], N[f"{_pre}{bw}{nm}RestMax"] = (
                    sgn(st.median(rst)), sgn(min(rst)), sgn(max(rst)))
                N[f"{_pre}{bw}{nm}RestPos"] = str(sum(1 for x in rst if x > 0))
            # early vs adaptive (the same code up to 8 tokens with this threshold): |difference| outside the CPU step
            N[f"{_pre}{bw}AaRest"] = f1(max(abs(100 * (_E8[r][b_]["r"] - _D8[r][b_]["r"]) / _E8[r][b_]["t"]) for r in _r8))
    N[f"{_pre}RoundsWord"] = ("no", "one", "two", "three", "four", "five", "six")[len(_r8)] if len(_r8) < 7 else str(len(_r8))
for _name in sorted(set(_re.findall(r"\\((?:XEight|SEight)[A-Za-z]*)", open(os.path.join(P, "main.tex")).read()))):
    N.setdefault(_name, "??")
