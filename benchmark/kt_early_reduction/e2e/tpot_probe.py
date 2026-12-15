"""Rough bs1 decode speed: (latency(1+n tokens) - latency(1 token)) / n, greedy, median of 3.

Usage: tpot_probe.py PORT [N] [general|math]"""
import json, sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/generate"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
PROMPTS = {
    "general": "Explain in detail how a mixture-of-experts transformer routes each token to its experts.",
    "math": "A farmer has 3 fields. The first yields 240 kg of wheat, the second 15% more than the first, and the "
            "third half of the other two combined. He sells 70% at $2.40 per kg. How much does he earn? "
            "Solve step by step.",
}
prompt = PROMPTS[sys.argv[3] if len(sys.argv) > 3 else "general"]
def run(m):
    body = json.dumps({"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": m, "ignore_eos": True}}).encode()
    t = time.perf_counter()
    urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=600).read()
    return time.perf_counter() - t
run(4)
a = sorted(run(1) for _ in range(3))[1]
b = sorted(run(1 + n) for _ in range(3))[1]
tpot = (b - a) / n * 1e3
print(json.dumps({"ttft_ms": round(a * 1e3, 1), "tpot_ms": round(tpot, 2), "tok_s": round(1e3 / tpot, 1), "n": n, "prompt": sys.argv[3] if len(sys.argv) > 3 else "general"}))
