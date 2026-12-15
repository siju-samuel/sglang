"""Decode speed at batch B: B concurrent greedy requests (distinct prompts, ignore_eos), each timed for 1 and 1+n
new tokens; per-step time = (median latency(1+n) - median latency(1)) / n, median of 3 rounds.

Usage: conc_probe.py PORT B [N]   prints one JSON line: {"batch": B, "step_ms": ..., "tok_s": B * 1000 / step_ms, ...}"""
import json
import statistics as st
import sys
import threading
import time
import urllib.request

port, batch = int(sys.argv[1]), int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
url = f"http://127.0.0.1:{port}/generate"
TOPICS = ["mixture-of-experts routing", "the history of the printing press", "how a heat pump works",
          "the rules of chess openings", "photosynthesis in C4 plants", "how TCP congestion control works",
          "the causes of the French Revolution", "how vaccines train the immune system", "the life cycle of stars",
          "how compilers optimize loops", "the economics of container shipping", "how bees communicate",
          "the design of suspension bridges", "how GPS computes a position", "the origins of jazz",
          "how batteries store energy"]


def one(i, m, out):
    body = json.dumps({"text": f"Request {i}: explain in detail {TOPICS[i % len(TOPICS)]}.",
                       "sampling_params": {"temperature": 0, "max_new_tokens": m, "ignore_eos": True}}).encode()
    t = time.perf_counter()
    urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=600).read()
    out[i] = time.perf_counter() - t


def wave(m):
    out = [None] * batch
    th = [threading.Thread(target=one, args=(i, m, out)) for i in range(batch)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    return st.median(out)


wave(4)
steps = []
for _ in range(3):
    a = wave(1)
    b = wave(1 + n)
    steps.append((b - a) / n * 1e3)
step = st.median(steps)
print(json.dumps({"batch": batch, "n": n, "step_ms": round(step, 2), "tok_s": round(batch * 1e3 / step, 1),
                  "steps_ms": [round(s, 2) for s in steps]}))
