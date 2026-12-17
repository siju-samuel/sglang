"""Once a second: mean core clock of the CPU expert cores, every uncore domain's clock, the GPU device holders and
the busy share of the cores we do not use. One JSON line per sample to OUT. Reads only (sudo -n cat / fuser).

Usage: host_sampler.py OUT OURS_MARK   (OURS_MARK: a string in the environment of our own server processes)"""
import glob
import json
import os
import subprocess
import sys
import time

out, mark = sys.argv[1], sys.argv[2].encode()
def cores(spec):  # "0-59,128-187" -> [0..59, 128..187]
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


KT = cores(os.environ.get("SAMPLER_KT_CORES", "0-59,128-187"))  # kt-kernel's expert threads
UNC = sorted(glob.glob("/sys/devices/system/cpu/intel_uncore_frequency/uncore*/current_freq_khz")) or \
    sorted(glob.glob("/sys/devices/system/cpu/intel_uncore_frequency/package_*_die_*/current_freq_khz"))
NCPU = os.cpu_count()
# cores we use: experts, proxies, keep-warm and helpers, and their SMT siblings
used = set(KT) | set(cores(os.environ.get("SAMPLER_OWN_CORES", "116,120-127,244,248-255")))
used |= {c + NCPU // 2 for c in list(used) if c + NCPU // 2 < NCPU}  # SMT siblings
other = [c for c in range(NCPU) if c not in used]


def cpu_times():
    t = {}
    for ln in open("/proc/stat"):
        if ln.startswith("cpu") and ln[3].isdigit():
            f = ln.split()
            v = list(map(int, f[1:9]))
            t[int(f[0][3:])] = (sum(v), v[3] + v[4])  # total, idle + iowait
    return t


def core_mhz(cpus):
    v = []
    for c in cpus:
        try:
            v.append(int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read()) / 1000)
        except OSError:
            pass
    return round(sum(v) / len(v)) if v else None


def holders():  # [pid, comm, [render nodes]] of every other process that holds a GPU
    r = subprocess.run("sudo -n find /proc/[0-9]*/fd -maxdepth 1 -lname '/dev/dri/render*' -printf '%h %l\\n' 2>/dev/null",
                       shell=True, capture_output=True, text=True)
    nodes = {}
    for ln in sorted(set(r.stdout.splitlines())):  # "/proc/PID/fd /dev/dri/renderDNNN"
        f = ln.split()
        if len(f) == 2:
            nodes.setdefault(int(f[0].split("/")[2]), []).append(int(f[1][-3:]))
    res = []
    for p in sorted(nodes):
        try:
            env = open(f"/proc/{p}/environ", "rb").read()
            comm = open(f"/proc/{p}/comm").read().strip()
        except OSError:
            continue
        if mark in env or comm in ("gnome-shell", "Xorg", "Xwayland", "mutter-x11-fram", "ibus-x11"):
            continue
        res.append([p, comm, nodes[p]])
    return res


prev = cpu_times()
with open(out, "a") as f:
    while True:
        time.sleep(1.0)
        cur = cpu_times()
        busy = [1 - (cur[c][1] - prev[c][1]) / max(1, cur[c][0] - prev[c][0]) for c in other if c in cur and c in prev]
        prev = cur
        unc = subprocess.run(["sudo", "-n", "cat"] + UNC, capture_output=True, text=True).stdout.split()
        rec = {"t": round(time.time(), 2), "kt_mhz": core_mhz(KT), "proxy_mhz": core_mhz([int(os.environ.get("SAMPLER_PROXY_CORE", "124"))]),
               "uncore_mhz": [int(x) // 1000 for x in unc], "other_busy": round(sum(busy) / max(1, len(busy)), 3),
               "other_busy_max": round(max(busy), 2) if busy else 0, "gpu_others": holders(),
               "load1": float(open("/proc/loadavg").read().split()[0])}
        f.write(json.dumps(rec) + "\n")
        f.flush()
