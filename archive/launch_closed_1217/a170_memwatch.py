"""a170 (11-05): per-GPU peak memory of a job's process tree (a153_memwatch.py, but split by card). usage: a170_memwatch.py ROOT_PID LOGFILE (SIGTERM -> PEAK line).
Every 10 s: for each card the tree uses, MiB used by the tree's processes on it and the whole-card used MiB; plus the tree's summed RSS (GiB)."""
import json, signal, subprocess, sys, time
root, log = int(sys.argv[1]), sys.argv[2]
peak = {"tree_mib": {}, "card_mib": {}, "rss_gib": 0.0}
def sh(*a):
    return subprocess.run(list(a), capture_output=True, text=True).stdout
def tree():
    out = sh("ps", "-eo", "pid=,ppid=,rss=").split()
    rows = [(int(out[i]), int(out[i + 1]), int(out[i + 2])) for i in range(0, len(out) - 2, 3)]
    kids = {}
    for p, pp, _ in rows:
        kids.setdefault(pp, []).append(p)
    rss = {p: r for p, _, r in rows}; seen, st = {root}, [root]
    while st:
        for c in kids.get(st.pop(), []):
            if c not in seen: seen.add(c); st.append(c)
    return seen, sum(rss.get(p, 0) for p in seen) / 1048576
def sample():
    pids, rss = tree()
    idx, used = {}, {}
    for l in sh("nvidia-smi", "--query-gpu=index,gpu_uuid,memory.used", "--format=csv,noheader,nounits").strip().splitlines():
        i, u, m = [x.strip() for x in l.split(",")]; idx[u] = i; used[i] = int(m)
    mine = {}
    for l in sh("nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits").strip().splitlines():
        a = [x.strip() for x in l.split(",")]
        if len(a) == 3 and a[0].isdigit() and int(a[0]) in pids and a[2] in idx:
            mine[idx[a[2]]] = mine.get(idx[a[2]], 0) + int(a[1])
    return mine, {i: used[i] for i in mine}, rss
def done(*_):
    open(log, "a").write(f"[memwatch] PEAK {json.dumps(peak)}\n"); sys.exit(0)
signal.signal(signal.SIGTERM, done); signal.signal(signal.SIGINT, done)
while True:
    try:
        m, c, r = sample()
        for k, v in m.items(): peak["tree_mib"][k] = max(peak["tree_mib"].get(k, 0), v)
        for k, v in c.items(): peak["card_mib"][k] = max(peak["card_mib"].get(k, 0), v)
        peak["rss_gib"] = max(peak["rss_gib"], round(r, 1))
        open(log, "a").write(f"{time.strftime('%H:%M:%S')} tree={m} card={c} rss_gib={r:.1f}\n")
    except Exception as e:  # noqa: BLE001
        open(log, "a").write(f"[memwatch] error {e}\n")
    time.sleep(10)
