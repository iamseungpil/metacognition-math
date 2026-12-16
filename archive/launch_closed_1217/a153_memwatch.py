"""a153: peak GPU memory of a job's process tree. usage: a153_memwatch.py ROOT_PID LOGFILE  (stop with SIGTERM -> prints the summary). Samples every 10 s:
nvidia-smi compute apps whose pid is in the tree of ROOT_PID (sum of MiB), the whole-card used memory of every card the tree uses, and the tree's summed RSS (GiB)."""
import signal, subprocess, sys, time
root, log = int(sys.argv[1]), sys.argv[2]
best = {"tree_gpu_mib": 0, "card_mib": 0, "rss_gib": 0.0}
def tree():
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.split()
    rows = [(int(out[i]), int(out[i + 1]), int(out[i + 2])) for i in range(0, len(out) - 2, 3)]
    kids = {}
    for p, pp, r in rows:
        kids.setdefault(pp, []).append(p)
    rss = {p: r for p, _, r in rows}; seen, st = {root}, [root]
    while st:
        for c in kids.get(st.pop(), []):
            if c not in seen: seen.add(c); st.append(c)
    return seen, sum(rss.get(p, 0) for p in seen) / 1048576
def sample():
    pids, rss = tree()
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    mine, cards = 0, set()
    for l in q.strip().splitlines():
        a = [x.strip() for x in l.split(",")]
        if len(a) == 3 and a[0].isdigit() and int(a[0]) in pids: mine += int(a[1]); cards.add(a[2])
    card = 0
    if cards:
        g = subprocess.run(["nvidia-smi", "--query-gpu=gpu_uuid,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        card = max([int(l.split(",")[1]) for l in g.strip().splitlines() if l.split(",")[0].strip() in cards] or [0])
    return mine, card, rss
def done(*_):
    open(log, "a").write(f"[memwatch] PEAK {best}\n"); sys.exit(0)
signal.signal(signal.SIGTERM, done); signal.signal(signal.SIGINT, done)
while True:
    try:
        m, c, r = sample()
        best = {"tree_gpu_mib": max(best["tree_gpu_mib"], m), "card_mib": max(best["card_mib"], c), "rss_gib": max(best["rss_gib"], round(r, 1))}
        open(log, "a").write(f"{time.strftime('%H:%M:%S')} tree_gpu_mib={m} card_mib={c} rss_gib={r:.1f}\n")
    except Exception as e:  # noqa: BLE001
        open(log, "a").write(f"[memwatch] error {e}\n")
    time.sleep(10)
