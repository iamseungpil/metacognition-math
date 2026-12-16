#!/usr/bin/env python3
"""(12-01 copy: GPUs 0-7, user «GPU 0에서 7까지 비는 대로 바로 잡아서 큐대로») GPU 4-7 빌려 쓰기 감시(10-22, 사용자 요청: 비면 큐대로 쓰고, 다른 사람이 잡으면 돌려주고 나중에 이어서). 클로드 없이 돈다.
2분마다 (1) 우리 작업자가 없고 GPU 가 4분 연속 비어 있으면(메모리 <1GB · 계산 프로세스 0) yielded 표시를 지우고 작업자를 띄운다.
(2) 빌린 GPU(4-7)에서 신호로 죽은 잡(rc -15/-9/143/137 — 다른 사람이 끄거나 gpu_yield.py 가 끈 것)은 failed/ 에서 pending/ 으로
되돌린다(a78c 는 마지막 체크포인트에서 이어 학습 · 평가는 끝난 시험을 건너뜀). 같은 이름으로 시작하는 잡이 이미 pending/running 이면
(pause_job.sh 가 다시 넣은 경우) 건드리지 않는다. 다른 사람 프로세스는 읽기만 한다. 다른 사람이 오면 끄는 일은 gpu_yield.py 몫이다."""
import json, os, subprocess, time
from pathlib import Path
Q = Path("/hdd_data/seungpil/queue"); GPUS = [0, 1, 2, 3, 4, 5, 6, 7]; NEED = 2; LOG = Path("/hdd_data/seungpil/scratch/logs/gpu_borrow.log")
R = "/home/ubuntu/seungpil/metacognition-math"; PY = "/hdd_data/seungpil/envs/simplerl/bin/python"; START = time.time()
def log(m): LOG.open("a").write(time.strftime("%m-%d %H:%M:%S ") + m + "\n")
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout
def has_worker(g): return any(f"gpu_queue.py worker --gpu {g}" in l for l in sh("ps", "-eo", "args").splitlines())
def free(g):
    mem = sh("nvidia-smi", "-i", str(g), "--query-gpu=memory.used", "--format=csv,noheader,nounits").strip()
    apps = sh("nvidia-smi", "-i", str(g), "--query-compute-apps=pid", "--format=csv,noheader").strip()
    return mem.isdigit() and int(mem) < 1000 and not apps
def names(d): return [json.loads(f.read_text()).get("name", "") for f in (Q / d).glob("*.json")]
def requeue(seen):
    live = names("pending") + names("running")
    for f in (Q / "failed").glob("*.json"):
        if f.name in seen or f.stat().st_mtime < START: continue
        seen.add(f.name)
        try: j = json.loads(f.read_text())
        except Exception: continue
        if j.get("assigned_gpu") not in GPUS or j.get("exit_code") not in (-15, -9, 143, 137): continue
        if any(n.startswith(j["name"]) for n in live): continue
        for k in ("assigned_gpu", "started_at", "pid", "exit_code", "finished_at"): j.pop(k, None)
        j["requeued_from_gpu"] = True
        tmp = Q / "pending" / (f.name + ".tmp"); tmp.write_text(json.dumps(j, indent=2)); os.rename(tmp, Q / "pending" / f.name); f.unlink(missing_ok=True)
        log(f"{j['name']}: 빌린 GPU 에서 신호로 끝남 → pending 으로 되돌림(체크포인트에서 이어서)")
def main():
    log(f"start pid={os.getpid()} gpus={GPUS}"); cnt = {g: 0 for g in GPUS}; seen = set()
    while True:
        try:
            requeue(seen)
            for g in GPUS:
                if has_worker(g): cnt[g] = 0; continue
                cnt[g] = cnt[g] + 1 if free(g) else 0
                if cnt[g] >= NEED:
                    (Q / f"yielded_{g}").unlink(missing_ok=True)
                    out = subprocess.run([PY, "scripts/local/gpu_queue.py", "start-workers", str(g)], cwd=R, capture_output=True, text=True,
                                         env={**os.environ, "MC_OWNER": "cd9"}).stdout.strip()
                    log(f"gpu {g}: 4분 비어 있음 → 작업자 시작 {out[-80:]}"); cnt[g] = 0
        except Exception as e: log(f"error {e!r}")
        time.sleep(120)
if __name__ == "__main__": main()
