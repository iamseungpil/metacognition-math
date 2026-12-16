#!/usr/bin/env python3
"""How far every run is and its metrics per step, read from the training logs (no Slurm query, no GPU).
usage: python3.12 scripts/exp/status.py [ROW] [--last N]     without ROW: last step of every run; with ROW: its last N steps (default 10)"""
import argparse, re, time  # noqa: E401
from pathlib import Path

from paths import P

COLS = {"reward": "critic/rewards/mean", "cut": "response_length/clip_ratio", "length": "response_length/mean", "entropy": "actor/entropy", "grad": "actor/grad_norm", "sec": "timing_s/step"}
MARK = re.compile(r"^\[exp\] (\w+): |\bstep:(\d+) - (.*)|(OutOfMemoryError: CUDA|FATAL|Error executing job|DistBackendError|\brc=[1-9]\d*)", re.M)


def read(logs: Path) -> dict:
    """row -> {"steps": {step: metrics}, "error": last error after the last finished step, "time": last write}; logs in order of time, so a step trained again keeps the newest values."""
    runs = {}
    for f in sorted(logs.glob("*.log"), key=lambda x: x.stat().st_mtime):
        row = None
        for name, step, body, err in MARK.findall(f.read_text(errors="replace")):
            if name:
                row = runs.setdefault(name, {"steps": {}, "error": "", "time": 0}); row["error"] = ""
            elif row is not None:
                if step:
                    row["steps"][int(step)] = {c: float(m[1]) if (m := re.search(re.escape(k) + r":(?:np\.float64\()?(-?[\d.]+(?:e[+-]?\d+)?)", body)) else None for c, k in COLS.items()}; row["error"] = ""
                elif err:
                    row["error"] = err
            if row is not None:
                row["time"] = f.stat().st_mtime
    return runs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("row", nargs="?"); ap.add_argument("--last", type=int, default=10); a = ap.parse_args()
    for name, r in sorted(read(Path(P["logs"])).items()):
        if a.row in (None, name):
            for k in sorted(r["steps"])[-(a.last if a.row else 1):] or ["-"]:
                v = r["steps"].get(k, {})
                print(f"{name:<32}{k:>5}  " + "  ".join(f"{c} {'-' if x is None else format(x, '.0f' if c in ('length', 'sec') else '.3f')}" for c, x in v.items()))
            print(f"{'':<39}log written {(time.time() - r['time']) / 60:.0f} min ago{'   ERROR: ' + r['error'] if r['error'] else ''}")


if __name__ == "__main__":
    main()
