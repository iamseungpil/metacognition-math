r"""a234 (12-03): P2 data = a224_data.py (round-refresh rules, unchanged) with the hard-coded paths/limits taken from the environment.
  TG (default p893b0r), P (data dir, default data/p893b0r/), MAXP (prompt+prefix limit, default 8600; training MAX_PROMPT 9000),
  OUT (default data/mc_pfx_round2_b0r_s3.parquet). Only module globals of a224_data / a152_data are replaced; no rule is copied.
usage: a234_data.py setup | mid g | plan MODEL r | final MODEL"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import a224_data as B  # noqa: E402  (imports a152_data as B.A)

D = B.A.D
B.TG = os.environ.get("TG", "p893b0r")
B.A.P = os.environ.get("P", D + f"data/{B.TG}").rstrip("/") + "/"
B.MAXP = B.A.MAXP9 = int(os.environ.get("MAXP", "8600"))
B.OUT = os.environ.get("OUT", D + "data/mc_pfx_round2_b0r_s3.parquet")

if __name__ == "__main__":
    a = sys.argv[1:]
    print(f"[a234] TG={B.TG} P={B.A.P} MAXP={B.MAXP} OUT={B.OUT}", flush=True)
    if a[0] == "setup": B.setup()
    elif a[0] == "mid": B.A.mid(B.TG, int(a[1]))
    elif a[0] == "plan": print("NEW", B.A.plan(B.TG, a[1], int(a[2])))
    elif a[0] == "final": B.final(a[1])
    else: raise SystemExit(__doc__)
