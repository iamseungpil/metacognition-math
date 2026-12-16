"""경로 한곳 관리: configs/paths.yaml (+ configs/paths.local.yaml, 환경변수 RLBT_<KEY>) 를 읽어 풀어 준다.
  python3 scripts/exp/paths.py            풀린 값 전체
  python3 scripts/exp/paths.py get KEY    값 하나 (paths·hf 의 키)
  python3 scripts/exp/paths.py --sh       export RLBT_<KEY>=... (scripts/exp/paths.sh 가 eval 한다)
  from scripts.exp.paths import P, HF, CKPTS
표준 라이브러리만 쓴다(PyYAML 불필요): 두 단계 「구역: / 키: 값」 형식만 읽는다."""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "configs"


def _read(p: Path) -> dict:
    out, sec = {}, None
    for ln in p.read_text(encoding="utf8").splitlines() if p.exists() else []:
        ln = re.sub(r"\s+#.*$", "", ln).rstrip()
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        k, _, v = ln.strip().partition(":")
        if not ln.startswith(" ") and not v.strip():
            sec = k
        else:   # 구역 없이 적은 줄(local 파일의 `root: ...`)은 paths 로 본다
            out.setdefault(sec if ln.startswith(" ") and sec else "paths", {})[k.strip()] = v.strip().strip("'\"")
    return out


def load():   # -> (paths, hf, checkpoints); must run on the Python 3.6 of the Hangang nodes
    base, loc = _read(HERE / "paths.yaml"), _read(HERE / "paths.local.yaml")
    cfg = {s: {**base.get(s, {}), **loc.get(s, {})} for s in ("paths", "hf", "checkpoints")}
    for s in ("paths", "hf"):
        for k in cfg[s]:
            cfg[s][k] = os.environ.get("RLBT_" + k.upper(), cfg[s][k])
    raw = cfg["paths"]

    def sub(v, seen=()):
        def value(m):
            k = m.group(1)
            if k in seen:
                raise ValueError("[paths] ${%s} refers to itself" % k)
            return sub(raw[k], seen + (k,))   # unknown key -> KeyError (= typo)
        return re.sub(r"\$\{(\w+)\}", value, v)
    P = {k: sub(v) for k, v in raw.items()}
    ck = {}
    for k, v in cfg["checkpoints"].items():
        src, _, dst = (x.strip() for x in v.partition("->"))
        if not dst:
            raise ValueError(f"[paths] checkpoints.{k}: '저장소 경로 -> 받을 자리' 형식이 아니다: {v!r}")
        ck[k] = (src, sub(dst))
    return P, cfg["hf"], ck


P, HF, CKPTS = load()
OVERRIDDEN = (HERE / "paths.local.yaml").exists() or any(k.startswith("RLBT_") and k[5:].lower() in {**P, **HF} for k in os.environ)   # False = 원래 서버 값 그대로

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["get"]:
        print({**HF, **P}[a[1]])
    elif a[:1] == ["--sh"]:
        print("\n".join(f"export RLBT_{k.upper()}='{v}'" for k, v in {**P, **HF}.items()))
    else:
        for name, d in (("paths", P), ("hf", HF), ("checkpoints", {k: f"{s} -> {d}" for k, (s, d) in CKPTS.items()})):
            print(f"[{name}]"); [print(f"  {k:10s} {v}") for k, v in d.items()]
