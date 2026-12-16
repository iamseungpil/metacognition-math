#!/usr/bin/env python3
"""허깅페이스에서 체크포인트를 받아 configs/paths.yaml 이 정한 자리에 둔다 (설명: docs/CHECKPOINTS.md).
  python3 scripts/exp/hf_fetch.py --list                 저장소에 있는 것(합친 모델 · resume/ · raw_fp32/ · start_models/)과 등록부
  python3 scripts/exp/hf_fetch.py v3_start [--dry]       등록부(paths.yaml 의 checkpoints) 이름으로 받기; --dry = 파일·용량만 보기
  python3 scripts/exp/hf_fetch.py --src resume/RLRT/global_step_190 --dst /어디/global_step_190     등록부에 없는 것 직접
  python3 scripts/exp/hf_fetch.py --data [--dry]         학습·평가 parquet (hf.data_repo 의 data/ -> paths.data)
끊겨도 다시 실행하면 이어 받는다. 받은 뒤 파일 크기를 저장소와 대조한다. 토큰이 필요하면 .env 의 HF_TOKEN (source scripts/exp/paths.sh 가 읽는다)."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CKPTS, HF, P  # noqa: E402


def files(api, repo, typ, src):
    out = [(f.path, f.size) for f in api.list_repo_tree(repo, path_in_repo=src, recursive=True, repo_type=typ) if hasattr(f, "size")]
    if not out:
        sys.exit(f"[hf_fetch] {repo} 에 {src}/ 가 없다 — `--list` 로 이름을 확인한다")
    return out


def fetch(api, repo, typ, src, dst, dry):
    from huggingface_hub import snapshot_download
    fs, dst = files(api, repo, typ, src), Path(dst)
    print(f"[hf_fetch] {repo}/{src} -> {dst}: {len(fs)} files, {sum(s for _, s in fs) / 1e9:.1f} GB")
    if dry:
        return [print(f"    {s / 1e9:8.2f} GB  {p}") for p, s in fs]
    done = [p for p, s in fs if (q := dst / os.path.relpath(p, src)).is_file() and q.stat().st_size == s]
    if len(done) < len(fs):
        free = shutil.disk_usage(dst.parent if dst.parent.exists() else P["root"]).free
        if free < sum(s for _, s in fs) * 1.05:
            sys.exit(f"[hf_fetch] 디스크 여유 {free / 1e9:.0f} GB — 모자란다")
        stage = dst.parent / ".hf_stage"                     # 같은 디스크의 임시 자리에 받고 옮긴다(받다 만 것이 완성본처럼 보이지 않게)
        snapshot_download(repo, repo_type=typ, allow_patterns=[f"{src}/*"], local_dir=stage, token=os.environ.get("HF_TOKEN") or None)
        dst.mkdir(parents=True, exist_ok=True)
        for p, _ in fs:
            q = dst / os.path.relpath(p, src); q.parent.mkdir(parents=True, exist_ok=True); os.replace(stage / p, q)   # noqa: E702
    bad = [p for p, s in fs if not (q := dst / os.path.relpath(p, src)).is_file() or q.stat().st_size != s]
    if bad:
        sys.exit(f"[hf_fetch] 크기가 다른 파일 {len(bad)}개: {bad[:5]} — 다시 실행한다")
    notes(src, dst)
    print(f"[hf_fetch] 완료, 크기 대조 통과: {dst}")


def notes(src, dst):
    if (dst / "config.json").is_file() and "pubfix" in src and json.loads((dst / "config.json").read_text()).get("rope_theta") != 5000000:
        sys.exit(f"[hf_fetch] {dst}/config.json 맨 위에 rope_theta 5000000 이 없다 — 공개 코드 학습의 시작 모델로 쓰면 안 된다")
    if dst.name.startswith("global_step_"):                  # 이어 학습: 트레이너가 읽는 «마지막 저장 스텝» 표시
        (dst.parent / "latest_checkpointed_iteration.txt").write_text(dst.name.rsplit("_", 1)[1])
        print(f"[hf_fetch] {dst.parent}/latest_checkpointed_iteration.txt = {dst.name.rsplit('_', 1)[1]} (RLBT 이어 학습은 RUN_ENV.txt 도 필요 — docs/CHECKPOINTS.md §4)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*"); ap.add_argument("--list", action="store_true"); ap.add_argument("--dry", action="store_true")   # noqa: E702
    ap.add_argument("--data", action="store_true"); ap.add_argument("--src"); ap.add_argument("--dst")   # noqa: E702
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api, repo = HfApi(token=os.environ.get("HF_TOKEN") or None), HF["ckpt_repo"]
    if a.list:
        top = [f.path for f in api.list_repo_tree(repo, repo_type="model") if not hasattr(f, "size")]
        print(f"[{repo}] 합친 모델(평가용):", *[t for t in top if "_step" in t], sep="\n    ")
        for d in ("start_models", "resume", "raw_fp32"):
            for v in api.list_repo_tree(repo, path_in_repo=d, repo_type="model"):
                print(f"  {v.path}: " + " ".join(x.path.rsplit("/", 1)[1] for x in api.list_repo_tree(repo, path_in_repo=v.path, repo_type="model") if not hasattr(x, "size")))
        print("[등록부 configs/paths.yaml]", *[f"{k}: {s} -> {d}" for k, (s, d) in CKPTS.items()], sep="\n    ")
        return
    jobs = [(repo, "model", *CKPTS[n]) if n in CKPTS else sys.exit(f"[hf_fetch] 등록부에 {n!r} 가 없다: {sorted(CKPTS)}") for n in a.names]
    if a.src:
        jobs.append((repo, "model", a.src.strip("/"), a.dst or sys.exit("[hf_fetch] --src 에는 --dst 가 필요하다")))
    if a.data:
        jobs.append((HF["data_repo"], "dataset", "data", P["data"]))
    if not jobs:
        sys.exit(__doc__)
    for j in jobs:
        fetch(api, *j, a.dry)


if __name__ == "__main__":
    main()
