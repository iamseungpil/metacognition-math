#!/usr/bin/env bash
# [paper_rlbt] copy of /hdd_data/seungpil/scratch/analysis/u_checks_0925/a117_full_eval.sh (2026-11-09); only path lines differ (tests/check_copies.py).
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../env.sh"   # [paper_rlbt] all paths (RLBT_*)
# a117 (11-01): 얇은 래퍼 — a117c_full_eval.sh(엔진 1회 + generate 1회, 3 시험지 동시)를 부른다. 같은 CLI: NAME ACTOR_DIR.
# 옛 순차 판(시험지마다 엔진 적재)은 /hdd_data/seungpil/tmp/a117c_smoke/a117_full_eval.sh.orig 에 보관.
exec bash "$(dirname "$(readlink -f "$0")")/a117c_full_eval.sh" "$@"
