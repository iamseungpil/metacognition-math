#!/usr/bin/env bash
# a117 (11-01): 얇은 래퍼 — a117c_full_eval.sh(엔진 1회 + generate 1회, 3 시험지 동시)를 부른다. 같은 CLI: NAME ACTOR_DIR.
# 옛 순차 판(시험지마다 엔진 적재)은 /hdd_data/seungpil/tmp/a117c_smoke/a117_full_eval.sh.orig 에 보관.
exec bash "$(dirname "$(readlink -f "$0")")/a117c_full_eval.sh" "$@"
