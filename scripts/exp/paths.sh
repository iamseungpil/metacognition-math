# source scripts/exp/paths.sh — configs/paths.yaml(+paths.local.yaml)의 값을 RLBT_* 환경변수로 내보낸다.
# 런처(scripts/exp, scripts/launch 의 현행 파일)는 RLBT_* 가 있으면 그 값을, 없으면 원래 서버 값을 쓴다.
_P="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
eval "$(python3 "$_P/paths.py" --sh)" || { echo "[paths] configs/paths.yaml 을 읽지 못했다" >&2; return 1 2>/dev/null || exit 1; }
export ROOT="$RLBT_ROOT" WORK="$RLBT_WORK" HF_HOME="$RLBT_HF_HOME" TMPDIR="$RLBT_TMP"   # scripts/local·mc 가 읽는 옛 이름
for _e in "$RLBT_REPO/.env" "${RLBT_KEEP:-$RLBT_REPO}/../.env"; do [ -f "$_e" ] && { set -a; . "$_e"; set +a; break; }; done   # tokens: in the repo, or (Hangang) one level above the keep folder
echo "[paths] root=$RLBT_ROOT repo=$RLBT_REPO work=$RLBT_WORK"
