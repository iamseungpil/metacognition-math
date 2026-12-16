#!/usr/bin/env bash
# env/build.sh rlbt|public — build one Python environment for the GH200 nodes (aarch64, CUDA 13 driver).
#   rlbt   = RLBT training and evaluation (verl 0.9.0, vLLM 0.20.2, torch 2.11)   -> paths.yaml env_verl
#   public = control methods and v3 stage 2 (public RLRT code, vLLM 0.15.1, torch 2.9.1) -> paths.yaml env_pub
# Versions are pinned in env/<name>.lock. Run inside a Slurm job. An environment with the .ok mark is kept as it is.
set -euo pipefail
NAME=${1:?rlbt or public}; HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$HERE")"
source "$REPO/scripts/exp/paths.sh"
export UV_CACHE_DIR="$RLBT_WORK/uv_cache" UV_PYTHON_INSTALL_DIR="$RLBT_ENVS/python" UV_LINK_MODE=copy UV_CONCURRENT_BUILDS=4 PYTHONNOUSERSITE=1
UV="$RLBT_ENVS/uvtool/bin/uv"
case "$NAME" in
  rlbt)   ENV="$RLBT_ENV_VERL"; PY=3.10; CUDA=cu130 ;;
  public) ENV="$RLBT_ENV_PUB";  PY=3.12; CUDA=cu128 ;;
  *) echo "unknown environment: $NAME" >&2; exit 2 ;;
esac
[ ! -e "$ENV/.ok" ] || { echo "[env] $ENV is ready"; exit 0; }
"$UV" venv -q --allow-existing --seed --python "$PY" "$ENV"
"$UV" pip install -q --python "$ENV/bin/python" --no-deps --index-strategy unsafe-best-match \
  --extra-index-url "https://download.pytorch.org/whl/$CUDA" -r "$HERE/$NAME.lock"
SITE="$("$ENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
if [ "$NAME" = rlbt ]; then
  VERL_ROOT="$SITE"
  grep -q MC_ZMQ_TAG "$SITE/verl/workers/rollout/vllm_rollout/utils.py" || patch -s -p1 -d "$SITE" < "$REPO/scripts/remote/env/verl09_local.patch"
else
  VERL_ROOT="$RLBT_EXT_VERL"
  "$UV" pip install -q --python "$ENV/bin/python" --no-deps -e "$VERL_ROOT"
fi
cp "$REPO/scripts/remote/env/verl_bert_padding_torch.py" "$VERL_ROOT/verl/utils/_bert_padding_torch.py"   # flash-attn has no aarch64 wheel
"$ENV/bin/python" "$REPO/scripts/patch_math_verify.py"
"$ENV/bin/python" - <<'PY'
import math_verify, ray, torch, transformers, verl, vllm
from verl.utils.attention_utils import index_first_axis  # noqa: F401
assert torch.cuda.is_available(), "no GPU visible"
x = torch.randn(512, 512, device="cuda"); assert torch.isfinite(x @ x).all()
print("[env] torch", torch.__version__, "| vllm", vllm.__version__, "| transformers", transformers.__version__, "| ray", ray.__version__, "|", torch.cuda.get_device_name(0))
PY
touch "$ENV/.ok"; echo "[env] ready: $ENV"
