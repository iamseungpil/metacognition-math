#!/usr/bin/env bash
# a253 (12-06): probe whether the q2c stage-2 verl rollout is broken by RoPE theta (pubtok config.json written by transformers 5 -> "rope_parameters";
# transformers 4.57.1 in the sdanalysis env then falls back to rope_theta=10000 instead of 5,000,000). Runs in the SAME env as the verl run.
# Order: (a) pubtok as-is, (a') pubtok with a fixed config (rope_theta top-level; weights symlinked), (b) base. Writes /hdd_data/seungpil/scratch/eval/diag_q2c/.
set -uo pipefail
O=/hdd_data/seungpil/scratch/eval/diag_q2c; M=/hdd_data/seungpil/scratch/models; E=/hdd_data/seungpil/envs/sdanalysis
export PATH="$E/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=1 PYTHONUNBUFFERED=1
export TMPDIR=/hdd_data/seungpil/tmp/a253 VLLM_CACHE_ROOT=/hdd_data/seungpil/cache/vllm TORCHINDUCTOR_CACHE_DIR=/hdd_data/seungpil/cache/torchinductor TRITON_CACHE_DIR=/hdd_data/seungpil/cache/triton
mkdir -p "$O" "$TMPDIR"; cd "$O"
P=/home/ubuntu/seungpil/metacognition-math/scripts/launch/a253_rope_probe.py
python -I "$P" a_pubtok_asis $M/merged_TdecayB0r_s3_step20_pubtok "$O" 2>&1 | grep -E "a253|Error|error" | tail -20
python -I "$P" a_pubtok_fixrope $O/fixcfg_s3 "$O" 2>&1 | grep -E "a253|Error|error" | tail -20
python -I "$P" b_base $M/Qwen3-4B-Instruct-2507 "$O" 2>&1 | grep -E "a253|Error|error" | tail -20
echo done > "$O/a253.done"
