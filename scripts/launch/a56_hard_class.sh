#!/bin/bash
# 수정 44 «고칠 수 있는 경계» 교실 — 큐 잡 한 개 = 단계 한 개(묶음 h = 0..11). 앞 단계 완료 표지를 최대 WAIT_H(기본 2)시간
# 기다린다 — 앞 잡이 실패해도 GPU 를 반나절 붙잡지 않게.
#   pool h · prep h · screen h · gate · train u|ch|add  (env V · ADVCAP · DISTILL · DSHUF · BRAKE · KEEP · KL · GUARD · SEED · NOPFX · RLEN)  (수정 43 판: /hdd_data/seungpil/tmp/a56_hard_class.sh.pre44)
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
export PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0
PY=/hdd_data/seungpil/envs/verl09/bin/python
D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; BASE=$D/models/Qwen3-4B-Instruct-2507; NCH=12
V=${V:-hc2}                                                # 학습 데이터 판: hc2(수정 44/45) · hc(수정 43 데이터 그대로 — 45 가중만 바꾼 짝 비교)
OUT=$D/data/mc_pfx_commit_${V}_screen_plain_le6000.parquet
wait_for() { for _ in $(seq $((${WAIT_H:-2} * 30))); do local ok=1; for f in "$@"; do [ -s "$f" ] || ok=0; done
             [ $ok = 1 ] && return 0; sleep 120; done; echo "[a56] 기다림 초과: $*" >&2; return 1; }
case "$1" in
  pool)
    MC_EAGER=0 $PY -m mc.pool --dataset parquet:$D/data/hc2_src_$2.parquet --model_path $BASE --k 4 --max_tokens 8192 --seed 7 \
      --select all --out $D/data/hc2_pool_$2.parquet ;;
  prep)
    wait_for $D/data/hc2_pool_$2.summary.json             # texts.jsonl 다 쓴 뒤 마지막에 쓰인다(--select all 이면 prefixes.jsonl 은 빈 파일)
    $PY $A/a56_hard_class.py mid $2
    $PY -m mc.shift_check --boxes --only_selected --pool_texts $D/data/hc2_mid_$2.texts.jsonl --out_dir $D/eval/box_scores_hc2_$2
    $PY -m mc.pool --pfx_from $D/data/hc2_mid_$2.texts.jsonl --commit_scores $D/eval/box_scores_hc2_$2/box_scores.jsonl \
      --probe_selection $D/eval/probe_commit_selection.json --val $D/data/math_val_plain.parquet --model_path $BASE \
      --out $D/data/hc2_pfx_$2.parquet
    $PY -m mc.pool --pfx_screen $D/data/hc2_pfx_$2.parquet --out $D/eval/hc2_sel_$2.tmp.json
    mv $D/eval/hc2_sel_$2.tmp.json $D/eval/hc2_sel_$2.json ;;
  screen)
    wait_for $D/eval/hc2_sel_$2.json
    MC_EAGER=0 $PY -m mc.probe --model_path $BASE --selection $D/eval/hc2_sel_$2.json --k 8 --max_tokens 8192 --seed 11 \
      --out_dir $D/eval/hc2_screen_$2 ;;
  gate)                                                    # 데이터·관문(학습 팔과 분리 — 어느 팔을 보류해도 나머지가 기다릴 수 있게)
    [ -s $OUT ] || { WAIT_H=1 wait_for $(for h in $(seq 0 $((NCH - 1))); do echo $D/eval/hc2_screen_$h/summary.json; done) || true
                     $PY $A/a56_hard_class.py weights; } ;;  # 빠진 묶음은 weights 가 기록 · 관문 미달이면 종료 3(OUT 없음)
  train)                                                   # 팔: u(균등) · ch(수정 28 가중) · add(수정 65 더하기 대조)
    wait_for ${OUT%.parquet}.summary.json
    [ -s $OUT ] || { echo "[a56] 관문 미달 — $2 학습 안 함" >&2; exit 3; }
    if [ -n "${DISTILL:-}" ]; then                         # 수정 52 선행 관문(51 의 «망침|R ≤ .06» 대체 — 증류는 틀린 첫 답 행만 만진다)
      wait_for $D/eval/fresh_stage0/summary.json
      $PY -c "import json,sys; s=json.load(open('$D/eval/fresh_stage0/summary.json')); sys.exit(0 if s['gate']['fix_x2'] and s['fresh_trunc|W'] <= .10 else 3)" \
        || { echo "[a56] 수정 52 선행 관문 미달(새 눈 고침 < .274 또는 새 풀이 잘림|W > .10) — 증류 팔 안 함" >&2; exit 3; }
    fi
    if [ -n "$(ps -eo etimes,args | awk '$1 < 300 && /mc\/run.sh SPONT_PFX/')" ]; then sleep 300; fi   # 다른 학습이 막 시작했을 때만 시차
    [ -z "${HARD:-}${DROWS:-}${ALLOC:-}${ASHUF:-}${CONFIRM:-}" ] || { echo "[a56] HARD(46)·DROWS(59b)·ALLOC·ASHUF(62b)·CONFIRM(63c) 는 닫힌 축으로 삭제" >&2; exit 2; }
    DX=$([ "${DSHUF:-}" = 1 ] && echo x || true)   # 수정 55 증류 위약(자리 섞기)
    NP=$([ "${NOPFX:-}" = 1 ] && echo np || true); RL=${RLEN:-8192}   # 수정 64 보통 GRPO 대조군: 앞부분 없이 처음부터(a69 데이터) · 응답 길이
    TR=$([ -n "$NP" ] && echo $D/data/mc_nopfx_${V}.parquet || echo $OUT)
    SD=${SEED:-2}; FORK=${2#u}; T=${2}${ADVCAP:+ac$ADVCAP}${DISTILL:+ds$DISTILL${DX}}${BRAKE:+bk$BRAKE}${KEEP:+kp$KEEP}${KL:+kl$KL}$V$NP$([ "$RL" = 8192 ] || echo "r$RL")$([ "$SD" = 2 ] || echo "sd$SD")   # ADVCAP 48 · DISTILL 51/52 · KEEP·KL·GUARD 53 · SEED
    L=mc_SPONT_PFX_gold_s${SD}_r${RL}_${FORK:+fork${FORK}_}tm_bw2_rp0.25${ADVCAP:+_ac$ADVCAP}${DISTILL:+_ds$DISTILL${DX}}${BRAKE:+_bk$BRAKE}${KEEP:+_kp$KEEP}${KL:+_kl$KL}_$V$NP
    [ -e $D/checkpoints/$L/TRAIN_DONE ] || env -u PFX_FORK -u PFX_REP_HARD -u PFX_ADV_CAP -u PFX_DISTILL -u PFX_DISTILL_SHUF -u PFX_DISTILL_ROWS -u PFX_ALLOC -u PFX_ALLOC_SHUF -u PFX_CONFIRM -u PFX_BRAKE -u PFX_KEEP -u KL_COEF -u PFX_GUARD_ABS ${FORK:+PFX_FORK=$FORK} ${ADVCAP:+PFX_ADV_CAP=$ADVCAP} ${DISTILL:+PFX_DISTILL=$DISTILL} ${DX:+PFX_DISTILL_SHUF=1} ${BRAKE:+PFX_BRAKE=$BRAKE} ${KEEP:+PFX_KEEP=$KEEP} ${KL:+KL_COEF=$KL} ${GUARD:+PFX_GUARD_ABS=$GUARD} PFX_TRUNC=mask PFX_BREAK_W=2 PFX_REP=0.25 LR_SCHED=constant REF_OFFLOAD=1 ACTOR_OFFLOAD=1 \
      LABEL=gold PFX_WEIGHT_KEY=sample_weight LR=5e-6 TRAIN_BATCH=32 RESP_LEN=$RL MAX_PROMPT=6000 \
      DATA_VAL=$D/data/math_val_plain.parquet VERL_ENV=/hdd_data/seungpil/envs/verl09 EVAL_STEPS=0 SAVE_FREQ=10 TAG=$V$NP \
      DATA_TRAIN=$TR bash mc/run.sh SPONT_PFX $SD 20
    M=$($PY -m mc.probe --merge_only $D/checkpoints/$L/global_step_20/actor)   # EVAL_STEPS=0 이라 run.sh 는 병합하지 않는다
    $PY -m mc.probe --selection $D/eval/probe_commit_selection.json --ref $D/eval/probe4_commit_base_k16/summary.json --k 16 \
      --max_tokens 8192 --seed 11 --model_path $D/checkpoints/$L/global_step_20/actor --out_dir $D/eval/probe4_commit_${T}_s20_k16
    $PY $A/a56_hard_class.py loopcheck $L || [ -n "$NP" ] || { echo "[a56] 수정 47 중단 규칙 — hdev·L5 생략(probe 만)" >&2; exit 0; }
    $PY -m mc.eval --protocol single --model_path $M --dataset parquet:$D/data/math_eval_L5_800.parquet --k 8 --seed 11 \
      --out_dir $D/eval/${L}_step20_single
    $PY $A/a56_hard_class.py fbgate ${L}_step20_single || [ -n "$NP" ] || { echo "[a56] 수정 48 첫 박스 관문 미달 — hdev 생략" >&2; exit 0; }
    MC_EAGER=0 $PY -m mc.eval --protocol single --max_tokens 32768 --model_path $M --dataset parquet:$D/data/hdev_all.parquet \
      --k 8 --seed 11 --out_dir $D/eval/hdevall_${T}_s20_k8 ;;
  *) echo "usage: $0 pool h | prep h | screen h | gate | train u|ch|add" >&2; exit 2 ;;
esac
echo "[a56] $* done"
