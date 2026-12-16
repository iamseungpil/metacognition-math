#!/bin/bash
# a176 (11-06): COPY of a171_pair.sh for THINKING mode: MN=q17k|q8k, MC_THINK=1, data a176_pair_data.py (POOL_MAXTOK = whole-solution cap, max_len = min(MAXP + cap + 512, 40960 = Qwen3 max positions)),
#   evals sel_ (a157, hdev+2026) then f_ (a176_eval.sh, contests + wide) at priority PRIO_F (default 101).
# a171 (11-05, amendment 111): COPY of a153_pair.sh; only change: MN=q17t44|q8t22 accepted (model by prefix).
# a153 (10-31): Pair-SFT on the 893 problems with the model's OWN attempts (a84 `pair` recipe = a134_pair_shared.sh / a141_pair_q17.sh): data (a141_pair_data.py over ALL usable candidate rows of the 893 problems
#   = analog of the 4B long9000 rows; pool = data/pm893/pm893<MN>_pool_*) -> a84_sft_train.py (lr 1e-5, bs 64, AdamW wd .01, warmup 3% cosine, clip 1.0, epochs 3.51 over unique pairs) -> evals as jobs (a117 + a120, priority 100).
# usage: MN=q17|q8 SEED=3 bash a153_pair.sh      (queue only; SMOKE=1: build data if missing, 2 updates at batch 4, no eval, output deleted)
set -euo pipefail
cd /home/ubuntu/seungpil/metacognition-math
MN=${MN:?MN}; SD=${SEED:?}; PF=pm893_$MN; TG=pm893${MN}; PRIO_F=${PRIO_F:-101}
export MC_THINK=1 PROMPT_VARIANT=plain HF_HOME=/hdd_data/seungpil/scratch/hf_home VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 MC_EAGER=0 TOKENIZERS_PARALLELISM=false TMPDIR=/hdd_data/seungpil/tmp
PY=/hdd_data/seungpil/envs/verl09/bin/python; D=/hdd_data/seungpil/scratch; A=$D/analysis/u_checks_0925; Q=/hdd_data/seungpil/envs/simplerl/bin/python
case "$MN" in q17k) M0=$D/models/Qwen3-1.7B; MAXP=24576; PCAP=24576 ;; q8k) M0=$D/models/Qwen3-8B; MAXP=32768; PCAP=32768 ;; *) exit 2 ;; esac
W=$D/checkpoints/${PF}_pairshr_s$SD; FINAL=$D/models/${PF}_pairshr_s$SD
mkdir -p $W /hdd_data/seungpil/tmp; df -h /hdd_data | tail -1
[ -s $W/data.jsonl ] || POOL_MAXTOK=$PCAP $PY $A/a176_pair_data.py --max_len $(( MAXP + PCAP + 512 < 40960 ? MAXP + PCAP + 512 : 40960 )) --tg pm893/$MN/$TG --model $M0 --route $D/data/pm893/$MN/${TG}_pairrows.parquet --uids_from $D/data/pm893/$MN/uids.parquet --seed $((SD * 100 + 1)) --out $W/data.jsonl
if [ "${SMOKE:-}" = 1 ]; then
  $PY $A/a84_sft_train.py --data $W/data.jsonl --model $M0 --out $D/models/${PF}_pairsmk --bs 4 --max_steps 2 --seed $SD
  [ -s $D/models/${PF}_pairsmk/TRAIN_DONE ] && rm -rf $D/models/${PF}_pairsmk && echo "[a153] pair smoke ok ($MN)"; exit 0
fi
$PY $A/a84_sft_train.py --data $W/data.jsonl --model $M0 --out $FINAL --bs 64 --lr 1e-5 --seed $SD
cp -f $FINAL/train_log.jsonl $W/train_log.jsonl
ST=$(python3 -c "import json;print(json.load(open('$FINAL/TRAIN_DONE'))['steps'])")
NAME=${PF}_pairshr_s${SD}_step$ST
ln -sfn $FINAL $D/models/merged_${NAME}_step$ST          # a117/a120 merged_model(): existing dir is reused, no FSDP merge
cd /home/ubuntu/seungpil/metacognition-math
$Q scripts/local/gpu_queue.py submit --name sel_$NAME --priority $PRIO_F --need-mb 70000 --cmd "MC_THINK=1 bash $A/a157_sel_eval.sh $NAME $FINAL"
$Q scripts/local/gpu_queue.py submit --name f_$NAME --priority $PRIO_F --need-mb 70000 --cmd "PROMPT_VARIANT=plain bash $A/a176_eval.sh $NAME $FINAL 1"
du -sh $W $FINAL
echo "[a153] $PF pair-shared s$SD trained -> eval job f_$NAME submitted (a117 + a120)"
