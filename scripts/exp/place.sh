#!/usr/bin/env bash
# Put downloaded files where the launchers look for them. Models and data are links to the keep folder (read only, never purged);
# a resume state is COPIED, because training deletes older steps of its own run folder.
#   place.sh                         link all models and data
#   place.sh resume VERSION STEP     copy hf_ckpt/resume/VERSION/global_step_STEP into the run folder of that version
#   place.sh gpus N                  let version 2 continue on N GPUs (the launcher compares RUN_ENV.txt, which names the number of GPUs)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/paths.sh" >/dev/null
HF="$RLBT_KEEP/hf_ckpt"
V2=mc_SPONT_PFX_gold_s3_r20480_t0_tr0_bw2_rp0.25_ds0.5K100l1dc30mix_pc7168_tcblind_kl0_chi0.28_mb16_base_boxed_dapoHwmixd_r20480b32

link() { mkdir -p "$(dirname "$2")"; if [ ! -e "$2" ] || [ -L "$2" ]; then ln -sfn "$1" "$2"; fi; }

link_all() {
  local d f
  for d in "$RLBT_KEEP"/base_models/* "$HF"/start_models/*; do [ -d "$d" ] && link "$d" "$RLBT_MODELS/$(basename "$d")"; done
  for d in "$HF"/*_step*; do [ -d "$d" ] && link "$d" "$RLBT_MODELS/merged_$(basename "$d")_step${d##*_step}"; done
  for f in "$RLBT_KEEP"/data/*; do link "$f" "$RLBT_DATA/$(basename "$f")"; done
  link "$RLBT_KEEP/data/dapo_asis.parquet" "$RLBT_DATA/std3200/dapo_asis.parquet"
  link "$RLBT_KEEP/data/probe_commit_selection.json" "$RLBT_WORK/eval/probe_commit_selection.json"
}

resume() {
  local version=$1 step=$2 run
  case "$version" in
    RLRT|SDPO|OPSD|GRPO) run="$RLBT_CKPT_PUB/W200_$(echo "$version" | tr 'A-Z' 'a-z')_s3" ;;
    RLBT_v2_mix_decay30_to_grpo) run="$RLBT_CKPT/$V2" ;;
    *) echo "[place] no run folder known for $version" >&2; exit 2 ;;
  esac
  local src="$HF/resume/$version/global_step_$step" dst="$run/global_step_$step"
  [ -s "$src/data.pt" ] && ! ls "$src"/*/*.part >/dev/null 2>&1 || { echo "[place] $src is not downloaded completely" >&2; exit 3; }
  if [ -e "$run/latest_checkpointed_iteration.txt" ]; then echo "[place] $run already has a state: $(cat "$run/latest_checkpointed_iteration.txt")"; return; fi
  mkdir -p "$run"; rm -rf "$dst.tmp"; cp -r --no-preserve=mode "$src" "$dst.tmp"; mv "$dst.tmp" "$dst"
  if [ "$version" = RLBT_v2_mix_decay30_to_grpo ]; then   # the launcher compares RUN_ENV.txt; only the data folder differs on this server
    sed "s#DATA_TRAIN=/hdd_data/seungpil/scratch/data/#DATA_TRAIN=$RLBT_DATA/#" "$HF/resume/$version/lineage/RUN_ENV.txt" > "$run/RUN_ENV.txt"
    cp --no-preserve=mode "$HF/resume/$version/lineage/FIRST_REF_PFX.json" "$run/"
  fi
  echo "$step" > "$run/latest_checkpointed_iteration.txt"   # written last: marks a complete copy
  echo "[place] $dst ready"
}

gpus() { local f="$RLBT_CKPT/$V2/RUN_ENV.txt"; sed -i -E "s/ N_GPUS=[0-9]+//; s/\$/ N_GPUS=$1/" "$f"; tail -c 60 "$f"; }

case "${1:-all}" in all) link_all ;; resume) resume "$2" "$3" ;; gpus) gpus "$2" ;; *) sed -n '2,7p' "$0"; exit 2 ;; esac
