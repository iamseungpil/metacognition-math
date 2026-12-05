#!/bin/bash
# cleanup_1107.sh -- generated 2026-11-07 17:58:34 (Claude). NOT executed by Claude. Review, then run:  bash docs/cleanup_1107.sh
# Deletes only FSDP actor/optimizer checkpoint dirs under /hdd_data/seungpil/scratch/checkpoints. Merged HF weights in models/ and eval/ are NOT touched.
# Disk at generation: 88.0% used (8796G of 10000G). Expected after section A: 72.7% (frees ~1526G); after A+B: 72.7% (frees ~1526G).
#   after A+C: 68.1% (frees ~1983G);  after A+B+C: 68.1% (frees ~1983G).  Queue guard blocks above 85%.
# Sections: A = actor/optimizer dirs with merged weights kept locally | B = actor dirs whose merged copy was made and verified on HF | C = legacy: finished-run resume states + merged models already verified on HF.
# Sizes = apparent size of the dir; hard-linked files are freed only when every link is gone (the totals above count that).
# HF backup: private repo iamseungpil/rlbt-ckpt-archive, folder merged/<name> (bf16 merged weights, see MANIFEST.json there).
# Guard: each target is skipped if a running/pending queue job or a live process mentions it at the time you run this.
set -u
C=/hdd_data/seungpil/scratch/checkpoints; Q=/hdd_data/seungpil/queue
del() {  # $1=dir $2=key to look for in queue jobs / processes
  [ -e "$1" ] || { echo "gone   $1"; return 0; }
  if grep -qF -- "$2" $Q/running/*.json $Q/pending/*.json 2>/dev/null || pgrep -f -- "$2" >/dev/null; then echo "SKIP   $1 (referenced now)"; return 0; fi
  rm -rf -- "$1" && echo "rm     $1"
}
df -h /hdd_data | tail -1

# ==== A: closed, merged weights exist locally (or stale/superseded resume state) -> only FSDP shards / optimizer state are lost (75 dirs, apparent 1608G) ====
#   16G 11-04 | closed, merged exists (paper: merged stays local) | merged: models/merged_Ctrl0_s3_step20_step20
del "$C/keep_hedge/Ctrl0_s3_step20" "Ctrl0_s3_step20"
#   16G 11-05 | closed, merged exists (paper: merged stays local) | merged: models/merged_Ctrl0_s3_step40_step40
del "$C/keep_hedge/Ctrl0_s3_step40" "Ctrl0_s3_step40"
#   16G 11-05 | closed, merged exists (paper: merged stays local) | merged: models/merged_Ctrl0_s3_step60_step60
del "$C/keep_hedge/Ctrl0_s3_step60" "Ctrl0_s3_step60"
#   16G 10-27 | closed, merged exists | merged: models/merged_LC8_s3_step10_step10
del "$C/keep_hedge/LC8_s3_step10" "LC8_s3_step10"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LC8_s3_step20_step20
del "$C/keep_hedge/LC8_s3_step20" "LC8_s3_step20"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LC8_s3_step40_step40
del "$C/keep_hedge/LC8_s3_step40" "LC8_s3_step40"
#   16G 10-27 | closed, merged exists | merged: models/merged_LC8_s3_step60_step60
del "$C/keep_hedge/LC8_s3_step60" "LC8_s3_step60"
#   16G 10-27 | closed, merged exists | merged: models/merged_LC8_s5_step10_step10
del "$C/keep_hedge/LC8_s5_step10" "LC8_s5_step10"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LC8_s5_step20_step20
del "$C/keep_hedge/LC8_s5_step20" "LC8_s5_step20"
#   16G 10-27 | closed, merged exists | merged: models/merged_LC8_s5_step40_step40
del "$C/keep_hedge/LC8_s5_step40" "LC8_s5_step40"
#   16G 10-28 | closed, merged exists | merged: models/merged_LC8_s5_step60_step60
del "$C/keep_hedge/LC8_s5_step60" "LC8_s5_step60"
#   16G 10-27 | closed, merged exists | merged: models/merged_LTd8_s3_step10_step10
del "$C/keep_hedge/LTd8_s3_step10" "LTd8_s3_step10"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LTd8_s3_step20_step20
del "$C/keep_hedge/LTd8_s3_step20" "LTd8_s3_step20"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LTd8_s3_step40_step40
del "$C/keep_hedge/LTd8_s3_step40" "LTd8_s3_step40"
#   16G 10-28 | closed, merged exists | merged: models/merged_LTd8_s3_step60_step60
del "$C/keep_hedge/LTd8_s3_step60" "LTd8_s3_step60"
#   16G 10-27 | closed, merged exists | merged: models/merged_LTd8_s5_step10_step10
del "$C/keep_hedge/LTd8_s5_step10" "LTd8_s5_step10"
#   16G 10-27 | closed, merged exists [held job ref, uses merged] | merged: models/merged_LTd8_s5_step20_step20
del "$C/keep_hedge/LTd8_s5_step20" "LTd8_s5_step20"
#   16G 10-28 | closed, merged exists | merged: models/merged_LTd8_s5_step40_step40
del "$C/keep_hedge/LTd8_s5_step40" "LTd8_s5_step40"
#   16G 11-03 | closed, merged exists (paper: merged stays local) | merged: models/merged_TdecayB0_s3_step40_step40
del "$C/keep_hedge/TdecayB0_s3_step40" "TdecayB0_s3_step40"
#   16G 11-04 | closed, merged exists (paper: merged stays local) | merged: models/merged_TdecayB0_s3_step60_step60
del "$C/keep_hedge/TdecayB0_s3_step60" "TdecayB0_s3_step60"
#   16G 11-04 | closed, merged exists (paper: merged stays local) | merged: models/merged_TdecayB0_s3_step80_step80
del "$C/keep_hedge/TdecayB0_s3_step80" "TdecayB0_s3_step80"
#   16G 11-02 | closed, merged exists | merged: models/merged_TdecayBU_s3_step20_step20
del "$C/keep_hedge/TdecayBU_s3_step20" "TdecayBU_s3_step20"
#   16G 11-03 | closed, merged exists | merged: models/merged_TdecayBU_s3_step40_step40
del "$C/keep_hedge/TdecayBU_s3_step40" "TdecayBU_s3_step40"
#   16G 11-02 | closed, merged exists | merged: models/merged_TdecayB_s3_step100_step100
del "$C/keep_hedge/TdecayB_s3_step100" "TdecayB_s3_step100"
#   16G 10-28 | closed, merged exists [held job ref, uses merged] | merged: models/merged_TdecayB_s3_step20_step20
del "$C/keep_hedge/TdecayB_s3_step20" "TdecayB_s3_step20"
#   16G 10-31 | closed, merged exists (paper: merged stays local) [held job ref, uses merged] | merged: models/merged_TdecayB_s3_step40_step40
del "$C/keep_hedge/TdecayB_s3_step40" "TdecayB_s3_step40"
#   16G 11-01 | closed, merged exists | merged: models/merged_TdecayB_s3_step60_step60
del "$C/keep_hedge/TdecayB_s3_step60" "TdecayB_s3_step60"
#   16G 11-01 | closed, merged exists | merged: models/merged_TdecayB_s3_step80_step80
del "$C/keep_hedge/TdecayB_s3_step80" "TdecayB_s3_step80"
#   16G 11-02 | closed, merged exists | merged: models/merged_TdecayBmask60_s3_step80_step80
del "$C/keep_hedge/TdecayBmask60_s3_step80" "TdecayBmask60_s3_step80"
#   16G 11-01 | closed, merged exists | merged: models/merged_TdecayBnoD_s3_step20_step20
del "$C/keep_hedge/TdecayBnoD_s3_step20" "TdecayBnoD_s3_step20"
#   16G 11-02 | closed, merged exists | merged: models/merged_TdecayBnoD_s3_step40_step40
del "$C/keep_hedge/TdecayBnoD_s3_step40" "TdecayBnoD_s3_step40"
#   16G 11-05 | closed, merged exists | merged: models/merged_TdecayEB0_s3_step20_step20
del "$C/keep_hedge/TdecayEB0_s3_step20" "TdecayEB0_s3_step20"
#   16G 10-29 | closed, merged exists [held job ref, uses merged] | merged: models/merged_TdecayEB_s3_step20_step20
del "$C/keep_hedge/TdecayEB_s3_step20" "TdecayEB_s3_step20"
#   16G 10-29 | closed, merged exists | merged: models/merged_TdecayE_s3_step20_step20
del "$C/keep_hedge/TdecayE_s3_step20" "TdecayE_s3_step20"
#   16G 11-05 | closed, merged exists (paper: merged stays local) | merged: models/merged_TdecayS0_s3_step20_step20
del "$C/keep_hedge/TdecayS0_s3_step20" "TdecayS0_s3_step20"
#   16G 10-29 | closed, merged exists [held job ref, uses merged] | merged: models/merged_TdecayS_s3_step20_step20
del "$C/keep_hedge/TdecayS_s3_step20" "TdecayS_s3_step20"
#   16G 10-27 | closed, merged exists | merged: models/merged_TdecayX_s5_step20_step20
del "$C/keep_hedge/TdecayX_s5_step20" "TdecayX_s5_step20"
#   16G 10-26 | closed, merged exists [held job ref, uses merged] | merged: models/merged_Tdecay_s3_step20_step20
del "$C/keep_hedge/Tdecay_s3_step20" "Tdecay_s3_step20"
#   16G 10-31 | closed, merged exists [held job ref, uses merged] | merged: models/merged_hedgeCL_s3_step20_step20
del "$C/keep_hedge/hedgeCL_s3_step20" "hedgeCL_s3_step20"
#   16G 11-01 | closed, merged exists | merged: models/merged_hedgeCM_s3_step20_step20
del "$C/keep_hedge/hedgeCM_s3_step20" "hedgeCM_s3_step20"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeC_s3_step10_step10
del "$C/keep_hedge/hedgeC_s3_step10" "hedgeC_s3_step10"
#   16G 11-01 | closed, merged exists | merged: models/merged_hedgeC_s3_step100_step100
del "$C/keep_hedge/hedgeC_s3_step100" "hedgeC_s3_step100"
#   16G 10-26 | closed, merged exists [held job ref, uses merged] | merged: models/merged_hedgeC_s3_step20_step20
del "$C/keep_hedge/hedgeC_s3_step20" "hedgeC_s3_step20"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeC_s3_step30_step30
del "$C/keep_hedge/hedgeC_s3_step30" "hedgeC_s3_step30"
#   16G 11-01 | closed, merged exists [held job ref, uses merged] | merged: models/merged_hedgeC_s3_step40_step40
del "$C/keep_hedge/hedgeC_s3_step40" "hedgeC_s3_step40"
#   16G 11-01 | closed, merged exists | merged: models/merged_hedgeC_s3_step60_step60
del "$C/keep_hedge/hedgeC_s3_step60" "hedgeC_s3_step60"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeC_s5_step10_step10
del "$C/keep_hedge/hedgeC_s5_step10" "hedgeC_s5_step10"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeC_s5_step20_step20
del "$C/keep_hedge/hedgeC_s5_step20" "hedgeC_s5_step20"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeT_s3_step10_step10
del "$C/keep_hedge/hedgeT_s3_step10" "hedgeT_s3_step10"
#   16G 10-26 | closed, merged exists | merged: models/merged_hedgeT_s5_step10_step10 | HF: merged/merged_hedgeT_s5_step10_step10
del "$C/keep_hedge/hedgeT_s5_step10" "hedgeT_s5_step10"
#   46G 11-04 | closed lineage resume state (optimizer); model kept in keep_hedge/ or merged | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dapoHeb0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dapoHeb0_r7168b32"
#   46G 11-04 | closed lineage resume state (optimizer); model kept in keep_hedge/ or merged | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcsame_kl0_chi0.28_mb16_dapoHs0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcsame_kl0_chi0.28_mb16_dapoHs0_r7168b32"
#   46G 11-05 | stale step (latest=100); cleaner leftover | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32/global_step_90" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32"
#   46G 11-05 | closed lineage resume state (optimizer); model kept in keep_hedge/ or merged | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHeb0d_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHeb0d_r7168b32"
#   46G 11-04 | closed lineage resume state (optimizer); model kept in keep_hedge/ or merged | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcsame_kl0_chi0.28_mb16_dapoHs0d_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcsame_kl0_chi0.28_mb16_dapoHs0d_r7168b32"
#   46G 11-04 | closed lineage resume state (optimizer); model kept in keep_hedge/ or merged | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_dapoHc0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_dapoHc0_r7168b32"
#   46G 11-05 | stale step (latest=100); cleaner leftover | merged: -
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32/global_step_90" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32"
#   46G 11-01 | closed, merged exists (paper step: merged stays local) [optimizer state lost] | merged: models/merged_pub_grpo_s3_step100_step100
del "$C/pub/grpo_s3/global_step_100" "pub/grpo_s3/global_step_100"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_grpo_s3_step20_step20
del "$C/pub/grpo_s3/global_step_20" "pub/grpo_s3/global_step_20"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_grpo_s3_step40_step40
del "$C/pub/grpo_s3/global_step_40" "pub/grpo_s3/global_step_40"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_grpo_s3_step60_step60
del "$C/pub/grpo_s3/global_step_60" "pub/grpo_s3/global_step_60"
#   16G 10-29 | closed, merged exists | merged: models/merged_pub_rlrt_s3_step10_step10
del "$C/pub/rlrt_s3/global_step_10" "pub/rlrt_s3/global_step_10"
#   46G 11-02 | closed, merged exists [optimizer state lost] | merged: models/merged_pub_rlrt_s3_step100_step100
del "$C/pub/rlrt_s3/global_step_100" "pub/rlrt_s3/global_step_100"
#   16G 10-30 | closed, merged exists | merged: models/merged_pub_rlrt_s3_step20_step20
del "$C/pub/rlrt_s3/global_step_20" "pub/rlrt_s3/global_step_20"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_rlrt_s3_step40_step40
del "$C/pub/rlrt_s3/global_step_40" "pub/rlrt_s3/global_step_40"
#   16G 11-01 | closed, merged exists (paper step: merged stays local) | merged: models/merged_pub_rlrt_s3_step60_step60
del "$C/pub/rlrt_s3/global_step_60" "pub/rlrt_s3/global_step_60"
#   46G 11-01 | closed, merged exists (paper step: merged stays local) [optimizer state lost] | merged: models/merged_pub_rlsd_paper_s3_step100_step100
del "$C/pub/rlsd_paper_s3/global_step_100" "pub/rlsd_paper_s3/global_step_100"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_rlsd_paper_s3_step20_step20
del "$C/pub/rlsd_paper_s3/global_step_20" "pub/rlsd_paper_s3/global_step_20"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_rlsd_paper_s3_step40_step40
del "$C/pub/rlsd_paper_s3/global_step_40" "pub/rlsd_paper_s3/global_step_40"
#   16G 10-31 | closed, merged exists | merged: models/merged_pub_rlsd_paper_s3_step60_step60
del "$C/pub/rlsd_paper_s3/global_step_60" "pub/rlsd_paper_s3/global_step_60"
#   46G 10-29 | closed, merged exists [optimizer state lost] | merged: models/merged_pub_rlsd_s3_step20_step20
del "$C/pub/rlsd_s3/global_step_20" "pub/rlsd_s3/global_step_20"
#   61G 11-02 | closed, merged exists [optimizer state lost] | merged: models/merged_pub_sdpo_ema_s3_step100_step100
del "$C/pub/sdpo_ema_s3/global_step_100" "pub/sdpo_ema_s3/global_step_100"
#   16G 10-31 | closed, merged exists (paper step: merged stays local) | merged: models/merged_pub_sdpo_ema_s3_step20_step20
del "$C/pub/sdpo_ema_s3/global_step_20" "pub/sdpo_ema_s3/global_step_20"
#   16G 11-01 | closed, merged exists | merged: models/merged_pub_sdpo_ema_s3_step40_step40
del "$C/pub/sdpo_ema_s3/global_step_40" "pub/sdpo_ema_s3/global_step_40"
#   16G 11-01 | closed, merged exists | merged: models/merged_pub_sdpo_ema_s3_step60_step60
del "$C/pub/sdpo_ema_s3/global_step_60" "pub/sdpo_ema_s3/global_step_60"

# ==== B: closed, had no merged weights -> merged now (models/) and uploaded+verified on HF (0 dirs, apparent 0G) ====

# ==== B not yet verified on HF (21) -- NOT deleted; rerun generator after upload ====
# pending: keep_hedge/TdecayEB0_s3_step10 (16G)
# pending: keep_hedge/TdecayBU_s3_step10 (16G)
# pending: keep_hedge/TdecayEB_s3_step10 (16G)
# pending: keep_hedge/Ctrl0_s3_step10 (16G)
# pending: keep_hedge/TdecayBnoD_s3_step60 (16G)
# pending: keep_hedge/TdecayX_s5_step10 (16G)
# pending: keep_hedge/TdecayE_s3_step10 (16G)
# pending: keep_hedge/TdecayBnoD_s3_step10 (16G)
# pending: keep_hedge/TdecayX_s7_step10 (16G)
# pending: keep_hedge/TdecayB_s3_step10 (16G)
# pending: keep_hedge/TdecayS_s3_step10 (16G)
# pending: keep_hedge/TdecayBmask_s3_step10 (16G)
# pending: keep_hedge/TdecayBmask60_s3_step10 (16G)
# pending: keep_hedge/hedgeC_s5_step30 (16G)
# pending: keep_hedge/hedgeCM_s3_step40 (16G)
# pending: keep_hedge/TdecayBU_s3_step60 (16G)
# pending: mc_SPONT_PFX_gold_s3_r12288_t0_bw2_rp0.25_kl0_chi0.28_mb16_dapo_np_r12288b32/global_step_10 (46G)
# pending: pub/rlsd_s3/global_step_10 (16G)
# pending: pub/grpo_s3/global_step_10 (16G)
# pending: pub/rlsd_paper_s3/global_step_10 (16G)
# pending: pub/sdpo_ema_s3/global_step_10 (16G)

# ==== C1: resume states (global_step dir with optimizer) of FINISHED runs; model shards stay in keep_hedge/ (+ merged). (13 dirs, apparent 603G) ====
# Deleting these means the run can no longer be continued past its last step (would need retraining).
#   46G 11-07 | finished TdecayB0rv ablation (TRAIN_DONE steps=10); model shards of kept steps stay in keep_hedge/TdecayB0rv_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dirrev_dapoHb0rv_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32_tcblind_kl0_chi0.28_mb16_dirrev_dapoHb0rv_r7168b32"
#   46G 11-05 | final step100 resume state of paper run (model stays in keep_hedge + merged); loses optimizer -> cannot extend past 100 steps
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32/global_step_100" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dapoHb0d_r7168b32"
#   46G 11-07 | finished TdecayB0rv ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/TdecayB0rv_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dirrev_dapoHb0rvd_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0.5K32l0.25_tcblind_kl0_chi0.28_mb16_dirrev_dapoHb0rvd_r7168b32"
#   46G 11-07 | finished Ctrl0ent1 ablation (TRAIN_DONE steps=10); model shards of kept steps stay in keep_hedge/Ctrl0ent1_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.001_dapoHc0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.001_dapoHc0_r7168b32"
#   46G 11-07 | finished Ctrl0ent3 ablation (TRAIN_DONE steps=10); model shards of kept steps stay in keep_hedge/Ctrl0ent3_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.003_dapoHc0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.003_dapoHc0_r7168b32"
#   46G 11-07 | finished Ctrl0ent10 ablation (TRAIN_DONE steps=10); model shards of kept steps stay in keep_hedge/Ctrl0ent10_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.01_dapoHc0_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0_kl0_chi0.28_mb16_ent0.01_dapoHc0_r7168b32"
#   46G 11-06 | final step100 resume state of paper run (model stays in keep_hedge + merged); loses optimizer -> cannot extend past 100 steps
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32/global_step_100" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent1 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent1_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.001_dapoHc0d_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.001_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent1 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent1_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.001_dapoHc0d_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.001_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent3 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent3_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.003_dapoHc0d_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.003_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent3 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent3_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.003_dapoHc0d_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.003_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent10 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent10_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.01_dapoHc0d_r7168b32/global_step_10" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.01_dapoHc0d_r7168b32"
#   46G 11-07 | finished Ctrl0ent10 ablation (TRAIN_DONE steps=20); model shards of kept steps stay in keep_hedge/Ctrl0ent10_s3_step*; loses optimizer -> cannot extend this run
del "$C/mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.01_dapoHc0d_r7168b32/global_step_20" "mc_SPONT_PFX_gold_s3_r7168_t0_tr0_bw2_rp0.25_ds0K0l0.25_kl0_chi0.28_mb16_ent0.01_dapoHc0d_r7168b32"

# ==== C2: merged models in models/ of closed runs, not used by paper/figures or any queue job (incl. held), copy verified on HF (21 dirs, 158G) ====
# Note: eval/<run>_*/meta.json of these runs still names the local path; re-download from HF if an old analysis needs the model again.
MD=/hdd_data/seungpil/scratch/models
#    8G 10-26 | closed, not in paper/queue; verified copy on HF rlbt-ckpt-archive
del "$MD/merged_hedgeT_s5_step10_step10" "hedgeT_s5_step10"
#    8G 10-08 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s2_r12288_tm_bw2_rp0.25_hc2np_step20" "mc_SPONT_PFX_gold_s2_r12288_tm_bw2_rp0.25_hc2np"
#    8G 10-04 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s2_r8192_forkch_tm_bw2_rp0.25_ac4_hc2_step20" "mc_SPONT_PFX_gold_s2_r8192_forkch_tm_bw2_rp0.25_ac4_hc2"
#    8G 10-04 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_ds0.5_hc2_step20" "mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_ds0.5_hc2"
#    8G 10-06 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2_step20" "mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2"
#    8G 10-03 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_hc2_step20" "mc_SPONT_PFX_gold_s2_r8192_tm_bw2_rp0.25_hc2"
#    8G 10-10 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r12288_tm_bw2_rp0.25_ds0.5_kl0.05_hc2np_step20" "mc_SPONT_PFX_gold_s3_r12288_tm_bw2_rp0.25_ds0.5_kl0.05_hc2np"
#    8G 10-08 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r12288_tm_bw2_rp0.25_hc2np_step20" "mc_SPONT_PFX_gold_s3_r12288_tm_bw2_rp0.25_hc2np"
#    8G 10-17 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r6144_tm_bw2_rp0.25_kl0.05_chi0.28_mb16_dapo_r6144b32_step110" "mc_SPONT_PFX_gold_s3_r6144_tm_bw2_rp0.25_kl0.05_chi0.28_mb16_dapo_r6144b32"
#    8G 10-19 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_forkrlsd_tm_bw2_rp0.25_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_forkrlsd_tm_bw2_rp0.25_hc2"
#    8G 10-05 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.25_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.25_hc2"
#    8G 10-05 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2"
#    8G 10-05 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kp0.5_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kp0.5_hc2"
#    8G 10-06 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kp0.5d_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5_kp0.5d_hc2"
#    8G 10-06 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5x_kl0.05_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_ds0.5x_kl0.05_hc2"
#    8G 10-04 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_hc2_step20" "mc_SPONT_PFX_gold_s3_r8192_tm_bw2_rp0.25_hc2"
#    8G 10-10 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s5_r12288_tm_bw2_rp0.25_hc2np_step20" "mc_SPONT_PFX_gold_s5_r12288_tm_bw2_rp0.25_hc2np"
#    8G 10-12 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s5_r12288_tm_bw2_rp0.25_hc2np_step40" "mc_SPONT_PFX_gold_s5_r12288_tm_bw2_rp0.25_hc2np"
#    8G 10-09 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2_step20" "mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2"
#    8G 10-10 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2_step40" "mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_ds0.5_kl0.05_hc2"
#    8G 10-17 | closed, not in paper/queue; verified copy on HF metacot-cd9-models
del "$MD/merged_mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_hc2_step20" "mc_SPONT_PFX_gold_s5_r8192_tm_bw2_rp0.25_hc2"

df -h /hdd_data | tail -1
