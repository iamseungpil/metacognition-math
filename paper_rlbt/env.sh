#!/usr/bin/env bash
# paper_rlbt/env.sh: every path used by the paper code. SOURCE it (the shell scripts in this tree source it themselves).
# The values come from configs/paths.yaml (+ paths.local.yaml) through scripts/exp/paths.sh; only the names the paper code uses are added here.
RLBT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"                       # this folder (paper_rlbt)
. "$RLBT_DIR/../scripts/exp/paths.sh" >/dev/null
RLBT_HDD=$RLBT_ROOT; RLBT_SCRATCH=$RLBT_WORK; RLBT_SD=$RLBT_EXT_VERL
RLBT_ENV_VERL09=$RLBT_ENV_VERL; RLBT_ENV_SIMPLERL=$RLBT_ENV_CPU; RLBT_ENV_SDANALYSIS=$RLBT_ENV_PUB
: "${RLBT_UCHK:=$RLBT_ANALYSIS/u_checks_0925}"                                 # original working folder; some inputs (best_step_1105/*.json ...) were written there
: "${RLBT_PAPER_FIG:=$RLBT_REPO/paper/figures}"                                # figure code (separate git repo, synced to Overleaf)
: "${RLBT_FIGDATA:=$RLBT_PAPER_FIG/data_1105}"                                 # figure data JSONs
: "${RLBT_TEST_OUT:=$RLBT_TMP/paper_rlbt_test}"                                # tests write only here
# section folders (scripts call each other through these)
: "${RLBT_S3:=$RLBT_DIR/s3_method}"
: "${RLBT_SETUP_DATA:=$RLBT_DIR/s4_setup/data}"
: "${RLBT_SETUP_EVAL:=$RLBT_DIR/s4_setup/eval}"
: "${RLBT_BASELINES:=$RLBT_DIR/s4_1_main/baselines}"
: "${RLBT_PAIR_SFT:=$RLBT_DIR/s4_1_main/baselines/pair_sft}"
: "${RLBT_COMPUTE:=$RLBT_DIR/s4_1_main/compute}"
: "${RLBT_S42:=$RLBT_DIR/s4_2_analysis}"
: "${RLBT_S43:=$RLBT_DIR/s4_3_behavior}"
: "${RLBT_APPENDIX:=$RLBT_DIR/appendix}"
: "${RLBT_SIZES:=$RLBT_DIR/appendix/sizes}"
export RLBT_DIR RLBT_REPO RLBT_HDD RLBT_SCRATCH RLBT_DATA RLBT_EVAL RLBT_MODELS RLBT_CKPT RLBT_LOGS RLBT_HF_HOME RLBT_TMP RLBT_QUEUE RLBT_UCHK \
  RLBT_SD RLBT_ENV_VERL09 RLBT_ENV_SIMPLERL RLBT_ENV_SDANALYSIS RLBT_PAPER_FIG RLBT_FIGDATA RLBT_TEST_OUT \
  RLBT_S3 RLBT_SETUP_DATA RLBT_SETUP_EVAL RLBT_BASELINES RLBT_PAIR_SFT RLBT_COMPUTE RLBT_S42 RLBT_S43 RLBT_APPENDIX RLBT_SIZES
