#!/bin/bash
# a212 (11-11): 20k / class-weighted rerun for Qwen3-8B thinking (MN=q8k) = a211_q17_20k.sh with MN=q8k (2-GPU pairs, <= CAP8 pairs, disk < 82 %).
# BEFORE starting, by hand (not done here):
#   (1) the 8B first-attempt data does not exist (data/pm893/q8k missing). Its attempt jobs (a176_base_q8k, a176_gen_q8k_s0..15) are held in
#       queue/held_1107_q8k and a176_chain.sh MN=q8k (pid 2219732, alive) waits on them. flags/a176_q8k_go EXISTS, so if the held jobs are released
#       while that chain lives, it will go on to submit the OLD 7k-setting 8B runs. Stop that chain or remove flags/a176_q8k_go first, then release
#       the held gen jobs (or let this script's data block run after select.json exists).
#   (2) memory: 8B at 20,480 was never run. 4B at 20,480 needed MC_LEAN_LOGITS/MC_ENT_CHUNK (ours) and chunked entropy / no top-k (GRPO) to avoid an
#       11.6 GiB logits OOM; for 8B the logits per row are the same size but weights/optimizer are 2x - run a 2-step smoke per arm first, e.g.
#       SMOKE=1 for a176_pub_train.sh / a211_train20k.sh, with a170_memwatch.py on the pair; SDPO-EMA keeps an EMA teacher (+16 GB fp32 for 8B).
#   (3) CTX_POLICY: cutresp gives an 8B continuation cap of only 7,936 (prefix cap 32,768); cutprefix keeps 20,480 but drops rows with prefix > 20,224.
# usage: CTX_POLICY=cutprefix setsid nohup bash a212_q8_20k.sh >> /hdd_data/seungpil/scratch/logs/a212_q8k.log 2>&1 < /dev/null &   DRY=1 -> plan only
MN=q8k exec bash "$(dirname "$(readlink -f "$0")")/a211_q17_20k.sh" "$@"
