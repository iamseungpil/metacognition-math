"""scripts/exp/ckpt_stage.sh: steps are saved in memory, copied in the background, and only whole steps count as saved."""
import subprocess
from pathlib import Path

SH = Path(__file__).resolve().parents[2] / "scripts/exp/ckpt_stage.sh"
HEAD = f"""set -euo pipefail
. {SH}
save() {{ mkdir -p "$S/global_step_$1/actor/huggingface"; for r in 0 1; do echo "w$1" > "$S/global_step_$1/actor/model_world_size_2_rank_$r.pt"; echo o > "$S/global_step_$1/actor/optim_world_size_2_rank_$r.pt"; done
  echo c > "$S/global_step_$1/actor/huggingface/config.json"; echo d > "$S/global_step_$1/data.pt"; echo "$1" > "$S/latest_checkpointed_iteration.txt"; }}
S=$(stage_dir "$F")
"""


def run(tmp_path, body, **env):
    final = tmp_path / "ckpt" / "run_s3"
    final.mkdir(parents=True, exist_ok=True)
    e = {"PATH": "/usr/bin:/bin", "F": str(final), "RLBT_STAGE": str(tmp_path / "shm"), "STAGE_POLL": "0.1", "STAGE_RETRY": "0.2", **env}
    r = subprocess.run(["bash", "-c", HEAD + body], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60)
    return final, r.returncode, r.stdout


def steps(d):
    return sorted(int(p.name.rsplit("_", 1)[1]) for p in d.glob("global_step_*"))


def test_copies_whole_steps_and_resumes(tmp_path):
    final, rc, out = run(tmp_path, 'stage_start "$F" "10 20"; save 10; sleep 1; save 20; stage_finish')
    assert rc == 0, out
    assert steps(final) == [10, 20] and (final / "latest_checkpointed_iteration.txt").read_text().strip() == "20"
    assert (final / "global_step_20/actor/huggingface/config.json").exists() and (final / "global_step_20/data.pt").exists()
    assert not (tmp_path / "shm/run_s3").exists() and not list(final.glob(".part*"))
    final, rc, out = run(tmp_path, 'stage_start "$F" ""; cat "$S/latest_checkpointed_iteration.txt" "$S/global_step_20/data.pt"; stage_finish')   # resume: the newest step is visible to the trainer
    assert rc == 0 and "resume from step 20" in out and steps(final) == [10, 20], out


def test_step_saved_right_before_the_end_is_copied(tmp_path):
    body = 'eval "$(declare -f stage_pending | sed "1s/stage_pending/list_steps/")"; stage_pending() { list_steps "$1"; sleep 0.4; }\n'   # the trainer saves and ends while the loop is between list and check
    final, rc, out = run(tmp_path, body + 'stage_start "$F" ""; sleep 0.2; save 20; stage_finish')
    assert rc == 0 and steps(final) == [20], out


def test_unfinished_steps_never_count(tmp_path):
    body = 'mkdir -p "$F/global_step_30/actor"; echo half > "$F/global_step_30/actor/old"; echo 20 > "$F/latest_checkpointed_iteration.txt"; mkdir "$F/global_step_20"\n'
    body += 'stage_start "$F" ""; save 30; mkdir -p "$S/global_step_40/actor"; echo half > "$S/global_step_40/actor/model"; stage_finish'
    final, rc, out = run(tmp_path, body)   # 30: rest of a dead save is replaced; 40: the trainer died while saving
    assert rc == 0, out
    assert steps(final) == [20, 30] and not (final / "global_step_30/actor/old").exists()
    assert (final / "latest_checkpointed_iteration.txt").read_text().strip() == "30"


def test_failed_copy_is_tried_again_and_training_goes_on(tmp_path):
    body = 'stage_start "$F" ""; chmod 500 "$F"; save 10; sleep 1; echo trainer-still-running; chmod 700 "$F"; stage_finish'
    final, rc, out = run(tmp_path, body)
    assert rc == 0 and "NOT copied" in out and "trainer-still-running" in out and steps(final) == [10], out


def test_backlog_drops_only_steps_no_table_needs(tmp_path):
    body = 'stage_copy() { [ -e "$F/go" ] || return 1; command cp -r "$1" "$2/" && echo "${1##*_}" > "$2/latest_checkpointed_iteration.txt"; }\n'
    body += 'stage_start "$F" "10 40"; for s in 10 20 30 40 50; do save $s; done; sleep 2; touch "$F/go"; stage_finish'
    final, rc, out = run(tmp_path, body)
    assert rc == 0, out
    assert steps(final) == [10, 40, 50], out
