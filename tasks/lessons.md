# Lessons (read at session start; add one line after each user correction)

- Before scaling a method to a new model, probe the behaviour it needs (text after the first \boxed) and report mismatches at once (11-06).
- Killed queue jobs requeue: move the json out after kill (11-19).
- Never edit a running shell script; write a new file (a220b instead of editing a220) (10-xx).
- Check what the gain is made of before designing fixes: RLBT's test gain is mostly first-attempt accuracy, not fixing (11-21).
- Before naming a cause, search RESULTS_cd9.md for runs that already tested it and compare all runs' trajectories (online, B-U/U16/B0P20, Cont-GRPO, RLRT) (11-21).
- Before archiving files or killing waiters, check the ledger for prepared-not-started pipelines (a211/a212 were killed and archived by a reference scan, 11-21). Read todo + ledger before saying "not prepared".
- Never `pkill -f`/`pgrep -f` with a pattern that appears in my own command line — it kills my shell (exit 144). Find the pid with `grep "[x]pattern"` first (11-22).
- Brief numbers must be checked against code (coef 1.0 not 0.5; blind teacher sees the problem only; K=100 in main run) (11-21).
- The gain coming from first-answer accuracy is the intent and what the paper says; do not report it as a tension or caveat (11-23).
- Say "exists" only after opening the contents: a folder name or a symlink is not a checkpoint; the token may be in the parent .env (11-25).
- Before averaging "the same setting" runs, read each lineage name: group by train cap / K / schedule first (the 9 "old-setting" runs had 4 different caps) (11-25).
- One checkpoint moves ±1.5 pts on the 5 test sets: call a rise or a fall only when two or more points agree (11-25).
- Upload the best run's weights to HF before any cleanup, and write every deletion in the ledger (B0 step 20 was lost) (11-25).
- Asking for OK and then acting before the answer is a violation; a question from the user is not an approval (11-24).
- When the user gives a constraint ("only GPU 7 tonight"), do not add automation that stops running jobs on my own; ask or leave it (11-25).
- pgrep -f also matches when the pattern text appears anywhere else in the same command line (a file path in a later sed); list with ps|grep first, then kill by pid number (12-03).
- 12-03: Do not say an arm "cannot be the final method" because the teacher is off after step 20: the blind teacher was used for steps 1-20, so "RLBT 20 steps -> teacher off (B) / full-solution GRPO (C)" are valid methods (user correction).
- 12-03: Before submitting an arm, write "arm vs control = which single variable, which hypothesis". P1 vs B tested teacher on/off, not renewed vs stale; the reviewer caught it, P1c added.
- 12-03: Every analysis table must first reproduce a recorded number (full-budget column = ledger value) before it is shown. The first token-budget table read the wrong RLRT run.
- 12-03: Evals at a higher priority than training starve new arms (6 sets x each checkpoint). Screen sets (hdev, AIME24) first; other sets below training.
- 12-04 Dry runs by a subagent started real trainers outside the queue (env var placed before `cd`, not before the launcher); one landed on GPU 0. Rule: in agent briefs, dry runs must set CUDA_VISIBLE_DEVICES="" and put PRINT_CMD=1 directly on the launcher call; never run a launcher outside the queue.
- 12-05 Queued an arm (mask cut rows) that the ledger already had (11-07 TdecayB0mask) and re-derived a known finding (11-04/11-08: decline = length change). Rule: before proposing an arm, grep docs/RESULTS_cd9.md and docs/INTENT.md section 3 for the same knob; keep one table of tried axes.
- 12-05 Never mix 3-set and 5-set numbers in one sentence (.573 is 3-set; its 5-set is .563). State the set count with every score.
- 12-05 Do not quote a confounded run as a clean comparison (UC .481 changed mask + teacher + sampling; the sampling-only comparison is BU .533 vs .573, 3 sets).
- 12-05 The 893 problems and their per-problem draw share are fixed (11-11 decision; controls depend on them). Data changes must keep them; I proposed a wider pool and the user had to stop it.
- 12-06 Queue the paper's 4.2/4.3 analyses together with the method arms; do not wait to be asked. Same for a same-code baseline when the reference run is weeks old.
- 12-06 A new arm states which single condition it changes; if it changes several (rot893: C3+C4+C5) say so before submitting and keep a one-condition arm beside it.
- 12-06: 다른 env 가 만든 모델을 새 파이프라인의 시작점으로 쓸 때는 두 env 에서 `AutoConfig` 로 읽은 핵심 값(rope_theta 등)을 먼저 비교하고, 스텝 1의 보상·엔트로피를 기준 실행과 나란히 본다. (2단계 세 실행이 rope_theta 오독으로 무효. 스텝 1 기록에 처음부터 보였음.)
- 12-06: 실행 스크립트는 큐에 넣기 전에 CPU 로 끝까지 한 번 돌려 본다(병합 경로 오류로 바꿔 넣기 시험 한 건 실패).
- 교훈(12-06): 파일을 고칠 때 open(p,'w').write(f(open(p).read())) 금지 — 쓰기 열기가 먼저 실행되어 파일이 비워짐(커밋 안 된 en/intro.tex 편집을 잃었다가 대화 기록에서 복원). 먼저 읽어 변수에 두고 쓴다.
- 12-11: 학습이 끝나면 평가가 자동으로 이어지게 대기 작업을 제출할 때 함께 건다(함께 주기 시드 7 평가를 17시간 놓침). 평가 경로는 keep_hedge/NAME/actor. 바닥 여부는 예측하지 말고 학습 전 모델 한 건으로 먼저 잰다.
- 12-11: 근거로 숫자를 말하기 전에 그 실행의 마지막 판정 줄을 장부에서 확인한다(철회·무효 표시). 요약이나 기억에 있는 숫자를 그대로 쓰지 않는다 — 무효 실행(2단계 .562/.563/.550)을 두 번 근거로 댔다.
- 12-12: 공개 설정에 맞추는 실험에서는 데이터 · 묶음 · 학습률 · 프롬프트 · 평가를 공개 실행 줄과 한 줄씩 비교하고, 다른 점을 모두 사용자에게 말한다. 공개 데이터를 내 판단으로 걸러 쓰지 않는다(12,313 목록은 내 선택이었고 의도와 어긋났다; 프롬프트 차이는 한 번 빠뜨렸다).
- 12-12: 음성 입력으로 흐린 지시는 내가 읽은 뜻을 짧은 목록으로 먼저 적고 시작한다(«20스텝 뒤 GRPO 전환»으로 잘못 읽어 의도 문서를 두 번 고쳤다).
- 12-12: 새 모델 · 새 과제는 학습 전에 저장된 답으로 «방법이 쓰는 버릇»이 있는지 먼저 잰다(CPU 몇 분으로 8B 생각 끔 7% 대 주 모델 48% 를 확인했다).
- 12-12: 통과선의 숫자는 그 숫자가 나온 설정과 함께 적는다(«32묶음 중 8개»는 가중 데이터의 값이라 고르게 뽑는 설정에는 맞지 않았다 → 같은 확인 안의 기준 팔에 대한 비율로).

## 12-13
- 평가 대기열을 제출 순서로 두면, 늦게 시작한 팔의 앞 스텝이 다른 팔의 뒤 스텝에 밀린다. 팔을 여럿 돌릴 때는 처음부터 «낮은 스텝 먼저» 우선순위로 제출한다(a267).
- 소요 시간을 처음 몇 스텝으로 어림하지 않는다. 행동이 바뀌면(이어쓰기 길이 10배) 스텝 시간도 바뀐다. 범위로 말하고, 행동이 바뀐 뒤 다시 잰다.
- Ray 를 띄우는 점검을 백그라운드 셸에서 돌린 뒤에는 남은 프로세스를 확인한다. 한 달 동안 루트 /tmp 에 로그를 쓴 서버가 있었다. 세션 임시 폴더 크기를 가끔 본다.
- 대조군을 넣는 방법을 제안하기 전에 예전 버전이 어떻게 했는지(원장 · 보관 스크립트 · 로그)와 이미 있는 대조군 코드를 먼저 확인한다. 대조군에 새 손실 코드를 더하지 않는다(12-13 사용자: «예전 버전은 그렇게 했나? 대조군 코드들 있지 않아?»).
- 정확도는 항상 답 길이(시험 토큰)와 함께 보고한다. 앞섰다고 말하기 전에 같은 토큰 예산 정확도를 확인한다(12-13: RLBT 스텝 20 의 답이 대조군의 2배 길이였는데 첫 보고에 빠짐).

## 12-19 (한강)
- 실험을 내기 전에 INTENT 7-1 의 규칙 10개를 한 줄씩 채운 표를 먼저 보인다. 12-19 데이터 비교는 5개를 어겼다: 학습 행을 읽지 않음, 옛 기록을 찾지 않음, 옛 서버의 v1 숫자와 비교, 통과선 1.5(규칙은 시드 하나 +2.6), 원장에 적지 않음.
- 통과선을 새로 정하지 않는다. INTENT 0-6 과 7-1 에 적힌 선을 쓴다.
- 기준 숫자는 같은 서버 · 같은 코드의 재실행으로 평가한 것을 쓴다. 재실행 모델이 있으면 평가부터 낸다.
- 첫 풀이에 의존하는 실험은 데이터 결정 전에 내지 않는다(12-19: 이어쓰기 GRPO 200 을 너무 일찍 제출해 취소함).
- 결과와 결정은 INTENT · todo · 원장에 먼저 적고 다음 작업으로 간다. 문서의 한 절만 고치면 다른 절과 어긋난다(12-19: 맨 위 상태만 고쳐 0절 주장 · 0-3 조립법이 옛 내용으로 남음).
- 작업을 낸 직후 감시를 건다. 감시 조건은 한 번 울려 보고 확인한다(12-18: v3 실패를 8시간 놓침; 12-19: 종료 조건 문구가 틀려 울리지 않을 뻔함).
- 같은 꼴의 실패가 두 번 나면 공통 원인을 찾는다(12-18 ~ 19: 체크포인트 저장 중 노드 멈춤이 세 번. 한강에서는 `SAVE_FREQ=10` 과 Ray 시간 초과 900초).
- 필요 없는 도구 출력을 화면에 내지 않는다(목록 전체, 로그 grep). 개수나 끝 몇 줄만 본다.
- «기준을 넘었다»고 말하기 전에 구간이 0 을 포함하는지 본다. 포함하면 «경계선»이라고 적는다.
