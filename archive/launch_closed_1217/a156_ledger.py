"""a156: wait for data/pm893/q8_t0.22/pm893_q8t22_report.json (written by a156_chain.sh final), then append ONE ledger line to docs/RESULTS_cd9.md (once; flag flags/a156_ledger)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a152_report as R
D = "/hdd_data/seungpil/scratch/"; p = D + "data/pm893/q8_t0.22/"; flag = D + "flags/a156_ledger"
while not os.path.exists(p + "pm893_q8t22_report.json"):
    time.sleep(300)
time.sleep(5)
if os.path.exists(flag):
    sys.exit(0)
r = json.load(open(p + "pm893_q8t22_report.json")); st = json.load(open(p + "struct.json")); s = json.load(open(p + "select.json"))
R.add(f"Qwen3-8B 데이터 다시 만듦(a156, 사전등록 수정 102: 약속 문턱 .5 → .22, 4B 통과 비율 .757 에 맞춤; 같은 893문제·롤아웃·박스 점수, 화면은 옛 8B 결과 244개 재사용 + 새 앞부분만): "
      f"옛 q8(문턱 .5) 245/1190행·162문제 → q8_t0.22 행 {r['rows']}/{r['target_rows']} (틀린 첫 답 {r['wrong_first']} / 맞은 첫 답 {r['right_first']}, 틀린 비율 {r['wrong_share']} 〈4B {r['target_wrong_share_4B']}〉), "
      f"문제 {r['problems_with_rows']}/{r['target_problems']}, 문제당 행 {r['rows_per_problem']} 〈목표 {r['target_rows_per_problem']}〉, 배정 모자람 {st['assign_shortfall_problems_by_k']} 〈행 {st['assigned_rows']}〉, 쓸 만한 앞부분 없는 문제 {st['problems_without_usable_candidate']}, "
      f"거르기 뒤 모자란 문제 {r['short_problems']} (행 {r['short_rows']}), 정보 있는 앞부분(0<p<1) 틀린 {r['informative_wrong']} / 맞은 {r['informative_right']}, Pair 후보 행 {r['pair_rows']} (틀린 {r['pair_rows_wrong']}), "
      f"열 4B와 같음={r['cols_equal_4B'] and not r['extra_keys_missing_vs_4B']}. 첫 답 유지율 8B .939(@.5) → .963(@.22) (4B@.5 .972). 파일 data/pm893/q8_t0.22/ (= q8t22). 1.7B 는 .5 로 1,113/1,190행 불변.")
open(flag, "w").write("1")
