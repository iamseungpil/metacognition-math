# [paper_rlbt] copy of /tmp/claude-1000/-home-ubuntu-seungpil-metacognition-math/b0994816-6b22-4091-9863-f9b0fe4225e3/scratchpad/pairc0.py (2026-11-09); only path lines differ (tests/check_copies.py).
import sys
src=open(sys.argv[0].replace('pairc0.py','pair2.py')).read().split("R='f_TdecayB0")[0]
exec(src)
R='f_TdecayB0_s3_step20'
for b in ['f_Ctrl0_s3_step20','f_hedgeC_s3_step20']:
    print(b,cmp([(R,b)]),flush=True)
