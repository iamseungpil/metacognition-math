# [paper_rlbt] copy of /tmp/claude-1000/-home-ubuntu-seungpil-metacognition-math/b0994816-6b22-4091-9863-f9b0fe4225e3/scratchpad/esc.py (2026-11-09); only path lines differ (tests/check_copies.py).
import json,sys
for fn in sys.argv[1:]:
    R=[json.loads(l) for l in open(fn)]
    W=[r for r in R if not r['right']]; C=[r for r in R if r['right']]
    def cat(r):
        if r['trunc']: return 't'
        if r['fix']: return 'c'
        if r['follow']: return 'k'
        return 'o'
    pw=lambda k: round(100*sum(cat(r)==k for r in W)/len(W))
    pc=lambda k: round(100*sum(cat(r)==k for r in C)/len(C))
    ends=round(100*sum(r['fix'] and not r['trunc'] for r in R)/len(R))
    print(fn.split('/')[-1], len(W),len(C),'W keep/corr/oth/trunc',pw('k'),pw('c'),pw('o'),pw('t'),'| C keep/wrong/trunc',pc('c'),pc('o')+pc('k'),pc('t'),'| ends',ends)
