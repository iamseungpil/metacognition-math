# Related work for the blind (less-informed) self-teacher — 10-28 search

Rows marked * were read in full; the others were read from the arXiv abstract only.

## Claim status
- A, a teacher that knows less than the student, is **partly taken**.
  - SDPO 2601.20802 §4.6* removes the attempt from the teacher context; accuracy goes 44.5 → 48.3 and copying falls.
  - 2606.11173 §4.3* hides only the wrong step, because the full wrong attempt "anchors" the teacher.
  - BCT/ACT (2403.05518, 2510.27062) train the model on its own outputs made without a biasing context.
  - Still open: a teacher with no privileged information and strictly less context (problem + continuation), used in math RL against anchoring on the model's own first answer.
- B, a gate on hedge words, is **mostly taken in general**: Guide 2506.13923, AMPO 2510.02227, RG-OPD 2607.04037, EGRSD 2605.13255, RUSD 2610.19176*, SELFDOUBT 2604.06389.
  - Still open, but narrow: a per-row hedge gate on the first answer that needs no labels. Treat it as a design choice plus an ablation.
- C, correction after a first answer, is **taken**: SCoRe 2409.12917, SD-Zero 2604.12002 (its reviser sees the attempt).
  - Still open: correction trained by a teacher that does not see the first attempt.
- The decay schedule is **not new**: SDPG 2606.04036*, SAF-OPD 2607.29209.

## Risk
2610.18011 reports that on-policy distillation (OPD) on failed problems reinforces errors in the wrong prefix. Our teacher never sees that prefix, and we must show this with an ablation.

## Motivation
- 2603.24472: a privileged teacher suppresses epistemic verbalization, by up to 40%.
- 2607.05184: OPSD penalizes reconsideration tokens.

## Other privileged-teacher work
LEAF 2610.17734*, ICE 2608.02087, OP²SD 2608.09228, 2609.25623, OPST 2610.32770.
