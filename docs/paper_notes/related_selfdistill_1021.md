# Related work: self-distillation / guided RL for contaminated re-solve (10-21 survey)

Sonnet survey, closest items spot-checked by Opus on arXiv abstracts. Verify the rest before citing.

## Closest prior art (a reviewer will cite these against "teacher samples in GRPO")
- **Off-Context GRPO** (Agrawal et al., arXiv 2607.19313, 2026-07).
  - Privileged guidance, such as solution prefixes, sits in the training prompt.
  - An importance-corrected objective maps the guided rollouts back to the unguided policy.
  - Same mechanism as our splice. Their guidance is privileged (gold-derived). Ours is a less-informed self.
- **LUFFY** (2504.14945): off-policy traces mixed into GRPO with policy shaping.
- **Guide** (2506.13923): hints are added only when all rollouts fail, with a ratio corrected to the hint-free context.
- **PrefixRL** (2601.18795): self-sourced successful prefixes; on-policy tail; prefix masked.
- **Prefix-RFT** (2507.01679) and **BREAD** (2506.17211): an expert prefix, then the student completes.
- **AMPO** (2510.02227): a teacher replaces failed rollouts.
- **Context distillation** (Snell 2209.15189) and **STaR rationalization** (2203.14465): the "just context distillation" control.

## Warning that supports our angle
- **Rethinking On-Policy Self-Distillation for Thinking Models** (arXiv 2607.05184, 2026-07).
  - A privileged-context self-teacher penalizes sampled reconsideration tokens.
  - The resulting models produce fewer verification, backtracking and hedging markers.
  - Accuracy drops by up to 17% relative avg@16 on AIME24, AIME25 and HMMT25.
  - Our teacher knows less than the student and keeps re-checking alive (on-policy re-check opens 89–96%).

## Token-credit self-distillation (family of our current c_t)
- On-policy distillation (Thinking Machines blog, 2025-10)
- SDPO (2601.20802)
- OPSD (2601.18734, gold in teacher context)
- RLSD (2604.03128): verifier sign × teacher magnitude
- SDPG (2606.04036)
- RLCSD (2606.11709): correct-hint vs wrong-hint contrast

## Self-correction and anchoring
- SCoRe (2409.12917)
- Try Again / UFO (2507.14295)
- Self-Correction Bench (2507.02778): 64.5% blind spot; "Wait" reduces it
- Lost at the Beginning (2506.22058): the first step anchors the outcome
- Underthinking (2501.18585)
- SmartSwitch (2510.19767)
- Delethink / Markovian Thinker: a learned chunked context reset at test time
- SCOUT (2609.38360): a trained teacher continues from student prefixes

No training-time method targeting contamination of the student's own failed context by a less-informed frozen self was found. The search was not exhaustive.

## Design axes
| Axis | Options |
|---|---|
| Whose tokens are trained | student / teacher / mixed |
| Where the teacher starts | full response / prefix / the student's own prefix |
| Signal form | token credit / sequence advantage / SFT |
| Sign | signed / verifier-signed / positive-only |
| Off-policy handling | none / shaping / context-mismatch ratio / prefix masking |
| Gating | always / on failure |
| Teacher information | gold / sibling / less than the student |
