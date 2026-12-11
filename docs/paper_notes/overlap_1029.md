# Train/test overlap check (10-29)

Train: pub_train_hedgeprobs.parquet, 893 problems. Normalization: lowercase, remove whitespace/`$`/LaTeX spacing (`\,` `\;` `\!` `\left` `\right` `\displaystyle`), dfrac->frac. Flags: exact normalized text match; char 13-gram Jaccard >= 0.5 (any gold); Jaccard >= 0.5 AND same gold.

| test set | n test | exact | J>=0.5 | J>=0.5 & same gold | max J (any pair) |
|---|---|---|---|---|---|
| aime24 (hf:HuggingFaceH4/aime_2024:train) | 30 | 0 | 0 | 0 | 0.172 |
| aime25 (hf:math-ai/aime25:test) | 30 | 0 | 0 | 0 | 0.233 |
| hmmt25 (hf:MathArena/hmmt_feb_2025:train) | 30 | 0 | 0 | 0 | 0.090 |
| math500 (hf:HuggingFaceH4/MATH-500:test) | 500 | 0 | 0 | 0 | 0.222 |

## Flagged pairs

None: no exact match and no pair with Jaccard >= 0.5.
