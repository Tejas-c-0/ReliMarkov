# Does tag order improve next-exposure ranking?

**The ordered ranker failed the predefined MRR test.** On 2,864 tagged validation targets, the previous item's tags helped relative to the history baseline on pooled MRR. Shuffling training order within each viewer retained most of that apparent gain. We cannot attribute the improvement to sequence order with this design.

[Protocol committed first](https://github.com/Tejas-c-0/ReliMarkov/blob/7f2e845c935c897297ab031327d128120680d401/docs/tag-ranking-protocol.md) · [Code and training-only weights locked before validation](https://github.com/Tejas-c-0/ReliMarkov/commit/d89a22c72d07dda90660cc0a46fca473ed466d2f) · [Inner scores](results/tag-selection.json) · [Validation results](results/tag-validation.json)

## What changed when we shuffled training order?

| Comparison | Pooled MRR difference [95% interval] | Equal-viewer MRR difference [95% interval] |
|---|---:|---:|
| Ordered minus viewer history | +0.01101 [+0.00009, +0.02458] | +0.00432 [−0.01117, +0.01965] |
| Ordered minus shuffled | +0.00212 [−0.00206, +0.00622] | +0.00005 [−0.00716, +0.00746] |

Only one of the four intervals lies entirely above zero. Giving viewers equal weight leaves ordered and shuffled MRR almost identical. After excluding the viewer with 633 queries, all four MRR intervals include zero. This result leaves room for small effects in either direction.

The secondary metrics tell a more specific story. C placed a true tag in the Top 5 more often than D and had lower log loss than D for both averages. Yet B had the best observed Hit@5 and lowest log loss of all four methods. Order can affect the probability distribution without reliably improving the first relevant rank over both controls. The secondary outcomes do not change the MRR decision.

## Design and interpretation

The target was the next recorded tab-1 exposure under the platform's standard feed. We ranked the 57 distinct tags observed across the training feed. The [coverage audit](sparsity.md) saw only 48 in ordered training pairs because tied exposures contribute to histories but cannot supply transitions.

- **A** uses global training popularity. **B** smooths a viewer's time-decayed tag history with A.
- **C** adds transitions from the previous item's tags to B. **D** uses the same method after shuffling intact tag bundles in each viewer's training sequence. Neither ranker uses watch state. D averages query metrics over 50 shuffles, leaving the actual evaluation sources and targets fixed.
- For multi-tag items, training mass is split evenly. MRR uses the reciprocal of the first true tag's rank across the full list. Hit@1 and Hit@5 count at least one true tag in the prefix. Log loss averages the negative natural log probability over the true tags. Lower log loss is better. The mapped tag ID 0 is treated as missing. A missing source uses B in C and D. A missing target is excluded from tag scores only.
- Each interval uses 10,000 paired resamples of whole viewers. Pooled scores give each scorable pair equal weight. Equal-viewer scores average each person's mean. The difference tables use raw units, so a hit difference of 0.01 means one percentage point. Differences use unrounded scores. Intervals condition on the training data and 50 fixed randomizations.

We selected weights on 4,250 scorable inner queries from 404 viewers. We fitted on April 8–23, used April 24 as a source buffer and scored April 25–28. The selected global pseudocount was 0.01, the history half-life was seven days, the viewer smoothing mass was 100 and the transition smoothing mass was 1,000. We froze these choices, refitted on April 8–28 and used April 29 as a buffer for April 30–May 3. All dates are in 2022, UTC+8. No May 4–8 outcomes entered the analysis. We made no changes to weights or scoring after validation.

## Full validation cohort

Of 2,907 pairs from 458 viewers, **2,864 pairs from 456 viewers** had target tags. We excluded 43 missing targets from all four tag scores. Two viewers had no scorable target. There were 48 missing sources among the original pairs. All observed target tags appeared in training.

### Pooled queries

| Ranker | MRR | Hit@1 | Hit@5 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| A · Global | 0.34084 | 19.83% | 49.13% | 3.17079 |
| B · Viewer | 0.43971 | 26.26% | 66.48% | 2.74120 |
| C · Ordered | 0.45072 | 28.04% | 65.96% | 2.76523 |
| D · Shuffled | 0.44860 | 28.25% | 65.15% | 2.78281 |

| Difference with 95% interval | C − B | C − D |
| --- | ---: | ---: |
| MRR | +0.01101 [+0.00009, +0.02458] | +0.00212 [−0.00206, +0.00622] |
| Hit@1 | +0.01781 [−0.00127, +0.04245] | −0.00216 [−0.00951, +0.00426] |
| Hit@5 | −0.00524 [−0.01900, +0.00523] | +0.00807 [+0.00347, +0.01479] |
| Log loss | +0.02403 [+0.00655, +0.04903] | −0.01758 [−0.02350, −0.01367] |

### Equal weight per viewer

| Ranker | MRR | Hit@1 | Hit@5 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| A · Global | 0.38436 | 24.55% | 52.17% | 3.14547 |
| B · Viewer | 0.49212 | 32.91% | 70.64% | 2.66950 |
| C · Ordered | 0.49643 | 33.88% | 69.44% | 2.69062 |
| D · Shuffled | 0.49638 | 34.24% | 68.75% | 2.71206 |

| Difference with 95% interval | C − B | C − D |
| --- | ---: | ---: |
| MRR | +0.00432 [−0.01117, +0.01965] | +0.00005 [−0.00716, +0.00746] |
| Hit@1 | +0.00973 [−0.01522, +0.03409] | −0.00357 [−0.01607, +0.00866] |
| Hit@5 | −0.01197 [−0.03094, +0.00657] | +0.00697 [+0.00143, +0.01301] |
| Log loss | +0.02112 [−0.00749, +0.04824] | −0.02144 [−0.02825, −0.01488] |

Across 50 shuffles, the sample standard deviation of D’s MRR was 0.001226 pooled and 0.001704 with equal viewer weights.

## Sensitivity to the most active viewer

We removed the person with 633 eligible queries from scoring only. That removed 623 scorable targets and 10 missing targets. Training, selected weights and predictions for everyone else stayed fixed.

Of 2,274 pairs from 457 viewers, **2,241 pairs from 455 viewers** had target tags. We excluded 33 missing targets from all four tag scores. Two viewers had no scorable target. There were 36 missing sources among the original pairs. All observed target tags appeared in training.

### Pooled queries

| Ranker | MRR | Hit@1 | Hit@5 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| A · Global | 0.36606 | 23.43% | 48.95% | 3.13843 |
| B · Viewer | 0.46256 | 28.38% | 69.57% | 2.67062 |
| C · Ordered | 0.47683 | 31.06% | 68.76% | 2.70454 |
| D · Shuffled | 0.47469 | 31.31% | 67.78% | 2.72370 |

| Difference with 95% interval | C − B | C − D |
| --- | ---: | ---: |
| MRR | +0.01427 [−0.00008, +0.02706] | +0.00215 [−0.00286, +0.00699] |
| Hit@1 | +0.02677 [+0.00388, +0.04652] | −0.00250 [−0.01104, +0.00534] |
| Hit@5 | −0.00803 [−0.02216, +0.00524] | +0.00983 [+0.00405, +0.01608] |
| Log loss | +0.03392 [+0.01470, +0.05290] | −0.01916 [−0.02489, −0.01422] |

### Equal weight per viewer

| Ranker | MRR | Hit@1 | Hit@5 | Log loss |
| --- | ---: | ---: | ---: | ---: |
| A · Global | 0.38465 | 24.59% | 52.17% | 3.14516 |
| B · Viewer | 0.49241 | 32.94% | 70.67% | 2.66878 |
| C · Ordered | 0.49674 | 33.92% | 69.47% | 2.68998 |
| D · Shuffled | 0.49669 | 34.27% | 68.78% | 2.71144 |

| Difference with 95% interval | C − B | C − D |
| --- | ---: | ---: |
| MRR | +0.00433 [−0.01082, +0.01977] | +0.00005 [−0.00724, +0.00761] |
| Hit@1 | +0.00978 [−0.01461, +0.03432] | −0.00357 [−0.01625, +0.00907] |
| Hit@5 | −0.01201 [−0.03143, +0.00695] | +0.00698 [+0.00130, +0.01314] |
| Log loss | +0.02119 [−0.00726, +0.04859] | −0.02146 [−0.02838, −0.01489] |

Across 50 shuffles, the sample standard deviation of D’s MRR was 0.001415 pooled and 0.001710 with equal viewer weights.

## Creator Top-20 comparison

Restoring the creator-to-creator row gained one hit and lost two. Restoring both creator-directed rows gave the same totals. The full model had **104 hits versus 105** with both rows removed. Without the most active viewer, the net difference was zero.

| Cohort | Removed | Pairs | Full hits | Ablated hits | Both hit | Gained | Lost | Neither hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | Creator → creator | 2,907 | 104 | 105 | 103 | 1 | 2 | 2,801 |
| All | Both rows | 2,907 | 104 | 105 | 103 | 1 | 2 | 2,801 |
| Without 633 | Creator → creator | 2,274 | 90 | 90 | 89 | 1 | 1 | 2,183 |
| Without 633 | Both rows | 2,274 | 90 | 90 | 89 | 1 | 1 | 2,183 |

A gain means only the full model hit. A loss means only the ablated model hit. The first comparison retains video → creator evidence. The second retains only the original weighted viewer profile and popularity prior. All 2,907 original pairs are eligible here, including those without target tags. The one gain is consistent with the [analytical bound](sparsity.md). This comparison holds the published creator settings fixed and uses a different prediction target from A–D.

## Where the candidate pairs went

| Window | Filter | Before | Removed | Added | Net removed | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | Tab 1 | 7,580,573 | 2,760,969 | 140,556 | 2,620,413 | 4,960,160 |
| Training | Tied timestamps | 4,960,160 | 4,933,842 | 0 | 4,933,842 | 26,318 |
| Training | 30-minute limit | 26,318 | 8,476 | 0 | 8,476 | 17,842 |
| Validation | Tab 1 | 1,742,447 | 619,769 | 38,709 | 581,060 | 1,161,387 |
| Validation | Tied timestamps | 1,161,387 | 1,156,652 | 0 | 1,156,652 | 4,735 |
| Validation | 30-minute limit | 4,735 | 1,828 | 0 | 1,828 | 2,907 |

Tab filtering changes adjacency. For example, removing an intervening event on another tab can turn two tab-1 events into neighbors. We count disappearing pairs and those new neighbors separately. Net removed equals removed minus added. Candidate slots at equal times are counted only for accounting. The tie filter rejects every pair touching a non-unique viewer timestamp. We then require a positive gap of at most 30 minutes. The resulting pairs reconcile with the original selector.

Most tab-1 candidate pairs touch a timestamp tie. Results describe a small, selected subset of the feed. This validation period had already informed the earlier coverage analysis. The shuffle preserves viewer-specific tag mixtures and can change sequence-boundary frequencies. The control tests order while the platform’s exposure policy remains in place. These data cannot establish user preference, causal effects or generalization to another period.

## Reproduce the study

Use the [three pinned CSV inputs](reproduce.md#exact-inputs-for-the-public-results) in the same data folder. The published run used Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3 with a single BLAS thread. Run from the repository root. Choose an empty output directory.

```bash
python -m unittest discover -s tests -v
python -m relimarkov.study select --data data --out outputs/ranking
python -m relimarkov.study validate --data data --out outputs/ranking
```

The first study command writes `tag-selection.json` using training dates alone. The second reads that file, verifies the selection and environment, then writes `tag-validation.json`. The two commands refuse to overwrite existing results. [Study runner](../relimarkov/study.py) · [Pair accounting](../relimarkov/study_data.py) · [Rankers and bootstrap](../relimarkov/tag_ranking.py) · [Tests](../tests/test_ranking.py)
