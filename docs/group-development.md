# Predicting the next timestamp group's tags

> This page records protocol 2. See the [final model amendment and April comparison](group-mixture.md) for C2 and D2.

**April development only.** We fitted the rankers on April 8–16 and selected their settings on April 17–21, 2022 (UTC+8). The release ends on May 8, so the [amended protocol](https://github.com/Tejas-c-0/ReliMarkov/blob/e58d14e8e43bca972cdbdc4c48efbed68a337063/docs/group-tag-protocol.md) reserves May 4–8 for one final test. The second log stayed closed during development. See the later [May 4–8 evaluation](group-final.md).

Each query asks which tags appear in a viewer's next tab-1 group within 30 minutes. Tied videos form a set. At the source timestamp, B, C and D share a history of strictly earlier groups. C and D also receive the current set's tags. No feedback fields enter the predictions.

## What was frozen

| Setting | Selected value | Interpretation |
|---|---:|---|
| History half-life | 3 days | A group loses half its history weight every three days. |
| Viewer smoothing | 1 group | The global distribution adds one group of prior mass. |
| Transition smoothing | 10,000 pairs | A row with 10,000 pairs of mass gives equal weight to its successor distribution and the viewer baseline. |

We chose the best of 16 history settings, then the best of five transition settings with history fixed. Transition smoothing reached the top of the specified grid. We kept that value and used it for both C and D. The [weights and full selection grid](results/group-weights.json) were saved before computing D. The [development aggregates](results/group-development.json) identify that exact file by SHA-256.

## Selection-period diagnostics

History alone ranked highest on the same dates used to choose the weights. Ordered transitions improved on shuffled transitions by 0.00242 but trailed history by 0.01422. These estimates describe the selection period. We made no final decision.

| Ranker | Equal-viewer NDCG@5 |
|---|---:|
| A · Global popularity | 0.39296 |
| B · Viewer history | 0.56558 |
| C · History and ordered transitions | 0.55136 |
| D · History and shuffled transitions | 0.54894 |

| Paired comparison | Difference | 95% viewer bootstrap interval |
|---|---:|---:|
| C − B | −0.01422 | [−0.01601, −0.01243] |
| C − D | +0.00242 | [+0.00205, +0.00278] |

We averaged D's per-query scores across 50 shuffles (seeds 31000–31049). Of 391,253 participating tagged positions per draw, 96.92% moved and 96.03% changed tag vector on average. Both comparisons use the same 10,000 paired viewer resamples (seed 42021). The intervals hold the chosen settings and shuffles fixed. They do not account for selecting on these dates.

The fit block contained 401,276 groups and 57 known tags. Of 363,697 eligible fit links, 363,258 had tags on both sides. The selection block contained 210,802 groups. Of 190,011 eligible pairs, 157 lacked target tags, leaving **189,854 scored pairs from 917 viewers**. Another 28 viewers had no scorable target. There were 117 empty sources among eligible pairs and no unseen target tags.

## Reproduce development only

Place only `log_standard_4_08_to_4_21_1k.csv` and `item_features_mapped.csv` from the [pinned inputs](reproduce.md#exact-inputs-for-the-public-results) in `data/`. The reader verifies both hashes, uses the static video-to-tag mapping and rejects timestamps from April 22 onward. We used the public mirrors. [Official archive verification](timestamps.md) remains open.

From the repository root with Python 3.12.16, run the following in PowerShell with a fresh output directory.

```powershell
python -m pip install numpy==2.3.5 pandas==2.2.3
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -W error -m unittest discover -s tests -p "test_group_tags.py" -v
python -W error -m relimarkov.group_study --data data --out outputs/group-development
```

All 11 [synthetic tests](../tests/test_group_tags.py) passed before selection. They cover future-label and timestamp mutations, strict history cutoffs, input restrictions, tied and repeated videos, missing and unseen tags, the 30-minute boundary, shuffles, viewer weighting, paired intervals and the decision thresholds. Final dates were tested only with synthetic integers.

[Rankers](../relimarkov/group_tags.py) · [Development command](../relimarkov/group_study.py) · [Protocol 2 decision rule](https://github.com/Tejas-c-0/ReliMarkov/blob/65ef1583b117672b05c8e695ec55a14c53be7117/docs/group-tag-protocol.md#5-primary-metric-and-decision)
