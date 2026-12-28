# Do the previous group's tags help predict the next group?

**The final test did not meet the prespecified success rule.** On May 4–8, viewer history alone ranked first across 224,843 predictions for 974 viewers. Adding ordered transitions reduced equal-viewer NDCG@5 by 0.001063. Keeping real training order improved the mixture by 0.000678 over shuffling, far below the +0.010 minimum.

On [April selection dates](group-mixture.md), the same mixture had beaten history by 0.001362. That advantage reversed in May. The small advantage over shuffled order persisted. For this task, the evidence favors using viewer history alone. It does not rule out other ways of using sequence information.

[Protocol 3](group-tag-protocol.md) · [Frozen weights](results/mixture-weights.json) · [April development](group-mixture.md) · [Full aggregate results](results/group-final.json)

## What we predicted

KuaiRand-1K records many videos for the same viewer at the same millisecond. We treated those videos as one unordered set. Given the current set, we ranked five tags for the viewer's next recorded set within 30 minutes. We used only tab 1. No watch time, likes or other feedback entered the models.

B uses the viewer's groups strictly before the current timestamp. C2 gives that history 80% of the weight and a transition prediction from the current set 20%. If no transition row is available, C2 uses history alone. D2 shuffles the order of groups in training within each viewer and size category. It receives the same real source group as C2 at prediction time.

C2 − B measures the gain from adding transitions. C2 − D2 tests how much of the gain depends on the order of the training groups. The original C and D retain their earlier smoothing and remain descriptive comparisons.

## May 4–8, 2022

Each tagged video contributes equally within its group, and its weight is divided among its distinct tags. NDCG@5 rewards placing the most heavily weighted target tags near the top. We averaged scores within each viewer, then across viewers equally. These scores are ranking measures and cannot be read as percentages of videos predicted correctly.

| Ranker | Equal-viewer NDCG@5 |
|---|---:|
| A · Global popularity | 0.366426 |
| B · Viewer history | 0.545356 |
| C · Original ordered transitions | 0.495449 |
| D · Original shuffled transitions | 0.488793 |
| C2 · Ordered mixture | 0.544293 |
| D2 · Shuffled mixture | 0.543615 |

| Comparison | Role | Difference | Paired 95% interval |
|---|---|---:|---:|
| C2 − B | Primary | -0.001063 | [-0.001766, -0.000376] |
| C2 − D2 | Primary | +0.000678 | [+0.000479, +0.000878] |
| C − B | Descriptive | -0.049907 | [-0.052879, -0.046910] |
| C − D | Descriptive | +0.006656 | [+0.005971, +0.007375] |

**Decision rule.** Both primary estimates had to reach +0.010, with both 95% lower endpoints strictly positive and an informative shuffle. We used unrounded differences for the decision. The intervals use 10,000 paired viewer resamples with common draws (seed 42021) and linear percentile endpoints. Each interval applies to one comparison and holds the fitted models and shuffles fixed.

**Shuffle check.** Across 50 within-viewer permutations (seeds 31000–31049), 98.60% of the 1,160,810 participating tagged positions moved on average and 97.68% changed their tag vector. D and D2 used the same draws. We averaged their per-query scores over draws before averaging by viewer. Both C2 and each D2 draw fell back to history on 273 scorable queries.

## Who counted

| Stage | Refit, April 8–May 3 | Test, May 4–8 |
|---|---:|---:|
| Tab-1 events | 6,386,375 | 1,329,911 |
| Viewer timestamp groups | 1,190,794 | 247,945 |
| Consecutive pairs within 30 minutes | 1,079,112 | 225,188 |
| Pairs used for transitions or scoring | 1,077,266 | 224,843 |

We excluded 2,240 rows dated before April 8 across the two logs. We built links separately within each period. A fit link needs tags at both ends. In the test period, 345 targets lacked tags and were excluded for every method. There were 276 untagged sources among eligible pairs. All target tags belonged to the 57-tag fit vocabulary. Of 979 test viewers, 974 contributed at least one score and five had no scorable target.

## Scope and limitations

These are recorded exposures under the platform's existing recommendation policy. The outcome cannot establish viewer satisfaction or the causal effect of showing a video. A timestamp group may not correspond to a single request. The shuffle preserves viewer composition and group sizes but can change session composition.

The April results informed the final mixture design. The May period was reserved for one evaluation under this protocol. [Earlier project records](group-tag-protocol.md#1-prior-use-of-dates-and-the-reserved-final-test) limit claims of historical independence. The test window is now used. Any model changes would require an independent evaluation period for a new confirmatory claim.

## Reproducibility

After explicit approval we verified the [model freeze](https://github.com/Tejas-c-0/ReliMarkov/commit/826089259070a7b2949334ab78172b40eeeff98f) and committed the [evaluation reader and synthetic tests](https://github.com/Tejas-c-0/ReliMarkov/commit/79c532fa1b62f73a3729480ccc22e8454f5cd748) before scoring. The reader verifies hashes for the protocol, weights, five source files and three [public mirror inputs](reproduce.md#exact-inputs-for-the-public-results). [Official archive verification](timestamps.md) remains open.

We rebuilt counts from April 8 up to May 4 at midnight, UTC+8. We scored once through the end of May 8. Only viewer histories advanced during scoring. All 23 group tests passed before the run. All 65 repository tests passed on synthetic inputs.

For independent reproduction, use an LF checkout with Python 3.12.16. Place both pinned standard logs and the mapped tag CSV in `data/`. The command writes to a new directory and has no weight selection option.

```powershell
python -m pip install numpy==2.3.5 pandas==2.2.3
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -W error -m unittest discover -s tests -p "test_group*.py"
python -W error -m relimarkov.group_final --data data --out outputs/group-final
```

The [aggregate JSON](results/group-final.json) includes input and code hashes, event counts, all six means, paired intervals, per-seed control means and the final decision. No viewer IDs or individual predictions are published.
