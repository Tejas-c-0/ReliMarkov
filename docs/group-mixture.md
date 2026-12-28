# Do recent tags help predict what appears next?

KuaiRand often records several videos for one viewer at the same millisecond. We treat those videos as a set. The task is to rank five tags for the next recorded set within 30 minutes. The target describes what the platform showed. It cannot establish what a viewer enjoyed.

**April development only.** The [first comparison](group-development.md) motivated one [final amendment](https://github.com/Tejas-c-0/ReliMarkov/blob/2edba0c5ed81bf4278b508ce4328b7fc21a5a5e3/docs/group-tag-protocol.md) before testing any mixture. We reused April 17–21 to select the weight. The results below are exploratory. No further model changes are permitted. The second log stayed closed during development. The [one-time May 4–8 evaluation](group-final.md) followed approval.

## What changed

B summarizes a viewer's groups strictly before the current timestamp. C2 adds the tags available at that timestamp. We estimated how often each source tag led to each next tag across viewers on April 8–16. We normalized each supported row and averaged those predictions in proportion to the source tags' weights. We used history alone when no row was available.

We fixed the original history half-life at 3 days and smoothing at 1 group. Original C and D retain smoothing of 10,000 pairs. The only new choice was the share of the pooled prediction in C2. The [seven-weight search](results/mixture-weights.json) selected **λ = 0.20**, so C2 uses 80% history and 20% transitions when available. We saved the choice before scoring D2.

D2 uses the same 20% weight after shuffling whole training groups within each viewer and size category. It keeps the actual source at prediction time. Comparing C2 with B measures the extra value of transitions. Comparing C2 with D2 asks how much depends on the recorded order.

## April 17–21 results

All six rankers scored the same 189,854 pairs from 917 viewers. We excluded 157 untagged targets from 190,011 eligible pairs. All target tags were known. The [original report](group-development.md) gives the full group counts.

C2 ranked highest on these dates. The difference from history was +0.00136. The shuffled version also improved on history, leaving +0.00076 between ordered and shuffled transitions. Both primary estimates were smaller than the prespecified +0.010 threshold. All four earlier scores and the 50 original D seed means reproduced. In 113 scored cases C2 fell back to B because the source had no usable transition. D2 had 113 such cases per shuffle.

| Ranker | Equal-viewer NDCG@5 |
|---|---:|
| A · Global popularity | 0.392964 |
| B · Viewer history | 0.565580 |
| C · Original ordered transitions | 0.551363 |
| D · Original shuffled transitions | 0.548940 |
| C2 · Ordered mixture | 0.566942 |
| D2 · Shuffled mixture | 0.566187 |

| Comparison | Role | Gain | Paired 95% interval |
|---|---|---:|---:|
| C2 − B | Primary | +0.001362 | [+0.000645, +0.002144] |
| C2 − D2 | Primary | +0.000756 | [+0.000590, +0.000926] |
| C − B | Descriptive | −0.014217 | [−0.016010, −0.012428] |
| C − D | Descriptive | +0.002422 | [+0.002048, +0.002782] |

The [aggregate results](results/mixture-development.json) include per-seed means for both shuffled models. We averaged query scores over 50 shared permutations (seeds 31000–31049). We averaged scores within each viewer, then resampled viewers with replacement 10,000 times using seed 42021. Each draw kept the same viewers across methods. The intervals condition on the settings and shuffle draws. They do not account for reusing the selection period.

The [final rule](group-tag-protocol.md#5-primary-metric-and-decision) requires an estimated gain of at least +0.010 and a 95% lower endpoint above zero for each primary contrast, with an informative shuffle. The [final report](group-final.md) applies this rule to the reserved period.

## Reproducing the April freeze

Use the repository root with original LF line endings and Python 3.12.16. The reader accepts the [pinned public mirror inputs](reproduce.md#exact-inputs-for-the-public-results) for the first standard log and static tags only. Place `log_standard_4_08_to_4_21_1k.csv` and `item_features_mapped.csv` under `data/`. The [official archive check](timestamps.md) remains open.

From PowerShell, use a new output directory.

```powershell
python -m pip install numpy==2.3.5 pandas==2.2.3
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -W error -m unittest discover -s tests -p "test_group*.py" -v
python -W error -m relimarkov.group_mixture --data data --out outputs/mixture-development
```

All 19 synthetic tests passed before selection. The [original tests](../tests/test_group_tags.py) check group construction, leakage and scoring. The [eight new tests](../tests/test_group_mixture.py) cover mixture arithmetic, missing rows, zero weight, ties, shared shuffles, future data, decision thresholds and reproduction of the original scores. The [development command](../relimarkov/group_mixture.py) has no final-test mode.
