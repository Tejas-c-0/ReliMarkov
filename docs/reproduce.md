# Reproduce the KuaiRand-1K evaluation

For the six group-tag rankers on May 4–8, see the [final evaluation record](group-final.md#reproducibility). The date restrictions below describe the earlier studies.

For the four item-level tag rankers, creator ablations and filter counts, use the [ranking study commands](tag-ranking.md#reproduce-the-study).

The original 2.1 experiment uses two standard-policy logs and a video-to-creator lookup. It never reads a random-exposure log, a precomputed test split or a fitted model. Only one recommender is fitted. Keep all data outside version control and follow the dataset authors' terms.

See the [timestamp audit and local archive check](timestamps.md) for the current status of first-log verification.

## Original distribution

Use [the KuaiRand project](https://kuairand.com/) to obtain KuaiRand-1K. Extract it locally. Point the command at the directory containing the three files below.

- `log_standard_4_08_to_4_21_1k.csv`
- `log_standard_4_22_to_5_08_1k.csv`
- `video_features_basic_1k.csv`

```bash
python -m relimarkov --data "path/to/KuaiRand-1K/data"
```

## Exact inputs for the public results

Our run used these public mirrors. Creator identifiers in the mapped file may differ from the original numeric IDs. Only the equality of creator IDs is used. The ranking model ignores the table's duration and tag columns. The separate sparsity audit uses its tag column. The log files supply the original play time and duration in milliseconds.

| File | Bytes | SHA-256 |
|---|---:|---|
| [First log](https://huggingface.co/datasets/numberbeat6/kuairand/resolve/b86438794b71ac3ebb95d96e167f52d22edccda7/log_standard_4_08_to_4_21_1k.csv) | 373,670,312 | `355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810` |
| [Second log](https://huggingface.co/datasets/numberbeat6/kuairand/resolve/b86438794b71ac3ebb95d96e167f52d22edccda7/log_standard_4_22_to_5_08_1k.csv) | 492,303,531 | `548daf771e54e2b73086cc8e7c6f56787d44421f5026c2100421810e47ae9dd4` |
| [Creator map](https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k/resolve/69344b394642cb79afcaaa3b3bf8c6683a1e4dac/item_features_mapped.csv) | 152,633,094 | `ae0108559e182825643c04a9d46a31eb1fdeb609e47f5c464ee689b8d1ff107c` |

Place the three linked CSVs under `data/` with their original filenames. From the project root, run the following commands with Python 3.12.

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3
python -m relimarkov --data data --metadata data/item_features_mapped.csv
```

The two logs have 11,713,045 records in total. The creator map has 4,371,868 distinct videos and 1,407,475 creators. The first log has 2,119,510 distinct videos. For an identity check only, the earlier training catalogue rule (tab 1, click flag 1, upper time bound only) reproduced 948,911 videos and 388,734 creators with zero unmapped videos. These checks support compatibility. They do not independently verify every individual mapping.

## Run the sparsity audit

Use the same two standard logs and metadata CSV. The audit requires columns `video_id`, `author_id` and `tag` in the metadata. From the project root, run the following command for the pinned mirror inputs.

```bash
python -m relimarkov.sparsity --data data --metadata data/item_features_mapped.csv
```

For the original distribution, omit the metadata argument. Windows users can choose option 3 in `run_windows.cmd`. If both metadata files exist in the folder the launcher prefers the original. Use the explicit command above to reproduce the mapped run.

The command prints coverage and writes an aggregate `sparsity.json` in a new directory under `outputs/`. No model is fitted. Compare with the [published JSON](results/sparsity.json) and [audit interpretation](sparsity.md). The recorded run used Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3.

Tags are comma-separated IDs. Empty entries, -1, None, NaN and null are ignored. The default treats zero as missing only for a file called `item_features_mapped.csv`. Override this with `--exclude-zero-tag` or `--no-exclude-zero-tag`. When zero is excluded, the JSON also shows the same-state counts obtained by including it. ID conventions can differ across distributions.

## Time and inclusion rules

All dates use UTC+8 in 2022. The code reads timestamps first to limit the event fields parsed. The distributed CSV format has one record per physical line.

| Period | Dates | Use |
|---|---|---|
| Training | April 8–28 | Fit weights, counts, user histories and catalogue |
| Buffer | April 29 | A source may precede the first validation target |
| Validation | April 30–May 3 | Rank once per eligible transition and score |
| Held out | May 4–8 | No outcome loading, fitting, tuning or evaluation |

There are 2,240 rows before the training start across the original logs. The model excludes these. The default feed is tab 1. All records on this tab are retained, including those with a zero click flag. In the single-column interface the click flag is tied to duration. Filtering it can discard brief plays. State definitions and timestamp ties are covered in the [method](method.md).

Each validation query uses the preceding item's final watch state and creator. This assumes the viewer has left the source and this information is available before ranking. Some platform records may be logged in batches. The evaluation is an offline reconstruction. A production implementation would need to verify feature availability against serving timestamps.

## Reading the output

Each run creates a separate directory under `outputs/`. The summary shows raw counts. The JSON includes all denominators, calibration cell counts, settings and software versions. The generated ZIP contains only the summary and aggregate JSON. A separate local prediction example shows the first query's state, mixing coefficients and top five IDs for each task. It is left out of the archive.

Every eligible transition has a next-creator label and a next-video label. The primary outcome is creator Hit@20 over all eligible transitions. The secondary outcome is video Hit@20 using the same denominator. No competing model is run. The viewer profile is frozen at the training cutoff. Seven days is the decay half-life, and the smoothing vector gives video-context, creator-context, viewer and reliability strengths in that order.

In the aggregate JSON, `creator_validation` reports the first task and `validation` retains the video metrics under the earlier API name. `creator_breakdown` reports descriptive groups defined after ranking. The code distinguishes a creator present in a viewer's training history from a creator known only through other viewers. The `weight` in each calibration cell is a pooled reference ratio. Final event weights use individual shrinkage and time decay as specified in the method. No personal weight tables are published.

A miss contributes zero, including when the label lies outside the training catalogue. Hit@20 counts labels in the first 20. MRR@20 uses reciprocal rank and NDCG@20 uses the reciprocal of the base-two logarithm of rank plus one, both truncated at 20. The 95% percentile interval resamples users with replacement 1,000 times using seed 42 and divides each replicate's total hits by its total queries. Intervals with very few hits can understate uncertainty. Target watch-state groups are descriptive and are formed after prediction.

## Creator-return check

After all ranking decisions, the evaluator looks at validation exposures with a complete 24-hour follow-up. Each exposure receives a binary outcome according to whether that user encountered the same creator at a strictly later time within 24 hours. Equal timestamps do not count as returns. For each watch state the evaluator compares the observed rate with the mean of the corresponding pooled training cell estimates. This secondary check is independent of personal shrinkage and time decay. This is a separate diagnostic. It does not score whether the exact next video was recommended. Repeat exposure depends on what the platform served.

The event-weighted complete-minus-short difference uses 1,000 common draws of users with replacement, seed 42. Each draw includes all events belonging to its sampled users. A separate equal-user estimate computes the difference within each user who experienced both states, then averages. These are descriptive analyses. Re-running the study should reproduce aggregate counts and rates under the recorded environment. Wall time varies.

## Further reading

- [Gao et al., KuaiRand, CIKM 2022](https://doi.org/10.1145/3511808.3557624) describes the dataset and its collection policies.
- [Deconfounding Duration Bias in Watch-time Prediction for Video Recommendation](https://arxiv.org/abs/2206.06003) discusses why watch time can reflect video length. Our duration buckets are heuristic controls and do not establish causal identification.
- [A Critical Study on Data Leakage in Recommender System Offline Evaluation](https://arxiv.org/abs/2010.11060) motivates keeping all training events before the evaluation period.
