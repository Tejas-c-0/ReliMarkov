# ReliMarkov 3.0 | Can recent errors tell us when to trust transitions?

**Prospective protocol.** The 2.1 [May result](group-final.md) motivated this study. That holdout is spent. This protocol precedes any 3.0 model fitting or scoring. Only public descriptions, input availability, file structure and timestamp coverage may be checked before fitting. Commit the implementation, synthetic checks and calibration tables before scoring the new test.

**Question.** Does a context-dependent transition weight improve next-group tag rankings over history alone, a calibrated constant weight and shuffled order? The contribution under study is the measured behavior of a transparent rule. Dynamic preference fusion already exists.

## Population and time

Use the [KuaiRec](https://kuairec.com/) big matrix only, from the [pinned Parquet mirror](https://huggingface.co/datasets/valeriol29/KuaiRec/tree/dc658a7928af7eec258ab3ba12ee0280513db238). This is a different 2020 log from the same platform. No claim of disjoint people across releases. The big matrix omits interactions reserved for the small matrix, so predict the next **recorded** group. Keep every viewer whose numeric ID is divisible by five, a deterministic laptop-sized cohort. IDs need not be random. Never choose viewers by future activity or tags.

| Stage | Fit counts and vocabulary | Score |
|---|---|---|
| KuaiRec calibration | July 5–August 1, 2020 | August 2–15 |
| KuaiRec one-time test | Rebuild July 5–August 15 | August 16–September 5 |
| Secondary transfer policy only | KuaiRand-1K April 8–16, 2022 | Learn a separate policy April 17–21 |

Dates include both named days in UTC+8. Filter by recorded time. Exclude invalid or missing timestamps with counts. Use only numeric IDs, time and static categories. Preserve KuaiRec category zero by shifting all nonnegative IDs up one. Treat blanks and negative IDs as missing. Reject conflicting or absent metadata. No ordering within a timestamp. Use the unchanged [2.1 group definitions](group-tag-protocol.md#3-one-set-per-timestamp-one-unit-of-mass-per-group), including the 30-minute inclusive limit and weighting by distinct tagged video then by distinct tag. KuaiRec has no tab restriction. The auxiliary KuaiRand run uses its original tab-1 first-log reader, never the second log. Only the learned lookup transfers. There is no mapping of users or categories between releases.

Both endpoints must be in the same block. Carry viewer history across boundaries. Only earlier groups enter history. At time t observe the complete current source and forecast the immediate successor. Use elapsed time to that successor only to define eligibility. Keep untagged sources with history fallback, exclude untagged targets uniformly, never bridge them. Preserve unseen tags in ideal gain. Never use watch ratios, feedback, daily aggregates, model scores on future queries or test-set popularity.

## Frozen predictor family

Use the existing fit-only popularity A, history B (3-day half-life and one group of prior mass) and pooled transition T from [protocol 3](group-tag-protocol.md#4-six-rankers). For empty or unsupported sources T equals B. Keep counts and vocabulary fixed inside each scoring block. Use the observed group in subsequent history, even after a broken link.

For each query and weight w, predict

$$
P_w=(1-w)B+wT.
$$

Evaluate weights in order **0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1**. The adaptive policy G selects one using four binary indicators. Their sum with the multipliers shown indexes a 16-row table.

| Multiplier | Indicator at the source |
|---:|---|
| 1 | The sum of T minus B per-query NDCG@5 on this viewer's previous 20 eligible links in the scoring block is positive. Use all available prior links up to 20. Count missing targets as zero difference. |
| 2 | Total variation distance between the strictly prior 30-minute half-life history and B is at least 0.25. Use the same prior smoothing for both. |
| 4 | The 3-day decayed known history mass before adding the current group is at least 20. |
| 8 | The source-weighted mean outgoing transition count over supported tags is at least 1,000 pair units. Zero if unsupported. |

The first indicator measures recent relative ranking performance. Initialize it to zero per viewer at the block boundary to avoid scoring the counts on their own fit data. An earlier prediction can be assessed once its target is observed, including when that target is the present source. Never include the current prediction's outcome. Reset at viewer changes. No query uses the future gap, target or number of future links as a feature.

### Choosing weights

Let $d_i(w)$ be NDCG@5 and $a_i=1/n_u$ for viewer u's $n_u$ scorable calibration queries. Let $Q(w)$ be the overall equal-viewer mean. The constant F maximizes Q. In each context c maximize

$$
Q_c(w)=\frac{\sum_{i\in c}a_i d_i(w)+10Q(w)}{\sum_{i\in c}a_i+10}.
$$

Each viewer contributes one unit of calibration mass in total. Ten prior units pull small cells toward the overall curve. Empty cells inherit F. These are averages of ranking scores. They do not estimate a probability of correctness. Take the first exact maximum. Fix thresholds, windows and shrinkage now. No tuning on the test. Fit the same rule on the previously used April block for the separate transfer diagnostic X. Record both grids and cell masses.

## Controls and decision

Score A, B, T, fixed 0.20 (C2), F, G and the following on identical queries.

- **S** shuffles fit groups within viewer and size strata using the [unchanged whole-group procedure](group-tag-protocol.md#4-six-rankers), PCG64 seeds 31000–31009. Freeze the G table. Recompute support and earlier error features for each shuffled matrix. Average the ten per-query scores. Report fractions moved and changed. No changed vectors precludes success.
- **H** adds the source vector to B's history counts at unit weight before normalization. **R** uses the short history with the same update. These control for source access and recency.
- **N** removes the relative-error indicator, pooling the contexts that differ only in bit 1 during calibration. **X** applies the April policy to KuaiRec features and counts without recalibrating its table.

Primary metric is viewer-macro NDCG@5 over all fit tags, linear relevance, log-base-two discount, smaller numeric ID first on ties. Report counts and all means. Bootstrap the paired viewer differences with 10,000 identical draws per contrast, ascending viewer ID, PCG64 seed 42021, linear 2.5th and 97.5th percentiles. Hold tables and shuffle draws fixed. These are individual intervals.

**Success requires each of G − B, G − F and G − S to have an unrounded estimate ≥ +0.010 and a lower 95% endpoint > 0**, with an informative shuffle. Report G − H, G − R, G − N and G − X descriptively. Report context support, chosen weights and G − F by context as exploratory diagnostics. Report negative results. No follow-up selection using these dates.

Verify causal prefix invariance, exact time boundaries, category zero, ties, cold starts, missing data, hand-calculated shrinkage, shuffle and bootstrap arithmetic, input and code fingerprints and refusal to overwrite a run. Publish only code, tests and aggregates.
