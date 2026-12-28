# When should a short-video ranker trust transitions?

**ReliMarkov 3.0 · Final KuaiRec evaluation**  
[Protocol](adaptive-protocol.md) · [Calibration tables](results/adaptive-weights.json) · [Final aggregates](results/adaptive-final.json) · [Reproduction](adaptive-reproduce.md)

## Finding

A context-dependent blend of history and transitions scored **0.413141** on viewer-averaged NDCG@5. It improved on history by 0.008680, a tuned fixed blend by 0.002849 and shuffled transitions by 0.001716. All three intervals excluded zero. All three gains fell below the prespecified 0.010 minimum. **The study did not meet its success rule.**

The best observed score, 0.413589, came from a simpler adaptive variant that ignored recent prediction errors. It retained the change in topic distribution, the amount of history and transition support. The data support small gains from contextual weighting on this sample. They do not support the extra error signal as implemented.

## Question and prior work

A transition table summarizes which topics tend to follow a source topic. It can help when a session follows a theme, yet add noise when an individual has a stable viewing pattern. We asked whether a ranker could choose between these signals using information available at prediction time.

[Rendle, Freudenthaler and Schmidt-Thieme (WWW 2010)](https://doi.org/10.1145/1772690.1772773) combined personal preference and sequential structure with factorized personalized Markov chains. [Yu et al. (IJCAI 2019)](https://doi.org/10.24963/ijcai.2019/585) studied adaptive fusion of long- and short-term preferences. We evaluate a smaller, inspectable rule. We make no priority claim for adaptive mixing and did not benchmark those architectures.

In [ReliMarkov 2.1](group-final.md), a fixed 20% mixture trailed history by 0.001063 on KuaiRand. That observation motivated this experiment. We preserved [the original project](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/v2.1) and did not re-evaluate the May period. The new test uses a separate 2020 log from the same platform.

## Study design

We used the big interaction matrix of [KuaiRec, Gao et al. (CIKM 2022)](https://doi.org/10.1145/3511808.3557220) and its static category table. We selected viewer IDs divisible by five before modeling to limit memory. We grouped videos sharing the same viewer and millisecond. Each tagged video contributed equal mass divided across its distinct categories. A query predicts the tags in the immediately following group when the gap is at most 30 minutes. We never use the actual future gap for prediction.

| 2020, UTC+8 | Purpose | Groups | Usable pairs |
|---|---|---:|---:|
| July 5–August 1 | Initial counts | 564,420 | 508,031 |
| August 2–15 | Choose weights | 1,126,865 | 1,070,243 |
| July 5–August 15 | Refit once with frozen weights | 1,691,285 | 1,578,380 |
| August 16–September 5 | Final test | 584,873 | 518,700 |

The refit combines the two earlier periods and permits links across their old boundary. No link crosses into the test. The sample included 1,813,740 refit events and 650,066 test events. All eligible test pairs had usable tags within the 31-tag fit vocabulary. Of 1,394 test viewers, 1,393 had a scorable pair. No selected timestamp was invalid.

## Model

Let B summarize the viewer's strictly earlier groups with a three-day half-life and one group of popularity smoothing. Let T average the row-normalized successor distributions for supported current tags, in proportion to their source weights. Unsupported groups use B.

$$
P_t=(1-\lambda_t)B_t+\lambda_t T_t.
$$

Four indicators choose a row in a 16-row table. They ask whether T beat B on the last 20 resolved links, whether the recent and longer histories differ by at least 0.25 in total variation, whether decayed history mass reaches 20 and whether source-weighted outgoing support reaches 1,000. The recent history uses a 30-minute half-life. History and the error record advance after observations arrive. We never update learned weights or transition counts during testing.

The [calibration rule](adaptive-protocol.md#choosing-weights) maximizes viewer-weighted NDCG@5 over nine choices. Each context borrows ten viewer-equivalents from the global score curve to reduce noise. The global optimum was 0.20. Contexts chose 0.05, 0.10, 0.20 or 0.40. For an example with high support, substantial history and low drift, the weight changed from 0.05 to 0.40 when transitions had recently won. This shows how the model responds. It does not establish that this response helped.

## Results

We ranked all known tags. NDCG@5 rewards placing relevant tags near the top and divides the discounted relevance by the ideal ranking. A score of 0.413 does not mean 41.3% of videos were guessed correctly. We averaged first within each viewer, then equally across viewers.

| ID | Ranker | NDCG@5 |
|---|---|---:|
| N | Adaptive without recent errors | 0.413589 |
| G | Primary adaptive model | 0.413141 |
| X | KuaiRand transfer table | 0.411960 |
| S | Adaptive with shuffled training order | 0.411425 |
| C2 | Earlier 20% blend | 0.410292 |
| F | Calibrated constant blend | 0.410292 |
| H | Three-day history including source | 0.406819 |
| T | Pooled transitions | 0.406654 |
| B | Viewer history before the source | 0.404461 |
| A | Global popularity | 0.396015 |
| R | 30-minute history including source | 0.372768 |

F and C2 coincide because calibration selected 0.20. S uses the same adaptive table as G, recomputing support and earlier errors under each of ten shuffled training matrices. Training groups were shuffled within viewer and size category. Across 1,666,250 participating positions, 99.91% moved and 94.86% changed tag vector on average. We averaged per-query scores across permutations before aggregating.

| Difference | Role | Estimate | 95% viewer interval |
|---|---|---:|---:|
| G − B | Primary | +0.008680 | [+0.007949, +0.009411] |
| G − F | Primary | +0.002849 | [+0.002420, +0.003281] |
| G − S | Primary | +0.001716 | [+0.001385, +0.002069] |
| G − H | Descriptive | +0.006322 | [+0.005578, +0.007103] |
| G − R | Descriptive | +0.040373 | [+0.038019, +0.042661] |
| G − N | Descriptive | -0.000448 | [-0.000742, -0.000164] |
| G − X | Descriptive | +0.001181 | [+0.000841, +0.001489] |

The 95% percentile intervals use the same 10,000 paired viewer bootstrap samples for each contrast. They are per-comparison intervals conditional on this period, fitted models and permutations. The primary decision required every point estimate to reach +0.010, every lower bound to exceed zero and a shuffle that changed tag vectors. Even the upper endpoint for G − B fell below +0.010.

## What changed across contexts?

The four contexts with at least 20 units of history and 1,000 units of transition evidence contained **96.92%** of scored pairs. The following differences are exploratory averages over queries in each context. The primary analysis weights viewers equally.

| Recent drift | T recently beat B | Pairs | Transition weight | G − F |
|---|---|---:|---:|---:|
| Low | No | 82,912 | 5% | −0.002187 |
| Low | Yes | 68,796 | 40% | +0.002908 |
| High | No | 163,919 | 20% | 0.000000 |
| High | Yes | 187,116 | 40% | +0.003358 |

The low-drift group illustrates a risk. Reducing transition weight to 5% after recent losses coincided with worse rankings than the fixed 20% rule. This is a conditional association. The [full table](results/adaptive-final.json) includes all 16 contexts and viewer counts. The four least populated cells have only one to three queries each.

## What the result supports

- **Adaptivity.** G beat the tuned constant F by 0.002849. This is a small positive effect for the complete rule on these dates.
- **Recent reliability.** Removing the error indicator and recalibrating the remaining contexts improved the score by 0.000448. This diagnostic was specified in advance. We did not replace the primary model after scoring.
- **Transfer.** X used weights learned on the April portion of [KuaiRand, Gao et al. (CIKM 2022)](https://doi.org/10.1145/3511808.3557624) with KuaiRec histories and counts. It trailed G by 0.001181. Only the table transferred. The source log is from 2022, so this is a retrospective cross-dataset comparison.

## Limits

The target is the next recorded group under the platform's logging and recommendation policy. The big matrix excludes interactions assigned to the small matrix. This study cannot establish engagement, satisfaction or causal benefit. The deterministic ID sample may be unrepresentative, and the two datasets may share viewers. Their tag vocabularies and dates differ. Both come from Kuaishou. We cannot attribute different results across versions solely to the new model.

The [Parquet mirror](https://huggingface.co/datasets/valeriol29/KuaiRec/tree/dc658a7928af7eec258ab3ba12ee0280513db238) matched its published checksums. We could not independently compare it with the original Zenodo archive. The test is now spent. Any revised rule needs new data for confirmation.
