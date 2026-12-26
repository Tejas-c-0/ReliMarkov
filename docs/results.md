# Can viewing behaviour predict the next video?

**Exploratory evaluation of ReliMarkov 2.0 on KuaiRand-1K**

The logged watch state was associated with later exposure to the same creator. Predicting the exact next video remained difficult. Across 2,907 eligible validation queries from 458 users, the model returned the actual next video twice in its first 100 recommendations and never in its first 20.

[Model and derivation](method.md) · [Experiment protocol and input checksums](reproduce.md) · [Aggregate data](results/kuairand.json)

## 1. Did the watch patterns carry information?

The reliability calculation estimates how frequently a user encounters a creator again at a **strictly later timestamp within 24 hours**. A replay of the same video can count. Several videos recorded at the same instant cannot establish a return. The model uses the resulting rates to weight historical evidence.

The following check covers 866,875 validation exposures with a full day of follow-up. It includes tied events because this particular question does not require knowing which video came first at one timestamp. The estimated column averages training cell estimates over the validation events in each row.

| Source watch state | Eligible events | Later creator encounters | Estimated rate | Observed rate |
|---|---:|---:|---:|---:|
| Complete | 159,252 | 19,605 | 12.84% | 12.31% |
| Partial | 239,199 | 25,327 | 10.94% | 10.59% |
| Short | 397,114 | 40,024 | 10.67% | 10.08% |
| Unknown | 71,310 | 4,785 | 6.27% | 6.71% |

The observed complete-minus-short difference was **2.23 percentage points**. Resampling the same 975 users for both watch states gave a descriptive 95% interval of **1.68 to 2.80 points** (1,000 user-cluster draws, seed 42). This calculation weights each event equally. Among the 959 users who had both types of play, the mean of the individual differences was **2.75 points** when each user counted equally. This contrast was explored after the first results were seen.

The feed policy, viewer activity, video duration and creator popularity can influence these percentages. A later encounter could be chosen by the platform. These observational results do not show that watching a video to completion causes someone to return, or that the weights improve next-video accuracy.

## 2. Where did the next-video predictions fail?

| Outcome for the correct next video | Queries |
|---|---:|
| Outside the training catalogue | 2,102 |
| In the catalogue but below the first 100 positions | 803 |
| Ranked 21 to 100 | 2 |
| Ranked 1 to 20 | 0 |
| **All queries** | **2,907** |

The training catalogue contained 1,857,582 videos by 701,610 creators. Only 805 validation targets were present. Even a perfect ranking restricted to that catalogue could reach at most **27.69%** of the queries. Among all queries, Hit@10, Hit@20, MRR@20 and NDCG@20 were zero. The all-zero bootstrap interval in the raw output is degenerate because no resampled user contributed a hit. It cannot rule out a nonzero population hit rate.

| Source evidence available before prediction | Queries | Target in catalogue | Top-100 hits |
|---|---:|---:|---:|
| Same video and watch state had training successors | 26 | 11 | 1 |
| Seen video, no successors in this watch state | 752 | 332 | 0 |
| Unseen source video | 2,129 | 462 | 1 |

The model produced lists for every row. Direct state-specific evidence was available for only 26 queries. A future study should examine catalogue freshness and learn from timestamp groups without imposing an order within a group.

## 3. Why the two analyses have different sample sizes

Of 4,961,137 training events, only 73,649 had a timestamp unique for that user. Of 1,161,459 validation events, 14,971 met that condition. Predicting an exact next video requires two consecutive, unambiguous events within 30 minutes. This left 17,842 training transitions and 2,907 validation queries. The remaining users and viewing contexts may differ markedly from this small subset.

The [initial pilot](results/pilot.json) used unique timestamps for the return proxy and transition destinations for user histories. It obtained zero Top-20 hits and three Top-100 hits. After identifying how many events shared timestamps, we used all training exposures for user history and counted creator returns only across distinct times. The revised run still had zero Top-20 hits and had two Top-100 hits. The revision retained more behavioural information but showed no ranking gain. Both runs used the same validation period. We report the development history to make that reuse explicit.

## 4. What remains open

This is a single-model exploratory study. The held-out May 4–8 window was excluded from outcome parsing and scoring. Testing a comparative claim would require a locked protocol, comparable candidate universes, an adequately powered evaluation and a separate comparison. The earlier click-filtered experiment uses different sequences and denominators. Its hit rates cannot be treated as a matched baseline.

The strongest claim supported here is descriptive. Creator re-exposure rates differed across watch states, while the exact next-video task had little usable sequential evidence. No novel algorithm, causal effect or improvement over prior work has been established.
