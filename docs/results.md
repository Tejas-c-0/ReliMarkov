# What predicts the next creator?

**ReliMarkov 2.1 · Exploratory KuaiRand-1K validation**

Of 2,907 queries, 104 placed the correct creator in the Top 20. All 104 were creators the viewer had encountered during training. **Only one of those hits had a matching transition to that creator in the training tables.** This makes viewer history an important explanation for the result. The study does not establish that the Markov component improves accuracy.

[Transition sparsity audit](sparsity.md) · [Aggregate results](results/kuairand.json) · [Mathematical model](method.md) · [Reproduction steps](reproduce.md) · [Version 2.0 study](https://github.com/Tejas-c-0/ReliMarkov/blob/9f4bb90d9c20073be0f75fdf2bbfec147b918f6e/docs/results.md)

## 1. One model, two prediction tasks

A query asks for the creator and the exact video of the next logged event. The model ranks both before seeing either answer. Each outcome uses all 2,907 queries from 458 viewers. If a target is absent from training, that prediction counts as a miss.

| Measure | Next creator | Exact next video |
|---|---:|---:|
| Training catalogue size | 701,610 | 1,857,582 |
| Targets in the training catalogue | 2,406 (82.77%) | 805 (27.69%) |
| Top-5 hits | 41 | 0 |
| Top-10 hits | 69 | 0 |
| Top-20 hits | 104 | 0 |
| Top-100 hits | 262 | 3 |
| Hit@20 | 3.58% | 0.00% |
| MRR@20 | 0.00880 | 0 |
| NDCG@20 | 0.01462 | 0 |
| Viewers with a Top-20 hit | 65 | 0 |

The descriptive 95% user bootstrap interval for creator Hit@20 is **2.82%–4.62%**. An all-zero video bootstrap cannot estimate uncertainty when no viewer contributed a hit. The raw output stores the degenerate interval for reproducibility.

**Why can a creator hit coexist with a video miss?** For 91 of the 104 creator hits, the correct next video had never appeared in training. For the remaining 13, the video was eligible but did not rank in the Top 20. A change from predicting a video to predicting its creator changes the task. These two percentages cannot measure improvement over version 2.0.

## 2. Where did the creator hits come from?

| Actual next creator's history | Queries | Hits at 20 | Hit@20 |
|---|---:|---:|---:|
| Seen by this viewer in training | 975 | 104 | 10.67% |
| Seen only by other viewers | 1,431 | 0 | 0% |
| Outside the training catalogue | 501 | 0 | 0% |

The subgroup with a 10.67% hit rate is defined by the eventual target. It cannot be selected in advance. The overall rate is 3.58%. All 262 Top-100 hits also came from the familiar-creator subgroup.

### Was the observed next creator supported by a learned transition?

After scoring, we checked whether the actual next creator occurred in either transition row for the source and its watch state. The following categories are mutually exclusive, in order of precedence.

| Evidence available in training | Queries | Top-20 creator hits |
|---|---:|---:|
| Source video and state led to the actual creator | 0 | 0 |
| Source creator and state led to the actual creator | 1 | 1 |
| Matching rows led only to other creators | 468 | 15 |
| Neither row had successors | 2,438 | 88 |

For 88 hits, the model relied entirely on the viewer profile and global prior. For another 15, transition weights could promote competitors but supplied no direct evidence for the correct creator. Even the one matching transition cannot show that the transition caused the hit. The subsequent [paired comparison](tag-ranking.md#creator-top-20-comparison) found one hit gained and two lost when both transition rows were restored.

### What happened after different watch states?

| Current play | Queries | Top-20 creator hits | Hit@20 |
|---|---:|---:|---:|
| Complete | 328 | 11 | 3.35% |
| Partial | 673 | 33 | 4.90% |
| Short | 1,664 | 51 | 3.06% |
| Unknown | 242 | 9 | 3.72% |

These are descriptive subsets with different users, videos and catalogue availability. They cannot establish that a watch state causes higher accuracy.

## 3. A separate behavioural question

On 866,875 validation exposures with a full 24-hour follow-up, 12.31% of complete plays and 10.08% of short plays were followed by a later encounter with the same creator. The observed difference was 2.23 percentage points, with a user bootstrap interval of 1.68–2.80 points. The same video can reappear. This measures repeated exposure under the platform's policy. The next-creator task allows any creator and asks only about the immediately following event.

## 4. Limits and reproducibility

The ranking analysis uses 17,842 training transitions. Only 73,649 of 4,961,137 training events and 14,971 of 1,161,459 validation events had unique timestamps for their viewer. We require consecutive unique events within 30 minutes for an ordered transition. Tied exposures still contribute to unordered user histories, popularity and creator-return estimates. Results may not generalize to ambiguous batches.

The validation period had already been inspected before selecting this research direction. We did not score the held-out May 4–8 outcomes. We reran the same fitted specification after adding the transition-support diagnostic. All shared output fields matched apart from elapsed time. The model was evaluated without a competing method or hyperparameter search. A future confirmatory run should freeze the protocol before using independent data.
