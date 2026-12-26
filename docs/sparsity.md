# Can a past transition point to the right next item?

**On this split, exact transitions are too sparse to explain most creator hits. Tags connect almost everything.** Matching at least one target tag looks promising at 93.33%, until we see that randomly reassigning next items within each viewer would average 93.13%. The difference is only 0.20 percentage points.

[Aggregate data](results/sparsity.json) · [Python implementation](../relimarkov/sparsity.py) · [Reproduce the audit](reproduce.md#run-the-sparsity-audit) · [Separate ranking study](results.md)

## What we counted

The target is the next logged exposure on tab 1 of the standard feed, including brief plays. It says what the platform showed. Clicks, long views and random exposures would answer different questions.

We used the same **17,842 training pairs** and **2,907 validation pairs from 458 viewers** as the ranking study. Both events must have unique timestamps for that viewer and be consecutive within 30 minutes. Tied batches break the sequence. Training covers April 8–28, 2022 and validation targets cover April 30–May 3 (UTC+8). April 29 can supply source context. No May 4–8 outcomes enter this audit.

Each row below checks a separate training lookup. A match requires the same source identity or at least one shared source tag, plus the same source watch state. **Any** means the lookup has at least one destination, even if it is wrong. **Correct** means the actual destination is among them. For a tag destination, one overlapping target tag suffices. Every query contributes at most one count per column. All percentages use 2,907 as the denominator.

| Training lookup | Any | Correct | Expected correct after shuffling within viewers |
|---|---:|---:|---:|
| Video → video | 26 (0.89%) | 0 (0%) | 0.00 |
| Creator → creator | 469 (16.13%) | 1 (0.034%) | 0.72 |
| Tag → tag | 2,859 (98.35%) | 2,713 (93.33%) | 2,707.20 |
| Video → creator | 26 (0.89%) | 0 (0%) | 0.01 |
| Tag → creator | 2,859 (98.35%) | 93 (3.20%) | 83.76 |
| Tag → video | 2,859 (98.35%) | 2 (0.069%) | 1.37 |

These are **coverage counts**. A lookup can include hundreds of candidates. It earns a match even if the right one would rank last. A tag match alone identifies neither the creator nor the exact video. This audit fits no model.

### A limit on what the existing creator transitions can add

ReliMarkov 2.1 combines video → creator and creator → creator evidence. In the [smoothing equations](method.md#3-predict-the-creator-first), the final creator score takes the form $C_b=cU_b+d_b$, where $U_b$ is the history and popularity score, $c>0$ is common to all creators in that query and $d_b\geq0$ comes from the two transition rows.

If the correct creator has no matching edge, its $d_b$ is zero. Every candidate that was ahead of it stays ahead under the same tie rule. Only **one** query has a matching edge to the correct creator in either table. With the profile, catalogue and tie rule fixed, adding the two transition rows can therefore gain at most **one new Top-20 hit**, or **0.0344 percentage points**, on this split. It could lose hits by promoting competing creators. This bound concerns the current additive scoring rule in exact arithmetic. It does not bound other ways of using sequences.

## Which viewers have tag → creator evidence?

Here the target is still the actual next creator. We grouped viewers by how many ordered pairs they contributed during training. Zero pairs can coexist with many tied exposures.

| Training pairs per viewer | Viewers | Queries | Correct creator supported | Within-viewer shuffle expectation |
|---|---:|---:|---:|---:|
| 0 | 37 | 57 | 0 | 0.00 |
| 1–9 | 240 | 619 | 15 | 16.81 |
| 10–99 | 163 | 998 | 33 | 32.18 |
| 100+ | 18 | 1,233 | 45 | 34.77 |

The largest positive difference appears among just 18 viewers. Across all groups, 52 viewers account for the 93 matches and one viewer supplies 27. In 61 of those 93 cases, at least one *other* viewer had supplied a matching training edge. The remaining 32 relied entirely on the query viewer's own transitions.

The overall tag → creator difference from the shuffle expectation was **+0.32 percentage points**. Its descriptive 95% viewer bootstrap interval was **−0.31 to +0.81 points**. For tag → tag, the corresponding interval was **−0.27 to +0.55 points**. Both include zero. The observed concentration makes a general benefit for active viewers uncertain.

## How the comparison works

For query $i$, let $D_i$ be the union of all reachable destinations in training and let $T_j$ be the target label set of validation query $j$. A creator or video has one label. An item can carry multiple tags. Write $I_{ij}=1$ when $D_i$ and $T_j$ overlap, and zero otherwise. If $V_i$ contains the validation queries of the same viewer as $i$, then

$$
N_{\mathrm{correct}}=\sum_i I_{ii},\qquad
E_{\mathrm{shuffle}}=\sum_i\frac{1}{|V_i|}\sum_{j\in V_i} I_{ij}.
$$

This is the exact expected count under uniform permutations of whole target items within each viewer. It preserves tag bundles, repeated items and each viewer's mix of targets. Fixed points are allowed. The 185 viewers with one query contribute zero to the difference. The JSON also gives the expectation from permuting across all viewers.

We resampled entire validation viewers with replacement 1,000 times (seed 42). For each draw we summed observed minus expected matches and divided by the number of queries in the draw. The reported limits are the 2.5th and 97.5th percentiles, keeping the training table fixed. These are exploratory intervals. Shuffling changes time order and can mix sessions. It cannot remove platform selection effects. An all-zero bootstrap provides no estimate of how rare an unseen edge might be elsewhere.

## Sensitivity checks and decision

- **Ignore source watch state.** Video → video coverage increases to 42 available rows with zero correct. Creator → creator reaches 695 with one correct. Tag → tag reaches 2,792 correct against 2,793.69 expected. Tag → creator reaches 154 against 150.14 expected. Removing the watch-state requirement alone leaves the main conclusion unchanged.
- **Tag coding.** We treated ID 0 in the mapped metadata as missing because its meaning is uncertain. This leaves 48 distinct tags in training pairs. In validation, 48 sources and 43 targets lack usable tags, with 88 queries missing at least one side. They remain in the denominator. Including 0 as a tag gives 2,788 tag → tag matches and still yields 93 tag → creator and two tag → video matches.
- **Scope.** These results apply to an already explored, highly filtered subset of standard-feed exposures. They cannot establish engagement, user satisfaction or performance under random exposure.

**Decision.** Keep the current model unchanged. First compare the existing creator ranking with the same viewer history, reliability weights, decay and popularity prior after removing both transition terms. Count gained and lost hits on the same queries. A separate test of tag frequency or ranking would need to beat a suitable baseline before we add a tag layer.
