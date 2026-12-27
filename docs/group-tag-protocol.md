# Do the previous timestamp group's tags help predict the next group?

**Protocol 1 · Design only · No experiment run.** The primary endpoint is the mean of viewer-level **NDCG@5 over tags**. The minimum meaningful improvement is **0.010 absolute NDCG** over both viewer history and shuffled training order. Development is confined to April 8–21. **May 4–8 stays locked.**

The question concerns the next recorded group in the standard feed. A timestamp group is an observed set of videos. We make no claim that it represents one request, a screen, or a sequence of watches.

## 1. Prior use of dates and the proposed evaluation

All dates are in 2022, UTC+8. Each date range includes both named days. We checked the earlier project manuscript separately. In the repository we checked the [item-level protocol](tag-ranking-protocol.md), [split code](../relimarkov/study_data.py), [date constants](../relimarkov/events.py), [selection record](results/tag-selection.json) and [ranking report](tag-ranking.md) at [4215722](https://github.com/Tejas-c-0/ReliMarkov/tree/42157225682e65c2589cca87ee89ed2a6c4406bb). This check used written records only.

| Dates | Documented prior use | Decision |
|---|---|---|
| April 8–20 | Earlier fitting and [timestamp diagnostics](timestamps.md) | Development only |
| April 21–23 | Earlier hierarchy selection scored April 21–28. The tag study also fitted through April 23. | April 21 is development only. Exclude April 22–23. |
| April 24 | Inside hierarchy selection and used as the tag study's inner source buffer | Exclude |
| April 25–28 | Hierarchy selection and tag hyperparameter scoring on 4,250 tagged inner queries | Exclude |
| April 29 | Source buffer for April 30 validation. Its targets were excluded, but its events could affect predictions. | Do not certify as untouched |
| April 30–May 3 | Repeated validation and research decisions | Exploratory history only |
| May 4–8 | Reserved test dates | No access, including for source context |

The earlier ReliMarkov manuscript, section 4.10 (Experiment 6), reports choosing two hierarchy strengths by fitting through April 20 and scoring April 21–28. This earlier inner split also rules out April 22–24 even though the later tag study did not score those days. Section 4.11 mentions older whole-timeline filtering and per-user splits. The available records cannot certify a fresh unlocked evaluation block in this release.

**We propose May 9–15 for one evaluation if a separate compatible continuation becomes available.** These dates lie beyond the [current release](reproduce.md#time-and-inclusion-rules). No such continuation is available in the audited inputs. Before opening it, require documented provenance, consistent viewer and tag identifiers, the same tab and logging definitions, and a record that these dates were never used for model choice. If any condition fails, leave evaluation pending. A replacement window requires a new dated protocol before inspecting outcomes.

Use the frozen April 8–21 fit. Both endpoints must fall within May 9–15. The first observed group per viewer can only be a source. No bridging the intervening dates, profile refresh, or borrowing May 8 context. This design tests transfer across a time gap. A change in the feed could affect performance.

## 2. Development and data boundary

Use only the [pinned first standard log and tag lookup](reproduce.md#exact-inputs-for-the-public-results). Restrict to tab 1 before grouping. Do not open the second standard log, random logs, prior fitted models or outcome-derived feature tables. The permitted fields are viewer ID, video ID, tab, exact millisecond timestamp and static video tags. Use time and tab for filtering, grouping, adjacency and historical decay only. No watch time, completion, likes, clicks, duration, creator features or other feedback enters selection, weighting or prediction.

| Stage | Fit counts and vocabulary | Score targets |
|---|---|---|
| Inner development | April 8–16 | April 17–21 |
| Frozen refit after selection | April 8–21 | None |
| Conditional evaluation | Reuse frozen refit | May 9–15 only if verified |

Construct pairs separately within each block, including the inner scoring block. Never cross a split boundary. The development score is exploratory. Before any evaluation, commit the implementation, test results, full inner score table, selected settings, data identifiers and seeds. Do not revisit choices after seeing evaluation scores.

## 3. One set per timestamp, one unit of mass per group

1. Within each viewer, collect all distinct video IDs at the exact same integer millisecond. Count repeated video IDs once. Sort only the distinct timestamps. Never use CSV position or video ID to order videos inside a group.
2. A query links **immediately consecutive** groups of that viewer when the gap satisfies $0 < t_{next}-t_{prev} \le 1{,}800{,}000$ milliseconds. A gap of exactly 30 minutes qualifies. Longer gaps break the sequence. Retain groups of every size, including singletons.
3. Deduplicate each video's tags, ignoring 0 in the mapped file, −1, blanks and null markers. Stop on absent or conflicting video metadata. Write $T_v$ for the remaining tag set of video $v$. Let $V_g$ contain the distinct videos in group $g$ with at least one usable tag. For tag $j$ define

$$
x_g(j)=\frac{1}{|V_g|}\sum_{v\in V_g}\frac{\mathbf{1}[j\in T_v]}{|T_v|}.
$$

Each tagged video receives equal weight, divided equally across its tags. For example, videos tagged {A, B} and {B} give A weight 0.25 and B weight 0.75. Duplicating either row changes nothing. Use this same vector for histories, transitions and target relevance. A large group still contributes one unit.

A wholly untagged group stays in sequence with zero mass. Never skip over it to create a pair. Exclude pairs with either zero vector from transition fitting. At scoring time an untagged source falls back to viewer history. Predict before checking the target. Exclude untagged targets from all four methods together and report their count. Keep tagged targets with unseen tags in the denominator.

## 4. Four rankers

Let $K$ be the tag vocabulary observed in the current fit block. Rank all known tags by descending score, breaking ties by smaller numeric tag ID. No candidate sampling. Use a fixed viewer profile for every scoring query. Only C and D receive the immediately preceding group's tags at prediction time. The viewer ID selects the profile and video IDs serve only to deduplicate and look up tags. Keep the next group’s identities, size, elapsed gap and tags hidden from every ranker. Use the gap only to decide whether a pair is eligible.

| Method | Distribution over tags |
|---|---|
| **A · Global popularity** | Normalize the sum of tagged fit-group vectors into $A$. |
| **B · Viewer history** | For viewer $u$, sum $H_u=\sum_{g\in u}2^{-d_g/h} x_g$ over fit groups, using fractional days $d_g$ before the exclusive fit cutoff. Set $B_u=(H_u+bA)/(\sum_j H_u(j)+b)$. An unseen viewer receives A. |
| **C · Ordered groups** | Pool eligible fit pairs into $M=\sum_{(g,q)}x_g x_q^T$. Each usable pair contributes one unit. For every previous tag $i$, smooth its successor row toward B as below. |
| **D · Shuffled groups** | Rebuild only $M$ after the within-viewer permutations below. Use exactly C's settings and the actual previous group at scoring time. |

$$
R_{ui}=\frac{M_{i,:}+cB_u}{\sum_j M_{ij}+c},\qquad
C(u,g)=\sum_i x_g(i) R_{ui}.
$$

For unseen source tags or empty rows set $R_{ui}=B_u$. Give unseen tags their original share of the mixture. For an empty source return B directly. Evaluation groups never update any fitted table.

**Order control.** Within each viewer's fit data, take distinct group positions participating in eligible links. Stratify positions by the number of distinct videos and the number with usable tags. Uniformly permute intact tagged groups within each stratum, leaving empty groups and singleton strata fixed. Preserve the clock, links, viewer profiles and group sizes. A shared endpoint receives one assignment for both incident links. Never shuffle individual videos or evaluation groups. The null preserves viewer composition and size patterns but can change session composition.

Use 50 NumPy PCG64 seeds 31000–31049, processing viewers and size strata in ascending order and positions chronologically. For D, average the 50 **per-query NDCG scores**, then aggregate across viewers. Report the fraction of participating tagged positions that moved and the fraction whose tag vector changed. If no tag vectors change, the order comparison is uninformative and cannot pass.

**Selection.** Maximize equal-viewer NDCG@5 on the inner scoring block. A has no tuned parameters. For B search half-life $h$ in 1, 3, 7, 14 days, then within each half-life search $b$ in 1, 10, 100, 1000 group units. Freeze B. For C search $c$ in 1, 10, 100, 1000, 10000 pair units. D inherits C's choice. Resolve exact ties by the first listed option. No other tuning.

## 5. Primary metric and decision

For the true next group $q$ and ranked tags $r_1,\ldots,r_5$, use linear gains with base-two discounts.

$$
\mathrm{DCG@5}=\sum_{k=1}^{5}\frac{x_q(r_k)}{\log_2(k+1)},\qquad
\mathrm{NDCG@5}=\frac{\mathrm{DCG@5}}{\mathrm{IDCG@5}}.
$$

Compute the ideal score by sorting **all** true tag weights, including unseen tags, largest first. Pad missing ranks with zero. Unknown tags cannot be recommended. A wholly unseen tagged target scores zero. Average across scorable queries within each viewer, then average viewers equally. Report all four means and the counts of eligible pairs, scorable targets, unseen tags, and viewers with and without scorable targets. No other metric determines success.

For C − B and C − D, compute paired differences per viewer. Resample the scorable viewers with replacement 10,000 times, drawing the original number of viewers each time. Use ascending viewer IDs, NumPy PCG64 seed 42021 and identical draws for both contrasts. Each draw retains every query of each sampled viewer with its multiplicity. Report two-sided 95% percentile intervals using linear 2.5th and 97.5th percentiles. Keep fits and shuffle draws fixed. These are separate intervals conditional on this period.

**Meaningful gain.** Set the margin at **+0.010 absolute** on the 0–1 scale, one point on a 100-point scale. This is a prospective research judgment about the minimum benefit worth adding transition complexity. It is not an empirical estimate of user value. Require the unrounded lower endpoint of each 95% interval to be **at least +0.010 for both contrasts**. A positive estimate alone, an interval crossing the margin, or beating only one comparator is insufficient. Publish the result either way.

## 6. Required checks before a future run

Verify invariance to row order within ties and duplicate video rows, unit mass for multi-tag groups, no cross-viewer or cross-window links, the exact gap boundary, missing-group behavior, unseen-tag ideal scores, and paired bootstrap arithmetic. Mutating future targets or feedback must leave earlier predictions and fitted counts unchanged. Verify shuffle strata and shared endpoints. Confirm that the development reader cannot access the second log and that any evaluation reader rejects dates outside the newly authorized window. Publish aggregates only.
