# Do the previous timestamp group's tags help predict the next group?

**Protocol 3 · Final model amendment after April development.** The sole primary endpoint is equal-viewer **NDCG@5 over tags**. For each of C2 − B and C2 − D2 require an estimated gain of at least +0.010 and a two-sided 95% interval with lower endpoint strictly above zero. **May 4–8 is reserved for a single final test and stays locked until explicit approval.**

### Why one final amendment?

[Protocol 2](https://github.com/Tejas-c-0/ReliMarkov/blob/65ef1583b117672b05c8e695ec55a14c53be7117/docs/group-tag-protocol.md) was frozen before the first group study. On the [April selection dates](group-development.md), C trailed B by 0.01422 and beat D by 0.00242. Its smoothing reached the largest value in the grid. Those results motivated testing a single, explicit transition weight that can also switch transitions off. We have already seen April outcomes. Reusing these dates makes all development comparisons exploratory.

This amendment precedes any C2 or D2 experiment and access to the reserved test under this study. It supersedes the earlier primary comparisons. Report original C alongside the other models regardless of outcome. **This is the last model change.** After the one selection below, freeze the code and weights. No new features, variants, grid extensions, retuning or changes to comparisons or thresholds are allowed, even if history wins.

### Earlier amendment

The [original protocol](https://github.com/Tejas-c-0/ReliMarkov/blob/8275897199fbec355da5a532a727d52968e7d277/docs/group-tag-protocol.md) depended on a continuation beyond the May 8 end of the release. Use the existing reserved window instead. Separate the minimum worthwhile point estimate from evidence of a positive gain. After freezing weights, a later refit can use all available pre-test groups without selecting on them. A rolling viewer history reflects what was available at prediction time. These changes were specified before fitting or scoring any group models.

The question concerns the next recorded group in the standard feed. A timestamp group is an observed set of videos. We make no claim that it represents one request, a screen, or a sequence of watches.

## 1. Prior use of dates and the reserved final test

All dates are in 2022, UTC+8. Each date range includes both named days. We checked the earlier project manuscript separately. In the repository we checked the [item-level protocol](tag-ranking-protocol.md), [split code](../relimarkov/study_data.py), [date constants](../relimarkov/events.py), [selection record](results/tag-selection.json) and [ranking report](tag-ranking.md) at [4215722](https://github.com/Tejas-c-0/ReliMarkov/tree/42157225682e65c2589cca87ee89ed2a6c4406bb). This check used written records only.

| Dates | Documented prior use | Decision |
|---|---|---|
| April 8–16 | Earlier fitting and [timestamp diagnostics](timestamps.md) | Fit during development |
| April 17–21 | Earlier fitting, diagnostics and, on April 21, hierarchy selection | Select weights only |
| April 22–24 | Hierarchy selection, earlier item-level fitting or buffer | Later refit only |
| April 25–28 | Hierarchy selection and tag hyperparameter scoring on 4,250 tagged inner queries | Later refit only |
| April 29 | Source buffer for April 30 validation | Later refit only |
| April 30–May 3 | Repeated validation and research decisions | Later refit only |
| May 4–8 | Reserved test dates | Locked pending explicit approval |

The earlier manuscript, section 4.10 (Experiment 6), reports selecting hierarchy strengths on April 21–28. Section 4.11 mentions older whole-timeline filtering and per-user splits. This history limits claims of independence. We treat May 4–8 as reserved under the current study and make no claim that every historical analysis left it unseen.

## 2. Two stages with a hard stop

Use the [pinned standard logs and static tag lookup](reproduce.md#exact-inputs-for-the-public-results). Restrict to tab 1 before grouping. Use only viewer ID, video ID, tab, exact integer milliseconds and static tags. Time and tab determine eligibility, order and decay. Exclude random logs, watch time, clicks, likes, all other feedback, creators, platform aggregates and prior fitted counts. Carry over only the specified fixed settings.

| Stage | Fit A, vocabulary and ordered and shuffled transition counts | Score within |
|---|---|---|
| Development | April 8–16 | April 17–21 for selection |
| Single final test, only after approval | Rebuild from April 8–May 3 with locked weights | May 4–8 |

**Development.** Use only the first standard log. Discard pre-April 8 rows and reject any event on or after April 22. Do not open the second log, even for timestamps. Restrict lookup use to needed video IDs. All windows use midnight-inclusive starts and exclusive midnight after the last day. Fit vocabulary from the fit block alone. Ignore out-of-vocabulary tags in history without redistributing their mass. Preserve their separate relevance weights for scoring.

Keep the [original settings](results/group-weights.json) fixed. Select only the C2 weight as in section 4. Write the lock before computing D2. Reuse the same shuffle draws for D and D2. Publish the full selection grid, settings, seeds, code, test record and input identifiers. **Stop after that commit. No April 22 onward data, pre-test refit or final scoring until approval.** Development scores cannot count as final evidence.

**After approval only.** Verify the frozen settings and implementation. Rebuild global counts, vocabulary, initial histories, ordered and shuffled counts from scratch on the full pre-test block ending strictly before May 4 at 00:00. No selection, grid extension or revision based on later data. Score once through May 8 inclusive. The global distribution, vocabulary and transition tables stay fixed. Only the per-viewer history advances.

**Pair boundaries.** Construct links separately within each fit and scoring block. Both endpoints must lie in the same block. The first scoring group per viewer may be a source but never a target. Carry history across the boundary, including gaps longer than 30 minutes. The gap limit applies only to links. Never use a target's time, tags, size or identity to form a prediction.

## 3. One set per timestamp, one unit of mass per group

1. Within each viewer, collect all distinct video IDs at the exact same integer millisecond. Count repeated video IDs once. Sort only the distinct timestamps. Never use CSV position or video ID to order videos inside a group.
2. A query links **immediately consecutive** groups of that viewer when the gap satisfies $0 < t_{next}-t_{prev} \le 1{,}800{,}000$ milliseconds. A gap of exactly 30 minutes qualifies. Longer gaps break the sequence. Retain groups of every size, including singletons.
3. Deduplicate each video's tags, ignoring 0 in the mapped file, −1, blanks and null markers. Stop on absent or conflicting video metadata. Write $T_v$ for the remaining tag set of video $v$. Let $V_g$ contain the distinct videos in group $g$ with at least one usable tag. For tag $j$ define

$$
x_g(j)=\frac{1}{|V_g|}\sum_{v\in V_g}\frac{\mathbf{1}[j\in T_v]}{|T_v|}.
$$

Each tagged video receives equal weight, divided equally across its tags. For example, videos tagged {A, B} and {B} give A weight 0.25 and B weight 0.75. Duplicating either row changes nothing. Use this same vector for histories, transitions and target relevance. A large group still contributes one unit.

A wholly untagged group stays in sequence with zero mass. Never skip over it to create a pair. Exclude pairs with either zero vector from transition fitting. At scoring time an untagged source falls back to viewer history. Predict before checking the target. Exclude untagged targets from all six methods together and report their count. Keep tagged targets with unseen tags in the denominator.

## 4. Six rankers

Let $K$ be the tag vocabulary observed in the current fit block. Rank all known tags by descending score, breaking ties by smaller numeric tag ID. No candidate sampling. Use the same strictly earlier viewer profile for B, C, D, C2 and D2 at each query. Only C, D, C2 and D2 receive the immediately preceding group's tags at prediction time. The viewer ID selects the profile and video IDs serve only to deduplicate and look up tags. Keep the next group’s identities, size, elapsed gap and tags hidden from every ranker. Use the gap only to decide whether a pair is eligible.

| Method | Distribution over tags |
|---|---|
| **A · Global popularity** | Normalize the sum of tagged fit-group vectors into $A$. |
| **B · Viewer history** | At source time $t$, use $H_u(t)=\sum_{g:u_g=u, t_g<t}2^{-(t-t_g)/(h\,\mathrm{day})}x_g$ and $B_u(t)=(H_u(t)+bA)/(\sum_j H_u(t,j)+b)$. One day is 86,400,000 ms. Zero history gives A. |
| **C · Ordered groups** | Pool eligible fit pairs into $M=\sum_{(g,q)}x_g x_q^T$. Each usable pair contributes one unit. For every previous tag $i$, smooth its successor row toward B as below. |
| **D · Shuffled groups** | Rebuild only $M$ after the within-viewer permutations below. Use exactly C's settings and the actual previous group at scoring time. |
| **C2 · Fixed mixture** | Mix B with the pooled transition prediction from the ordered fit groups. |
| **D2 · Shuffled mixture** | Use the same weight and true source tags as C2, replacing only the transition counts with D's shuffled counts. |

$$
R_{ui}=\frac{M_{i,:}+cB_u}{\sum_j M_{ij}+c},\qquad
C(u,g)=\sum_i x_g(i) R_{ui}.
$$

For unseen source tags or empty rows set $R_{ui}=B_u$. Give unseen tags their original share of the mixture. For an empty source return B directly. Here $B_u$ abbreviates $B_u(t)$.

**Pooled prediction for C2 and D2.** Use the same pooled matrix $M$ as C or its shuffled counterpart as in D. Write $m_i=\sum_j M_{ij}$ and $S_g=\{i\in K:x_g(i)>0,\ m_i>0\}$. For each supported source tag, normalize its row to a distribution. Combine these rows in proportion to source tag weights, renormalized over supported tags only.

$
T_g=\frac{\sum_{i\in S_g}x_g(i)\,M_{i,:}/m_i}{\sum_{i\in S_g}x_g(i)},\qquad
C2(u,g)=(1-\lambda)B_u(t)+\lambda T_g.
$

When $S_g$ is empty, return B exactly. This includes untagged groups, unknown-only groups and groups without outgoing fit transitions. Apply the same fallback independently for each shuffled matrix in D2. Neither mixture uses C's smoothing constant. At $\lambda=0$ both return B exactly, so the primary differences are zero. Retain that choice if selected.

**Prediction clock.** Predict at the current source timestamp $t$. First decay the viewer's existing history to $t$. Form B before adding any member of the current group. C, D, C2 and D2 additionally observe the complete unordered source vector. Only after the prediction append the current group once to that viewer's history. Advance through every group, even when there is no eligible outgoing link. A scored target becomes source context at its own timestamp and enters history only for later timestamps. No feedback or future gap is used. Never update A or either transition table with scoring-block groups.

**Order control.** Within each viewer's fit data, take distinct group positions participating in eligible links. Stratify positions by the number of distinct videos and the number with usable tags. Uniformly permute intact tagged groups within each stratum, leaving empty groups and singleton strata fixed. Preserve the clock, links, viewer profiles and group sizes. A shared endpoint receives one assignment for both incident links. Never shuffle individual videos or evaluation groups. The null preserves viewer composition and size patterns but can change session composition.

Use 50 NumPy PCG64 seeds 31000–31049, processing viewers and size strata in ascending order and positions chronologically. For D and D2 separately, average the 50 **per-query NDCG scores**, then aggregate across viewers. Report the fraction of participating tagged positions that moved and the fraction whose tag vector changed. Count vector changes up to absolute numerical tolerance 1e-12. If no tag vectors change, the order comparison is uninformative and cannot pass.

**Selection.** A has no tuned parameters. Keep B's history half-life at 3 days and smoothing at 1 group. Keep C and D at 10,000 pairs of smoothing. Evaluate C2 for $\lambda$ in **0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4**, in that order, using April 8–16 counts and April 17–21 targets. Maximize unrounded equal-viewer NDCG@5. Choose the first maximum on an exact tie. D2 inherits that single weight. Never use D2 to choose it. Freeze even if the winner lies on a grid boundary.

## 5. Primary metric and decision

For the true next group $q$ and ranked tags $r_1,\ldots,r_5$, use linear gains with base-two discounts.

$$
\mathrm{DCG@5}=\sum_{k=1}^{5}\frac{x_q(r_k)}{\log_2(k+1)},\qquad
\mathrm{NDCG@5}=\frac{\mathrm{DCG@5}}{\mathrm{IDCG@5}}.
$$

Compute the ideal score by sorting **all** true tag weights, including unseen tags, largest first. Pad missing ranks with zero. Unknown tags cannot be recommended. A wholly unseen tagged target scores zero. Average across scorable queries within each viewer, then average viewers equally. Report all six means and the counts of eligible pairs, scorable targets, unseen tags, and viewers with and without scorable targets. No other metric determines success.

For the two primary comparisons C2 − B and C2 − D2, compute paired differences per viewer. Also report C − B and C − D as descriptive comparisons using the same draws. Resample the scorable viewers with replacement 10,000 times, drawing the original number of viewers each time. Use ascending viewer IDs, NumPy PCG64 seed 42021 and identical draws for all contrasts. Each draw retains every query of each sampled viewer with its multiplicity. Report two-sided 95% percentile intervals using linear 2.5th and 97.5th percentiles. Keep fits and shuffle draws fixed. These are separate intervals conditional on this period.

**Final decision.** For each primary contrast separately require **both** an unrounded estimated NDCG@5 difference ≥ +0.010 and a lower 95% endpoint > 0. Exactly +0.010 qualifies as an estimate. A lower endpoint of zero fails. The +0.010 margin applies only to the estimate. Both primary contrasts must pass and the shuffle must be informative. Report the result either way. Do not apply this success rule to development. Intervals are per contrast, with no claim of simultaneous 95% coverage.

## 6. Required checks

Verify invariance to row order within ties and duplicate video rows, unit mass for multi-tag groups, no cross-viewer or cross-window links, the exact gap boundary, missing-group behavior, unseen-tag ideal scores, and paired bootstrap arithmetic. Mutating future targets or feedback must leave earlier predictions and fitted counts unchanged. Verify shuffle strata and shared endpoints. Check that each source is excluded from its own history, a later group can enter only subsequent histories, and the development reader cannot access the second log. Test final boundaries on synthetic timestamps only. A future final reader must reject dates outside the approved windows. Check the normalized row mixture against hand calculations, exact B fallback, zero weight, first-maximum tie breaking, identical weights and shuffles for controls, and agreement with the original A–D development scores. Verify that the new primary decision uses only C2 − B and C2 − D2. Publish aggregates only.
