# Does the previous item's tag help rank the next exposure's tags?

**Protocol 1 · Frozen before the new ranking experiment.** Based on [ReliMarkov 2.1 at 95064bb](https://github.com/Tejas-c-0/ReliMarkov/tree/95064bbc9081275656dc7510bbdea7b31f408470). The earlier [coverage audit](sparsity.md) motivated this question. This is a prospective analysis plan for an already explored validation split. The result will be reported even if order hurts.

## 1. Decision rule

Compare the ordered transition ranker C with the viewer-history ranker B and the shuffled-order control D. The primary metric is full-list mean reciprocal rank (MRR). Require **all four lower endpoints to exceed zero** on the full evaluable validation cohort, using paired two-sided 95% viewer bootstrap intervals for C − B and C − D, each pooled and equal-viewer. Use unrounded numbers. A zero lower endpoint fails. The claim is joint. Report each interval separately without claiming simultaneous 95% coverage.

If the rule fails, report insufficient evidence that previous tags improve ranking under this design. If it passes, limit the conclusion to these logged exposures. Show whether the conclusion survives removal of the most active viewer. This sensitivity analysis and all other metrics are secondary. They cannot rescue a failed primary test.

## 2. Fixed data boundaries

Use the [pinned standard logs and mapped metadata](reproduce.md#exact-inputs-for-the-public-results). Use local dates in 2022, UTC+8, with inclusive calendar days.

| Stage | Fit | Source buffer only | Score by target time |
|---|---|---|---|
| Inner selection | April 8–23 | April 24 | April 25–28 |
| Final validation | April 8–28 | April 29 | April 30–May 3 |

Use only the timestamp field to gate the combined CSV before parsing event fields. Stop data inclusion at midnight starting May 4. Never load May 4–8 outcomes, test splits or random-exposure logs. Do not use future popularity, future tag vocabulary, validation interactions in training or platform aggregate features. Metadata supplies only the video-to-creator and video-to-tags lookups for the items needed at each stage.

Use the existing [event rules](../relimarkov/events.py). Restrict to tab 1 first, sort each viewer chronologically and retain consecutive events only if both timestamps are unique for that viewer on that tab and the gap is in (0, 30 minutes]. A tied batch breaks both adjacent links. Keep all click and play outcomes. Form fit pairs strictly inside the fit window. Form evaluation pairs on the buffer plus scoring window, retaining only targets in the scoring window. A validation exposure may be the observed source of the next query. Freeze all fitted counts, weights and histories at the fit cutoff.

Before reporting, reconcile the outer counts with the audit's 17,842 training pairs, 2,907 validation pairs and 458 viewers. Use the original 2,907 queries to identify the unique viewer with 633 queries before masking missing targets. Stop and investigate any mismatch. Do not change the split to obtain agreement.

## 3. Labels and missing data

- Predict the next logged exposure. The unit of scoring is one eligible pair. Only the current source's tags and viewer ID may enter C and D. No tag ranker uses watch state, click, creator, duration or the target's features at prediction time.
- Parse the mapped CSV as in the audit. Deduplicate tag IDs and remove 0, −1, empty and null markers. Treat missing metadata rows and inconsistent mappings as errors. Do not form new adjacent pairs by dropping untagged events.
- A tagged event with set $S$ contributes mass $1/|S|$ to each member. Untagged fit events add no tag mass. Fit the tag vocabulary from all tagged tab-1 exposures in the relevant fit window, including tied events. Reserve one extra probability bucket for unseen tags. It never occupies a ranked position.
- A missing or wholly unseen source backs off to B in C and D. For a partly unseen source, each unseen tag contributes B with its original fractional weight. A viewer without history receives A as B.
- A target with no usable tags has no observable ranking label. Keep the pair in the flow table, predict it, then exclude it from all four tag metrics with the same mask across methods. Report omitted queries, viewers with no scorable targets, source missingness and counts of partially and wholly unseen targets. Keep these queries in the creator comparison.
- Unseen target IDs cannot earn a hit. They use the reserved bucket in log loss. A wholly unseen but tagged target scores zero reciprocal rank and hits. A partially seen target can earn a hit from any known member.

## 4. Four probability distributions

Let $x_e$ be the fractional tag vector of event $e$ with zero in the unseen bucket. Let $K$ include that bucket. All fits and scores use double precision. Rank the entire known vocabulary by decreasing probability, breaking exact ties by smaller numeric tag ID. No candidate sampling.

**A · Global popularity.** Sum all fit vectors into $g$. Set $A_j=(g_j+a)/(\sum_k g_k+Ka)$ with positive pseudocount $a$.

**B · Viewer history.** For viewer $u$, sum $H_u=\sum_{e \in u}2^{-d_e/h}x_e$ over fit exposures, where $d_e$ is fractional days before the fit cutoff. Set $B_u=(H_u+bA)/(\sum_j H_{uj}+b)$. History is frozen, including the decay reference time.

**C · Ordered transitions.** Pool eligible fit pairs across viewers. Each pair with both endpoints tagged adds the outer product $x_{source}x_{target}^{T}$ to $M$, so its total weight is one. For each source tag $i$, use

$$
R_{ui}=\frac{M_{i,:}+c B_u}{\sum_j M_{ij}+c}, \qquad
C(u,S)=\frac{1}{|S|}\sum_{i\in S} R_{ui}.
$$

An absent row gives B. The source tag is the only incremental input. There is no transition decay or other learned weight.

**D · Shuffled training order.** Keep the original B, all fit times, viewer IDs, eligible adjacency slots, missing positions, observed evaluation sources and targets fixed. For each viewer, collect the unique chronological event positions participating in at least one eligible fit pair. Uniformly permute the whole nonempty tag sets among that viewer's tagged positions in this list. Use the same shuffled assignment wherever a position is both a target and the next source. Rebuild only $M$ on the original edges. This preserves the participating item multiset and number of usable edges. Individual tags' source and destination frequencies can vary at sequence boundaries.

Use 50 independent NumPy PCG64 generators seeded 31000 through 31049, processing viewers by ascending ID and positions chronologically. Use C's selected strength for every shuffle. Compute each metric per query for each shuffled fit, then average those metric values per query. Do not average probabilities or select a favorable seed. Report the across-seed standard deviation of pooled and equal-viewer MRR. Bootstrap intervals condition on these fixed draws.

## 5. Select weights on training data only

Run one chronological inner selection. Rebuild every relevant count and vocabulary from April 8–23 only. Optimize **equal-viewer MRR** on April 25–28, then lower equal-viewer log loss for exact MRR ties, then the first candidate in the order listed below. Use the same scoring rules at both stages.

1. Select A's $a$ from 0.01, 0.1, 1. Freeze it for B–D.
2. Select B's half-life $h$ in days from 1, 3, 7, 14 and smoothing mass $b$ from 1, 10, 100, 1000. Iterate half-life first, smoothing second. Freeze both for C and D.
3. Select C's transition smoothing mass $c$ from 1, 10, 100, 1000, 10000. D inherits C's value to keep the intervention limited to order.

Save the complete inner score table, chosen values, seeds, software versions and protocol commit before opening the outer scoring window. Refit the locked specification on April 8–28. No validation-based changes to parameters, masks, seed selection, metrics or decision rules. Record any implementation correction and its reason. A change informed by the results is a new exploratory analysis.

## 6. Scoring and uncertainty

For target set $T$, let $r$ be the best rank among its known tags, or infinity if none. Score reciprocal rank $1/r$ (zero for infinity), Hit@1 and Hit@5 as indicators of $r$ at most the cutoff, and log loss in nats as

$$
-\frac{1}{|T|}\sum_{t\in T}\log p_{m(t)},
$$

where $m$ maps unknown tags to the reserved bucket. This is cross-entropy for one uniformly drawn true tag. Multiple labels do not multiply a query's weight. Positive smoothing keeps log loss finite. Higher is better except for log loss.

For every method and metric report the pooled query mean and the arithmetic mean of per-viewer means. Include only viewers with at least one scorable target. For both C − B and C − D report signed differences and paired 95% intervals on **all four metrics** for both averages. Negative log-loss differences favor C.

Draw as many viewers as there are evaluable viewers, with replacement, 10,000 times using NumPy PCG64 seed 42021 and ascending viewer IDs. Bring every query of each sampled viewer with its draw multiplicity. Use identical draws across comparisons. Divide resampled sums by resampled query counts for pooled estimates. Average sampled viewer means for equal-viewer estimates. Take linear 2.5th and 97.5th percentiles. These intervals condition on the fitted training data.

Repeat all summaries, differences and intervals after excluding the 633-query viewer from evaluation only. Reset the generator to the same seed on the reduced cohort. Keep training, selected weights, shuffle fits and remaining predictions unchanged. Report raw and scored denominators in both cohorts.

## 7. Two companion checks

**Creator Top-20.** Use the unchanged [2.1 scoring rule](method.md#3-predict-the-creator-first) and its published settings, separate from A–D. Fit once on April 8–28. On every original validation pair compare the full creator list with (i) creator → creator counts zeroed while keeping video → creator counts, and (ii) both creator-directed transition tables zeroed, leaving the same viewer and global prior. Hold reliability, decay, catalogue, smoothing and tie rules fixed. A creator outside training is a miss. Count hits in both, full only (gained), ablated only (lost) and neither. Check that gains minus losses equals the full-minus-ablated hit count. Report both cohorts. Only comparison (ii) tests the prior one-hit bound.

**Pair accounting.** For training and validation separately, start with consecutive same-viewer candidate slots across all tabs in the corresponding window, using the same target-time rule and buffer. Use original input order only to identify slots at tied times. Rebuild adjacency after selecting tab 1, then reject pairs touching any timestamp tie, then reject gaps outside (0, 30 minutes]. Report before, removed, added and remaining at each stage. For tab 1 match ordered pairs by both original event row IDs, since filtering can create new neighbors. Report gross removals and net change separately. Never assign sequential evidence to a tied slot. Verify the final identities against the production pair selector. Show missing-tag exclusions separately.

## 8. Checks before scoring

- Test both chronological cutoffs, buffer-only sources, tab filtering that creates a new pair, ties on either side and exact 30-minute boundaries.
- Mutate future labels and future metadata for future-only items. Assert unchanged fit vocabulary, counts, chosen weights and earlier predictions. Reject post-cutoff training rows. Check that no May 4–8 event fields enter the reader output.
- Check unit mass, normalization, multi-tag best rank and cross-entropy, unknown labels, missing states, deterministic tie breaks and cold-start fallback.
- Check shuffle reproducibility, intact tag sets, no movement across viewers or missing slots and consistent shared endpoints. Compare bootstrap arithmetic to a small hand calculation. Check creator gains and losses on toy cases.
- Publish only aggregate results, the inner selection record and reproducible code. Keep raw logs, viewer IDs and individual predictions out of Git.
