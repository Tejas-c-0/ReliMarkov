# The model behind ReliMarkov 2.1

**Question.** After a viewer leaves a video, which creator appears next in the selected feed, and which video belongs at the top of the recommendation list? The prediction uses the current video's identity, creator, final watch state and the viewer's training history. This is a first-order model in the current context with a fixed user profile. There is one fitted model.

## 1. What counts as evidence?

Let the source be video $i$ by creator $a$, user $u$, and watch state $s$. Write $v$ for a candidate and $b(v)$ for its creator. A training transition connects consecutive events by the same user when each has a unique timestamp and their gap is in $(0,30]$ minutes. Any timestamp shared by multiple events interrupts the sequence on both sides. Popularity, the user profile and the creator-return calculation still use tied events because they do not need an ordering inside a timestamp.

For valid video duration $d>0$ and nonnegative play time $t$, the watch ratio is $t/d$. A ratio below 0.20 gives **short**, from 0.20 up to 1 gives **partial**, and at least 1 gives **complete**. Invalid or missing measurements give **unknown**. A complete view can include replays. A short view can be an interruption. The 20% threshold is an explicit design choice.

A training event belongs to a cell defined by its state, duration bucket and action. Duration codes 1, 2 and 3 mean up to 7 seconds, over 7 through 18 seconds and over 18 seconds. Code 0 means unknown telemetry. Action code 2 indicates negative feedback, 1 a like or forward and 0 neither. Negative feedback has precedence. These groups describe observed behaviour. Intent remains unobserved.

## 2. Reliability from a measurable proxy

For each training event with a full 24-hour observation window, set $Y=1$ if the user has another event from that creator at a strictly later timestamp within 24 hours in the selected feed. Replaying the same video can count. Exclude the final training day as anchor events to prevent right censoring. Return events may occur on that day.

Let $h$ count returns and $n$ eligible historical events. Subscripts select a cell $c$, a user $u$ or both. Let $p_0=(h+1)/(n+2)$, and fix a shrinkage strength of $L=50$.

$$
r_c=\frac{h_c+L p_0}{n_c+L},\quad
r_u=\frac{h_u+L p_0}{n_u+L},\quad
r_{uc}=\frac{h_{uc}+L r_c}{n_{uc}+L}.
$$

Each expression adds pseudo-counts from a broader population. For instance, the third is the posterior mean under a Bernoulli working model with a plug-in Beta prior of mean $r_c$ and concentration $L$. A viewer with little history for a watch pattern inherits the population estimate for that pattern. The rows share observations and exposures are correlated. These are shrinkage estimates, and the subsequent ranking scores need separate calibration before being used as probabilities of real outcomes.

For a training event $e$ with age $d_e$ in days at the training cutoff, assign

$$
w_e=2^{-d_e/7}\operatorname{clip}\left(\frac{r_{uc}}{r_u},0.25,4\right).
$$

The ratio compares a watch pattern to the viewer's own usual return rate. A relative rate of two at seven days gives a weight of one. At fourteen days it gives one half. The seven-day half-life spans three half-lives over the training window. The duration thresholds, half-life, clipping limits and smoothing strengths are exploratory choices. They have not been optimized. The model stays fixed throughout validation.

## 3. Predict the creator first

Write $f_v$ for the sum of event weights on video $v$, $F_b$ for the sum across creator $b$'s videos, and $G_b=F_b/\sum_j F_j$. A dot denotes a row total. Transition rows use the weight of the historical destination event. Only the current source's watch state is available at prediction time.

| Table | Evidence |
|---|---|
| $H_{ub}$ | All weighted training exposures of viewer $u$ to creator $b$, including tied timestamps |
| $A_{asb}$ | Weighted transitions from creator $a$ in state $s$ to creator $b$ |
| $N_{isb}$ | Weighted transitions from video $i$ in state $s$ to creator $b$ |

Start with a viewer's history, then incorporate evidence about the current creator and the current video.

$$
U_u(b)=\frac{H_{ub}+20G_b}{H_{u\cdot}+20}
$$

$$
B_{uas}(b)=\frac{A_{asb}+20U_u(b)}{A_{as\cdot}+20}
$$

$$
C(b\mid u,i,a,s)=\frac{N_{isb}+5B_{uas}(b)}{N_{is\cdot}+5}.
$$

For each row with evidence $x$ and background distribution $q$, maximize the penalized log score $\sum_b(x_b+\alpha q_b)\log p_b$ subject to $\sum_b p_b=1$. Setting the derivatives to zero yields $p_b=(x_b+\alpha q_b)/\lambda$. Normalization gives $\lambda=\sum_b x_b+\alpha$. Positive background mass ensures strict concavity. This justifies a smoothed estimate with fractional evidence. Overlap between levels means this derivation applies separately to each row.

The local mixing coefficient $m/(m+\alpha)$ increases with the row mass $m$. For direct mass 1 the video contributes 1/6 of the estimate. At mass 45 it contributes 90%. At zero it delegates the entire estimate to the next level. The three local coefficients returned by the API act sequentially and need not sum to one.

## 4. Rank videos without discarding creators

Inside creator $b$'s catalogue, use the conditional distribution $Q(v\mid b)=f_v/F_b$ for videos by $b$ and zero otherwise. The creator is uniquely determined by the video, so

$$
P(v\mid u,i,a,s)=C(b(v)\mid u,i,a,s)\frac{f_v}{F_{b(v)}}.
$$

Summing the video scores for one creator recovers that creator's probability, and summing over all videos gives one. Personalization enters through $C$. The order within each creator is shared by viewers. An unfamiliar source can still use its known creator or the viewer profile. A new target video outside the training catalogue has zero support.

**Worked example.** Suppose A has probability 0.60 shared equally across three videos and B has probability 0.40 on a single video. A ranks first among creators. B's video ranks first among videos with 0.40, ahead of each A video at 0.20. A shortlist containing only A would miss the best video.

## 5. Exact sparse ranking

1. Cache two global prefixes of length $K$, one for creators by $F_b$ and one for videos by $f_v$.
2. For the viewer prefix, add every creator appearing in the viewer's history. Other creators receive only a common scaling of the global distribution. For videos, consider every creator represented in the global video prefix or viewer history. Each creator's best possible video score is $U_u(b)\max_{v:b(v)=b}f_v/F_b$. Discard only creators whose maximum is strictly below the Kth largest maximum. If fewer than K creators are present, keep all of them.
3. To the viewer prefixes add every creator with a positive matching transition count and every video by those creators. Recompute the final scores on the resulting sets. Break ties by higher raw training exposure count, then lower ID.

An omitted creator gets only common scaling when a transition level is applied. Its videos inherit the same scaling. Included creators may gain extra mass. Therefore an omitted candidate cannot overtake the retained prefix. The maximum-based cutoff also preserves ties because every surviving maximum corresponds to a distinct video. The tests check both sparse rankings against exhaustive enumeration.

For $E$ events, fitting uses time-sorted operations of order $O(E\log E)$. Global prefixes require a catalogue pass. For a cached viewer, if the affected creators have $D$ videos in total, the final video search costs $O((K+D)\log(K+1))$. Profile construction can be more expensive on first use. The model stores observed counts and creator membership lists without a dense video-by-video matrix.
