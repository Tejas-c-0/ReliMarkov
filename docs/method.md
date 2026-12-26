# The model behind ReliMarkov 2.0

**Question.** After a viewer leaves a video, which video appears next in the selected feed? The prediction uses the current video's identity, creator, final watch state and the viewer's training history. This is a first-order model in the current context with a fixed user profile. There is one fitted model.

## 1. What counts as evidence?

Let the source be video $i$ by creator $a$, user $u$, and watch state $s$. Write $v$ for a candidate and $b(v)$ for its creator. A training transition connects consecutive events by the same user when each has a unique timestamp and their gap is in $(0,30]$ minutes. Any timestamp shared by multiple events interrupts the sequence on both sides. Popularity, the user profile and the creator-return calculation still use tied events because they do not need an ordering inside a timestamp.

For valid video duration $d>0$ and nonnegative play time $t$, the watch ratio is $t/d$. A ratio below 0.20 gives **short**, from 0.20 up to 1 gives **partial**, and at least 1 gives **complete**. Invalid or missing measurements give **unknown**. A complete view can include replays. A short view can be an interruption. The 20% threshold is an explicit design choice.

A training event belongs to a cell defined by its state, duration bucket and action. Duration codes 1, 2 and 3 mean up to 7 seconds, over 7 through 18 seconds and over 18 seconds. Code 0 means unknown telemetry. Action code 2 indicates negative feedback, 1 a like or forward and 0 neither. Negative feedback has precedence. These are compressed groups of behavioural features, not labels of a person's intent.

## 2. Reliability from a measurable proxy

For each training event with a full 24-hour observation window, set $Y=1$ if the user has another event from that creator at a strictly later timestamp within 24 hours in the selected feed. Replaying the same video can count. Exclude the final training day as anchor events to prevent right censoring. Return events may occur on that day.

Let $h_c$ of $n_c$ eligible events in cell $c$ have a return. Set $p_0=(1+\sum_c h_c)/(2+\sum_c n_c)$. With a plug-in Beta prior of concentration $s_0=50$ and mean $p_0$, the Bernoulli posterior mean is

$$
r_c=\frac{h_c+s_0p_0}{n_c+s_0},\qquad
w_c=\operatorname{clip}(r_c/p_0,0.25,4).
$$

This follows by adding successes and failures to the two Beta parameters. An unseen cell gives weight one. Clipping bounds the influence of rare groups. The prior is estimated on the same training data, and repeated observations from the same user are dependent. Treat this as a shrinkage estimator. The return rate reflects the exposure policy as well as the viewer. We do not observe a causal measure of preference.

Each training transition adds the weight of its historical **destination** to two transition tables. Separately, every training exposure contributes its own weight to the user–creator profile. At prediction time only the **source** watch state is available. The actual next video and all of its feedback stay hidden until scoring has finished.

## 3. Adaptive estimates and unseen sources

Let $f_v$ count training events for video $v$. Define $F_b=\sum_{v:b(v)=b} f_v$ and $p_v=f_v/\sum_j f_j$ on the training catalogue. Each row total below is denoted by a dot.

| Table | Meaning |
|---|---|
| $H_{ub}$ | Weighted exposures of user $u$ to creator $b$ |
| $A_{asv}$ | Weighted transitions from creator $a$ in state $s$ to video $v$ |
| $N_{isv}$ | Weighted transitions from video $i$ in state $s$ to video $v$ |

First distribute a viewer's creator history across each creator's videos. Then combine this with source creator evidence, and finally with direct video evidence.

$$
U_u(v)=\frac{H_{u,b(v)} f_v / F_{b(v)} + 20p_v}{H_{u\cdot}+20}
$$

$$
B_{uas}(v)=\frac{A_{asv}+20 U_u(v)}{A_{as\cdot}+20}
$$

$$
P(v\mid u,i,a,s)=\frac{N_{isv}+5 B_{uas}(v)}{N_{is\cdot}+5}.
$$

**Why these equations work.** For a weighted count row $C$, background distribution $q$ and strength $\alpha>0$, maximize the penalized log score $\sum_v(C_v+\alpha q_v)\log p_v$ over the probability simplex. The derivative with multiplier $\lambda$ gives $p_v=(C_v+\alpha q_v)/\lambda$. Summing gives $\lambda=\sum_v C_v+\alpha$. Strict concavity for positive background mass gives a unique maximum. This argument permits noninteger evidence. The overlapping tables share observations, so the construction is a sequence of smoothed estimates rather than an independent joint Bayesian likelihood.

The within-creator fractions sum to one for each creator. Consequently $U$, $B$ and $P$ each sum to one. The fraction assigned to a row with mass $m$ is $m/(m+\alpha)$, which increases with $m$. At $m=1$ the direct row contributes 1/6 of the prediction. At $m=45$ it contributes 90%. The three returned mixing coefficients act at successive levels and need not sum to one. The constants 5, 20, 20 and 50 are fixed exploratory choices.

**Worked example.** Suppose ten historical transitions to B carry a learned weight of 0.4 each, while six to C carry 1.5 each. With a background of 0.5 for each, the direct counts are 4 and 9. After smoothing, B receives $6.5/18$ and C receives $11.5/18$. This illustration uses invented weights. If the observed return rates favour short views, the fitted weights can also favour short views.

## 4. Exact sparse Top-K retrieval

1. Select the $K$ most popular training videos and include every video by a creator in the user's weighted history. Rank by $U$ and retain its first $K$.
2. Include every nonzero successor of the relevant creator-state and video-state rows.
3. Rank this union by $P$, breaking ties by higher training popularity then lower video ID.

**Why the shortened search is exact.** Outside the user's creator history, $U$ is proportional to popularity. Any omitted video there already has at least $K$ competitors at or above it under the same total ordering. In step 2, the only modifications to the scaled user distribution are nonnegative additions on included successors. An omitted candidate cannot overtake the retained prefix. The tests also compare sparse and exhaustive rankings on a small catalogue.

Fitting sorts events by user and time, then by user, creator and time for return labels. The main sorting cost for $E$ exposures is $O(E \log E)$. The global prefix is cached. If $L_u$ videos belong to creators in a user profile, its first lookup takes $O((K+L_u)\log K)$ after the global pass. For row support sizes $d_A,d_N$, each subsequent query uses $O((K+d_A+d_N)\log K)$ time. Tables store observed keys only. Popular creators and large user histories can still be expensive.

An unseen source can use its creator, then user history and popularity. A target outside the training catalogue cannot be retrieved. The evaluator counts it as a miss.
