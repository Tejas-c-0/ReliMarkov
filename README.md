![ReliMarkov 3.0 • Adaptive tag ranking for short videos](docs/assets/relimarkov.svg)

<p align="center">
  <a href="#try-the-demo"><strong>Try the demo</strong></a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/adaptive-results.md">Research report</a> ·
  <a href="docs/adaptive-reproduce.md">Reproduce the study</a>
</p>

## When should a short-video feed trust the latest topic?

Imagine a viewer whose feed usually shows sports. The last few videos are about music. **Which topic should the model rank first for the next group of videos?**

ReliMarkov combines a viewer’s topic history with patterns learned from what usually follows the current tags. It adjusts the balance for each prediction and ranks **five tags** for the next recorded group within 30 minutes.

| Dataset | Predictions | Viewers | What we learned |
|---|---:|---:|---|
| [KuaiRec · 3.0](docs/adaptive-results.md) | 518,700 | 1,393 | Adaptive weighting beat all three controls by small margins. |
| [KuaiRand-1K · 2.1](docs/group-final.md) | 224,843 | 974 | Viewer history alone beat the fixed blend. |

Both studies predict **what the platform showed**. The logs cannot tell us whether the viewer enjoyed it. Neither study met its prespecified success rule.

## Try the demo

Run a small example with **Python 3.10+**. It uses synthetic topics and the [published weights](docs/results/adaptive-weights.json). No dataset or GPU is needed.

**Windows** · [Download the ZIP](https://github.com/Tejas-c-0/ReliMarkov/archive/refs/heads/main.zip), extract it, open `run_windows.cmd` and choose **4**.

**Terminal** · Run these commands from the folder where you want to keep the project.

```bash
git -c core.autocrlf=false clone https://github.com/Tejas-c-0/ReliMarkov.git
cd ReliMarkov
python -m pip install .
python -m relimarkov.adaptive_demo
```

The [demo](relimarkov/adaptive_demo.py) holds both topic predictions constant. Only the recent performance of transitions changes.

| Previous 20 predictions | History weight | Transition weight | Top tag | Score |
|---|---:|---:|---|---:|
| History ranked better | 95% | 5% | 🏀 Sport | 0.326 |
| Transitions ranked better | 60% | 40% | 🎵 Music | 0.336 |

## How it works

**1. Keep tied videos together.** In the [first KuaiRand log](docs/timestamps.md), just 1.43% of tab-1 events had a timestamp unique to that viewer. We group videos recorded at the same millisecond so file order cannot create artificial transitions. Each tagged video gets equal weight, split evenly across its tags.

**2. Make two predictions.** A viewer history model **B** gives recent topics more weight, with a three-day half-life. A first-order Markov model **T** uses the current group’s tags to look up what typically followed them in training. If there is no transition evidence, the model uses history alone.

**3. Choose the blend.** Four yes/no questions select one of 16 weights learned during calibration. The table stays fixed during testing.

| Signal | Question at prediction time |
|---|---|
| Recent performance | Did transitions beat history across up to 20 resolved predictions? |
| Topic shift | Do the profiles with 30-minute and three-day half-lives differ substantially? |
| History depth | Does the viewer have enough recent history after time decay? |
| Transition support | How much training evidence supports the current tags? |

**4. Rank the tags.** For each tag, combine the two scores using the selected transition weight $w$, then return the five highest scores.

$$
P = (1-w)B + wT
$$

[Model code](relimarkov/adaptive.py) · [Group construction](relimarkov/group_tags.py) · [Thresholds and calibration](docs/adaptive-protocol.md)

## Results

On the **August 16–September 5, 2020** KuaiRec test, the adaptive model scored **0.413141 NDCG@5**. This metric rewards putting relevant tags near the top of the list. We average each viewer’s scores first, so frequent viewers do not dominate the result.

![KuaiRec NDCG@5 gains over history, fixed weighting and shuffled order. All three intervals are above zero and below the 0.010 target.](docs/assets/gains.svg)

| Comparison model | NDCG@5 | Adaptive gain | Paired 95% interval |
|---|---:|---:|---:|
| Viewer history | 0.404461 | +0.008680 | +0.007949 to +0.009411 |
| Best fixed blend (20% transitions) | 0.410292 | +0.002849 | +0.002420 to +0.003281 |
| Shuffled training order | 0.411425 | +0.001716 | +0.001385 to +0.002069 |
| Without recent errors* | 0.413589 | −0.000448 | −0.000742 to −0.000164 |

\* The last row is a secondary comparison. The simpler variant ranked highest, suggesting that tracking recent errors added little value here.

**Decision.** Each primary gain had to reach +0.010, with its 95% interval above zero. All three gains were positive, but even the largest fell short. Intervals use 10,000 paired viewer bootstrap samples.

**Who benefited?** In a [post-hoc analysis](docs/adaptive-sensitivity.md), gains over history were larger for KuaiRec small-matrix members (+0.0166) than nonmembers (+0.0066). The cause is unknown. All predictions came from the big matrix.

[All 11 scores and limitations](docs/adaptive-results.md) · [Aggregate JSON](docs/results/adaptive-final.json) · [Earlier studies and creator demo](docs/earlier-studies.md)

## Explore the code

| Goal | Start here |
|---|---|
| Understand the study design | [Protocol](docs/adaptive-protocol.md) and [frozen weight table](docs/results/adaptive-weights.json) |
| Follow a prediction | [Demo](relimarkov/adaptive_demo.py) → [adaptive scoring](relimarkov/adaptive.py) → [evaluation](relimarkov/adaptive_study.py) |
| Check the implementation | [Tests](tests/) for time boundaries, missing tags, ranking and calibration |
| Reproduce the published study | [Pinned inputs, Python environment and commands](docs/adaptive-reproduce.md) |
| Explore previous versions | [KuaiRand 2.1](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/v2.1) and [early experiments](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/pre-2.0) |

NumPy handles scoring and resampling, pandas processes the logs, and PyArrow reads the study’s Parquet files. To run the tests from the repository root without downloading either dataset, use

```bash
python -m pip install ".[study]"
python -m unittest discover -s tests -v
```

## Data and license

The [MIT license](LICENSE) covers the code. Obtain the datasets separately under their providers’ terms.

- [KuaiRec](https://kuairec.com/) · Gao et al., [CIKM 2022](https://doi.org/10.1145/3511808.3557220)
- [KuaiRand](https://kuairand.com/) · Gao et al., [CIKM 2022](https://doi.org/10.1145/3511808.3557624)
