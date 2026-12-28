# ReliMarkov 3.0

**Can a short-video ranker learn when to trust transitions?** We rank five tags for the next recorded group of videos. Videos shown at the same millisecond form one set. The model varies the weight of transitions using recent prediction errors, changes in topic mix, history length and available transition evidence.

[Research report](docs/adaptive-results.md) · [Protocol](docs/adaptive-protocol.md) · [Code](relimarkov/adaptive.py) · [Frozen weights](docs/results/adaptive-weights.json) · [Reproduce](docs/adaptive-reproduce.md) · [Version 2.1](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/v2.1)

## KuaiRec test result

On **518,700 predictions from 1,393 viewers**, the adaptive model improved on all three primary comparisons. **None of the gains reached the required +0.010 NDCG@5.** The simpler variant without recent prediction errors ranked highest. We kept the registered model and reported the negative decision.

| Comparison against the adaptive model (0.413141) | Baseline score | Adaptive gain |
|---|---:|---:|
| Viewer history | 0.404461 | +0.008680 |
| Best fixed weight from calibration | 0.410292 | +0.002849 |
| Shuffled training order | 0.411425 | +0.001716 |
| Without recent prediction errors, descriptive | 0.413589 | −0.000448 |

The test covers August 16–September 5, 2020. We used a deterministic one-in-five sample of viewer IDs in the [KuaiRec](https://kuairec.com/) big matrix. This measures logged exposure ranking. It cannot establish viewer satisfaction. [All 11 ranker scores, intervals and limitations](docs/adaptive-results.md) · [Machine-readable results](docs/results/adaptive-final.json)

## Try 3.0 without a dataset

On Windows, extract the repository ZIP, run **run_windows.cmd** and select **4**. In a terminal from the repository root, use the following commands.

```bash
python -m pip install numpy pandas
python -m relimarkov.adaptive_demo
```

The example holds two topic predictions fixed. When transitions have recently lost, the learned rule gives them 5% weight and ranks Sport first. When they have recently won, their weight rises to 40% and Music ranks first. The topics and probabilities are synthetic. The example illustrates one pair of contexts from the calibrated table.

## Earlier studies on KuaiRand

The [2.1 archive](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/v2.1) preserves the previous experiment. The May 4–8, 2022 window was used once and excluded from 3.0. The following sections document earlier models and tasks.

### Does knowing the previous group's tags help?

**Viewer history alone ranked first on the May 4–8 final test.** We predicted the next group's tags for 224,843 pairs from 974 viewers. The frozen mixture combined 80% viewer history with 20% transition prediction when available.

| Model | Equal-viewer NDCG@5 |
|---|---:|
| B · Viewer history | 0.545356 |
| C2 · Ordered mixture | 0.544293 |
| D2 · Shuffled mixture | 0.543615 |

The mixture lost 0.001063 against history and gained 0.000678 over the shuffled control. Neither reached the required +0.010 improvement. The small benefit of preserving training order did not translate into a better ranking than history alone. The one-time test is complete.

[Six-model results and intervals](docs/group-final.md) · [Frozen protocol](docs/group-tag-protocol.md) · [April selection](docs/group-mixture.md) · [Aggregate JSON](docs/results/group-final.json)

## Earlier creator and video validation

**The model found familiar creators. It struggled with discovery.** Across 2,907 validation queries from 458 viewers, all 104 creator hits in the Top 20 came from viewers who had previously encountered that creator.

| What the list predicts | Target in training | Top-5 hits | Top-20 hits | Hit rate at 20 |
|---|---:|---:|---:|---:|
| Next creator | 2,406 | 41 | 104 | 3.58% |
| Exact next video | 805 | 0 | 0 | 0.00% |

The 95% user bootstrap interval for creator Hit@20 was 2.82%–4.62%. For **91 of the 104 creator hits**, the actual next video was outside the training catalogue. Only **one** creator hit had a matching training transition to that creator. The contribution of the Markov component remains unproven. [Read the results and limitations](docs/results.md).

### Do transitions explain the hits?

The paired creator comparison found **one Top-20 hit gained and two lost** by adding transitions. The same viewer profiles and popularity prior had 105 hits without those rows.

The [tag ranking study](docs/tag-ranking.md) tested whether the previous item's tags predict the next exposure beyond viewer history. Pooled MRR was 0.43971 with history, 0.45072 with ordered transitions and 0.44860 with shuffled training order. The ordered-minus-shuffled interval included zero. **The predefined success criterion was not met.**

[Protocol](docs/tag-ranking-protocol.md) · [Training-only selection](docs/results/tag-selection.json) · [Ranking tables and paired intervals](docs/tag-ranking.md) · [Coverage audit](docs/sparsity.md)

### Why are so few pairs eligible?

The [first-log timestamp check](docs/timestamps.md) found that only 1.43% of tab-1 events had a unique timestamp for the viewer. Two public copies agree on all 5,055,984 first-log timestamps. The official archive comparison remains open. We do not infer viewing order inside ties.

The [group-tag study](docs/group-final.md) keeps tied videos together as one unordered set and predicts the tags of the next set within 30 minutes. Its scores measure the platform's recorded exposures. They cannot tell us what a viewer enjoyed.

## How the earlier creator model works

| Research objective | Implementation |
|---|---|
| **Reliability** | Estimate how often a user encounters the same creator again within a day, given watch duration and feedback. Sparse user estimates borrow information from the population. |
| **Adaptivity** | An event's weight halves every seven days. A transition row with mass $m$ receives a mixing weight of $m/(m+5)$ at the video level. |
| **Generalization** | For unfamiliar videos, combine evidence about the current creator, the viewer's history and catalogue popularity. |

A creator's probability is divided among that creator's videos. A creator with one very likely video can beat a higher-ranked creator whose probability is spread over many videos. The sparse search preserves both rankings without building a dense transition matrix.

## Run the 2.1 creator example

On Windows, extract the project ZIP, open **run_windows.cmd** and choose **1**. The launcher uses a project-local virtual environment and installs NumPy and pandas if needed. Choose **2** to use the KuaiRand-1K CSV folder (original or mapped metadata). Choose **3** for the [sparsity audit](docs/reproduce.md#run-the-sparsity-audit) without training a model.

From a terminal with Python 3.10 or later, run the following commands in the repository root. The demonstration generates its own data.

```bash
python -m pip install .
python -m relimarkov --demo
```

The demo deliberately simulates people staying with a creator after a completed play. Its scores illustrate software behaviour. The [KuaiRand study](docs/reproduce.md) uses separate, real interaction logs.

## Request five recommendations in Python

```python
from relimarkov import ReliMarkov
from relimarkov.demo import example
from relimarkov.events import TRAIN_END

events = example()
model = ReliMarkov().fit(events[events.time_ms < TRAIN_END])

for seconds in (2, 20):
    result = model.recommend(
        user=1, video=25, author=2,
        play_ms=seconds * 1000, duration_ms=20000, k=5,
    )
    print(result["watch_state"], result["mixing_coefficients"])
    print(result["creators"])
    print(result["recommendations"])
```

The creator list contains creator IDs and probabilities. The video list contains video IDs, their creator IDs and joint video probabilities. Probabilities are normalized over the full training catalogue. A five-item list will usually sum to less than one. The model estimates ranking probabilities under a weighted exposure distribution.

## Earlier implementation

| File | What to look for |
|---|---|
| [events.py](relimarkov/events.py) | Time windows, watch states and handling of tied timestamps |
| [sparsity.py](relimarkov/sparsity.py) | Transition coverage and the expected matches after shuffling next items within viewers |
| [model.py](relimarkov/model.py) | Reliability estimates, hierarchical smoothing and exact sparse Top-K search |
| [evaluate.py](relimarkov/evaluate.py) | Ranking metrics, a user-level bootstrap and a creator-return check |
| [Tests](tests/test_relimarkov.py) | Probability normalization, time boundaries, unseen items and agreement with exhaustive ranking |

[Earlier experiments](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/pre-2.0) remain available for historical reference.

Install the study dependencies with `python -m pip install ".[study]"`. Run `python -m unittest discover -s tests -v` to check the implementation locally. No dataset is needed for the tests. Generated files stay under `outputs/`.

## Attribution

Version 3.0 uses [KuaiRec](https://kuairec.com/) by Gao et al. ([CIKM 2022](https://doi.org/10.1145/3511808.3557220)). This project also uses [KuaiRand](https://kuairand.com/) by Gao et al. ([CIKM 2022](https://doi.org/10.1145/3511808.3557624)). The [MIT license](LICENSE) covers this repository's code. Get the data separately from the listed providers.
