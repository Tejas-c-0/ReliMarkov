# ReliMarkov 2.0

**A Python recommender that uses how much of a video someone watched to predict what they will watch next.**

Imagine two viewers leaving the same 30-second video. One leaves after two seconds and the other watches it to the end. ReliMarkov treats these as different contexts. It learns from earlier viewing sequences and can still make a recommendation when the current video has never appeared in training.

[Research results](docs/results.md) · [Mathematics and worked example](docs/method.md) · [Reproduce the study](docs/reproduce.md) · [Earlier research](https://github.com/Tejas-c-0/ReliMarkov/tree/archive/pre-2.0)

## What the model learns

| Research objective | Implementation |
|---|---|
| **Reliability** | Learn how often each watch pattern precedes another encounter with the creator within 24 hours. Use that rate to weight historical evidence. |
| **Adaptivity** | Give direct transitions a share of $m/(m+5)$ when their weighted evidence totals $m$. Sparse rows lean more on broader histories. |
| **Generalization** | Combine the source creator, the viewer's creator history and catalogue popularity to handle an unfamiliar source video. |

A short play is a possible skip. A later encounter with a creator can also reflect the platform's choices. Neither signal proves satisfaction.

## Real-data findings

In the KuaiRand-1K validation period, **12.31% of completed plays** were followed by another encounter with the same creator within 24 hours, compared with **10.08% of short plays**. The observed difference was 2.23 percentage points (95% user bootstrap interval 1.68–2.80). This includes replays and measures what appeared in the feed.

The exact next-video task produced **0 Top-20 hits in 2,907 queries**. Only 805 targets existed in the training catalogue. Just 26 queries had direct training transitions for the same source video and watch state. [See the evidence, limitations and pilot history](docs/results.md).

## Run a small example

On Windows, extract the project ZIP, open **run_windows.cmd** and choose **1**. The launcher uses a project-local virtual environment and installs NumPy and pandas if needed. Choose **2** to use the original KuaiRand-1K CSV folder.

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
    print(result["recommendations"])
```

Each recommendation includes a video ID and its probability under the weighted model. Probabilities are normalized over the full training catalogue. A five-item list will usually sum to less than one. These scores are estimates for ranking, not calibrated probabilities of satisfaction.

## Read the implementation

| File | What to look for |
|---|---|
| [events.py](relimarkov/events.py) | Time windows, watch states and handling of tied timestamps |
| [model.py](relimarkov/model.py) | Reliability estimates, hierarchical smoothing and exact sparse Top-K search |
| [evaluate.py](relimarkov/evaluate.py) | Ranking metrics, a user-level bootstrap and a creator-return check |
| [Tests](tests/test_relimarkov.py) | Probability normalization, time boundaries, unseen items and agreement with exhaustive ranking |

Run `python -m unittest discover -s tests -v` to check the implementation locally. No dataset is needed for the tests. Generated files stay under `outputs/`. The aggregate ZIP excludes raw event rows and individual prediction examples.

## Attribution

This project uses [KuaiRand](https://kuairand.com/) by Gao et al. ([CIKM 2022](https://doi.org/10.1145/3511808.3557624)). The [MIT license](LICENSE) covers this repository's code. Get the data separately from the listed providers.
