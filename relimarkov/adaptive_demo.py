"""Show how recent performance changes a prediction, without downloading data."""

import json
from pathlib import Path

import numpy as np

from .adaptive import choose, mix
from .group_tags import top5


def main():
    path = Path(__file__).resolve().parents[1] / "docs/results/adaptive-weights.json"
    table = json.loads(path.read_text(encoding="utf-8"))["kuairec"]["adaptive"]
    tags = np.array(["Sport", "Film", "Music", "Food", "Travel", "Science"])
    b = np.array([0.34, 0.25, 0.14, 0.12, 0.10, 0.05])
    t = np.array([0.05, 0.1, 0.63, 0.10, 0.09, 0.03])
    print("ReliMarkov 3.0 | Synthetic topics and probabilities, published weights")
    print("Both cases have drift 0.12, history mass 30 and transition support 2,000.")
    for advantage in (-0.25, 0.25):
        w = choose(table, advantage, 0.12, 30, 2000)
        prediction = mix(b, t, w)
        ranks = top5(prediction[None, :])[0]
        print(f"\nPrevious 20 predictions  T minus B = {advantage:+.2f}")
        print(f"Transition weight {w:.0%}   History weight {1 - w:.0%}")
        for i in ranks:
            print(f"  {tags[i]:8s}  {prediction[i]:.3f}")


if __name__ == "__main__":
    main()
