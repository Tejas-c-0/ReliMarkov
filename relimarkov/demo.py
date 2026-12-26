"""Generated data for software checks. No download or real user data."""

import numpy as np
import pandas as pd

from .events import DAY, START, VALID_START


def example(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for start, days in [(START, 21), (VALID_START, 4)]:
        for user in range(60):
            for day in range(days):
                author = int(rng.integers(30))
                for step in range(8):
                    video = author * 10 + int(rng.integers(10))
                    t = start + day * DAY + user * 60000 + step * 45000
                    # Construct a positive control: complete plays often precede a
                    # return to this creator. Real logs need not have this property.
                    finished = rng.random() < 0.46
                    play = 20000 if finished else int(rng.integers(500, 14000))
                    rows.append(
                        (
                            user,
                            video,
                            author,
                            t,
                            play,
                            20000,
                            int(finished and rng.random() < 0.2),
                            0,
                            0,
                        )
                    )
                    if not finished or rng.random() > 0.8:
                        author = int(rng.integers(30))
    return pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "video_id",
            "author_id",
            "time_ms",
            "play_time_ms",
            "duration_ms",
            "is_like",
            "is_forward",
            "is_hate",
        ],
    )
