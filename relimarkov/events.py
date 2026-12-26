"""Chronological event preparation. Times are UTC epoch milliseconds."""

from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86_400_000
GAP = 30 * 60_000
START = 1649347200000  # April 8, 2022, UTC+8
TRAIN_END = START + 21 * DAY  # exclusive
VALID_START = TRAIN_END + DAY
END = VALID_START + 4 * DAY  # May 4, UTC+8, exclusive
LOGS = ("log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv")
META = "video_features_basic_1k.csv"
FIELDS = [
    "user_id",
    "video_id",
    "time_ms",
    "play_time_ms",
    "duration_ms",
    "is_like",
    "is_forward",
    "is_hate",
]


def watch_state(play_ms, duration_ms):
    """Four mutually exclusive states, including incomplete telemetry."""
    if pd.isna(play_ms) or pd.isna(duration_ms) or duration_ms <= 0 or play_ms < 0:
        return "unknown"
    if play_ms >= duration_ms:
        return "complete"
    return "short" if play_ms < 0.20 * duration_ms else "partial"


def read_kuairand(directory, tab=1, metadata=None):
    """Read the standard logs. Assume one CSV record per physical line."""
    root = Path(directory)
    frames = []
    for filename in LOGS:
        path = root / filename
        print(f"Scanning timestamps in {filename}", flush=True)
        times = pd.read_csv(path, usecols=["time_ms"], skip_blank_lines=False).time_ms
        mask = times.ge(START) & times.lt(END)
        skip = np.flatnonzero(~mask.to_numpy()) + 1
        expected = int(mask.sum())
        del times, mask
        parsed = 0
        for chunk in pd.read_csv(
            path,
            usecols=FIELDS + ["tab"],
            skiprows=skip,
            skip_blank_lines=False,
            chunksize=200_000,
        ):
            parsed += len(chunk)
            if not (chunk.time_ms.ge(START) & chunk.time_ms.lt(END)).all():
                raise ValueError("Log window mismatch. Check CSV record boundaries.")
            part = chunk.loc[chunk.tab.eq(tab), FIELDS]
            if len(part):
                frames.append(part.copy())
        if parsed != expected:
            raise ValueError("Timestamp scan and log row counts disagree.")
    if not frames:
        raise ValueError(f"No events for tab {tab}")
    df = pd.concat(frames, ignore_index=True)
    del frames
    needed = pd.Index(df.video_id.unique())
    print("Matching creator IDs", flush=True)
    matched = []
    for part in pd.read_csv(
        Path(metadata) if metadata else root / META,
        usecols=["video_id", "author_id"],
        chunksize=250_000,
    ):
        matched.append(part.loc[part.video_id.isin(needed)])
    meta = pd.concat(matched).drop_duplicates()
    return df.merge(meta, on="video_id", how="left", validate="many_to_one")


def prepare(raw):
    """Ambiguous timestamps break both adjacent transitions. No imputed ordering."""
    df = raw[FIELDS + ["author_id"]].copy()
    if df.empty:
        raise ValueError("No input events")
    for name in ("user_id", "video_id", "author_id", "time_ms"):
        x = pd.to_numeric(df[name], errors="raise")
        if x.isna().any() or (x < 0).any() or (x % 1 != 0).any():
            raise ValueError(f"Invalid or missing {name}")
        df[name] = x.astype("int64")
    if not df.time_ms.between(START, END - 1).all():
        raise ValueError("Only training, buffer and validation events allowed")
    for flag in ("is_like", "is_forward", "is_hate"):
        if not df[flag].isin([0, 1]).all():
            raise ValueError(f"Invalid flag {flag}")
    if df.drop_duplicates(["video_id", "author_id"]).video_id.duplicated().any():
        raise ValueError("Inconsistent video creator")
    df = df.sort_values(["user_id", "time_ms"], kind="stable").reset_index(drop=True)
    play = pd.to_numeric(df.play_time_ms, errors="raise").astype(float)
    duration = pd.to_numeric(df.duration_ms, errors="raise").astype(float)
    if np.isinf(play).any() or np.isinf(duration).any():
        raise ValueError("Infinite watch measurements")
    known = (duration > 0) & (play >= 0)
    state = np.select(
        [~known, play >= duration, play < 0.2 * duration],
        ["unknown", "complete", "short"],
        default="partial",
    )
    df["state"] = pd.Categorical(state)
    length = np.select(
        [~known, duration <= 7000, duration <= 18000], [0, 1, 2], default=3
    )
    action = np.select(
        [df.is_hate.eq(1), df.is_like.eq(1) | df.is_forward.eq(1)], [2, 1], default=0
    )
    # Only historical targets receive this composite feature. Source states use play alone.
    # Encode repeated cell names once to keep large logs compact.
    labels = [
        f"{name}_{bucket}_{flag}"
        for name in df.state.cat.categories
        for bucket in range(4)
        for flag in range(3)
    ]
    codes = 12 * df.state.cat.codes.to_numpy() + 3 * length + action
    df["cell"] = pd.Categorical.from_codes(codes, categories=labels)
    unique = ~df.duplicated(["user_id", "time_ms"], keep=False)
    gap = df.time_ms.diff()
    pair = (
        unique
        & unique.shift(fill_value=False)
        & df.user_id.eq(df.user_id.shift())
        & gap.between(1, GAP)
    )
    df["singleton"] = unique
    df["pair"] = pair
    return df


def transition_rows(df, start, end):
    """Select by target time. Source features are from the preceding row only."""
    pos = np.flatnonzero(
        (df.pair & df.time_ms.ge(start) & df.time_ms.lt(end)).to_numpy()
    )
    if not len(pos):
        raise ValueError("No valid transitions in the selected window")
    src = df.iloc[pos - 1]
    tgt = df.iloc[pos]
    return pd.DataFrame(
        {
            "user": src.user_id.to_numpy(),
            "source": src.video_id.to_numpy(),
            "author": src.author_id.to_numpy(),
            "state": src.state.to_numpy(),
            "target": tgt.video_id.to_numpy(),
            "target_author": tgt.author_id.to_numpy(),
            "target_cell": tgt.cell.to_numpy(),
            "target_state": tgt.state.to_numpy(),
        }
    )
