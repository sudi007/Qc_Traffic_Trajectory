"""
stage1_parse.py
===============
Parse the 24-column tracking .txt file into a pandas DataFrame.

Each row is one object detection. Derived geometry columns (centroid,
diagonal, area, aspect ratio) are computed here so all downstream stages
can use them without re-computing.
"""

import numpy as np
import pandas as pd

from config import EXCLUDE_CLASSES


def read_tracking_file(path: str) -> pd.DataFrame:
    """
    Read the 24-column tracking file.

    Column layout (by position):
        parts[0]  = frame number
        parts[1]  = track ID
        parts[2]  = object class label
        parts[-7] = detection confidence
        parts[-4] = x1  (bounding box left)
        parts[-3] = y1  (bounding box top)
        parts[-2] = x2  (bounding box right)
        parts[-1] = y2  (bounding box bottom)

    Negative indices handle variable-length middle columns so the parser
    is robust to any number of columns between position 2 and the last 7.

    Returns
    -------
    pd.DataFrame with columns:
        frame, track_id, class, confidence,
        x1, y1, x2, y2, raw_line,
        w, h, area, cx, cy, diagonal, aspect_ratio

    Raises
    ------
    ValueError if no valid rows are found.
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 24:
                continue
            try:
                rows.append({
                    "frame":      int(parts[0]),
                    "track_id":   int(parts[1]),
                    "class":      parts[2],
                    "confidence": float(parts[-7]),
                    "x1": float(parts[-4]),
                    "y1": float(parts[-3]),
                    "x2": float(parts[-2]),
                    "y2": float(parts[-1]),
                    "raw_line": line,
                })
            except (ValueError, IndexError):
                continue

    if not rows:
        raise ValueError(f"No valid rows found in {path}")

    df = pd.DataFrame(rows)

    # Filter out excluded classes (e.g. pedestrians)
    if EXCLUDE_CLASSES:
        mask    = df["class"].isin(EXCLUDE_CLASSES)
        removed = int(mask.sum())
        if removed > 0:
            excluded_found = sorted(df.loc[mask, "class"].unique())
            df = df[~mask].reset_index(drop=True)
            print(f"  Filtered out {removed:,} detections — "
                  f"excluded classes: {excluded_found}")
    if df.empty:
        raise ValueError(
            f"No valid rows remain in {path} after filtering "
            f"excluded classes: {EXCLUDE_CLASSES}"
        )

    # Derived geometry — used by detection and polynomial stages
    df["w"]            = df["x2"] - df["x1"]
    df["h"]            = df["y2"] - df["y1"]
    df["area"]         = df["w"] * df["h"]
    df["cx"]           = (df["x1"] + df["x2"]) / 2
    df["cy"]           = (df["y1"] + df["y2"]) / 2
    df["diagonal"]     = np.sqrt(df["w"] ** 2 + df["h"] ** 2).clip(lower=1.0)
    df["aspect_ratio"] = (df["w"] / df["h"].replace(0, np.nan)).round(4)

    return df
