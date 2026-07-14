"""
stage3_zones.py
===============
Load corridor zone polygons drawn on the camera frame and classify
each track according to which zones it passes through and in what order.

The zones are drawn once using draw_corridor_boxes() (in stage6_evaluate.py)
and saved to corridor_boxes.json in the pipeline output folder.

Fix applied
-----------
Zone oscillation fix: a zone transition is only recorded when the track
has spent at least MIN_ZONE_DWELL_FRAMES consecutive detections inside
the new zone. This prevents boundary-hugging tracks from bouncing
B→C→B→C→... and producing unresolvable corridor strings.
"""

import json
import os

import numpy as np
import pandas as pd

from config import ZONE_PROXIMITY_PX

# Minimum consecutive detections inside a zone before it counts as "entered".
# Raise this if you still see oscillation; lower it for very sparse tracks.
MIN_ZONE_DWELL_FRAMES = 4


# ── zone loading ──────────────────────────────────────────────────────────────

def load_corridor_boxes(output_dir: str) -> list:
    """Load corridor_boxes.json. Returns empty list if file not found."""
    path = os.path.join(output_dir, "corridor_boxes.json")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── geometry helpers ──────────────────────────────────────────────────────────

def zone_points(zone: dict) -> np.ndarray:
    """Return zone polygon vertices as (N, 2) float array."""
    pts = zone.get("points", [])
    if not pts:
        x, y = zone.get("x", 0), zone.get("y", 0)
        w, h = zone.get("w", 1), zone.get("h", 1)
        pts  = [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
    return np.array(pts, dtype=float)


def _point_to_segment_distance(px, py, ax, ay, bx, by) -> float:
    """Minimum distance from point (px,py) to segment (ax,ay)-(bx,by)."""
    ab = np.array([bx - ax, by - ay], dtype=float)
    ap = np.array([px - ax, py - ay], dtype=float)
    denom = np.dot(ab, ab)
    if denom == 0:
        return float(np.linalg.norm(ap))
    t   = float(np.clip(np.dot(ap, ab) / denom, 0, 1))
    prj = np.array([ax, ay]) + t * ab
    return float(np.linalg.norm(np.array([px, py]) - prj))


def _point_to_polygon_distance(cx: float, cy: float, zone: dict) -> float:
    """
    Distance from point to zone polygon.
    Returns 0.0 if the point is inside the polygon.
    """
    pts = zone_points(zone)
    if len(pts) < 3:
        return float("inf")

    n, inside = len(pts), False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > cy) != (yj > cy) and
                cx < (xj - xi) * (cy - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    if inside:
        return 0.0

    min_d = float("inf")
    for i in range(n):
        d = _point_to_segment_distance(
            cx, cy,
            float(pts[i][0]), float(pts[i][1]),
            float(pts[(i+1) % n][0]), float(pts[(i+1) % n][1]),
        )
        min_d = min(min_d, d)
    return min_d


def point_in_zone(cx: float, cy: float, zone: dict,
                  proximity_px: float = ZONE_PROXIMITY_PX) -> bool:
    """True if point is inside or within proximity_px of the zone polygon."""
    return _point_to_polygon_distance(cx, cy, zone) <= proximity_px


# ── zone label sequence compression ──────────────────────────────────────────

def _compress_zone_labels(labels: list) -> str:
    """
    Collapse consecutive repeated labels.
    ['A','A','B','B','B','C'] → 'A-B-C'
    """
    if not labels:
        return ""
    out = [labels[0]]
    for lbl in labels[1:]:
        if lbl != out[-1]:
            out.append(lbl)
    return "-".join(str(x) for x in out)


def _dwell_stable_zones(g: pd.DataFrame, boxes: list,
                        dwell: int = MIN_ZONE_DWELL_FRAMES) -> list:
    """
    Build a zone-visit sequence that ignores brief boundary crossings.

    For each detection we find which zone (if any) it is inside.
    A zone is only appended to the sequence once the track has spent
    at least `dwell` consecutive frames inside it — this suppresses
    the B→C→B→C oscillation caused by tracks hugging a zone boundary.

    Returns a list of zone labels in visit order (consecutive duplicates
    already removed), e.g. ['A', 'B', 'C'].
    """
    g = g.sort_values("frame").reset_index(drop=True)

    # Per-row: which zone (first match) is this detection inside?
    row_zones = []
    for _, row in g.iterrows():
        hit = None
        for b in boxes:
            if point_in_zone(float(row["cx"]), float(row["cy"]), b):
                hit = b["label"]
                break
        row_zones.append(hit)   # None if outside every zone

    # Dwell filter: only commit to a zone after `dwell` consecutive frames
    committed  = []   # final committed sequence
    candidate  = None
    streak      = 0

    for lbl in row_zones:
        if lbl is None:
            # Outside all zones — reset streak but keep committed sequence
            candidate = None
            streak     = 0
            continue

        if lbl == candidate:
            streak += 1
        else:
            candidate = lbl
            streak     = 1

        if streak >= dwell:
            # Commit this zone if it differs from the last committed one
            if not committed or committed[-1] != lbl:
                committed.append(lbl)

    return committed


# ── track classification ──────────────────────────────────────────────────────

def classify_track(g: pd.DataFrame, boxes: list):
    """
    Classify a track by the corridor it follows.

    Uses dwell-stable zone detection to avoid oscillation artefacts.

    Returns
    -------
    corridor_class : str  e.g. "A-B-C-D"
    entry_box      : str  label of first zone touched
    exit_box       : str  label of last zone touched
    """
    if not boxes:
        return "unclassified", None, None

    touched = _dwell_stable_zones(g, boxes)

    if not touched:
        return "unclassified", None, None

    corridor_class = _compress_zone_labels(touched)
    return corridor_class, str(touched[0]), str(touched[-1])
