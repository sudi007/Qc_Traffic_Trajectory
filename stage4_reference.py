"""
stage4_reference.py
===================
Build a reference model from good (non-faulty) tracks.

For each (vehicle class, corridor direction) group:
  1. Select up to MAX_REFERENCE_TRACKS (25) tracks spread across the recording
  2. Split each track at zone boundaries (A→B, B→C, C→D)
  3. Fit a degree-4 polynomial to each zone piece
  4. Project the track's own points onto that polynomial
  5. Measure average projection distance per piece
  6. Store IQR bounds (5th-95th percentile) on those distances

The IQR bounds are used by stage5_validate.py:
    For each split segment, project its points onto its own polynomial
    per piece and compare the projection distance against these bounds.
    ALL pieces within bounds → KEEP. Any piece outside → DISCARD.

Structure of reference[class][corridor]:
    {
        "curves": [
            {
                "track_id": int,
                "pieces": {
                    "A_to_B": {"px": [...], "py": [...]},
                    "B_to_C": {"px": [...], "py": [...]},
                }
            }, ...
        ],
        "seg_bounds": [
            {
                "name":   "A_to_B",
                "lower":  float,   2nd-percentile projection distance
                "upper":  float,   98th-percentile (min 15px floor) projection distance
                "median": float,
                "n":      int,
            }, ...
        ],
        "n_tracks": int,
    }
"""

import json

import numpy as np
import pandas as pd

from config import (
    POLY_DEGREE, POLY_MIN_FRAMES, ZONE_PROXIMITY_PX,
    MIN_REFERENCE_TRACKS, MAX_REFERENCE_TRACKS,
)

# Minimum upper-bound for IQR validation — prevents overly tight reference
# clusters from discarding legitimate trajectories. Any segment with a
# projection distance below this value is always accepted.
MIN_IQR_UPPER_PX = 15.0
from stage3_zones import (
    classify_track, _point_to_polygon_distance,
)


# ── zone split indices ────────────────────────────────────────────────────────

def _zone_split_indices(g: pd.DataFrame, boxes: list) -> tuple:
    """
    Find where the trajectory enters each corridor zone and return:
        boundaries  : list of row indices [0, idx_A, idx_B, idx_C, last]
        zone_labels : list of zone labels in order touched ['A', 'B', 'C']

    Uses dwell-stable zone detection (same logic as classify_track) so that
    tracks hugging a zone boundary don't produce oscillating splits.
    """
    from stage3_zones import _dwell_stable_zones, MIN_ZONE_DWELL_FRAMES
    g = g.sort_values("frame").reset_index(drop=True)
    n = len(g)

    # Get dwell-stable zone sequence
    stable_zones = _dwell_stable_zones(g, boxes)

    if not stable_zones:
        return [0, n - 1], []

    # For each zone in stable_zones, find the first frame index where
    # the track has been inside it for MIN_ZONE_DWELL_FRAMES frames.
    boundaries  = [0]
    zone_labels = list(stable_zones)
    seen        = set()

    candidate = None
    streak     = 0
    for i, row in g.iterrows():
        hit = None
        for b in boxes:
            if _point_to_polygon_distance(
                    float(row["cx"]), float(row["cy"]), b) <= ZONE_PROXIMITY_PX:
                hit = b["label"]
                break

        if hit == candidate:
            streak += 1
        else:
            candidate = hit
            streak     = 1

        if hit and streak == MIN_ZONE_DWELL_FRAMES and hit not in seen:
            if i > 0:
                # Boundary is at the START of the dwell window
                boundaries.append(max(0, i - MIN_ZONE_DWELL_FRAMES + 1))
            seen.add(hit)

    last = n - 1
    if boundaries[-1] != last:
        boundaries.append(last)

    return sorted(set(boundaries)), zone_labels


# ── polynomial fitting ────────────────────────────────────────────────────────

def _fit_poly_piece(cx_seg, cy_seg, degree: int = POLY_DEGREE) -> dict | None:
    """
    Fit a degree-N parametric polynomial to one zone piece.

    Parameters
    ----------
    cx_seg, cy_seg : centroid x and y arrays for this piece

    Returns
    -------
    dict {"px": list, "py": list} — polynomial coefficients
    or None if fitting fails.
    """
    cx_seg = np.asarray(cx_seg, dtype=float)
    cy_seg = np.asarray(cy_seg, dtype=float)
    n      = len(cx_seg)

    if n < 2:
        return None

    deg = min(degree, n - 1)
    t   = np.linspace(0.0, 1.0, n)

    try:
        px = np.polyfit(t, cx_seg, deg).tolist()
        py = np.polyfit(t, cy_seg, deg).tolist()
    except (np.linalg.LinAlgError, ValueError):
        return None

    return {"px": px, "py": py}


def _avg_projection_distance(cx_seg, cy_seg, poly: dict,
                              n_eval: int = 200) -> float | None:
    """
    Project every point in a zone piece onto its fitted polynomial curve
    and return the average distance.

    This measures how closely the actual detection points follow the
    fitted curve — a good fit gives a small distance, a poor fit (e.g.
    two merged vehicles) gives a large distance.

    Parameters
    ----------
    cx_seg, cy_seg : centroid arrays for one zone piece
    poly           : {"px": [...], "py": [...]}

    Returns
    -------
    float — average projection distance in pixels, or None if empty.
    """
    cx_seg = np.asarray(cx_seg, dtype=float)
    cy_seg = np.asarray(cy_seg, dtype=float)
    if len(cx_seg) == 0:
        return None

    t        = np.linspace(0.0, 1.0, n_eval)
    cx_curve = np.polyval(poly["px"], t)
    cy_curve = np.polyval(poly["py"], t)

    distances = []
    for i in range(len(cx_seg)):
        d = float(np.min(np.sqrt(
            (cx_curve - cx_seg[i])**2 + (cy_curve - cy_seg[i])**2)))
        distances.append(d)

    return float(np.mean(distances)) if distances else None


def fit_track_pieces(g: pd.DataFrame, boxes: list) -> dict | None:
    """
    Split one track at zone boundaries, fit a polynomial to each piece,
    and measure average projection distance for that piece.

    Returns
    -------
    dict:
        "pieces": {
            "A_to_B": {
                "px":   [...],   polynomial coefficients for x(t)
                "py":   [...],   polynomial coefficients for y(t)
                "dist": float,   avg projection distance of this track's
                                 own points onto its own curve (pixels)
            },
            "B_to_C": {...},
            ...
        }
    or None if track is too short or fitting fails.
    """
    g = g.sort_values("frame").reset_index(drop=True)
    if len(g) < POLY_MIN_FRAMES:
        return None

    cx = g["cx"].values.astype(float)
    cy = g["cy"].values.astype(float)

    if boxes:
        boundaries, zone_labels = _zone_split_indices(g, boxes)
        all_labels = ["start"] + zone_labels + ["end"]
        piece_names = []
        for k in range(len(boundaries) - 1):
            l0 = all_labels[k]     if k     < len(all_labels) else f"z{k}"
            l1 = all_labels[k + 1] if k + 1 < len(all_labels) else f"z{k+1}"
            piece_names.append(f"{l0}_to_{l1}".upper().replace("START_TO_", "")
                               .replace("_TO_END", ""))
    else:
        boundaries  = [0, len(g) - 1]
        piece_names = ["full"]

    pieces = {}
    for k in range(len(boundaries) - 1):
        i0   = boundaries[k]
        i1   = boundaries[k + 1] + 1
        poly = _fit_poly_piece(cx[i0:i1], cy[i0:i1])
        if poly is None:
            continue
        dist = _avg_projection_distance(cx[i0:i1], cy[i0:i1], poly)
        pieces[piece_names[k]] = {
            "px":   poly["px"],
            "py":   poly["py"],
            "dist": round(float(dist), 2) if dist is not None else None,
        }

    return {"pieces": pieces} if pieces else None


# ── representative track selection ───────────────────────────────────────────

def _select_representative(track_ids: list,
                            df: pd.DataFrame,
                            n: int = MAX_REFERENCE_TRACKS) -> list:
    """Pick up to n tracks spread evenly across the recording period."""
    if len(track_ids) <= n:
        return track_ids
    first_frames = {
        tid: int(df[df["track_id"] == tid]["frame"].min())
        for tid in track_ids
    }
    sorted_tids = sorted(track_ids, key=lambda t: first_frames[t])
    step        = max(1, len(sorted_tids) // n)
    return sorted_tids[::step][:n]


# ── reference building ────────────────────────────────────────────────────────

def build_hierarchical_reference(non_faulty_df: pd.DataFrame,
                                   corridor_boxes: list) -> tuple:
    """
    Build the polynomial curve reference from good tracks.

    For each (class, corridor) group selects up to 25 tracks,
    fits a polynomial to each zone piece (A→B, B→C, C→D),
    and stores the coefficients.

    Returns
    -------
    reference    : dict  — polynomial curves per (class, corridor)
    selected_ids : set   — track IDs used (excluded from test dataset)
    """
    reference:    dict = {}
    selected_ids: set  = set()

    if non_faulty_df.empty or not corridor_boxes:
        print("  No corridor boxes or no good tracks — reference is empty")
        return reference, selected_ids

    print(f"  Fitting polynomials to "
          f"{non_faulty_df['track_id'].nunique()} good tracks...")

    # Classify every good track and fit its polynomials
    classified = []
    for tid, g in non_faulty_df.groupby("track_id"):
        obj_cls = str(g["class"].mode().iloc[0])
        corridor_cls, _, _ = classify_track(g, corridor_boxes)
        if corridor_cls == "unclassified":
            continue

        track_fit = fit_track_pieces(g, corridor_boxes)
        if track_fit is None or not track_fit["pieces"]:
            continue

        classified.append({
            "track_id":      int(tid),
            "object_class":  obj_cls,
            "corridor_class": corridor_cls,
            "pieces":        track_fit["pieces"],
            "n_detections":  len(g),
        })

    if not classified:
        print("  No tracks could be classified — reference is empty")
        return reference, selected_ids

    grp_df = pd.DataFrame(classified)

    for obj_cls, obj_grp in grp_df.groupby("object_class"):
        reference[obj_cls] = {}
        for corr_cls, grp in obj_grp.groupby("corridor_class"):
            tids = grp["track_id"].tolist()
            if len(tids) < MIN_REFERENCE_TRACKS:
                continue

            selected = _select_representative(tids, non_faulty_df)
            selected_ids.update(selected)

            # Build list of curve dicts — one per selected track
            curves = []
            for tid in selected:
                row = grp[grp["track_id"] == tid]
                if row.empty:
                    continue
                r = row.iloc[0]
                curves.append({
                    "track_id": int(tid),
                    "pieces":   r["pieces"],
                })

            if not curves:
                continue

            # ── Compute IQR bounds on projection distances per piece ───────────
            # For each zone piece, collect all 25 tracks' projection distances
            # and compute 5th-95th percentile bounds.
            # Stage 5 uses these bounds to decide KEEP/DISCARD.
            all_piece_names = list(curves[0]["pieces"].keys())
            seg_bounds = []
            for pname in all_piece_names:
                dists = [
                    c["pieces"][pname]["dist"]
                    for c in curves
                    if pname in c["pieces"]
                    and c["pieces"][pname]["dist"] is not None
                ]
                if len(dists) >= MIN_REFERENCE_TRACKS:
                    seg_bounds.append({
                        "name":   pname,
                        "lower":  round(float(np.percentile(dists,  2)), 2),
                        "upper":  round(max(float(np.percentile(dists, 98)), MIN_IQR_UPPER_PX), 2),
                        "median": round(float(np.median(dists)),         2),
                        "n":      len(dists),
                    })
                else:
                    seg_bounds.append(None)

            reference[obj_cls][corr_cls] = {
                "curves":     curves,
                "seg_bounds": seg_bounds,
                "n_tracks":   len(curves),
                "corridor":   corr_cls,
            }
            print(f"    {obj_cls} | {corr_cls} : "
                  f"{len(curves)} tracks | "
                  f"{len(all_piece_names)} pieces | "
                  f"IQR on projection distances stored")

    total = sum(len(v) for v in reference.values())
    print(f"\n  Reference built: {len(reference)} classes | "
          f"{total} (class, corridor) groups | "
          f"{len(selected_ids)} tracks used")
    return reference, selected_ids


def save_hierarchical_reference(reference: dict, output_path: str) -> None:
    """Save reference to JSON."""
    def _serial(obj):
        if isinstance(obj, np.ndarray):  return obj.tolist()
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        raise TypeError(type(obj))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(reference, f, indent=2, default=_serial)
    print(f"  → {output_path}")
