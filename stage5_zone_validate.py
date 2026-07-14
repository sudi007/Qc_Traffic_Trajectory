"""
stage5_validate.py
==================
Validate each split segment using IQR bounds on projection distances.

For each split segment:
  1. Classify corridor (A-B-C etc.)
  2. Split segment at zone boundaries — same pieces as reference (A→B, B→C)
  3. Fit a polynomial to each piece
  4. Project the segment's own points onto that polynomial
  5. Measure average projection distance per piece
  6. Compare against the IQR bounds from Stage 4:
       distance within [lower, upper] → piece PASS
       distance outside              → piece FAIL
  7. ALL pieces PASS → KEEP
     ANY piece FAIL  → DISCARD
     No reference found → UNCLASSIFIED

The key insight: a good vehicle trajectory follows a smooth polynomial
curve, so its own points project closely onto the fitted curve (small
distance). A false-connection segment has an abrupt direction change,
so its points project poorly (large distance) and will fall outside
the IQR bounds of real vehicle trajectories.

Output columns in validation CSV:
    corridor_class          — corridor the segment travelled
    dist_<piece>_px         — projection distance per piece
    check_<piece>           — PASS / FAIL / NO_REF per piece
    length_check            — PASS if all checked pieces pass
    decision                — KEEP / DISCARD / UNCLASSIFIED
"""

import pandas as pd

from config import MIN_SEGMENT_DETECTIONS
from stage3_zones import classify_track
from stage4_reference import (
    _zone_split_indices, _fit_poly_piece, _avg_projection_distance,
)


# ── main validation ───────────────────────────────────────────────────────────

def validate_split_segments_hierarchical(
    corrected_df: pd.DataFrame,
    split_log: pd.DataFrame,
    corridor_boxes: list,
    reference: dict,
    output_dir: str,
) -> tuple:
    """
    Validate each split segment against the IQR projection-distance bounds.

    Returns
    -------
    summary_df : DataFrame — one row per segment with decision
    final_df   : DataFrame — KEEP segments + all good tracks
    """
    if split_log is None or split_log.empty:
        return pd.DataFrame(), corrected_df

    split_tids = set(split_log["original_track_id"].astype(int))
    rows       = []

    for seg_id, g in corrected_df.groupby("corrected_track_id"):
        orig = int(g["track_id"].iloc[0])
        if orig not in split_tids:
            continue

        obj_cls  = str(g["class"].mode().iloc[0])
        g_sorted = g.sort_values("frame").reset_index(drop=True)

        # Too short — discard immediately
        if len(g) < MIN_SEGMENT_DETECTIONS:
            rows.append({
                "corrected_track_id": seg_id,
                "original_track_id":  orig,
                "object_class":       obj_cls,
                "corridor_class":     "too_short",
                "n_detections":       len(g),
                "first_frame":        int(g["frame"].min()),
                "last_frame":         int(g["frame"].max()),
                "length_check":       "FAIL",
                "decision":           "DISCARD",
            })
            continue

        # Classify corridor
        corr_cls, _, _ = classify_track(g_sorted, corridor_boxes)

        row = {
            "corrected_track_id": seg_id,
            "original_track_id":  orig,
            "object_class":       obj_cls,
            "corridor_class":     corr_cls,
            "n_detections":       len(g),
            "first_frame":        int(g["frame"].min()),
            "last_frame":         int(g["frame"].max()),
            "length_check":       None,
            "decision":           "UNCLASSIFIED",
        }

        # Look up reference for this class + corridor.
        # If no direct match, try the reversed corridor string
        # (e.g. "C-B" falls back to checking "B-C" reference in reverse).
        # This handles tracks that travel a known corridor in the opposite
        # direction — they are accepted as KEEP if the reversed corridor
        # has a valid reference entry.
        ref_entry = reference.get(obj_cls, {}).get(corr_cls)
        if not ref_entry:
            reversed_corr = "-".join(corr_cls.split("-")[::-1])
            ref_entry = reference.get(obj_cls, {}).get(reversed_corr)
            if ref_entry:
                corr_cls = reversed_corr   # use reversed corridor for piece lookup
                row["corridor_class"] = corr_cls + "_reversed"
        if not ref_entry:
            rows.append(row)
            continue

        seg_bounds = ref_entry.get("seg_bounds", [])
        if not seg_bounds:
            rows.append(row)
            continue

        # Split segment at zone boundaries — same pieces as reference
        cx_all = g_sorted["cx"].values.astype(float)
        cy_all = g_sorted["cy"].values.astype(float)

        if corridor_boxes:
            boundaries, zone_labels = _zone_split_indices(
                g_sorted, corridor_boxes)
            all_labels  = ["start"] + zone_labels + ["end"]
            piece_names = []
            for k in range(len(boundaries) - 1):
                l0 = all_labels[k]     if k     < len(all_labels) else f"z{k}"
                l1 = all_labels[k + 1] if k + 1 < len(all_labels) else f"z{k+1}"
                piece_names.append(
                    f"{l0}_to_{l1}".upper()
                    .replace("START_TO_", "")
                    .replace("_TO_END", ""))
        else:
            boundaries  = [0, len(g_sorted) - 1]
            piece_names = ["full"]

        # For each piece: fit polynomial, measure projection distance, check IQR
        all_checked = []
        for pi, pb in enumerate(seg_bounds):
            if pi >= len(piece_names):
                break

            pname    = piece_names[pi]
            i0       = boundaries[pi]
            i1       = boundaries[pi + 1] + 1 if pi + 1 < len(boundaries) \
                       else len(g_sorted)
            cx_piece = cx_all[i0:i1]
            cy_piece = cy_all[i0:i1]

            # Fit polynomial to this segment piece
            poly = _fit_poly_piece(cx_piece, cy_piece)
            if poly is None:
                row[f"dist_{pname}_px"]  = None
                row[f"check_{pname}"]    = "NO_REF"
                continue

            # Project segment's own points onto its polynomial
            dist = _avg_projection_distance(cx_piece, cy_piece, poly)
            if dist is None:
                row[f"dist_{pname}_px"]  = None
                row[f"check_{pname}"]    = "NO_REF"
                continue

            row[f"dist_{pname}_px"] = round(float(dist), 2)

            # Compare against IQR bounds from Stage 4
            if pb is None:
                row[f"check_{pname}"] = "NO_REF"
            else:
                passed = pb["lower"] <= dist <= pb["upper"]
                row[f"check_{pname}"] = "PASS" if passed else "FAIL"
                all_checked.append(passed)

        if all_checked:
            length_ok           = all(all_checked)
            row["length_check"] = "PASS" if length_ok else "FAIL"
            row["decision"]     = "KEEP" if length_ok else "DISCARD"

        rows.append(row)

    summary_df = pd.DataFrame(rows) if rows else pd.DataFrame()

    if not summary_df.empty:
        decisions = summary_df["decision"].value_counts().to_dict()
        print(f"  KEEP: {decisions.get('KEEP', 0)}  "
              f"DISCARD: {decisions.get('DISCARD', 0)}  "
              f"UNCLASSIFIED: {decisions.get('UNCLASSIFIED', 0)}")

    # Final df — KEEP segments + all good tracks
    keep_ids = set()
    if not summary_df.empty:
        keep_ids = set(
            summary_df[summary_df["decision"] == "KEEP"]
            ["corrected_track_id"].astype(str))

    final_df = corrected_df[
        corrected_df["corrected_track_id"].astype(str).isin(keep_ids)
        | ~corrected_df["track_id"].isin(split_tids)
    ].copy()

    return summary_df, final_df
