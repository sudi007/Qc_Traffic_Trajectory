"""
stage5_validate.py
==================
Validate the segments produced by splitting and decide which to keep.

A correct split separates one merged track into two (or more) *real* object
trajectories. Each resulting segment is then validated and either KEPT or
DISCARDed. Two validation modes are supported:

  LENGTH MODE (model=None, default)
    KEEP    — segment has >= MIN_SEGMENT_DETECTIONS detections (a real path)
    DISCARD — fewer detections (a noise fragment left at a cut)

  POLYNOMIAL MODE (model=<reference from poly_model.build_reference>)
    The method described in the academic brief: each split half is fit
    point-by-point with a degree-4 polynomial and KEPT only if its residual is
    within the threshold learned from genuine non-faulty trajectories — i.e. the
    half "fits a good trajectory". Halves that cannot be fit by one smooth curve
    (or are too short to fit) are DISCARDed.

This is the step the brief refers to as "find out if any of the split
trajectories are good and keep them". The downstream `final_df` it returns is
what visualization / counting should consume.
"""

import pandas as pd

from config import MIN_SEGMENT_DETECTIONS
from models import fits_model


def validate_split_segments(corrected_df: pd.DataFrame,
                            split_log: pd.DataFrame,
                            output_dir: str = None,
                            model: dict = None) -> tuple:
    """
    Validate each split segment and build the final cleaned dataset.

    Parameters
    ----------
    corrected_df : DataFrame with a 'corrected_track_id' column (post-split).
    split_log    : detected false connections (original_track_id column).
    model        : optional degree-4 reference model from poly_model. When given,
                   each split half is KEPT/DISCARDed by polynomial goodness-of-fit
                   (the brief's method); otherwise the length rule is used.

    Returns
    -------
    summary_df : one row per split segment with a KEEP/DISCARD decision.
    final_df   : all unsplit tracks + all KEEP segments — the cleaned output.
    """
    if split_log is None or split_log.empty:
        return pd.DataFrame(), corrected_df

    split_tids = set(split_log["original_track_id"].astype(int))
    rows = []

    for seg_id, g in corrected_df.groupby("corrected_track_id"):
        orig = int(g["track_id"].iloc[0])
        if orig not in split_tids:
            continue   # only report segments that came from a split

        n = len(g)
        residual = None
        if model is not None:
            keep, residual = fits_model(g, model)
            decision = "KEEP" if keep else "DISCARD"
            if keep:
                reason = f"fits_poly (resid={residual:.0f} <= {model['max_thresh']:.0f})"
            elif residual is None:
                reason = f"too_short ({n} < poly min)"
            else:
                reason = f"poor_fit (resid={residual:.0f} > {model['max_thresh']:.0f})"
        else:
            decision = "KEEP" if n >= MIN_SEGMENT_DETECTIONS else "DISCARD"
            reason   = ("ok" if decision == "KEEP"
                        else f"too_short ({n} < {MIN_SEGMENT_DETECTIONS})")
        rows.append({
            "corrected_track_id": int(seg_id),
            "original_track_id":  orig,
            "object_class":       str(g["class"].mode().iloc[0]),
            "n_detections":       n,
            "max_residual":       (round(residual, 1) if residual is not None else None),
            "first_frame":        int(g["frame"].min()),
            "last_frame":         int(g["frame"].max()),
            "decision":           decision,
            "reason":             reason,
        })

    summary_df = pd.DataFrame(rows) if rows else pd.DataFrame()

    if not summary_df.empty:
        d = summary_df["decision"].value_counts().to_dict()
        print(f"  KEEP: {d.get('KEEP', 0)}  DISCARD: {d.get('DISCARD', 0)}")

    # Final cleaned dataset: every unsplit track + every KEPT split segment.
    keep_ids = set()
    if not summary_df.empty:
        keep_ids = set(summary_df[summary_df["decision"] == "KEEP"]
                       ["corrected_track_id"].astype(int))

    final_df = corrected_df[
        corrected_df["corrected_track_id"].astype(int).isin(keep_ids)
        | ~corrected_df["track_id"].isin(split_tids)
    ].copy()

    return summary_df, final_df
