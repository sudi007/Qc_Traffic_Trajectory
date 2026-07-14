"""
stage2_detect_split.py
======================
File writers used by the pipeline (detection itself lives in
split_trajectory.py). These turn the in-memory results into the on-disk
deliverables required by the brief:

    write_txt          — write tracks back in the original 24-column format
    write_non_faulty   — tracks with no detected false connection
    write_test_dataset — balanced valid + known-faulty test dataset
"""

import os

import numpy as np
import pandas as pd

from config import GROUND_TRUTH_FAULTY


def write_txt(rows_df: pd.DataFrame, output_path: str,
              id_col: str = "corrected_track_id") -> None:
    """
    Write rows back to the original 24-column tracking format.
    Column 2 (track ID) is replaced with the value from id_col.
    Requires the 'raw_line' column (present when df came from read_tracking_file).
    """
    if "raw_line" not in rows_df.columns:
        raise ValueError("rows_df is missing 'raw_line' column — "
                         "ensure the DataFrame came from read_tracking_file().")
    lines = []
    for _, row in rows_df.sort_values(["frame", id_col]).iterrows():
        parts    = row["raw_line"].split()
        parts[1] = str(int(row[id_col]))
        lines.append(" ".join(parts))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  → {output_path}  ({len(rows_df):,} rows)")


def write_non_faulty(df: pd.DataFrame, split_log: pd.DataFrame,
                     output_path: str, segment_name: str = "") -> pd.DataFrame:
    """
    Write the GOOD tracks — the clean "good trajectory" set used to build the
    reference and as the non-faulty deliverable.

    Excludes BOTH (a) tracks the detector split, and (b) every known
    GROUND_TRUTH_FAULTY id for this segment — so the ground truth is filtered out
    of the good set (the brief's "filter out ground truth" step) and the
    polynomial reference is never built from a known-faulty track.
    Returns the non-faulty subset.
    """
    flagged = (set(split_log["original_track_id"].astype(int))
               if split_log is not None and not split_log.empty else set())

    gt_exclude = set()
    for key, ids in GROUND_TRUTH_FAULTY.items():
        if key in segment_name:
            gt_exclude = set(ids)
            break

    all_excluded = flagged | gt_exclude
    if gt_exclude:
        print(f"  Excluding {len(gt_exclude)} known ground-truth faulty IDs "
              f"from the good set")

    non_faulty = df[~df["track_id"].isin(all_excluded)].copy()
    non_faulty["corrected_track_id"] = non_faulty["track_id"].astype(int)
    write_txt(non_faulty, output_path)
    return non_faulty


def write_test_dataset(df: pd.DataFrame, corrected_df: pd.DataFrame,
                       split_log: pd.DataFrame, segment_name: str,
                       output_dir: str) -> pd.DataFrame:
    """
    Create the test dataset required by the brief: all known-faulty tracks plus
    an equal number of randomly sampled valid tracks, with a per-track log of
    expected vs detected labels.

    Produces:
        test_dataset_with_ground_truth.txt
        test_dataset_ground_truth_log.csv
    """
    gt_ids = set()
    for key, ids in GROUND_TRUTH_FAULTY.items():
        if key in segment_name:
            gt_ids = set(ids)
            break
    if not gt_ids:
        print(f"  Warning: no ground truth for {segment_name} — test dataset skipped")
        return None

    detected_ids = (set(split_log["original_track_id"].astype(int).unique())
                    if split_log is not None and not split_log.empty else set())

    all_ids   = set(df["track_id"].unique())
    valid_ids = sorted(all_ids - gt_ids)
    n_faulty  = len(gt_ids & all_ids)
    sample_n  = min(n_faulty, len(valid_ids))
    if not valid_ids or sample_n == 0:
        print("  Warning: no valid tracks to sample — test dataset skipped")
        return None

    rng           = np.random.default_rng(seed=42)
    sampled_valid = set(int(x) for x in
                        rng.choice(valid_ids, size=sample_n, replace=False))
    test_ids      = (gt_ids & all_ids) | sampled_valid

    subset = df[df["track_id"].isin(test_ids)].copy()
    subset["corrected_track_id"] = subset["track_id"].astype(int)
    write_txt(subset, os.path.join(output_dir, "test_dataset_with_ground_truth.txt"))
    print(f"     {len(gt_ids & all_ids)} known-faulty + "
          f"{len(sampled_valid)} sampled-valid tracks")

    log_rows = []
    for tid in sorted(test_ids):
        expected = "FAULTY" if tid in gt_ids else "VALID"
        detected = tid in detected_ids
        log_rows.append({
            "track_id":        int(tid),
            "expected_label":  expected,
            "detected_faulty": detected,
            "correct":         (expected == "FAULTY") == detected,
        })
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(os.path.join(output_dir, "test_dataset_ground_truth_log.csv"),
                  index=False)

    tp = int(((log_df.expected_label == "FAULTY") &  log_df.detected_faulty).sum())
    fn = int(((log_df.expected_label == "FAULTY") & ~log_df.detected_faulty).sum())
    fp = int(((log_df.expected_label == "VALID")  &  log_df.detected_faulty).sum())
    tn = int(((log_df.expected_label == "VALID")  & ~log_df.detected_faulty).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    print(f"  Test dataset — TP:{tp}  FN:{fn}  FP:{fp}  TN:{tn}  "
          f"P:{prec:.3f}  R:{rec:.3f}")
    return log_df
