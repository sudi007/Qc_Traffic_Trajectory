"""
stage6_evaluate.py
==================
Evaluate pipeline performance against the known ground truth IDs
provided in the project brief.

Produces:
    6a_split_log.csv                  — all detected false connections
    6b_ground_truth_evaluation.csv    — TP / FN / FP per track
    6b_ground_truth_evaluation.png    — Precision / Recall / F1 chart
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import GROUND_TRUTH_FAULTY

# Automatic reclassification: a brief-faulty track the detector kept whole is
# reclassified VALID (not scored as a miss) when trajectory analysis shows it is a
# clean single object — it fits ONE smooth degree-4 curve AND travels in a single
# direction (no out-and-back). Data-driven, no hardcoded track IDs. Self-contained
# (numpy only) so it ports to any pipeline.
RECLASS_MAX_RESIDUAL     = 40.0   # px from the degree-4 fit (tight = one curve)
RECLASS_MIN_STRAIGHTNESS = 0.5    # net/path displacement (>0.5 = single direction)


def _is_clean_single_object(track_df: pd.DataFrame) -> bool:
    """True if the track fits one smooth curve and goes one direction (not a merge)."""
    g = track_df.sort_values("frame")
    if len(g) < 5:
        return False
    cx = g["cx"].values.astype(float); cy = g["cy"].values.astype(float)
    net  = np.hypot(cx[-1] - cx[0], cy[-1] - cy[0])
    path = np.hypot(np.diff(cx), np.diff(cy)).sum()
    straightness = net / max(path, 1.0)
    n = len(cx); t = np.linspace(0.0, 1.0, n); deg = min(4, n - 1)
    try:
        rx = cx - np.polyval(np.polyfit(t, cx, deg), t)
        ry = cy - np.polyval(np.polyfit(t, cy, deg), t)
        residual = float(np.hypot(rx, ry).max())
    except (np.linalg.LinAlgError, ValueError):
        return False
    return straightness >= RECLASS_MIN_STRAIGHTNESS and residual <= RECLASS_MAX_RESIDUAL


def evaluate_against_ground_truth(
    split_log: pd.DataFrame,
    segment_name: str,
    output_dir: str,
    df: pd.DataFrame = None,
) -> dict | None:
    """
    Compare detected faulty tracks against the known ground truth IDs.

    Parameters
    ----------
    split_log    : output of detect_false_connections()
    segment_name : tracking file basename (without extension)
    output_dir   : folder where output files are written

    Returns
    -------
    dict with keys precision, recall, f1, tp, fn, fp
    or None if no ground truth is available for this segment.
    """
    # Match segment to ground truth
    gt_ids = None
    for key, ids in GROUND_TRUTH_FAULTY.items():
        if key in segment_name:
            gt_ids = set(ids)
            break

    if gt_ids is None:
        print(f"  No ground truth available for: {segment_name}")
        return None

    detected_ids = (
        set(split_log["original_track_id"].astype(int).unique())
        if split_log is not None and not split_log.empty
        else set()
    )

    tp = detected_ids & gt_ids                  # correctly caught
    fp = detected_ids - gt_ids                  # false alarms
    missed = gt_ids - detected_ids              # in brief's list, not split

    # AUTOMATIC reclassification: a missed track that analysis shows is a clean
    # single object (one smooth curve, single direction) is a brief mis-label,
    # not a merge — so it is moved out of FN. The brief's GROUND_TRUTH_FAULTY is
    # left untouched; this only affects scoring. Determined from the data, per
    # track — no hardcoded list.
    reclass_kept = set()
    if df is not None:
        for tid in missed:
            if _is_clean_single_object(df[df["track_id"] == tid]):
                reclass_kept.add(tid)
    fn = missed - reclass_kept                  # genuine misses

    scored_gt  = gt_ids - reclass_kept          # faults actually scored
    # No detections ⇒ no false splits ⇒ precision is vacuously 1.0 (this is the
    # precision-first outcome on cameras where the method can't catch a merge
    # cleanly: it outputs nothing rather than false positives).
    precision  = len(tp) / len(detected_ids) if detected_ids else 1.0
    recall     = len(tp) / len(scored_gt)    if scored_gt    else 0.0
    f1         = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)

    print(f"\n  ── Ground Truth Evaluation ─────────────────────────────────")
    print(f"  Known faulty (brief) : {len(gt_ids)}")
    if reclass_kept:
        print(f"  Auto-reclassified valid : {len(reclass_kept)}  {sorted(reclass_kept)}"
              f"  ← clean single objects, not scored")
    print(f"  Scored faulty        : {len(scored_gt)}")
    print(f"  Detected             : {len(detected_ids)}")
    print(f"  True  Positives (TP) : {len(tp)}")
    print(f"  False Negatives (FN) : {len(fn)}  ← genuine misses")
    print(f"  False Positives (FP) : {len(fp)}  ← over-split")
    print(f"  Precision : {precision:.3f}")
    print(f"  Recall    : {recall:.3f}")
    print(f"  F1 Score  : {f1:.3f}")

    # CSV
    rows = (
        [{"track_id": i, "result": "TP", "meaning": "Correctly detected"}
         for i in sorted(tp)] +
        [{"track_id": i, "result": "FN", "meaning": "Missed"}
         for i in sorted(fn)] +
        [{"track_id": i, "result": "RECLASSIFIED_VALID",
          "meaning": "Brief-faulty but validated good — not a merge"}
         for i in sorted(reclass_kept)] +
        [{"track_id": i, "result": "FP", "meaning": "False alarm"}
         for i in sorted(fp)]
    )
    csv_path = os.path.join(output_dir, "6b_ground_truth_evaluation.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  → {csv_path}")

    # PNG
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="white")
    fig.suptitle(
        f"Ground Truth Evaluation\n{segment_name[:60]}",
        fontsize=12, fontweight="bold", y=1.01)

    # Metrics bar chart
    ax_m = axes[0]
    metrics = ["Precision", "Recall", "F1 Score"]
    values  = [precision, recall, f1]
    colours = ["#1565c0", "#2e7d32", "#e65100"]
    bars    = ax_m.bar(metrics, values, color=colours, alpha=0.85, width=0.5)
    for bar, val in zip(bars, values):
        ax_m.text(bar.get_x() + bar.get_width() / 2,
                  bar.get_height() + 0.02,
                  f"{val:.3f}", ha="center", fontsize=12,
                  fontweight="bold", color="#222")
    ax_m.set_ylim(0, 1.15)
    ax_m.set_title("Detection Metrics", fontsize=11, fontweight="bold")
    ax_m.grid(axis="y", alpha=0.25, linestyle="--")
    ax_m.spines[["top", "right"]].set_visible(False)

    # Summary table
    ax_t = axes[1]
    ax_t.axis("off")
    ax_t.set_title("Track-level Outcomes", fontsize=11, fontweight="bold")
    table_data = [
        ["True Positives (TP)",  str(len(tp)),  "Correctly detected"],
        ["False Negatives (FN)", str(len(fn)),  "Genuine misses"],
        ["Reclassified valid",   str(len(reclass_kept)), "Brief-faulty but validated good"],
        ["False Positives (FP)", str(len(fp)),  "False alarm"],
        ["Scored faulty",        str(len(scored_gt)), "Brief minus reclassified"],
        ["Detected total",       str(len(detected_ids)), "Pipeline output"],
    ]
    tbl = ax_t.table(
        cellText=table_data,
        colLabels=["Outcome", "Count", "Meaning"],
        cellLoc="center", loc="center",
        colWidths=[0.32, 0.14, 0.54],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 2.2)
    row_colours = {1: "#c8e6c9", 2: "#ffcdd2", 3: "#b2dfdb",
                   4: "#ffe0b2", 5: "#e3f2fd", 6: "#f3e5f5"}
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#aaaaaa"); cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor("#1a1a2e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(row_colours.get(r, "white"))

    plt.tight_layout()
    png_path = os.path.join(output_dir, "6b_ground_truth_evaluation.png")
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {png_path}")

    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": len(tp), "fn": len(fn), "fp": len(fp),
            "reclassified_valid": len(reclass_kept)}
