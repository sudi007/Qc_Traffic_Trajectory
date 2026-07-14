"""
stage7_plots.py
===============
Four diagnostic plots produced after each pipeline run:

  plot_before_after_split   — faulty track before splitting vs after, side by side
  plot_fault_reason_matrix  — which detection signals caused the most splits
  plot_segment_outcomes     — example KEEP / DISCARD / UNCLASSIFIED segments
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


# ============================================================
# PLOT 1 — Before / After Split
# ============================================================

def plot_before_after_split(
    df: pd.DataFrame,
    corrected_df: pd.DataFrame,
    split_log: pd.DataFrame,
    frame_path: str,
    output_dir: str,
    n_examples: int = 4,
) -> None:
    """
    For up to n_examples faulty tracks show two panels side by side:
      Left  — original (faulty) trajectory in red
      Right — split segments after correction, each segment a different colour

    Saved as 7_before_after_split.png
    """
    if split_log is None or split_log.empty:
        print("  No splits to plot — skipping before/after plot")
        return

    # Load frame image
    frame_img = None
    if os.path.isfile(frame_path):
        try:
            frame_img = plt.imread(frame_path)
        except Exception:
            pass

    # Pick tracks that have at least one split and enough detections
    affected = split_log["original_track_id"].unique()
    examples = []
    for tid in affected:
        g = df[df["track_id"] == tid]
        if len(g) >= 10:
            examples.append(int(tid))
        if len(examples) >= n_examples:
            break

    if not examples:
        print("  No suitable tracks for before/after plot")
        return

    n      = len(examples)
    fig, axes = plt.subplots(
        n, 2,
        figsize=(14, n * 4.2),
        facecolor="white")

    if n == 1:
        axes = [axes]

    seg_colours = ["#e65100", "#1565c0", "#2e7d32", "#6a1b9a",
                   "#00838f", "#c62828", "#558b2f"]

    for row_i, tid in enumerate(examples):
        ax_before = axes[row_i][0]
        ax_after  = axes[row_i][1]

        g_orig = df[df["track_id"] == tid].sort_values("frame")
        segs   = corrected_df[corrected_df["track_id"] == tid]
        seg_ids = segs["corrected_track_id"].unique()

        # Determine crop region
        pad   = 80
        x_min = max(0,      int(g_orig["x1"].min()) - pad)
        x_max = int(g_orig["x2"].max()) + pad
        y_min = max(0,      int(g_orig["y1"].min()) - pad)
        y_max = int(g_orig["y2"].max()) + pad

        def _apply_bg(ax):
            if frame_img is not None:
                h, w = frame_img.shape[:2]
                xmx = min(w, x_max); ymx = min(h, y_max)
                if xmx > x_min and ymx > y_min:
                    ax.imshow(frame_img[y_min:ymx, x_min:xmx],
                              extent=[x_min, xmx, ymx, y_min],
                              origin="upper", zorder=0, alpha=0.45)
            else:
                ax.set_facecolor("#111827")

        # ── BEFORE ──────────────────────────────────────────────────────────
        _apply_bg(ax_before)
        ax_before.plot(g_orig["cx"], g_orig["cy"],
                       color="#e53935", linewidth=2.0, zorder=2,
                       label="Faulty trajectory")
        ax_before.scatter(g_orig["cx"].iloc[0],  g_orig["cy"].iloc[0],
                          color="lime", s=40, zorder=4, linewidths=0)
        ax_before.scatter(g_orig["cx"].iloc[-1], g_orig["cy"].iloc[-1],
                          color="red",  s=40, zorder=4, linewidths=0)

        # Mark split frame(s)
        splits_for_tid = split_log[
            split_log["original_track_id"] == tid]["split_at_frame"].tolist()
        for sf in splits_for_tid:
            sp = g_orig[g_orig["frame"] == sf]
            if not sp.empty:
                ax_before.scatter(sp["cx"].iloc[0], sp["cy"].iloc[0],
                                  color="yellow", s=100, marker="X",
                                  zorder=5, linewidths=0)

        ax_before.set_title(
            f"Track {tid} — BEFORE  ({len(g_orig)} detections)\n"
            f"Split point(s): frames {splits_for_tid}",
            fontsize=9, fontweight="bold", pad=4, color="#b71c1c")
        ax_before.tick_params(labelsize=6)
        ax_before.set_aspect("equal", adjustable="box")

        # ── AFTER ───────────────────────────────────────────────────────────
        _apply_bg(ax_after)
        handles = []
        for si, seg_id in enumerate(seg_ids):
            g_seg = segs[segs["corrected_track_id"] == seg_id
                         ].sort_values("frame")
            col = seg_colours[si % len(seg_colours)]
            ax_after.plot(g_seg["cx"], g_seg["cy"],
                          color=col, linewidth=2.0, zorder=2)
            ax_after.scatter(g_seg["cx"].iloc[0],  g_seg["cy"].iloc[0],
                             color="lime", s=40, zorder=4, linewidths=0)
            ax_after.scatter(g_seg["cx"].iloc[-1], g_seg["cy"].iloc[-1],
                             color="red",  s=40, zorder=4, linewidths=0)
            handles.append(Line2D([0], [0], color=col, linewidth=2,
                                  label=f"Seg {seg_id} ({len(g_seg)} fr)"))

        ax_after.legend(handles=handles, fontsize=7,
                        loc="upper right", framealpha=0.85)
        ax_after.set_title(
            f"Track {tid} — AFTER  ({len(seg_ids)} segments)",
            fontsize=9, fontweight="bold", pad=4, color="#1b5e20")
        ax_after.tick_params(labelsize=6)
        ax_after.set_aspect("equal", adjustable="box")

    # Shared legend for markers
    marker_legend = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="lime", markersize=8, label="Start"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="red", markersize=8, label="End"),
        Line2D([0], [0], marker="X", color="w",
               markerfacecolor="yellow", markersize=9, label="Split point"),
    ]
    fig.legend(handles=marker_legend, loc="lower center",
               ncol=3, fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("False Connection Correction — Before vs After Split",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.03, 1, 1])

    out = os.path.join(output_dir, "7_before_after_split.png")
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")


# ============================================================
# PLOT 2 — IQR Bounds per Class and Corridor
# ============================================================

# ============================================================
# PLOT 3 — Fault Reason Matrix
# ============================================================

def plot_fault_reason_matrix(
    split_log: pd.DataFrame,
    df: pd.DataFrame,
    output_dir: str,
) -> None:
    """
    Two-panel figure characterising the CONFIRMED splits:

      Left   — stacked bar: splits per detection RULE, stacked by vehicle class
      Right  — summary table: detection rules (sum to total) and the diagnostic
               join annotations (a subset of those splits; they overlap)

    The rule is what TRIGGERED each split (exactly one per split); the signals
    are diagnostic annotations measured at the join — they describe what the
    merge looks like but do not affect detection. Saved as 7_fault_reason_matrix.png
    """
    if split_log is None or split_log.empty:
        print("  No split log — skipping fault reason matrix")
        return

    sl = split_log.copy()

    # Primary detection rule — exactly one per split, parsed from the reason text.
    # Each reason string begins with its rule tag ("Rule A:" … "Rule D:").
    RULES = ["Rule A", "Rule B", "Rule C", "Rule D"]
    RULE_SHORT = {"Rule A": "A: Full-frame\nreversal",
                  "Rule B": "B: Round-trip",
                  "Rule C": "C: Stop-swap",
                  "Rule D": "D: Corner\nhand-off"}
    for r in RULES:
        sl[r] = sl["reason"].str.contains(r, regex=False)

    # Secondary diagnostic signals (boolean columns from main.py).
    SIGNALS   = ["large_jump", "low_iou", "size_change", "shape_change", "class_change"]
    SIG_SHORT = {"large_jump": "Large jump", "low_iou": "Low IoU",
                 "size_change": "Size change", "shape_change": "Shape change",
                 "class_change": "Class change"}
    for s in SIGNALS:
        sl[s] = sl[s].astype(bool) if s in sl.columns else False

    tid_to_cls = (df.drop_duplicates("track_id")
                    .set_index("track_id")["class"].to_dict())
    sl["object_class"] = sl["original_track_id"].map(tid_to_cls).fillna("unknown")

    n_splits   = len(sl)
    n_affected = sl["original_track_id"].nunique()

    short_cls = {
        "cl2_passenger_car":                        "Car",
        "cl3_four_tire_single_unit":                "4-Tire",
        "cl4_bus":                                  "Bus",
        "cl5_two_axle_six_tire_single_unit_truck":  "6-Tire",
        "bicycle":                                  "Bicycle",
        "cl1_motorcycle":                           "Moto",
        "cl6-7_single_unit_truck":                  "Truck 6-7",
        "cl8-10_truck_single_trailer":              "Trailer",
        "unknown":                                  "Unknown",
    }
    cls_colours = ["#1565c0", "#2e7d32", "#e65100", "#6a1b9a",
                   "#00838f", "#c62828", "#558b2f", "#4e342e", "#888888"]
    classes     = sorted(sl["object_class"].unique())
    cls_col_map = {c: cls_colours[i % len(cls_colours)] for i, c in enumerate(classes)}

    rule_counts  = {r: int(sl[r].sum()) for r in RULES}
    sorted_rules = sorted(RULES, key=lambda r: -rule_counts[r])

    fig = plt.figure(figsize=(14, 8), facecolor="white")
    fig.suptitle(
        "Fault Reason Matrix — Confirmed Splits\n"
        f"Total splits: {n_splits}  |  Affected tracks: {n_affected}",
        fontsize=13, fontweight="bold", y=1.01, color="#1a1a2e")

    gs     = fig.add_gridspec(1, 2, wspace=0.30, width_ratios=[1.3, 1.0])
    ax_bar = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1])

    # ── Bar: splits per rule, stacked by class ───────────────────────────────
    x = np.arange(len(sorted_rules)); bottom = np.zeros(len(sorted_rules))
    for cls in classes:
        vals = np.array([int(sl[sl["object_class"] == cls][r].sum())
                         for r in sorted_rules])
        ax_bar.bar(x, vals, bottom=bottom, color=cls_col_map[cls], alpha=0.85,
                   label=short_cls.get(cls, cls), width=0.6)
        bottom += vals
    for xi, r in enumerate(sorted_rules):
        total = rule_counts[r]; pct = 100 * total / n_splits if n_splits else 0
        ax_bar.text(xi, bottom[xi] + 0.3, f"{total}\n({pct:.0f}%)", ha="center",
                    va="bottom", fontsize=8, fontweight="bold", color="#333")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([RULE_SHORT[r] for r in sorted_rules], fontsize=9)
    ax_bar.set_ylabel("Number of splits", fontsize=10)
    ax_bar.set_title("Splits by detection rule\n(stacked by vehicle class)",
                     fontsize=11, fontweight="bold", pad=8)
    ax_bar.legend(fontsize=8, loc="upper right", framealpha=0.9,
                  title="Vehicle class", title_fontsize=8)
    ax_bar.grid(axis="y", alpha=0.25, linestyle="--")
    ax_bar.spines[["top", "right"]].set_visible(False)

    # ── Table: detection rules and join annotations, in SEPARATE sections ─────
    # The two groups mean different things and must not be read as one list:
    #   rules      — exactly one fires per split, so their counts sum to the total
    #   annotations— properties measured at each cut; a SUBSET of the same splits,
    #                and they overlap, so they do NOT sum to the total.
    ax_tbl.axis("off")
    ax_tbl.set_title("Summary", fontsize=11, fontweight="bold", pad=8)

    HDR_BG = "#b0bec5"
    table_data, row_bg, row_kind = [], [], []

    table_data.append(["── DETECTION RULES ──", "", "", ""])
    row_bg.append(HDR_BG); row_kind.append("hdr")
    for r in sorted_rules:
        cnt = rule_counts[r]; pct = 100 * cnt / n_splits if n_splits else 0
        trk = int(sl[sl[r]]["original_track_id"].nunique())
        table_data.append([RULE_SHORT[r].replace("\n", " "), str(cnt), f"{pct:.0f}%", str(trk)])
        row_bg.append("#e3f2fd"); row_kind.append("data")

    table_data.append(["── JOIN ANNOTATIONS ──", "", "", ""])
    row_bg.append(HDR_BG); row_kind.append("hdr")
    for s in SIGNALS:
        cnt = int(sl[s].sum()); pct = 100 * cnt / n_splits if n_splits else 0
        trk = int(sl[sl[s]]["original_track_id"].nunique())
        table_data.append([SIG_SHORT[s], str(cnt), f"{pct:.0f}%", str(trk)])
        row_bg.append("#fff8e1"); row_kind.append("data")

    tbl = ax_tbl.table(
        cellText=table_data,
        colLabels=["Rule / signal", "Splits", "% total", "Tracks"],
        cellLoc="center", colLoc="center", loc="center",
        colWidths=[0.46, 0.18, 0.18, 0.18])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.7)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc"); cell.set_linewidth(0.7)
        if ri == 0:
            cell.set_facecolor("#1a1a2e")
            cell.set_text_props(color="white", fontweight="bold")
            continue
        cell.set_facecolor(row_bg[ri - 1])
        if row_kind[ri - 1] == "hdr":
            cell.set_text_props(fontweight="bold", color="#1a1a2e", fontsize=8)
            cell.set_edgecolor(HDR_BG)
    ax_tbl.text(0.5, 0.005,
                "Detection rules fire once per split, so they sum to the total.\n"
                "Join annotations (Low IoU, Class change, …) describe what a split\n"
                "looked like — a SUBSET of those splits, and they overlap, so they\n"
                "are NOT additional splits.",
                ha="center", va="bottom", fontsize=7.5, color="#444",
                transform=ax_tbl.transAxes)

    plt.savefig(os.path.join(output_dir, "7_fault_reason_matrix.png"),
                dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {os.path.join(output_dir, '7_fault_reason_matrix.png')}")


# ============================================================
# PLOT 5 — Full-Scene Overview: Before vs After (all tracks)
# ============================================================

def plot_scene_overview(
    df: pd.DataFrame,
    corrected_df: pd.DataFrame,
    split_log: pd.DataFrame,
    output_dir: str,
) -> None:
    """
    Two-panel full-scene overview:

      Left  — all tracks as grey background, faulty tracks in blue,
               red dots at every break point detected
      Right — same grey background, corrected segments in distinct
               colours, green circles at starts, brown squares at ends

    Saved as 7_scene_overview.png
    """
    if split_log is None or split_log.empty:
        print("  No splits — skipping scene overview")
        return

    faulty_ids = set(split_log["original_track_id"].astype(int))
    n_breaks   = len(split_log)

    # Break-point lookup: track_id → [frames]
    break_frames: dict = {}
    for _, row in split_log.iterrows():
        tid = int(row["original_track_id"])
        break_frames.setdefault(tid, []).append(int(row["split_at_frame"]))

    # Distinct colours for corrected segments
    cmap       = plt.cm.get_cmap("tab20")
    seg_ids    = sorted(corrected_df["corrected_track_id"].unique())
    seg_colour = {sid: cmap(i % 20) for i, sid in enumerate(seg_ids)}

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(20, 8), facecolor="white")

    # ── LEFT — before ────────────────────────────────────────────────────────
    for tid, g in df.groupby("track_id"):
        if int(tid) in faulty_ids:
            continue
        g = g.sort_values("frame")
        ax_l.plot(g["cx"], g["cy"], color="#cccccc", linewidth=0.5,
                  alpha=0.4, zorder=1)

    for tid in faulty_ids:
        g = df[df["track_id"] == tid].sort_values("frame")
        if g.empty:
            continue
        ax_l.plot(g["cx"], g["cy"], color="#1565c0", linewidth=1.4,
                  alpha=0.85, zorder=2)

    for tid, frames in break_frames.items():
        g = df[df["track_id"] == tid]
        for fr in frames:
            bp = g[g["frame"] == fr]
            if not bp.empty:
                ax_l.scatter(bp["cx"].iloc[0], bp["cy"].iloc[0],
                             color="#e53935", s=40, zorder=4, linewidths=0)

    n_raw = df["track_id"].nunique()
    ax_l.set_title(
        f"BEFORE — Raw Tracking Data\n"
        f"{n_raw:,} tracks  |  {n_breaks} break points",
        fontsize=12, fontweight="bold", pad=8)
    ax_l.set_xlabel("X (pixels)", fontsize=10)
    ax_l.set_ylabel("Y (pixels)", fontsize=10)
    ax_l.invert_yaxis()
    ax_l.set_facecolor("white")
    ax_l.grid(alpha=0.12, linestyle="--")
    ax_l.spines[["top", "right"]].set_visible(False)

    # ── RIGHT — after ─────────────────────────────────────────────────────────
    for tid, g in df.groupby("track_id"):
        if int(tid) in faulty_ids:
            continue
        g = g.sort_values("frame")
        ax_r.plot(g["cx"], g["cy"], color="#cccccc", linewidth=0.5,
                  alpha=0.4, zorder=1)

    faulty_segs = corrected_df[corrected_df["track_id"].isin(faulty_ids)]
    for sid, g in faulty_segs.groupby("corrected_track_id"):
        g   = g.sort_values("frame")
        col = seg_colour.get(sid, "#888888")
        ax_r.plot(g["cx"], g["cy"], color=col, linewidth=1.8,
                  alpha=0.9, zorder=2)
        ax_r.scatter(g["cx"].iloc[0],  g["cy"].iloc[0],
                     color="#2e7d32", s=50, marker="o",
                     zorder=4, linewidths=0)
        ax_r.scatter(g["cx"].iloc[-1], g["cy"].iloc[-1],
                     color="#4e342e", s=50, marker="s",
                     zorder=4, linewidths=0)

    n_final = corrected_df["corrected_track_id"].nunique()
    ax_r.set_title(
        f"AFTER — Corrected Trajectories\n{n_final:,} tracks",
        fontsize=12, fontweight="bold", pad=8)
    ax_r.set_xlabel("X (pixels)", fontsize=10)
    ax_r.set_ylabel("Y (pixels)", fontsize=10)
    ax_r.invert_yaxis()
    ax_r.set_facecolor("white")
    ax_r.grid(alpha=0.12, linestyle="--")
    ax_r.spines[["top", "right"]].set_visible(False)

    legend_elements = [
        plt.Line2D([0], [0], color="#cccccc", linewidth=1.5,
                   label="Background tracks"),
        plt.Line2D([0], [0], color="#1565c0", linewidth=2,
                   label="Flagged tracks (before)"),
        plt.Line2D([0], [0], color="#888888", linewidth=2,
                   label="Corrected segments"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#e53935", markersize=7,
                   label="Break point"),
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#2e7d32", markersize=7,
                   label="Segment start"),
        plt.Line2D([0], [0], marker="s", color="w",
                   markerfacecolor="#4e342e", markersize=7,
                   label="Segment end"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=6, fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    out = os.path.join(output_dir, "7_scene_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")
