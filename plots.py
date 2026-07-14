"""
plots.py — consolidated Stage-7 visualization helpers.
Merged from plot_zones, plot_fit_example, plot_tp_fn_fp, plot_trajectories.
"""
import os, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from config import GROUND_TRUTH_FAULTY
from stage1_parse import read_tracking_file




# ======================= from plot_zones.py =======================

ZONE_COLORS = ["#1565c0", "#2e7d32", "#e65100", "#6a1b9a", "#00838f", "#c62828"]

def plot_segment(frame_path: str, txt_path: str) -> None:
    seg = os.path.splitext(os.path.basename(txt_path))[0]
    od  = os.path.join(os.path.dirname(txt_path), "pipeline_output")
    zpath = os.path.join(od, "corridor_boxes.json")
    rpath = os.path.join(od, "4_reference_bounds.json")
    if not (os.path.isfile(zpath) and os.path.isfile(rpath)):
        print(f"  skip {seg[:34]} — run `main.py --validate zone` first")
        return

    with open(zpath, encoding="utf-8") as f:
        zones = json.load(f)
    with open(rpath, encoding="utf-8") as f:
        reference = json.load(f)
    df = read_tracking_file(txt_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), facecolor="white")

    # ── Panel 1: zones on the frame ──────────────────────────────────────────
    has_frame = os.path.isfile(frame_path)
    if has_frame:
        ax1.imshow(plt.imread(frame_path), alpha=0.55, zorder=0)
    for i, (tid, g) in enumerate(df.groupby("track_id")):
        if i % 8:                       # show ~1/8 of tracks as faint context
            continue
        g = g.sort_values("frame")
        ax1.plot(g["cx"], g["cy"], color="#777", lw=0.4, alpha=0.4, zorder=1)
    for i, z in enumerate(zones):
        pts = np.array(z["points"], dtype=float)
        col = ZONE_COLORS[i % len(ZONE_COLORS)]
        ax1.add_patch(Polygon(pts, closed=True, fill=True,  fc=col, alpha=0.16, zorder=2))
        ax1.add_patch(Polygon(pts, closed=True, fill=False, ec=col, lw=2.2, zorder=3))
        ax1.text(pts[:, 0].mean(), pts[:, 1].mean(), z["label"], color=col,
                 fontsize=22, fontweight="bold", ha="center", va="center", zorder=4)
    ax1.set_title(f"Corridor zones — {seg[:38]}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("cx (px)"); ax1.set_ylabel("cy (px)")
    if not has_frame:
        ax1.invert_yaxis()
    ax1.set_aspect("equal", adjustable="datalim")

    # ── Panel 2: per-zone reference bounds (largest class+corridor group) ─────
    # Prefer the most illustrative group: most zone-pieces first, then most tracks.
    best = None   # (n_pieces, n_tracks, class, corridor, seg_bounds)
    for cls, corrs in reference.items():
        for corr, entry in corrs.items():
            sb = [b for b in entry.get("seg_bounds", []) if b]
            key = (len(sb), entry.get("n_tracks", 0))
            if sb and (best is None or key > best[:2]):
                best = (len(sb), entry.get("n_tracks", 0), cls, corr, sb)

    if best:
        _, n, cls, corr, sb = best
        names = [b["name"] for b in sb]
        med   = np.array([b["median"] for b in sb], dtype=float)
        lo    = np.array([b["median"] - b["lower"] for b in sb], dtype=float)
        hi    = np.array([b["upper"] - b["median"] for b in sb], dtype=float)
        x     = np.arange(len(names))
        ax2.errorbar(x, med, yerr=[lo, hi], fmt="o", color="#1565c0",
                     ecolor="#9fb6cc", elinewidth=9, capsize=7, ms=9, zorder=3)
        for xi, b in zip(x, sb):
            ax2.text(xi, b["upper"] + 1.5, f"{b['lower']:.0f}–{b['upper']:.0f}px",
                     ha="center", fontsize=7.5, color="#555")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax2.set_ylabel("Projection distance from degree-4 curve (px)")
        ax2.set_title(f"Per-zone reference bounds\n{cls} · corridor {corr} · "
                      f"{n} good tracks", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3, linestyle="--")
        ax2.set_ylim(bottom=0)
        ax2.margins(x=0.15)
        ax2.text(0.5, -0.22,
                 "dot = median deviation · band = 2nd–98th percentile (KEEP range)\n"
                 "a split piece is KEPT only if its deviation falls in the band",
                 transform=ax2.transAxes, ha="center", va="top",
                 fontsize=8, color="#666")
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "no reference bounds available", ha="center", va="center")

    plt.tight_layout()
    out = os.path.join(od, "7_zones_and_reference.png")
    plt.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")



# ======================= from plot_fit_example.py =======================

def _segment_path(corrected_txt: str, target_id: int):
    """Centroid path (cx, cy) of one corrected_track_id from the corrected file."""
    xs, ys = [], []
    with open(corrected_txt, encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) < 24:
                continue
            try:
                if int(p[1]) != target_id:
                    continue
                x1, y1, x2, y2 = map(float, p[-4:])
            except (ValueError, IndexError):
                continue
            xs.append((x1 + x2) / 2.0)
            ys.append((y1 + y2) / 2.0)
    return np.array(xs), np.array(ys)

def _base_corr(c: str) -> str:
    return str(c).replace("_reversed", "")

def plot_fit_example(txt_path: str, label: str = "") -> None:
    od = os.path.join(os.path.dirname(txt_path), "pipeline_output")
    rpath = os.path.join(od, "4_reference_bounds.json")
    vpath = os.path.join(od, "5_validation.csv")
    cpath = os.path.join(od, "2_corrected_tracks.txt")
    if not all(os.path.isfile(p) for p in (rpath, vpath, cpath)):
        print(f"  skip {label} — run `main.py --validate zone` first")
        return

    with open(rpath, encoding="utf-8") as f:
        reference = json.load(f)
    val = pd.read_csv(vpath)
    if "decision" not in val.columns or "corridor_class" not in val.columns:
        print(f"  skip {label} — 5_validation.csv is not zone-format")
        return

    # Pick the most illustrative KEEP example: a kept split segment whose
    # (class, corridor) has a reference, preferring more zone-pieces + length.
    best = None
    for _, r in val[val["decision"] == "KEEP"].iterrows():
        cls, corr = r["object_class"], _base_corr(r["corridor_class"])
        entry = reference.get(cls, {}).get(corr)
        if not entry:
            continue
        npieces = len([b for b in entry.get("seg_bounds", []) if b])
        score = (npieces, int(r["n_detections"]))
        if best is None or score > best[0]:
            best = (score, r, cls, corr, entry)

    if best is None:
        print(f"  skip {label} — no KEEP segment with a matching reference")
        return

    _, row, cls, corr, entry = best
    seg_id = int(row["corrected_track_id"])
    sx, sy = _segment_path(cpath, seg_id)
    if len(sx) == 0:
        print(f"  skip {label} — could not read segment {seg_id}")
        return

    fig, ax = plt.subplots(figsize=(9.5, 7.2), facecolor="white")

    # Reference good-trajectory curves (faint) — the "envelope" of good tracks
    labelled = False
    for c in entry["curves"]:
        for pname, poly in c["pieces"].items():
            t  = np.linspace(0.0, 1.0, 80)
            cx = np.polyval(poly["px"], t)
            cy = np.polyval(poly["py"], t)
            ax.plot(cx, cy, color="#64b5f6", lw=1.0, alpha=0.45, zorder=1,
                    label=(f"{entry['n_tracks']} reference good tracks"
                           if not labelled else None))
            labelled = True

    # The kept split segment, on top
    ax.plot(sx, sy, color="#c62828", lw=2.8, zorder=3,
            label=f"split segment {seg_id}  →  KEEP")
    ax.scatter(sx[0],  sy[0],  color="#00e676", s=70, ec="k", zorder=4)
    ax.scatter(sx[-1], sy[-1], color="black",   s=70, zorder=4)

    ax.set_title(f"{label}: a split segment fitted to the reference\n"
                 f"{cls} · corridor {corr} · degree-4 per-zone fit",
                 fontsize=11.5, fontweight="bold")
    ax.set_xlabel("cx (px)"); ax.set_ylabel("cy (px)")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    # Per-piece projection distance vs the KEEP band
    lines = ["piece        dist   KEEP band     result"]
    for b in entry.get("seg_bounds", []):
        if not b:
            continue
        col = f"dist_{b['name']}_px"
        d = row[col] if (col in row and pd.notna(row[col])) else None
        if d is None:
            continue
        ok = b["lower"] <= d <= b["upper"]
        lines.append(f"{b['name']:<11} {d:5.1f}  [{b['lower']:4.0f},{b['upper']:4.0f}]   "
                     f"{'PASS' if ok else 'FAIL'}")
    if len(lines) > 1:
        ax.text(0.02, 0.02, "\n".join(lines), transform=ax.transAxes,
                fontsize=8, va="bottom", ha="left", family="monospace",
                bbox=dict(fc="white", ec="#bbbbbb", alpha=0.9))

    out = os.path.join(od, "7_fit_example.png")
    plt.tight_layout()
    plt.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")



# ======================= from plot_tp_fn_fp.py =======================

TP_COLOUR = "#2e7d32"

FN_COLOUR = "#e65100"

FP_COLOUR = "#c62828"

def _draw_track(ax, g, colour, split_frames=None):
    """Draw a single track centroid path with optional split markers."""
    ax.plot(g["cx"], g["cy"], color=colour, linewidth=1.8,
            alpha=0.85, zorder=2)
    ax.scatter(g["cx"].iloc[0],  g["cy"].iloc[0],
               color="lime", s=30, zorder=4, linewidths=0)
    ax.scatter(g["cx"].iloc[-1], g["cy"].iloc[-1],
               color="black", s=30, marker="s", zorder=4, linewidths=0)

    if split_frames:
        for fr in split_frames:
            nearest = (g["frame"] - fr).abs().argsort()
            if len(nearest) > 0:
                row = g.iloc[nearest.iloc[0]]
                ax.scatter(row["cx"], row["cy"],
                           color="yellow", s=60, marker="X",
                           zorder=5, linewidths=0.5,
                           edgecolors="black")

def plot_overview(df, split_log, tp_ids, fn_ids, fp_ids,
                  frame_img, output_dir, segment):
    """All three categories overlaid on the scene."""
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), facecolor="white")
    titles    = ["True Positives (TP)\nCorrectly detected as faulty",
                 "False Negatives (FN)\nFaulty tracks missed by pipeline",
                 "False Positives (FP)\nGood tracks wrongly flagged"]
    id_lists  = [tp_ids, fn_ids, fp_ids]
    colours   = [TP_COLOUR, FN_COLOUR, FP_COLOUR]

    for ax, title, ids, colour in zip(axes, titles, id_lists, colours):
        if frame_img is not None:
            ax.imshow(frame_img, origin="upper", alpha=0.4, zorder=0)
        else:
            ax.set_facecolor("#111827")

        present = sorted(set(ids) & set(df["track_id"].unique()))
        for tid in present:
            g = df[df["track_id"] == tid].sort_values("frame")
            split_frames = []
            if split_log is not None and not split_log.empty:
                split_frames = split_log[
                    split_log["original_track_id"] == tid
                ]["split_at_frame"].tolist()
            _draw_track(ax, g, colour, split_frames)
            mid = len(g) // 2
            ax.text(g["cx"].iloc[mid], g["cy"].iloc[mid],
                    f" {tid}", fontsize=6, color="white",
                    fontweight="bold", zorder=5,
                    bbox=dict(facecolor=colour, alpha=0.7,
                              pad=1, linewidth=0, boxstyle="round"))

        ax.set_title(f"{title}\n{len(present)} tracks",
                     fontsize=10, fontweight="bold",
                     color=colour)
        ax.set_xlabel("X (pixels)")
        ax.set_ylabel("Y (pixels)")
        ax.set_aspect("equal", adjustable="box")

    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="lime", markersize=7, label="Start"),
        Line2D([0], [0], marker="s", color="w",
               markerfacecolor="black", markersize=7, label="End"),
        Line2D([0], [0], marker="X", color="w",
               markerfacecolor="yellow", markersize=8,
               markeredgecolor="black", label="Split point"),
    ]
    fig.legend(handles=legend_elements, loc="lower center",
               ncol=3, fontsize=9, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"Ground Truth Evaluation — {segment[:60]}\n"
                 f"TP={len(tp_ids)}  FN={len(fn_ids)}  FP={len(fp_ids)}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 1])

    out = os.path.join(output_dir, "tp_fn_fp_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")

def plot_grid(df, split_log, tp_ids, fn_ids, fp_ids,
              frame_img, output_dir, segment):
    """One subplot per track grouped by TP / FN / FP."""

    groups = [
        ("TP — Correctly detected", tp_ids, TP_COLOUR),
        ("FN — Missed",             fn_ids, FN_COLOUR),
        ("FP — False alarm",        fp_ids, FP_COLOUR),
    ]

    all_present = []
    for label, ids, colour in groups:
        present = sorted(set(ids) & set(df["track_id"].unique()))
        for tid in present:
            all_present.append((tid, label, colour))

    if not all_present:
        print("  No tracks to plot in grid")
        return

    n      = len(all_present)
    n_cols = min(6, n)
    n_rows = math.ceil(n / n_cols)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.5, n_rows * 3.2),
        facecolor="white")
    axes_flat = np.array(axes).flatten().tolist() if n > 1 else [axes]

    for i, (tid, label, colour) in enumerate(all_present):
        ax = axes_flat[i]
        g  = df[df["track_id"] == tid].sort_values("frame").reset_index(drop=True)

        # Cropped background
        if frame_img is not None:
            h_img, w_img = frame_img.shape[:2]
            pad   = 50
            x_min = max(0,     int(g["x1"].min()) - pad)
            x_max = min(w_img, int(g["x2"].max()) + pad)
            y_min = max(0,     int(g["y1"].min()) - pad)
            y_max = min(h_img, int(g["y2"].max()) + pad)
            if x_max > x_min and y_max > y_min:
                ax.imshow(frame_img[y_min:y_max, x_min:x_max],
                          extent=[x_min, x_max, y_max, y_min],
                          origin="upper", zorder=0, alpha=0.45)
        else:
            ax.set_facecolor("#1a1a2e")

        split_frames = []
        if split_log is not None and not split_log.empty:
            split_frames = split_log[
                split_log["original_track_id"] == tid
            ]["split_at_frame"].tolist()

        _draw_track(ax, g, colour, split_frames)

        # For FP tracks — add reason as a box directly on the subplot
        if "FP" in label and split_log is not None and not split_log.empty:
            rows = split_log[split_log["original_track_id"] == tid]
            if not rows.empty:
                full_reason = rows["reason"].iloc[0]
                full_reason = full_reason.replace("poly_residual=", "residual=")
                full_reason = full_reason.replace("direction_reversal", "dir_reversal")
                parts   = full_reason.split("; ")
                wrapped = "\n".join(parts)
                ax.text(0.02, 0.02, wrapped,
                        transform=ax.transAxes,
                        fontsize=5.5, color="white",
                        verticalalignment="bottom",
                        bbox=dict(facecolor=FP_COLOUR, alpha=0.8,
                                  boxstyle="round,pad=0.3", linewidth=0))

        # Get detection reason from split log
        reason_text = ""
        if split_log is not None and not split_log.empty:
            rows = split_log[split_log["original_track_id"] == tid]
            if not rows.empty:
                reason_text = rows["reason"].iloc[0]
                # Shorten for display
                reason_text = reason_text.replace("full_frame_reversal", "reversal")
                reason_text = reason_text.replace("hard_teleport", "teleport")
                reason_text = reason_text.replace("straightness", "straight")
                # Wrap long reasons
                if len(reason_text) > 35:
                    reason_text = reason_text[:35] + "…"

        title_str = (
            f"Track {tid}  [{label.split(chr(8212))[0].strip()}]\n"
            f"{len(g)} dets · fr {int(g['frame'].min())}–{int(g['frame'].max())}"
        )
        if reason_text and "FP" in label:
            title_str += f"\n⚠ {reason_text}"

        ax.set_title(title_str, fontsize=7, fontweight="bold",
                     color=colour, pad=3)
        ax.tick_params(labelsize=5)
        ax.set_aspect("equal", adjustable="box")

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"TP / FN / FP Track Detail — {segment[:55]}\n"
        "Green=start  Black=end  Yellow X=split point",
        fontsize=10, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = os.path.join(output_dir, "tp_fn_fp_grid.png")
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")

def generate_tp_fn_fp_plots(frame_path, txt_path):
    """Build both TP/FN/FP plots for one segment (callable from main.py)."""
    segment    = os.path.splitext(os.path.basename(txt_path))[0]
    output_dir = os.path.join(os.path.dirname(txt_path), "pipeline_output")

    eval_path = os.path.join(output_dir, "6b_ground_truth_evaluation.csv")
    if not os.path.isfile(eval_path):
        print(f"  No evaluation CSV at {eval_path} — skipping TP/FN/FP plots")
        return

    eval_df = pd.read_csv(eval_path)
    tp_ids  = eval_df[eval_df["result"] == "TP"]["track_id"].tolist()
    fn_ids  = eval_df[eval_df["result"] == "FN"]["track_id"].tolist()
    fp_ids  = eval_df[eval_df["result"] == "FP"]["track_id"].tolist()
    print(f"  TP: {len(tp_ids)}  FN: {len(fn_ids)}  FP: {len(fp_ids)}")

    split_log = None
    sl_path   = os.path.join(output_dir, "1_split_log.csv")
    if os.path.isfile(sl_path):
        split_log = pd.read_csv(sl_path)

    try:
        df = read_tracking_file(txt_path)
    except Exception as e:
        print(f"  Could not read tracking file: {e}")
        return

    frame_img = None
    if os.path.isfile(frame_path):
        try:
            frame_img = plt.imread(frame_path)
        except Exception:
            pass

    plot_overview(df, split_log, tp_ids, fn_ids, fp_ids,
                  frame_img, output_dir, segment)
    plot_grid(df, split_log, tp_ids, fn_ids, fp_ids,
              frame_img, output_dir, segment)



# ======================= from plot_trajectories.py =======================

def _load_frame(frame_path):
    if frame_path and os.path.isfile(frame_path):
        try:
            return plt.imread(frame_path)
        except Exception:
            return None
    return None

def _background(ax, img, W, H):
    if img is not None:
        ax.imshow(img, alpha=0.45, zorder=0)
    else:
        ax.set_facecolor("#1a1a2e")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([]); ax.set_yticks([])

def _gt_for(segment):
    for key, ids in GROUND_TRUTH_FAULTY.items():
        if key in segment:
            return set(ids)
    return set()

def _path(ax, g, color, lw=1.6, alpha=0.85, ends=True):
    g = g.sort_values("frame")
    ax.plot(g["cx"], g["cy"], color=color, lw=lw, alpha=alpha, zorder=2)
    if ends:
        ax.scatter(g["cx"].iloc[0],  g["cy"].iloc[0],  color="lime",
                   s=16, zorder=3, linewidths=0)
        ax.scatter(g["cx"].iloc[-1], g["cy"].iloc[-1], color="black",
                   s=14, marker="s", zorder=3, linewidths=0)

def plot_ground_truth_trajectories(df, segment, frame_path, output_dir):
    """Plot every known-faulty (ground-truth) trajectory for this segment."""
    gt = _gt_for(segment)
    present = sorted(gt & set(df["track_id"].unique()))
    if not present:
        print("  No ground-truth tracks present — skipping GT trajectory plot")
        return

    img = _load_frame(frame_path)
    W, H = float(df["cx"].max()), float(df["cy"].max())
    cmap = plt.get_cmap("tab20")

    fig, ax = plt.subplots(figsize=(12, 8), facecolor="white")
    _background(ax, img, W, H)
    for i, tid in enumerate(present):
        g = df[df["track_id"] == tid]
        col = cmap(i % 20)
        _path(ax, g, col, lw=1.9)
        mid = len(g) // 2
        gm = g.sort_values("frame")
        ax.text(gm["cx"].iloc[mid], gm["cy"].iloc[mid], str(tid),
                fontsize=7, color="white", fontweight="bold", zorder=4,
                bbox=dict(facecolor=col, alpha=0.75, pad=1,
                          boxstyle="round", linewidth=0))

    ax.set_title(f"Ground-truth faulty trajectories — {len(present)} tracks\n"
                 f"{segment[:55]}", fontsize=12, fontweight="bold")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="lime",
               markersize=7, label="Start"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="black",
               markersize=7, label="End")],
        loc="upper right", fontsize=9)
    plt.tight_layout()
    out = os.path.join(output_dir, "8_ground_truth_trajectories.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")

def plot_good_and_recovered(df, corrected_df, non_faulty_df, split_log,
                            summary_df, segment, frame_path, output_dir):
    """
    Two panels:
      Left  — all existing good (non-faulty) trajectories.
      Right — the new good trajectories recovered by splitting merged tracks
              (each merged track's halves drawn in different colours).
    """
    img = _load_frame(frame_path)
    W, H = float(df["cx"].max()), float(df["cy"].max())

    fig, axes = plt.subplots(1, 2, figsize=(20, 8), facecolor="white")

    # ── Left: existing good tracks ────────────────────────────────────────────
    _background(axes[0], img, W, H)
    n_good = non_faulty_df["track_id"].nunique()
    for _, g in non_faulty_df.groupby("track_id"):
        _path(axes[0], g, "#2e7d32", lw=0.7, alpha=0.5, ends=False)
    axes[0].set_title(f"All good (non-faulty) trajectories — {n_good} tracks",
                      fontsize=12, fontweight="bold", color="#2e7d32")

    # ── Right: recovered split segments ───────────────────────────────────────
    _background(axes[1], img, W, H)
    split_tids = (set(split_log["original_track_id"].astype(int))
                  if split_log is not None and not split_log.empty else set())

    kept_ids = None
    if summary_df is not None and not summary_df.empty:
        kept_ids = set(summary_df[summary_df["decision"] == "KEEP"]
                       ["corrected_track_id"].astype(int))

    seg_palette = ["#1565c0", "#e65100", "#6a1b9a", "#00838f", "#c62828"]
    n_recovered = 0
    for tid in sorted(split_tids):
        sub = corrected_df[corrected_df["track_id"] == tid]
        seg_ids = sorted(sub["corrected_track_id"].unique(),
                         key=lambda c: sub[sub["corrected_track_id"] == c]["frame"].min())
        for k, cid in enumerate(seg_ids):
            if kept_ids is not None and int(cid) not in kept_ids:
                continue
            gg = sub[sub["corrected_track_id"] == cid]
            _path(axes[1], gg, seg_palette[k % len(seg_palette)], lw=1.8)
            n_recovered += 1

    axes[1].set_title(
        f"New good trajectories recovered from splits — "
        f"{len(split_tids)} merges → {n_recovered} clean tracks\n"
        f"(each merged track's halves in different colours)",
        fontsize=12, fontweight="bold", color="#1565c0")

    for ax in axes:
        ax.legend(handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="lime",
                   markersize=7, label="Start"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="black",
                   markersize=7, label="End")],
            loc="upper right", fontsize=8)

    fig.suptitle(f"Good vs recovered trajectories — {segment[:55]}",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(output_dir, "8_good_and_recovered.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")

def plot_test_dataset_detection(test_log, segment, output_dir):
    """
    Confusion summary on the balanced test dataset: how many of the faulty
    tracks were detected vs missed, and whether any valid tracks were flagged.
    """
    if test_log is None or len(test_log) == 0:
        print("  No test-dataset log — skipping test detection plot")
        return

    exp = test_log["expected_label"]
    det = test_log["detected_faulty"].astype(bool)
    tp = int(((exp == "FAULTY") &  det).sum())
    fn = int(((exp == "FAULTY") & ~det).sum())
    fp = int(((exp == "VALID")  &  det).sum())
    tn = int(((exp == "VALID")  & ~det).sum())
    n_faulty = tp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")

    # ── Left: 2×2 confusion matrix ────────────────────────────────────────────
    ax = axes[0]
    cm = np.array([[tp, fn], [fp, tn]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Detected\nfaulty", "Not\ndetected"], fontsize=10)
    ax.set_yticklabels(["Actually\nFAULTY", "Actually\nVALID"], fontsize=10)
    labels = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=15, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "#1a1a2e")
    ax.set_title("Test-dataset confusion matrix", fontsize=12, fontweight="bold")

    # ── Right: summary bars / table ───────────────────────────────────────────
    ax2 = axes[1]
    ax2.axis("off")
    ax2.set_title("Detection on the test dataset", fontsize=12, fontweight="bold")
    rows = [
        ["Faulty tracks in test set", str(n_faulty)],
        ["Faulty detected (TP)",      str(tp)],
        ["Faulty missed (FN)",        str(fn)],
        ["Valid wrongly flagged (FP)", str(fp)],
        ["Valid correct (TN)",        str(tn)],
        ["Precision",                 f"{precision:.2f}"],
        ["Recall (faulty detected)",  f"{recall:.2f}"],
    ]
    tbl = ax2.table(cellText=rows, colLabels=["Metric", "Value"],
                    cellLoc="left", colLoc="left", loc="center",
                    colWidths=[0.68, 0.22])
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 1.9)
    row_bg = ["#e3f2fd", "#c8e6c9", "#ffcdd2", "#ffcdd2",
              "#c8e6c9", "#fff8e1", "#fff8e1"]
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cccccc"); cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor("#1a1a2e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(row_bg[r - 1])

    ax2.text(0.5, 0.02,
             f"{tp} of {n_faulty} faulty tracks detected   |   "
             f"{fp} valid tracks wrongly flagged",
             ha="center", va="bottom", fontsize=10, color="#444",
             transform=ax2.transAxes)

    fig.suptitle(f"Test-dataset detection — {segment[:55]}",
                 fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    out = os.path.join(output_dir, "8_test_dataset_detection.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")

def plot_track_accounting(df, split_log, summary_df, final_df, segment, output_dir):
    """
    Table accounting for the track count through the pipeline:
      good tracks before  →  + good tracks recovered from splits  →  final total.
    """
    raw       = int(df["track_id"].nunique())
    split_tids = int(split_log["original_track_id"].nunique()) \
        if split_log is not None and not split_log.empty else 0
    unsplit   = raw - split_tids

    if summary_df is not None and not summary_df.empty:
        n_kept = int((summary_df["decision"] == "KEEP").sum())
        n_disc = int((summary_df["decision"] == "DISCARD").sum())
    else:
        n_kept = n_disc = 0
    n_segments = n_kept + n_disc
    final_total = int(final_df["corrected_track_id"].nunique()) \
        if final_df is not None and not final_df.empty else unsplit + n_kept

    rows = [
        ("Original tracks (input)",                 str(raw),         "#e3f2fd"),
        ("Good tracks kept unchanged (not split)",  str(unsplit),     "#c8e6c9"),
        ("Faulty merged tracks detected & split",   str(split_tids),  "#ffe0b2"),
        ("   segments produced by splitting",       str(n_segments),  "#fff8e1"),
        ("   — kept as new good tracks (added)",    f"+{n_kept}",      "#c8e6c9"),
        ("   — discarded (too short / noise)",      str(n_disc),      "#ffcdd2"),
        ("FINAL TOTAL GOOD TRACKS",                 str(final_total), "#bbdefb"),
    ]

    fig, ax = plt.subplots(figsize=(11, 5.0), facecolor="white")
    ax.axis("off")
    ax.set_title(f"Track accounting — {segment[:55]}",
                 fontsize=13, fontweight="bold", pad=14)

    tbl = ax.table(cellText=[[r[0], r[1]] for r in rows],
                   colLabels=["Stage", "Tracks"],
                   cellLoc="left", colLoc="left", loc="center",
                   colWidths=[0.74, 0.20])
    tbl.auto_set_font_size(False); tbl.set_fontsize(12); tbl.scale(1, 2.1)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#bbbbbb"); cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1a1a2e")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(rows[r - 1][2])
            if rows[r - 1][0].startswith("FINAL"):
                cell.set_text_props(fontweight="bold")

    ax.text(0.5, 0.02,
            f"{unsplit} good + {n_kept} recovered from splits = "
            f"{final_total} final  "
            f"({raw} raw → {final_total} final)",
            ha="center", va="bottom", fontsize=11, color="#333",
            transform=ax.transAxes, fontweight="bold")

    plt.tight_layout()
    out = os.path.join(output_dir, "8_track_accounting.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  → {out}")
