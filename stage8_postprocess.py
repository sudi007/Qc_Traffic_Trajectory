"""
stage8_postprocess.py — Stage 8: post-detection processing.

Two reusable steps that run after the detection/correction pipeline, both taking
the results and video folders as arguments:

  appearance_filter(...)  colour-based appearance verification — the one fix pure
                          geometry cannot do (a single vehicle turning around vs.
                          two merged cars). Compares the object's colour histogram
                          before vs. after the split; same colour = one car = FALSE
                          positive (dropped), different = two cars = REAL merge (kept).
                          Writes _appearance_verdicts.csv, filters each split log to
                          the real merges (original saved as *_full.csv), and
                          rewrites _SUMMARY.csv.

  extract_clips(...)      annotated video clip + per-frame data CSV per fault:
                          <output>/_clips/<segment>/track<id>.mp4  (+ _data.csv)

CLI:
  python stage8_postprocess.py appearance --output RESULTS --videos VIDS
  python stage8_postprocess.py clips      --output RESULTS --videos VIDS
"""
import os, glob, argparse
import numpy as np
import pandas as pd
from stage1_parse import read_tracking_file

_COLS = ["frame", "segment_part", "note", "class", "confidence",
         "cx", "cy", "x1", "y1", "x2", "y2", "w", "h", "area", "aspect_ratio", "raw_line"]


def _index_videos(video_dir):
    return {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(os.path.join(video_dir, "**", "*.mp4"), recursive=True)}


# ============================================================
# Appearance verification (colour histogram before vs after)
# ============================================================
def _hist(frame, box, bins):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = frame[y1:y2, x1:x2].reshape(-1, 3)
    hist, _ = np.histogramdd(crop, bins=(bins, bins, bins), range=((0, 256), (0, 256), (0, 256)))
    s = hist.sum()
    return hist / s if s > 0 else None


def _side(reader, g, frames, bins):
    hs = []
    for f in frames:
        row = g[g.frame == f]
        if row.empty:
            continue
        try:
            fr = reader.get_data(int(f))
        except (IndexError, RuntimeError):
            continue
        h = _hist(fr, (row.x1.iloc[0], row.y1.iloc[0], row.x2.iloc[0], row.y2.iloc[0]), bins)
        if h is not None:
            hs.append(h)
    return np.mean(hs, axis=0) if hs else None


def appearance_filter(output_dir, video_dir, same_car=0.60, low_iou=0.30, bins=4, win=(3, 11)):
    import imageio
    vids = _index_videos(video_dir)
    rows, checked = [], set()
    segdirs = sorted(d for d in glob.glob(os.path.join(output_dir, "*"))
                     if os.path.isdir(d) and not os.path.basename(d).startswith("_"))
    for sd in segdirs:
        seg = os.path.basename(sd)
        slp = os.path.join(sd, "pipeline_output", "1_split_log.csv")
        if not os.path.isfile(slp) or seg not in vids:
            continue
        sl = pd.read_csv(slp)
        if sl.empty:
            continue
        checked.add(seg)
        df = read_tracking_file(os.path.join(sd, seg + ".txt"))
        reader = imageio.get_reader(vids[seg])
        for tid, grp in sl.groupby("original_track_id"):
            tid = int(tid); r = grp.iloc[0]
            sf = int(r["split_at_frame"]); rule = str(r["reason"]).split(":")[0]
            iou = pd.to_numeric(pd.Series([r.get("iou")]), errors="coerce").iloc[0]
            g = df[df.track_id == tid].sort_values("frame")
            before = _side(reader, g, range(sf - win[1], sf - win[0]), bins)
            after = _side(reader, g, range(sf + win[0], sf + win[1]), bins)
            sim = float(np.minimum(before, after).sum()) if (before is not None and after is not None) else None
            strong_two = (not np.isnan(iou)) and (iou < low_iou)
            if sim is None and not strong_two:
                verdict = "unknown"
            elif (sim is not None and sim < same_car) or strong_two:
                verdict = "different-car (real)"
            else:
                verdict = "same-car (FALSE)"
            rows.append({"segment": seg, "track": tid, "rule": rule,
                         "appearance_sim": round(sim, 3) if sim is not None else "",
                         "iou": round(float(iou), 3) if not np.isnan(iou) else "",
                         "verdict": verdict})
        reader.close()

    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "_appearance_verdicts.csv"), index=False)
    keep = {(r["segment"], r["track"]) for r in rows if r["verdict"] != "same-car (FALSE)"}

    for sd in segdirs:
        seg = os.path.basename(sd)
        if seg not in checked:
            continue
        slp = os.path.join(sd, "pipeline_output", "1_split_log.csv")
        sl = pd.read_csv(slp)
        bak = slp.replace(".csv", "_full.csv")
        if not os.path.isfile(bak):
            sl.to_csv(bak, index=False)
        if not sl.empty:
            sl[sl["original_track_id"].astype(int).map(lambda t: (seg, int(t)) in keep)].to_csv(slp, index=False)

    sm_path = os.path.join(output_dir, "_SUMMARY.csv")
    if os.path.isfile(sm_path):
        sm = pd.read_csv(sm_path); new = []
        for _, row in sm.iterrows():
            seg = row["segment"]
            slp = os.path.join(output_dir, seg, "pipeline_output", "1_split_log.csv")
            sl = pd.read_csv(slp) if os.path.isfile(slp) else pd.DataFrame()
            det = sl["original_track_id"].nunique() if not sl.empty else 0
            prim = {}
            if not sl.empty:
                for tid, grp in sl.groupby("original_track_id"):
                    reasons = " ".join(grp["reason"].astype(str))
                    for tag in ("Rule A", "Rule B", "Rule C", "Rule D"):
                        if tag in reasons:
                            prim[int(tid)] = tag[-1]; break
            rc = {k: sum(1 for v in prim.values() if v == k) for k in "ABCD"}
            new.append([seg, row["tracks"], det, rc["A"], rc["B"], rc["C"], rc["D"], "ok"])
        pd.DataFrame(new, columns=["segment", "tracks", "detected", "A", "B", "C", "D", "status"]).to_csv(sm_path, index=False)

    real = sum(1 for r in rows if r["verdict"] == "different-car (real)")
    false = sum(1 for r in rows if r["verdict"] == "same-car (FALSE)")
    unk = sum(1 for r in rows if r["verdict"] == "unknown")
    print(f"appearance_filter: {len(rows)} checked -> {real} real kept, {false} false dropped, {unk} unknown kept")
    return real, false, unk


# ============================================================
# Clip + data CSV extraction
# ============================================================
def extract_clips(output_dir, video_dir=None, pad=20):
    """Write clip (if video available) + data CSV for each fault under output_dir."""
    try:
        import imageio
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("arial.ttf", 15)
        except Exception:
            font = ImageFont.load_default()
    except ImportError:
        imageio = None
    vids = _index_videos(video_dir) if video_dir else {}
    clip_root = os.path.join(output_dir, "_clips")
    os.makedirs(clip_root, exist_ok=True)
    n_clip = n_csv = 0

    for sd in sorted(glob.glob(os.path.join(output_dir, "*"))):
        seg = os.path.basename(sd)
        if not os.path.isdir(sd) or seg.startswith("_"):
            continue
        slp = os.path.join(sd, "pipeline_output", "1_split_log.csv")
        txt = os.path.join(sd, seg + ".txt")
        if not (os.path.isfile(slp) and os.path.isfile(txt)):
            continue
        sl = pd.read_csv(slp)
        if sl.empty:
            continue
        df = read_tracking_file(txt)
        segclip = os.path.join(clip_root, seg)
        os.makedirs(segclip, exist_ok=True)
        reader = imageio.get_reader(vids[seg]) if (imageio and seg in vids) else None
        for tid, grp in sl.groupby("original_track_id"):
            tid = int(tid)
            splits = sorted(set(int(x) for x in grp["split_at_frame"]))
            reason = " ; ".join(str(x) for x in grp["reason"])
            g = df[df.track_id == tid].sort_values("frame").copy()
            if g.empty:
                continue
            # ---- data CSV (+ before/after comparison block) ----
            g["segment_part"] = ["seg%d" % (1 + sum(1 for s in splits if f >= s)) for f in g.frame]
            g["note"] = ["<-- SPLIT POINT" if f in splits else "" for f in g.frame]
            parts = []
            for part, pg in g.groupby("segment_part"):
                pg = pg.sort_values("frame"); m = pg["class"].mode()
                parts.append((part, f"{int(pg.frame.min())}-{int(pg.frame.max())}", len(pg),
                              m.iloc[0] if len(m) else pg["class"].iloc[0],
                              round(float(pg.area.median()), 1), f"{pg.w.median():.0f}x{pg.h.median():.0f}",
                              f"({pg.cx.iloc[0]:.0f},{pg.cy.iloc[0]:.0f})", f"({pg.cx.iloc[-1]:.0f},{pg.cy.iloc[-1]:.0f})"))
            parts.sort(key=lambda p: int(p[0][3:]))
            with open(os.path.join(segclip, f"track{tid}_data.csv"), "w", encoding="utf-8", newline="") as f:
                f.write(f"# segment: {seg}\n# track: {tid} | {reason} | split_at_frame(s): {splits} | {len(g)} detections\n")
                f.write("# ===== WHAT THE SPLIT SEPARATED (before vs after) =====\n")
                f.write("# part | frames | n | dominant_class | med_area | med_box | start_cxcy | end_cxcy\n")
                for p in parts:
                    f.write("# " + " | ".join(str(x) for x in p) + "\n")
                f.write("# ======================================================\n")
                g.reindex(columns=_COLS).to_csv(f, index=False)
            n_csv += 1
            # ---- annotated clip ----
            if reader is None:
                continue
            sf = splits[0]
            f0, f1 = int(g.frame.min()), int(g.frame.max())
            box = {int(t.frame): (t.x1, t.y1, t.x2, t.y2) for t in g.itertuples()}
            cen = {int(t.frame): (float(t.cx), float(t.cy)) for t in g.itertuples()}
            writer = imageio.get_writer(os.path.join(segclip, f"track{tid}.mp4"),
                                        fps=10, quality=8, macro_block_size=None)
            pre, post = [], []
            for fi in range(max(f0 - pad, 0), f1 + pad + 1):
                try:
                    fr = reader.get_data(fi)
                except (IndexError, RuntimeError):
                    break
                img = Image.fromarray(fr).convert("RGB"); d = ImageDraw.Draw(img)
                if fi in cen:
                    (pre if fi <= sf else post).append(cen[fi])
                if len(pre) > 1:
                    d.line(pre, fill=(235, 40, 40), width=3)
                if len(post) > 1:
                    d.line(post, fill=(40, 120, 255), width=3)
                if fi >= sf and sf in cen:
                    x, y = cen[sf]
                    d.line([(x - 8, y - 8), (x + 8, y + 8)], fill=(255, 215, 0), width=3)
                    d.line([(x - 8, y + 8), (x + 8, y - 8)], fill=(255, 215, 0), width=3)
                if fi in box:
                    x1, y1, x2, y2 = box[fi]
                    d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40) if fi <= sf else (40, 120, 255), width=3)
                d.rectangle([0, 0, img.width, 20], fill=(0, 0, 0))
                d.text((4, 3), f"{seg[:26]} trk {tid} | {reason[:34]} | fr {fi}", fill=(255, 255, 0), font=font)
                writer.append_data(np.array(img))
            writer.close(); n_clip += 1
        if reader is not None:
            reader.close()
    print(f"extract_clips: {n_csv} data CSVs, {n_clip} clips -> {clip_root}")
    return n_clip, n_csv


# ============================================================
# Confusion matrices (scored against the appearance verdicts)
# ============================================================
def _draw_cm(path, title, subtitle, tp, fp, tn, ylabel="Actual (video-verified)", small=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array([[tp, 0], [fp, tn]])
    fig, ax = plt.subplots(figsize=(4.8, 4.4) if small else (5.4, 4.8), facecolor="white")
    disp = np.zeros((2, 2, 3))
    disp[0, 0] = (0.13, 0.40, 0.67); disp[1, 1] = (0.20, 0.55, 0.80)
    disp[0, 1] = (0.97, 0.92, 0.92); disp[1, 0] = (0.86, 0.30, 0.28)
    ax.imshow(disp, aspect="auto")
    lab = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            tc = "white" if (i == j or (i == 1 and j == 0)) else "#333"
            ax.text(j, i - 0.13, lab[i][j], ha="center", va="center", fontsize=13, fontweight="bold", color=tc)
            ax.text(j, i + 0.15, f"{cm[i, j]:,}", ha="center", va="center", fontsize=16, fontweight="bold", color=tc)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Faulty", "Clean"], fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Faulty", "Clean"], fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, color="#1a1a2e")
    plt.tight_layout(); plt.savefig(path, dpi=140, facecolor="white"); plt.close(fig)


def confusion_matrices(output_dir):
    """Overall + per-segment confusion matrices, written to
    <output>/confusion_matrix.png and <segment>/pipeline_output/confusion_matrix.png.

    If the appearance filter has run (_appearance_verdicts.csv present) the flagged
    tracks are split into TP (real merges) vs FP (same-car false positives). Without
    it, detections are shown unverified (TP = detected, FP = 0). Always runnable as
    long as _SUMMARY.csv exists."""
    spath = os.path.join(output_dir, "_SUMMARY.csv")
    if not os.path.isfile(spath):
        print("confusion_matrices: no _SUMMARY.csv — skipped")
        return
    sm = pd.read_csv(spath)
    sm["tracks"] = pd.to_numeric(sm["tracks"], errors="coerce").fillna(0).astype(int)
    sm["detected"] = pd.to_numeric(sm["detected"], errors="coerce").fillna(0).astype(int)
    total = int(sm["tracks"].sum())

    vpath = os.path.join(output_dir, "_appearance_verdicts.csv")
    verified = os.path.isfile(vpath)
    if verified:
        ver = pd.read_csv(vpath)
        real = ver[ver.verdict != "same-car (FALSE)"].groupby("segment").size().to_dict()
        false = ver[ver.verdict == "same-car (FALSE)"].groupby("segment").size().to_dict()
    ylab = "Actual (video-verified)" if verified else "Actual (unverified)"

    rows = []; TTP = TFP = 0
    for _, r in sm.iterrows():
        seg = r["segment"]; tot = int(r["tracks"]); det = int(r["detected"])
        tp, fp = (int(real.get(seg, 0)), int(false.get(seg, 0))) if verified else (det, 0)
        TTP += tp; TFP += fp; d = tp + fp
        outp = os.path.join(output_dir, seg, "pipeline_output", "confusion_matrix.png")
        if os.path.isdir(os.path.dirname(outp)):
            if verified:
                sub = f"{tot:,} tracks · {d} flagged · " + (f"precision {tp/d:.2f}" if d else "no detections")
            else:
                sub = f"{tot:,} tracks · {det} detected" + ("" if det else " · no detections")
            _draw_cm(outp, seg[:24], sub, tp, fp, tot - d, ylabel=ylab, small=True)
        rows.append({"segment": seg, "tracks": tot, "detected": d, "TP": tp,
                     "FP": fp, "TN": tot - d, "precision": round(tp / d, 3) if d else ""})
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, "_confusion_per_segment.csv"), index=False)

    det = TTP + TFP
    if verified:
        title = "Confusion Matrix (video appearance-verified)"
        sub = f"{det} detected of {total:,} tracks · precision {TTP/det:.2f}" if det else f"0 detected of {total:,} tracks"
    else:
        title = "Detection Matrix (unverified)"
        sub = f"{det} detected of {total:,} tracks"
    _draw_cm(os.path.join(output_dir, "confusion_matrix.png"), title, sub, TTP, TFP, total - det, ylabel=ylab)
    print(f"confusion_matrices: overall + {sum(1 for r in rows if r['detected'] > 0)} per-segment "
          f"({'verified' if verified else 'unverified'}; detected={det} of {total} tracks)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 8 — post-detection processing.")
    sub = ap.add_subparsers(dest="step", required=True)

    a1 = sub.add_parser("appearance", help="colour appearance false-positive filter")
    a1.add_argument("--output", required=True, help="results dir")
    a1.add_argument("--videos", required=True, help="dir of <segment>.mp4")
    a1.add_argument("--same-car", type=float, default=0.60, help="colour-similarity >= this = same car (drop)")
    a1.add_argument("--low-iou", type=float, default=0.30, help="box overlap < this = keep (two objects)")

    a2 = sub.add_parser("clips", help="annotated clip + data CSV per fault")
    a2.add_argument("--output", required=True, help="results dir")
    a2.add_argument("--videos", default=None, help="dir of <segment>.mp4 (omit for CSVs only)")
    a2.add_argument("--pad", type=int, default=20, help="frames of context padding each side")

    a3 = sub.add_parser("confusion", help="confusion matrices from appearance verdicts")
    a3.add_argument("--output", required=True, help="results dir")

    a = ap.parse_args()
    if a.step == "appearance":
        appearance_filter(a.output, a.videos, a.same_car, a.low_iou)
    elif a.step == "clips":
        extract_clips(a.output, a.videos, a.pad)
    else:
        confusion_matrices(a.output)
