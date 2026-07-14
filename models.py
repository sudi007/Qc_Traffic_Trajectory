"""
models.py — data-derived models and calibration used across the pipeline.

  make_zones(df)                 Stage 3: auto-generate 4 flow-aligned corridor
                                 zones (A-B-C-D) from the traffic's dominant axis.
  fit_residual / build_reference / classify / fits_model
                                 Stage 4/5: degree-4 polynomial reference fit and
                                 residual model learned from the good tracks.
  tune(verbose=True)             supervised per-camera threshold tuning: sweep
                                 candidate RES_THRESH values against the labelled
                                 faulty tracks, keep the strictest at precision 1.0.
                                 Writes tuned_thresholds.json. CLI: python models.py
"""
import os, json
import numpy as np
import split_trajectory as ST
from split_trajectory import detect_splits
from stage1_parse import read_tracking_file
from config import _ROOT, GROUND_TRUTH_FAULTY




# ============================================================
# from auto_zones.py
# ============================================================

N_ZONES     = 4

MARGIN_FRAC = 0.04

def make_zones(df):
    cx0, cx1 = float(df["cx"].min()), float(df["cx"].max())
    cy0, cy1 = float(df["cy"].min()), float(df["cy"].max())
    rx, ry = cx1 - cx0, cy1 - cy0
    horizontal = rx >= ry          # road runs left↔right → vertical bands on x

    zones = []
    if horizontal:
        m   = MARGIN_FRAC * rx
        lo, hi = cx0 - m, cx1 + m
        p0, p1 = cy0 - MARGIN_FRAC * ry, cy1 + MARGIN_FRAC * ry
        for i in range(N_ZONES):
            a = lo + (hi - lo) * i / N_ZONES
            b = lo + (hi - lo) * (i + 1) / N_ZONES
            pts = [[a, p0], [b, p0], [b, p1], [a, p1]]
            zones.append({"label": chr(65 + i),
                          "points": [[float(x), float(y)] for x, y in pts]})
        orient = "horizontal road → vertical bands"
    else:
        m   = MARGIN_FRAC * ry
        lo, hi = cy0 - m, cy1 + m
        p0, p1 = cx0 - MARGIN_FRAC * rx, cx1 + MARGIN_FRAC * rx
        for i in range(N_ZONES):
            a = lo + (hi - lo) * i / N_ZONES
            b = lo + (hi - lo) * (i + 1) / N_ZONES
            pts = [[p0, a], [p1, a], [p1, b], [p0, b]]
            zones.append({"label": chr(65 + i),
                          "points": [[float(x), float(y)] for x, y in pts]})
        orient = "vertical road → horizontal bands"
    return zones, orient



# ============================================================
# from poly_model.py
# ============================================================

POLY_DEGREE = 4

SAMPLE_N    = 25

MIN_FIT_LEN = 25

GOOD_PCTILE = 90

MARGIN      = 1.15

def fit_residual(cx, cy, degree=POLY_DEGREE):
    """
    Fit a degree-`degree` polynomial to the path point-by-point and return
    (max_residual, rms_residual, argmax_index) in pixels. The residual is the
    per-point Euclidean distance from the smooth fitted curve; argmax_index is
    the worst-fitting point = the most likely fault location.
    """
    n = len(cx)
    if n < degree + 2:
        return 0.0, 0.0, 0
    t = np.linspace(0.0, 1.0, n)
    d = min(degree, n - 1)
    try:
        rx = cx - np.polyval(np.polyfit(t, cx, d), t)
        ry = cy - np.polyval(np.polyfit(t, cy, d), t)
    except (np.linalg.LinAlgError, ValueError):
        return 0.0, 0.0, 0
    res = np.hypot(rx, ry)
    return float(res.max()), float(np.sqrt((res ** 2).mean())), int(np.argmax(res))

def build_reference(non_faulty_df, sample_n=SAMPLE_N, seed=42):
    """
    Learn the 'good fit' residual threshold from non-faulty trajectories.

    Parameters
    ----------
    non_faulty_df : DataFrame of tracks believed non-faulty (cx, cy, track_id).
    sample_n      : how many non-faulty tracks to sample for the model.

    Returns a model dict, or None if there are too few usable tracks.
    """
    tracks = [g for _, g in non_faulty_df.groupby("track_id")
              if len(g) >= MIN_FIT_LEN]
    if len(tracks) < 3:
        return None

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tracks), size=min(sample_n, len(tracks)), replace=False)
    max_res, rms_res = [], []
    for i in pick:
        g = tracks[i].sort_values("frame")
        mx, rm, _ = fit_residual(g["cx"].values.astype(float),
                                 g["cy"].values.astype(float))
        max_res.append(mx)
        rms_res.append(rm)

    return {
        "degree":     POLY_DEGREE,
        "n_samples":  len(pick),
        "max_thresh": float(np.percentile(max_res, GOOD_PCTILE) * MARGIN),
        "rms_thresh": float(np.percentile(rms_res, GOOD_PCTILE) * MARGIN),
        "sample_max": max_res,
        "sample_rms": rms_res,
    }

def classify(track_df, model):
    """
    Classify one trajectory against the good model.
    Returns (is_faulty, max_residual, fault_index_in_sorted_track).
    A path too short to fit is treated as non-faulty here (it cannot be a merge
    of two real objects); short-fragment handling lives in the validator.
    """
    g = track_df.sort_values("frame").reset_index(drop=True)
    if len(g) < MIN_FIT_LEN:
        return False, 0.0, 0
    mx, _, ai = fit_residual(g["cx"].values.astype(float),
                             g["cy"].values.astype(float))
    return (mx > model["max_thresh"]), mx, ai

def fits_model(track_df, model):
    """
    Validation predicate for a split half: does it fit the good model?
    Returns (keep: bool, max_residual). A segment shorter than MIN_FIT_LEN is a
    noise fragment and does NOT fit (cannot be a real trajectory).
    """
    g = track_df.sort_values("frame")
    if len(g) < MIN_FIT_LEN:
        return False, None
    mx, _, _ = fit_residual(g["cx"].values.astype(float),
                            g["cy"].values.astype(float))
    return (mx <= model["max_thresh"]), mx



# ============================================================
# from tune_thresholds.py
# ============================================================

SWEEP   = list(range(20, 165, 5))

DEFAULT = 70.0

def metrics(detected, gt):
    tp = detected & gt; fp = detected - gt; fn = gt - detected
    P = len(tp) / len(detected) if detected else 1.0
    R = len(tp) / len(gt) if gt else 0.0
    return P, R, len(tp), len(fn), len(fp)

def tune(verbose: bool = True) -> dict:
    """
    Run the supervised sweep against ground truth and write tuned_thresholds.json.

    Returns the tuned-thresholds dict. Importable so main.py can self-calibrate
    inline (python main.py --tune); also runnable standalone.
    """
    # Load each labelled segment once
    segdata = {}
    for name, gt in GROUND_TRUTH_FAULTY.items():
        txt = os.path.join(_ROOT, f"{name}_out", f"{name}.txt")
        if not os.path.isfile(txt):
            continue
        df = read_tracking_file(txt)
        scene = (float(df.cx.min()), float(df.cx.max()),
                 float(df.cy.min()), float(df.cy.max()))
        segdata[name] = (df, scene, set(gt))

    if not segdata:
        if verbose:
            print("  No labelled segments found — cannot tune (need ground truth).")
        return {}

    # Detected set for every (threshold, segment)
    detected = {thr: {} for thr in SWEEP}
    for thr in SWEEP:
        ST.RES_THRESH = thr
        for name, (df, scene, gt) in segdata.items():
            detected[thr][name] = {int(t) for t, g in df.groupby("track_id")
                                   if detect_splits(g, scene_bounds=scene)[0]}

    # Per-camera optimum: max recall at P=1.0, tie-break higher thr (more margin)
    tuned_per = {}
    if verbose:
        print("Per-camera optimal RES_THRESH (lowest value keeping precision = 1.0):")
    for name, (df, scene, gt) in segdata.items():
        best = None  # (recall, thr)
        for thr in SWEEP:
            P, R, tp, fn, fp = metrics(detected[thr][name], gt)
            if P >= 1.0 and (best is None or (R, thr) > best[:2]):
                best = (R, thr, tp, fn, fp)
        thr = best[1] if best else DEFAULT
        tuned_per[name] = float(thr)
        if verbose:
            P, R, tp, fn, fp = metrics(detected[thr][name], gt)
            print(f"  {name[:40]:42} thr={thr:5.0f}  P={P:.3f} R={R:.3f}  TP/FN/FP={tp}/{fn}/{fp}")

    # Global optimum: one value maximizing overall recall at overall P=1.0
    best_g = None
    for thr in SWEEP:
        TP = FN = FP = 0
        for name, (df, scene, gt) in segdata.items():
            d = detected[thr][name]
            TP += len(d & gt); FN += len(gt - d); FP += len(d - gt)
        P = TP / (TP + FP) if (TP + FP) else 1.0
        R = TP / (TP + FN) if (TP + FN) else 0.0
        if P >= 1.0 and (best_g is None or (R, thr) > best_g[:2]):
            best_g = (R, thr, TP, FN, FP)
    global_thr = float(best_g[1]) if best_g else DEFAULT

    out = {"_global": global_thr, "_default": DEFAULT,
           "per_camera": {n: tuned_per[n] for n in segdata}}
    with open(os.path.join(_ROOT, "tuned_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if verbose:
        print(f"\nGlobal optimal: {global_thr:.0f}px  (overall R={best_g[0]:.3f})")
        print(f"  -> wrote tuned_thresholds.json")
    return out



if __name__ == "__main__":
    tune()
