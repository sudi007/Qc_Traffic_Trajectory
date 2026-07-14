"""
split_trajectory.py
===================
Detect false object-trajectory connections in a single track and split it
into clean per-object segments.

Design (precision-first)
------------------------
A false connection means the tracker merged two real objects under one ID. The
shared physical signature is that the track "goes out and comes back" — a single
real object on a road moves monotonically and leaves once it reaches the edge of
view. Two rules capture this, both calibrated to each camera's scene extent so
they adapt to roads running horizontally, vertically, or diagonally. Tuned
across four cameras to the precision = 1.0 frontier (zero valid tracks split out
of ~6,500). See tune_thresholds.py for the supervised threshold sweep.

    RULE A — FULL-FRAME REVERSAL (a.k.a. "Bounce-Back"). The centroid reaches BOTH edges of an axis
    (left+right OR top+bottom) and then returns toward its origin (low
    "straightness"). One object exits a frame edge and a different one enters
    from the same side going the other way. Valid look-alikes (a car that
    approaches and reverses at a junction) only reach ONE edge, so they pass.

    RULE B — ROUND-TRIP (return with residual). For cameras where the road runs into the
    distance and merged tracks never touch the frame edges: the ID covers a long
    path (travel > MIN_TRAVEL of a scene axis), ends back near where it started
    (low straightness), and the path cannot be fit by one smooth curve (large
    polynomial residual). Axis-agnostic.

    RULE C — STOP-SWAP (distant-queue dwell swap). A subtler merge that A and B both miss:
    the ID parks on a tiny, near-stationary blob in the far field (where distant
    cars queue and the tracker confuses one for another) between two genuinely
    moving objects. The centroid stays continuous and polynomial-smooth, so the
    only tell is a long interior STATIONARY dwell flanked by real motion, where
    the dwell box is far smaller than the flanks (a distant blob, not a close car
    that stopped at a junction — which has the opposite area ratio). Tuned to the
    precision = 1.0 frontier; recovers 11 of the 12 dwell-swap merges the reversal
    rules miss while splitting zero valid tracks. See _detect_dwell_swap.

NOTE on what is intentionally NOT detected
------------------------------------------
Some labelled faults are merges between a bicycle/motorcycle and a pedestrian
(e.g. tracks 240, 516). These are only visible in the raw class labels, and the
bicycle/pedestrian class signal is unreliable (the detector routinely confuses
cyclists and pedestrians, and at least one *valid* track shows the same
pattern). Flagging them cannot be done without also splitting valid tracks, so
they are left for manual review rather than violating the "never split a valid
trajectory" requirement. See find_class_merge_candidates() which surfaces them
as a non-splitting report.

Usage
-----
    from split_trajectory import detect_splits, split_signal_metadata

    break_frames, reasons = detect_splits(track_df, scene_bounds=(cx_lo, cx_hi,
                                                                   cy_lo, cy_hi))
"""

import math
import pandas as pd
import numpy as np


# ── thresholds ────────────────────────────────────────────────────────────────
# Tuned across four cameras (north_east / north_west / south_west) to the
# precision = 1.0 frontier: these are the loosest values that still split ZERO
# valid trajectories across ~6,500 tracks. Loosening any of them starts to
# produce false positives. See tune_thresholds.py for the supervised sweep.

STRAIGHT_MAX     = 0.18   # net_displacement / path_length below this = "returns to origin"
EDGE_FRAC        = 0.06   # within 6% of a scene edge counts as "reached the edge"
MIN_REV_LEN      = 25     # minimum detections to evaluate a reversal
RES_THRESH       = 70.0   # poly residual (px) for the return+residual rule
MIN_TRAVEL       = 0.45   # min fraction of a scene axis travelled (ignore tiny wobble)
LOOP_SEP         = 0.125  # Rule-B loop guard: if the return half is separated from
                          # the outbound half by more than this fraction of the scene
                          # diagonal, the track LOOPS (one vehicle going around a
                          # roundabout / turning) rather than RETRACING (two objects
                          # out-and-back). Suppress the split. Set above the max seen
                          # on labelled real merges (0.122) so P/R there is preserved.

# Rule C — DISTANT-QUEUE DWELL SWAP. A merge where the ID parks on a tiny
# far-field blob between two moving objects. Tuned on the north_west camera to
# the precision = 1.0 frontier (recovers all but the rarest swap, splits ZERO
# valid tracks across all four cameras). See _detect_dwell_swap.
DWELL_MIN        = 50     # min length (samples) of the interior stationary run
DWELL_STILL_FRAC = 0.04   # stationary radius as a fraction of the scene diagonal
DWELL_FLANK      = 0.25   # min motion (scene-diag fraction) required on BOTH sides
DWELL_AREA_RATIO = 2.0    # flank median box area / dwell median box area above this
                          # = the dwell is a distant blob, not a close stopped car
# Area-independent path for a far->far swap (the two objects are the same size,
# so there is no area contrast). A *valid* parked car dwells at the START or END
# of its track (one flank has ~zero motion); only a merge dwells this long in the
# interior with strong motion on BOTH sides. Tuned to 0 false positives.
DWELL_LONG       = 200    # a very long interior dwell ...
DWELL_BOTH_FLANK = 0.40   # ... flanked by strong motion on BOTH sides = a swap

# Rule D — CORNER HAND-OFF (baton-pass cusp). A merge at a sharp corner: the heading reverses
# sharply WHILE the object is still moving fast on both sides (one vehicle must
# slow to ~0 to turn that hard, so sustained speed => two objects), and the box
# before the cusp barely overlaps the box after it (different objects, not one
# pivoting). Tightly gated — the only track it fires on across all four cameras
# is the genuine corner-merge. See _detect_baton_cusp.
CUSP_W         = 8       # frames each side of a candidate cusp
CUSP_ANGLE     = 150.0   # min heading-reversal angle (deg) — velocity nearly flips
CUSP_MIN_SPEED = 10.0    # min displacement over the window on BOTH sides (px)
CUSP_MAX_IOU   = 0.20    # box(before) vs box(after) overlap must be below this
CUSP_STRAIGHT_MAX = 0.60 # a real ~150 deg hand-off leaves a low-straightness track;
                         # a near-straight track (high straightness) with a 150 deg
                         # spike is tracking jitter, not a corner hand-off — skip it.
CUSP_MIN_PATHFRAC = 0.50 # a real hand-off = two vehicles covering real distance; the
                         # track's path must span >= this fraction of the scene
                         # diagonal. A distant object jittering in place (tiny path)
                         # fakes a sharp angle — skip it.

# General
MIN_DETECTIONS   = 20     # skip tracks shorter than this
MIN_SEGMENT_DETS = 4      # keep a split point at least this many samples from a track end

# Annotation thresholds — DIAGNOSTIC ONLY. They do NOT affect detection; they
# describe what a confirmed merge looks like (comparing the two split segments)
# for the split log and the fault-reason matrix.
ANN_JUMP   = 1.0   # relative centroid jump at the join > this = "large jump"
ANN_IOU    = 0.30  # box overlap at the join < this = "low IoU"
ANN_SIZE   = 1.8   # ratio of the two segments' median box areas > this
ANN_SHAPE  = 1.5   # ratio of the two segments' median aspect ratios > this

# Classes to exclude (kept identical to stage1_parse.EXCLUDE_CLASSES)
EXCLUDE_CLASSES = ["pedestrian"]

# Class groups used only by the (non-splitting) class-merge reporter
_CLASS_GROUP = {"pedestrian": "ped", "bicycle": "twowheel", "cl1_motorcycle": "twowheel"}
def _group_of(c: str) -> str:
    return _CLASS_GROUP.get(c, "vehicle")


# ── helpers ───────────────────────────────────────────────────────────────────

def _iou(a, b):
    """Intersection-over-union of two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter  = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _ensure_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """Add centroid, diagonal, area, aspect_ratio if not already present.
    Also removes excluded classes (e.g. pedestrians) before any analysis."""
    df = df.copy()
    if EXCLUDE_CLASSES:
        df = df[~df["class"].isin(EXCLUDE_CLASSES)].reset_index(drop=True)
    if "w" not in df.columns:
        df["w"] = df["x2"] - df["x1"]
        df["h"] = df["y2"] - df["y1"]
    if "area" not in df.columns:
        df["area"] = df["w"] * df["h"]
    if "cx" not in df.columns:
        df["cx"] = (df["x1"] + df["x2"]) / 2
        df["cy"] = (df["y1"] + df["y2"]) / 2
    if "diagonal" not in df.columns:
        df["diagonal"] = np.sqrt(df["w"]**2 + df["h"]**2).clip(lower=1.0)
    if "aspect_ratio" not in df.columns:
        df["aspect_ratio"] = (df["w"] / df["h"].replace(0, np.nan)).round(4)
    return df


# ── detection signals ─────────────────────────────────────────────────────────

def _straightness(cx, cy):
    """net displacement / path length. ~1 = straight through, ~0 = returns to origin."""
    net  = math.hypot(cx[-1] - cx[0], cy[-1] - cy[0])
    path = np.hypot(np.diff(cx), np.diff(cy)).sum()
    return net / max(path, 1.0)


def _poly_residual(cx, cy):
    """Max distance of any point from a smooth degree-4 path through the track."""
    n = len(cx)
    t = np.linspace(0.0, 1.0, n)
    deg = min(4, n - 1)
    try:
        rx = cx - np.polyval(np.polyfit(t, cx, deg), t)
        ry = cy - np.polyval(np.polyfit(t, cy, deg), t)
    except (np.linalg.LinAlgError, ValueError):
        return 0.0, 0
    res = np.hypot(rx, ry)
    return float(res.max()), int(np.argmax(res))


def _turnaround_index(cx, cy):
    """
    Index of the turn-around in an out-and-back track — the point farthest along
    the dominant travel axis, i.e. where the outbound object ends and the return
    object begins. This is the correct place to split a merged track: it cuts the
    path into the outbound trajectory and the return trajectory, rather than
    lopping off a fragment at one end.
    """
    a = cx if (cx.max() - cx.min()) >= (cy.max() - cy.min()) else cy
    mid = (a.min() + a.max()) / 2.0
    # If the track starts on the low side it travelled to the high extreme and
    # back (turn-around at the max); otherwise the reverse.
    return int(np.argmax(a)) if a[0] < mid else int(np.argmin(a))


def _return_loop_separation(cx, cy, ti, scene):
    """
    How far the RETURN half strays from the OUTBOUND half, as a fraction of the
    scene diagonal.

    A real out-and-back merge (two objects on the same road) RETRACES: every
    return point sits near an outbound point -> small separation. A single vehicle
    going around a roundabout / turning LOOPS: it comes back on a different route
    -> large separation. Used by Rule B to suppress legitimate loops.
    """
    n = len(cx)
    if ti < 3 or ti > n - 3:
        return 0.0
    diag = math.hypot(scene[1] - scene[0], scene[3] - scene[2])
    ox, oy = cx[:ti], cy[:ti]
    nearest = [float(np.min(np.hypot(ox - cx[i], oy - cy[i]))) for i in range(ti, n)]
    return float(np.median(nearest)) / max(diag, 1.0)


def _detect_full_frame_reversal(g, scene):
    """
    Rule A — the track crosses an entire scene axis and returns.

    One object exits a frame edge and a different one enters from the same side
    going the other way; the tracker keeps the ID. The centroid therefore
    reaches BOTH edges of an axis (left+right, OR top+bottom) and then returns
    toward its origin (low straightness). Works for roads running horizontally,
    vertically, or diagonally.

    Returns (split_frame, reason) or (None, None).
    """
    n = len(g)
    if n < MIN_REV_LEN:
        return None, None
    cx = g["cx"].values.astype(float)
    cy = g["cy"].values.astype(float)
    cx_lo, cx_hi, cy_lo, cy_hi = scene
    spanx = max(cx_hi - cx_lo, 1.0); spany = max(cy_hi - cy_lo, 1.0)

    both_x = (cx.min() <= cx_lo + EDGE_FRAC * spanx and
              cx.max() >= cx_hi - EDGE_FRAC * spanx)
    both_y = (cy.min() <= cy_lo + EDGE_FRAC * spany and
              cy.max() >= cy_hi - EDGE_FRAC * spany)
    if not (both_x or both_y):
        return None, None
    if _straightness(cx, cy) >= STRAIGHT_MAX:
        return None, None

    idx = _turnaround_index(cx, cy)
    return int(g["frame"].iloc[idx]), f"Rule A: full-frame reversal (straightness={_straightness(cx,cy):.2f})"


def _detect_return_residual(g, scene):
    """
    Rule B — the track returns toward its origin along a NON-smooth path.

    Catches merged objects that don't reach the frame edges (e.g. the camera
    where the road runs into the distance): the ID covers a long path, ends back
    near where it started (low straightness), and the path cannot be fit by a
    single smooth curve (large polynomial residual). Axis-agnostic.

    Returns (split_frame, reason) or (None, None).
    """
    n = len(g)
    if n < MIN_REV_LEN:
        return None, None
    cx = g["cx"].values.astype(float)
    cy = g["cy"].values.astype(float)
    cx_lo, cx_hi, cy_lo, cy_hi = scene
    spanx = max(cx_hi - cx_lo, 1.0); spany = max(cy_hi - cy_lo, 1.0)

    travel = max((cx.max() - cx.min()) / spanx, (cy.max() - cy.min()) / spany)
    if travel < MIN_TRAVEL:
        return None, None
    if _straightness(cx, cy) >= STRAIGHT_MAX:
        return None, None
    max_res, _ = _poly_residual(cx, cy)
    if max_res < RES_THRESH:
        return None, None

    # Loop guard — a single vehicle going around a roundabout / making a large turn
    # also returns toward its origin with a high residual, but it LOOPS (comes back
    # on a different route) rather than RETRACING like a genuine out-and-back merge.
    # Suppress it when the two halves are spatially separated.
    idx = _turnaround_index(cx, cy)
    if _return_loop_separation(cx, cy, idx, scene) > LOOP_SEP:
        return None, None

    # The residual only DETECTS the fault; split at the turn-around (where the
    # outbound and return objects meet), kept away from the track ends.
    idx = min(max(idx, MIN_SEGMENT_DETS), n - 1 - MIN_SEGMENT_DETS)
    return int(g["frame"].iloc[idx]), f"Rule B: round-trip (residual={max_res:.0f}px)"


def _detect_dwell_swap(g, scene):
    """
    Rule C — distant-queue dwell swap.

    Catches a merge that neither reversal rule sees: the ID latches onto a tiny,
    near-stationary blob in the far field (where distant cars queue and the
    tracker confuses one for another) between two genuinely moving objects. The
    centroid is continuous frame-to-frame, never reaches a frame edge, and is
    smooth enough to fit a polynomial — so Rules A and B both pass it.

    Signature (all required):
      * a long interior run where the centroid stays within DWELL_STILL_FRAC of
        the scene diagonal (the dwell on the far blob),
      * real motion (>= DWELL_FLANK of the scene) on BOTH sides of that run,
      * the dwell's median box area is much smaller than the flanks'
        (DWELL_AREA_RATIO) — i.e. it is a DISTANT blob, not a close car that
        legitimately stopped at a junction (which has area_ratio ~< 1).

    Split at the MIDDLE of the dwell — the turn-around / apex of the out-and-back,
    so the break lands at the turn (consistent with Rules A and B), splitting the
    stationary stretch evenly between the outbound and return objects. Returns
    (frame, reason).
    """
    n = len(g)
    if n < MIN_REV_LEN:
        return None, None
    cx = g["cx"].values.astype(float)
    cy = g["cy"].values.astype(float)
    area = g["area"].values.astype(float)
    cx_lo, cx_hi, cy_lo, cy_hi = scene
    scene_diag = max(math.hypot(cx_hi - cx_lo, cy_hi - cy_lo), 1.0)
    still_r = DWELL_STILL_FRAC * scene_diag

    # Longest run that never strays more than still_r from where the run started.
    best_len, best_s, best_e = 0, 0, 0
    s = 0
    for i in range(1, n):
        if math.hypot(cx[i] - cx[s], cy[i] - cy[s]) > still_r:
            if (i - s) > best_len:
                best_len, best_s, best_e = i - s, s, i
            s = i
    if (n - s) > best_len:
        best_len, best_s, best_e = n - s, s, n - 1
    if best_len < DWELL_MIN:
        return None, None

    def _span(a, b):
        if b - a < 2:
            return 0.0
        return float(np.hypot(cx[a:b].max() - cx[a:b].min(),
                              cy[a:b].max() - cy[a:b].min()) / scene_diag)
    motion_before = _span(0, best_s)
    motion_after  = _span(best_e, n)
    if motion_before < DWELL_FLANK or motion_after < DWELL_FLANK:
        return None, None

    dwell_area = float(np.median(area[best_s:best_e + 1]))
    flank = np.concatenate([area[:best_s], area[best_e + 1:]])
    flank_area = float(np.median(flank)) if flank.size else dwell_area
    area_ratio = flank_area / max(dwell_area, 1.0)

    # Confirm the swap by EITHER signature:
    #   (a) the dwell is a distant blob, much smaller than the moving flanks, OR
    #   (b) a far->far swap with no size contrast — caught instead by a very long
    #       interior dwell with strong motion on BOTH sides (a real parked car
    #       only ever dwells at one END of its track, never the deep interior).
    far_blob   = area_ratio >= DWELL_AREA_RATIO
    long_swap  = (best_len >= DWELL_LONG and
                  min(motion_before, motion_after) >= DWELL_BOTH_FLANK)
    if not (far_blob or long_swap):
        return None, None

    mid = best_s + best_len // 2            # dwell midpoint ≈ the turn-around
    return int(g["frame"].iloc[mid]), (
        f"Rule C: stop-swap (dwell={best_len}, area_ratio={area_ratio:.1f})")


def _detect_baton_cusp(g, scene):
    """
    Rule D — baton-pass cusp (a merge at a sharp corner).

    One object hands the ID to another at a corner. Signature (all required):
      * the heading reverses sharply (>= CUSP_ANGLE) somewhere interior,
      * the object is STILL moving fast on BOTH sides of that reversal
        (>= CUSP_MIN_SPEED over the window) — a single vehicle physically must
        slow to ~0 to turn that hard, so sustained speed through the flip means
        two different objects,
      * the box CUSP_W frames before the cusp barely overlaps the box CUSP_W
        frames after it (IoU < CUSP_MAX_IOU) — confirming two objects, not one
        car pivoting (which keeps its box roughly in place through the turn).

    Split at the cusp frame. Returns (frame, reason) or (None, None).
    """
    n = len(g)
    if n < 2 * CUSP_W + 1:
        return None, None
    cx = g["cx"].values.astype(float); cy = g["cy"].values.astype(float)
    # A genuine ~150 deg hand-off makes the track double back (low straightness). A
    # near-straight track that trips the angle test is jitter, not a hand-off — skip.
    if _straightness(cx, cy) >= CUSP_STRAIGHT_MAX:
        return None, None
    # A real hand-off covers real distance; a distant object jittering in place has a
    # tiny path relative to the scene and only fakes a sharp angle — skip it.
    diag = math.hypot(scene[1] - scene[0], scene[3] - scene[2])
    if float(np.hypot(np.diff(cx), np.diff(cy)).sum()) < CUSP_MIN_PATHFRAC * diag:
        return None, None
    x1 = g["x1"].values.astype(float); y1 = g["y1"].values.astype(float)
    x2 = g["x2"].values.astype(float); y2 = g["y2"].values.astype(float)
    fr = g["frame"].values

    best_ang, bi, best_minspeed = 0.0, -1, 0.0
    for i in range(CUSP_W, n - CUSP_W):
        v1x, v1y = cx[i] - cx[i-CUSP_W], cy[i] - cy[i-CUSP_W]
        v2x, v2y = cx[i+CUSP_W] - cx[i], cy[i+CUSP_W] - cy[i]
        s1 = math.hypot(v1x, v1y); s2 = math.hypot(v2x, v2y)
        if s1 == 0 or s2 == 0:
            continue
        ang = math.degrees(math.acos(
            max(-1.0, min(1.0, (v1x*v2x + v1y*v2y) / (s1*s2)))))
        if ang > best_ang:
            best_ang, bi, best_minspeed = ang, i, min(s1, s2)

    if bi < 0 or best_ang < CUSP_ANGLE or best_minspeed < CUSP_MIN_SPEED:
        return None, None
    iou_cross = _iou([x1[bi-CUSP_W], y1[bi-CUSP_W], x2[bi-CUSP_W], y2[bi-CUSP_W]],
                     [x1[bi+CUSP_W], y1[bi+CUSP_W], x2[bi+CUSP_W], y2[bi+CUSP_W]])
    if iou_cross >= CUSP_MAX_IOU:
        return None, None
    return int(fr[bi]), f"Rule D: corner hand-off (angle={best_ang:.0f}, iou={iou_cross:.2f})"


# ── step 1: detect where splits should happen ─────────────────────────────────

def detect_splits(track_df: pd.DataFrame, scene_bounds: tuple = None) -> tuple:
    """
    Detect where false connections occurred in a single track.

    Parameters
    ----------
    track_df     : per-track DataFrame (from read_tracking_file).
    scene_bounds : (cx_lo, cx_hi, cy_lo, cy_hi) scene-wide centroid range, used
                   to calibrate the "reached a frame edge" / "travelled far"
                   tests. If None, the track's own range is used (degraded — only
                   for standalone debugging). A 2-tuple (cx_lo, cx_hi) is also
                   accepted for backward compatibility.

    Returns
    -------
    (break_frames, reasons) — parallel lists, sorted by frame, deduplicated.
    """
    g = _ensure_geometry(track_df).sort_values("frame").reset_index(drop=True)
    n = len(g)
    if n < MIN_DETECTIONS:
        return [], []

    if scene_bounds is None:
        scene = (float(g["cx"].min()), float(g["cx"].max()),
                 float(g["cy"].min()), float(g["cy"].max()))
    elif len(scene_bounds) == 2:                       # backward compat (cx only)
        scene = (float(scene_bounds[0]), float(scene_bounds[1]),
                 float(g["cy"].min()), float(g["cy"].max()))
    else:
        scene = tuple(float(v) for v in scene_bounds)

    candidates = []   # (frame, reason)
    for fn in (_detect_full_frame_reversal, _detect_return_residual,
               _detect_dwell_swap, _detect_baton_cusp):
        fr, reason = fn(g, scene)
        if fr is not None:
            candidates.append((fr, reason))

    # Dedupe split points that fall within MIN_REV_LEN frames of each other
    # (the rules often agree on the same turn-around) — keep the first.
    candidates.sort(key=lambda c: c[0])
    break_frames, reasons = [], []
    for fr, reason in candidates:
        if break_frames and abs(fr - break_frames[-1]) < MIN_REV_LEN:
            continue
        break_frames.append(int(fr))
        reasons.append(reason)

    return break_frames, reasons


def split_signal_metadata(track_df: pd.DataFrame, split_frame: int) -> dict:
    """
    Characterise a confirmed split for the split log and fault-reason matrix.

    Records both the geometry AT the join (relative jump, IoU between the last
    box before and the first box after) and a comparison of the two resulting
    SEGMENTS (outbound vs return): their median size, aspect ratio, and dominant
    class. The boolean flags are diagnostic annotations only — they do not affect
    detection (which already happened) — they describe what the merge looks like.
    """
    g = _ensure_geometry(track_df).sort_values("frame").reset_index(drop=True)
    idx = int((g["frame"] - split_frame).abs().argsort().iloc[0])
    si = max(idx, 1)
    prev = g.iloc[si - 1]; curr = g.iloc[si]

    ov   = _iou([prev.x1, prev.y1, prev.x2, prev.y2],
                [curr.x1, curr.y1, curr.x2, curr.y2])
    rel  = math.hypot(curr.cx - prev.cx, curr.cy - prev.cy) / max(float(prev.diagonal), 1.0)

    # Segment-level comparison: A = before the split, B = from the split on.
    A = g[g["frame"] <  split_frame]
    B = g[g["frame"] >= split_frame]
    aA = float(A["area"].median()) if len(A) else float(prev.area)
    aB = float(B["area"].median()) if len(B) else float(curr.area)
    area_ratio = max(aA, aB) / max(min(aA, aB), 1.0)
    sA = float(A["aspect_ratio"].median()) if len(A) else float(prev.aspect_ratio)
    sB = float(B["aspect_ratio"].median()) if len(B) else float(curr.aspect_ratio)
    asp_change = (max(sA, sB) / max(min(sA, sB), 1e-6)
                  if sA and sB and not (pd.isna(sA) or pd.isna(sB)) else 1.0)
    clsA = str(A["class"].mode().iloc[0]) if len(A) else str(prev["class"])
    clsB = str(B["class"].mode().iloc[0]) if len(B) else str(curr["class"])

    return {
        "previous_frame": int(prev["frame"]),
        "relative_jump":  round(float(rel), 4),
        "iou":            round(float(ov), 4),
        "area_ratio":     round(float(area_ratio), 2),
        "aspect_change":  round(float(asp_change), 2),
        "class_before":   clsA,
        "class_after":    clsB,
        "large_jump":     bool(rel > ANN_JUMP),
        "low_iou":        bool(ov < ANN_IOU),
        "size_change":    bool(area_ratio > ANN_SIZE),
        "shape_change":   bool(asp_change > ANN_SHAPE),
        "class_change":   bool(clsA != clsB),
    }


# ── non-splitting class-merge reporter (manual review) ────────────────────────

def find_class_merge_candidates(track_df: pd.DataFrame,
                                min_minority_run: int = 10) -> list:
    """
    Surface tracks that mix incompatible class groups (e.g. pedestrian merged
    with bicycle) for MANUAL review. This is reported, NOT auto-split, because
    the bicycle/pedestrian class signal is too unreliable to split on without
    risking valid trajectories. Operates on RAW class labels (call before any
    pedestrian filtering).

    Returns a list of {boundary_frame, from_group, to_group} dicts.
    """
    g = track_df.sort_values("frame").reset_index(drop=True)
    n = len(g)
    if n < 2 * min_minority_run:
        return []
    groups = g["class"].map(_group_of).values
    runs, start = [], 0
    for i in range(1, n):
        if groups[i] != groups[i-1]:
            runs.append((start, i-1, groups[start])); start = i
    runs.append((start, n-1, groups[start]))
    big = [(s, e, gp) for s, e, gp in runs if (e - s + 1) >= min_minority_run]
    out = []
    for k in range(1, len(big)):
        if big[k][2] != big[k-1][2]:
            out.append({"boundary_frame": int(g["frame"].iloc[big[k][0]]),
                        "from_group": big[k-1][2], "to_group": big[k][2]})
    return out
