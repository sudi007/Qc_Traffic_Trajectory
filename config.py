"""
config.py
=========
All tunable constants and ground truth data for the
False Trajectory Detection and Correction pipeline.
"""

import os

# Project root = the folder containing this config.py. Data folders live
# alongside it, so paths stay correct wherever the project is copied.
_ROOT = os.path.dirname(os.path.abspath(__file__))


def _segment(name: str):
    """Build (frame_jpg, tracking_txt) paths for a segment's _out folder."""
    out = os.path.join(_ROOT, f"{name}_out")
    return (os.path.join(out, f"{name}_frame.jpg"),
            os.path.join(out, f"{name}.txt"))


# Segments processed by `python main.py` (the config-based entry point). Add a
# segment name here once its `<name>_out/<name>.txt` folder is present alongside
# this file. For arbitrary data folders use run_batch.py instead (no config edit).
_ALL_SEGMENTS = [
    # "my-camera-segment-001",
]

CAMERA_SEGMENTS = [
    _segment(name) for name in _ALL_SEGMENTS
    if os.path.isfile(os.path.join(_ROOT, f"{name}_out", f"{name}.txt"))
]

# ============================================================
# CLASS FILTER — classes dropped before geometric analysis
# ============================================================
EXCLUDE_CLASSES = ["pedestrian"]

# ============================================================
# VALIDATION (stage5_validate.py)
# A split segment with fewer detections than this is a noise fragment
# and is DISCARDed; otherwise it is a real object path and is KEPT.
# ============================================================
MIN_SEGMENT_DETECTIONS = 4

# NOTE: the detection thresholds themselves live in split_trajectory.py,
# next to the code that uses them (EDGE_FRAC, STRAIGHT_MAX, MIN_REV_LEN,
# RES_THRESH, MIN_TRAVEL), so there is a single source of truth.

# ============================================================
# ZONE-BASED POLYNOMIAL VALIDATION (--validate zone)
# Used only by stage3_zones / stage4_reference / stage5_zone_validate when the
# optional corridor-zone polynomial method is selected. Mirrors code_modified.
# ============================================================
ZONE_PROXIMITY_PX    = 30.0   # a centroid within this many px of a zone is "in" it
POLY_DEGREE          = 4      # degree of the per-zone-piece polynomial fit
POLY_MIN_FRAMES      = 5      # skip a track shorter than this when fitting
MIN_REFERENCE_TRACKS = 3      # need this many good tracks to build a (class,corridor) ref
MAX_REFERENCE_TRACKS = 25     # sample up to this many good tracks per group

# ============================================================
# GROUND TRUTH (evaluation only)
# ============================================================
# Optional labels used ONLY by stage6 (evaluation) and `main.py --tune`. Leave
# empty for unlabelled data — evaluation is skipped gracefully. To measure
# precision/recall or auto-tune, map a segment name to its known-faulty track IDs:
#     GROUND_TRUTH_FAULTY = {"my-camera-segment-001": [24, 257, 315]}
GROUND_TRUTH_FAULTY = {}
