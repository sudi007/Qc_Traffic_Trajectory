# False Trajectory-Connection Detection & Correction

A pipeline that finds and fixes **false connections** in multi-object tracking data —
cases where one object's detections are wrongly assigned to another object's
trajectory (an ID "swap" or "merge") — and splits the affected track back into
the correct separate trajectories.

---

## 1. The problem

An object tracker assigns each vehicle a persistent ID across frames. Sometimes it
**glues two different objects under one ID**: e.g. car A drives out of view and the
ID jumps to car B entering from the other side. The result is a single "trajectory"
that is physically impossible for one vehicle.

The pipeline:

1. **Detects** these false connections from the trajectory geometry.
2. Finds the **exact frame** where the swap happened.
3. **Splits** the track there into two (or more) correct trajectories, each with its
   own ID.
4. **Validates** the resulting pieces and **evaluates** against ground truth.

Input is the tracker's text output (one detection per row); output is a corrected
track file plus diagnostics.

---

## 2. How the pipeline works

Seven stages, orchestrated by `main.py`:

| Stage | Module | What it does |
|-------|--------|--------------|
| 1. Parse | `stage1_parse.py` | Read the 24-column tracker file → clean table with centroids; drop pedestrians (their wandering motion mimics merges). |
| 2. Detect & split | `split_trajectory.py` | Apply four geometric rules, find the split frame, relabel each piece with a new ID. |
| 2b. Test set | `stage2_detect_split.py` | Write a balanced valid + faulty test dataset. |
| 3. Zones | `stage3_zones.py`, `models.py` | Auto-generate 4 flow-aligned corridor zones (A–B–C–D). |
| 4. Reference | `stage4_reference.py` | Learn a per-zone degree-4 polynomial reference + IQR bounds from the *good* tracks. |
| 5. Validate | `stage5_zone_validate.py` | Keep a split piece only if every zone-piece fits the reference bounds. |
| 6. Evaluate | `stage6_evaluate.py` | Precision / recall / F1 vs. ground-truth IDs (when labels exist). |
| 7. Visualize | `stage7_plots.py`, `plots.py` | Before/after, scene overview, fault-reason matrix, confusion matrix. |
| 8. Post-process | `stage8_postprocess.py` | Colour appearance filter (video-verified false-positive removal) + annotated clip / data CSV per fault. |

### 2.1 The two core signals

Detection rests on two measurements of a track's centroid path:

- **Straightness** = `net_displacement / path_length`.
  ≈ 1 → drove straight through; ≈ 0 → returned to its start (the tell-tale sign of
  two merged objects — one out, one back).

- **Polynomial residual** = fit one smooth degree-4 curve `cx(t), cy(t)` to the path
  and take the largest point-to-curve distance. One real object fits a single smooth
  curve (small residual); two merged objects cannot (large residual).

> **Detector vs. cut location.** These signals only *detect* whether a track is
> faulty. They do **not** decide where to cut. The split is placed at the
> **turn-around** — the point farthest along the travel axis, where the outbound
> object ends and the returning object begins.

### 2.2 The four detection rules

Each rule targets a different merge geometry, and each threshold is set by **what a
single real vehicle can physically do** — anything outside that is two objects.

| Rule | Name | Fires when | Physical reasoning |
|------|------|-----------|--------------------|
| **A** | Full-frame reversal | reaches **both edges** of an axis **and** straightness < 0.18 | a car crossing the whole scene and returning = two cars (one each way). |
| **B** | Round-trip | travel > 0.45 **and** straightness < 0.18 **and** residual > threshold | returns to origin along a path no single smooth curve can fit. |
| **C** | Stop-swap | mid-track dwell ≥ 50 frames within 4% of the scene diagonal, motion on both sides, tiny far-field box | the ID parked on a distant blob between two moving objects. |
| **D** | Corner hand-off | turn ≥ 150° **and** still moving fast (≥ 10 px) on both sides **and** box overlap < 0.20 | a car must slow to ~0 to turn 150°; sustained speed through the flip = two cars. |

### 2.3 Threshold calibration

The residual threshold is **learned per camera** by the tuner in `models.py`: it sweeps
candidate values against the labelled faulty tracks and keeps the largest value that
still catches them all at precision 1.0. All other thresholds are physical constants.

---

## 3. Output artefacts

Per segment, the pipeline writes to `<results>/<segment>/pipeline_output/`:

```
1_split_log.csv              detected false connections (rule, split frame, evidence)
2_corrected_tracks.txt       all tracks after splitting
5_final_corrected_tracks.txt cleaned output for downstream use
5_validation.csv             KEEP / DISCARD per split segment
6b_ground_truth_evaluation.* precision / recall / F1  (only when labels are provided)
7_before_after_split.png     before vs. after the split
7_scene_overview.png         whole-scene before/after
confusion_matrix.png         detection confusion matrix
```

Batch runs also write a top-level `_SUMMARY.csv` (per-segment fault counts by rule).

---

## 4. Generalizing to new cameras

The rules were designed and validated against labelled cameras. On new, unlabelled
cameras (e.g. busy roundabouts) they can over-fire, for three distinct reasons, each
handled differently:

- **Tracking jitter** (small, distant objects whose noisy centroid fakes a sharp
  angle) → suppressed by two **Rule D guards**: skip if the track is near-straight
  (straightness ≥ 0.60) or barely moves (path < 0.5× the scene diagonal).
- **Untuned thresholds** → raise/tune `RES_THRESH` for the new camera.
- **Legitimate U-turns / roundabout loops** (a single car that returns to its start,
  geometrically identical to a merge) → resolved by the **appearance check**
  (Stage 8, `stage8_postprocess.py`): compare the object's colour histogram before vs. after the
  split; same colour = one car (drop the split), different = two cars (keep). Colour
  is perspective-invariant, so it works where pure geometry cannot.

---

## 5. How to run

### Plug-and-play (recommended)

Point `run_batch.py` at a folder of tracker outputs and a results folder — no code
edits, no config. Everything is passed as arguments.

```bash
pip install -r requirements.txt

# EVERYTHING in one go — zone validation + appearance filter + clips + confusion matrices
python run_batch.py --input DATA --output RESULTS --videos VIDS --all

# or just detection + correction (fast, no video needed)
python run_batch.py --input DATA --output RESULTS

# or pick steps individually
python run_batch.py --input DATA --output RESULTS --videos VIDS \
                    --validate zone --clips --appearance --confusion
```

`--all` = `--validate zone --appearance --clips --confusion` (requires `--videos`).

**Expected input layout** (each segment in its own subfolder, found recursively):

```
DATA/**/<segment>/<segment>.txt          tracker output   (required)
DATA/**/<segment>/<segment>_frame.jpg    reference frame  (optional)
VIDS/**/<segment>.mp4                     video, matched by name (for --clips/--appearance)
```

**Outputs** (under `RESULTS/`):

```
_SUMMARY.csv                         per-segment fault counts by rule
<segment>/pipeline_output/           split log, corrected tracks, plots, confusion
_clips/<segment>/track<id>.mp4       annotated clip per fault        (--clips)
_clips/<segment>/track<id>_data.csv  per-frame data per fault        (--clips)
_appearance_verdicts.csv             real-vs-false verdict per fault (--appearance)
```

Individual steps can also be run on an existing results folder:

```bash
python stage8_postprocess.py clips      --output RESULTS --videos VIDS
python stage8_postprocess.py appearance --output RESULTS --videos VIDS --same-car 0.60
```

### Config-based (the original labelled cameras)

```bash
python main.py                       # every segment registered in config.CAMERA_SEGMENTS
python main.py --segment 0 --validate zone
python main.py --tune                # re-learn per-camera thresholds from labels
```

A segment is registered automatically if a folder `<name>_out/` exists containing
`<name>.txt` and `<name>_frame.jpg`; output goes to `<name>_out/pipeline_output/`.

**Requirements:** Python 3 with the packages in `requirements.txt`
(`numpy`, `pandas`, `matplotlib`; plus `imageio`, `imageio-ffmpeg`, `pillow` for
video clips and the appearance check).

---

## 6. Repository layout

```
run_batch.py               plug-and-play batch runner (input/output/videos as args)
requirements.txt           Python dependencies
main.py                    orchestrator / CLI (config-based)
config.py                  segment registry + thresholds
split_trajectory.py        the 4 rules + guards (detection engine)
stage1_parse.py            parsing
stage2_detect_split.py     test-dataset builder
stage3_zones.py            corridor zones
stage4_reference.py        per-zone polynomial reference
stage5_validate.py         length/poly validation
stage5_zone_validate.py    per-zone IQR validation
stage6_evaluate.py         precision/recall/F1 vs ground truth
stage7_plots.py            core visualizations (before/after, scene overview, matrices)
plots.py                   additional visualization helpers (zones, fit, TP/FN/FP, trajectories)
stage8_postprocess.py      Stage 8: appearance filter + clip/CSV extraction
models.py                  zone generation + polynomial model + threshold tuning
tuned_thresholds.json      learned per-camera thresholds
```

---

## 7. Summary

The pipeline detects false trajectory connections from geometry alone, splits them at
the physically correct point, and validates the result. For new camera geometries it
adds guards for tracking noise and a colour-based appearance check for the one case
geometry cannot resolve (legitimate U-turns vs. real merges). Every decision is
interpretable and traceable to a physical property of vehicle motion.
