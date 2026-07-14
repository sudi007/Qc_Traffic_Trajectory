"""
main.py
=======
Entry point for the False Trajectory Detection and Correction pipeline.

Implements the project brief:

  1. Detect false connections in trajectory data (split_trajectory.py)
  2. Split affected trajectories at the exact frame(s) of the false connection
  3. Validate the resulting segments and keep the good ones (stage5_validate.py)
  4. Build a test dataset with both valid and known-faulty tracks (stage2)
  5. Evaluate against the known ground-truth IDs from the brief (stage6)
  6. Produce split-based visualizations for downstream use (stage7)

Usage
-----
    python main.py                 # process every segment in config.CAMERA_SEGMENTS
    python main.py --segment 0     # process one segment (0-indexed)

Output (per segment, in <tracking_dir>/pipeline_output/)
--------------------------------------------------------
    1_split_log.csv                      detected false connections (+ evidence)
    1_class_merge_review.csv             non-splitting class-merge candidates
    2_corrected_tracks.txt               all tracks after splitting
    2_non_faulty_tracks.txt              tracks with no detected fault
    test_dataset_with_ground_truth.txt   balanced valid+faulty test set
    test_dataset_ground_truth_log.csv    per-track expected/detected labels
    5_validation.csv                     KEEP/DISCARD per split segment
    5_final_corrected_tracks.txt         cleaned output for downstream use
    6b_ground_truth_evaluation.csv/.png  precision / recall / F1 vs ground truth
    7_before_after_split.png             before vs after the split
    7_fault_reason_matrix.png            which signals fired
    7_scene_overview.png                 whole-scene before/after
"""

import argparse
import json
import os
import sys

# Ensure Unicode (→, ✓, …) in status prints works on Windows cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import pandas as pd

from config import CAMERA_SEGMENTS
from stage1_parse        import read_tracking_file
import split_trajectory as _ST
from split_trajectory    import (detect_splits, split_signal_metadata,
                                  find_class_merge_candidates)
from stage2_detect_split import write_txt, write_non_faulty, write_test_dataset
from stage5_validate     import validate_split_segments
from models           import build_reference
from stage3_zones         import load_corridor_boxes
from stage4_reference     import (build_hierarchical_reference,
                                  save_hierarchical_reference)
from stage5_zone_validate import validate_split_segments_hierarchical
from models           import make_zones
from stage6_evaluate     import evaluate_against_ground_truth
from stage7_plots        import (plot_before_after_split,
                                 plot_fault_reason_matrix,
                                 plot_scene_overview)
from plots               import (plot_segment as plot_zones_and_reference,
                                 plot_fit_example,
                                 generate_tp_fn_fp_plots,
                                 plot_ground_truth_trajectories,
                                 plot_good_and_recovered,
                                 plot_test_dataset_detection,
                                 plot_track_accounting)


def _load_tuned_thresholds():
    """Load supervised-tuned thresholds written by tune_thresholds.py (if any)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tuned_thresholds.json")
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return {}


_TUNED = _load_tuned_thresholds()


def run_pipeline(frame_path: str, txt_path: str, validate: str = "length") -> None:
    """Run the full detection and correction pipeline for one camera segment.

    validate : "length" (default) keeps a split half if it has enough detections;
               "poly" applies the brief's degree-4 polynomial fit-to-good test.
    """
    segment    = os.path.splitext(os.path.basename(txt_path))[0]
    output_dir = os.path.join(os.path.dirname(txt_path), "pipeline_output")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}\n  Segment: {segment}\n  Output:  {output_dir}\n{'='*60}")

    # Self-calibrate the Rule-B split threshold from tune_thresholds.py output:
    # use this camera's tuned value, else the global tuned value, else the default.
    if _TUNED:
        per = _TUNED.get("per_camera", {})
        _ST.RES_THRESH = float(per.get(segment, _TUNED.get("_global", _ST.RES_THRESH)))
        print(f"  RES_THRESH self-calibrated to {_ST.RES_THRESH:.0f}px")

    # ── Stage 1: Parse ────────────────────────────────────────────────────────
    print("\n  [Stage 1] Parsing tracking file...")
    if not os.path.isfile(txt_path):
        print(f"  ERROR: tracking file not found: {txt_path}  — skipping segment")
        return
    df = read_tracking_file(txt_path)
    print(f"  {len(df):,} detections  |  {df['track_id'].nunique()} tracks  |  "
          f"frames {int(df['frame'].min())}-{int(df['frame'].max())}")

    # Scene-wide centroid range — calibrates the "reached a frame edge" / travel
    # tests so detection adapts to each camera's road orientation.
    scene_bounds = (float(df["cx"].min()), float(df["cx"].max()),
                    float(df["cy"].min()), float(df["cy"].max()))
    print(f"  Scene cx {scene_bounds[0]:.0f}..{scene_bounds[1]:.0f}  "
          f"cy {scene_bounds[2]:.0f}..{scene_bounds[3]:.0f}")

    # Raw (pre-filter) frame for class-merge review, which needs pedestrian rows.
    raw_df = _read_raw(txt_path)

    # ── Stage 2: Detect and Split ─────────────────────────────────────────────
    print("\n  [Stage 2] Detecting false connections...")
    all_events   = []
    merge_review = []
    corrected_df = df.copy()
    corrected_df["corrected_track_id"] = corrected_df["track_id"].astype(int)
    next_new_id  = int(df["track_id"].max()) + 1

    all_tids   = df["track_id"].unique()
    n_tids     = len(all_tids)
    n_affected = 0

    for i, (tid, g) in enumerate(df.groupby("track_id")):
        if i % 200 == 0:
            print(f"    {i}/{n_tids} tracks processed...", flush=True)

        break_frames, reasons = detect_splits(g, scene_bounds=scene_bounds)

        # Non-splitting class-merge candidates (manual review only)
        if raw_df is not None:
            for c in find_class_merge_candidates(raw_df[raw_df["track_id"] == tid]):
                merge_review.append({"track_id": int(tid), **c})

        if not break_frames:
            continue
        n_affected += 1

        # Split-log entries with REAL measured evidence + diagnostic annotations.
        for fr, reason in zip(break_frames, reasons):
            meta = split_signal_metadata(g, fr)
            all_events.append({
                "original_track_id": int(tid),
                "split_at_frame":    int(fr),
                "previous_frame":    meta["previous_frame"],
                "reason":            reason,
                "relative_jump":     meta["relative_jump"],
                "iou":               meta["iou"],
                "area_ratio":        meta["area_ratio"],
                "aspect_change":     meta["aspect_change"],
                "class_before":      meta["class_before"],
                "class_after":       meta["class_after"],
                "large_jump":        meta["large_jump"],
                "low_iou":           meta["low_iou"],
                "size_change":       meta["size_change"],
                "shape_change":      meta["shape_change"],
                "class_change":      meta["class_change"],
            })

        # Apply the splits to corrected_df (segment 0 keeps the original id).
        breaks      = sorted(set(break_frames))
        current_id  = int(tid)
        split_index = 0
        for idx, row in g.sort_values("frame").iterrows():
            if split_index < len(breaks) and row["frame"] >= breaks[split_index]:
                current_id   = next_new_id
                next_new_id += 1
                split_index += 1
            corrected_df.at[idx, "corrected_track_id"] = current_id

    split_log = pd.DataFrame(all_events) if all_events else pd.DataFrame(
        columns=["original_track_id", "split_at_frame", "previous_frame", "reason",
                 "relative_jump", "iou", "area_ratio", "aspect_change",
                 "class_before", "class_after", "large_jump", "low_iou",
                 "size_change", "shape_change", "class_change"])

    print(f"  {len(split_log)} false connections  |  {n_affected} tracks split")

    split_log.to_csv(os.path.join(output_dir, "1_split_log.csv"), index=False)
    print(f"  -> 1_split_log.csv")

    # Class-merge review (reported, not split — see split_trajectory docstring)
    review_df = pd.DataFrame(merge_review) if merge_review else pd.DataFrame(
        columns=["track_id", "boundary_frame", "from_group", "to_group"])
    review_df.to_csv(os.path.join(output_dir, "1_class_merge_review.csv"), index=False)
    print(f"  -> 1_class_merge_review.csv  ({len(review_df)} candidates for manual review)")

    # Corrected + non-faulty track files
    write_txt(corrected_df, os.path.join(output_dir, "2_corrected_tracks.txt"))
    non_faulty_df = write_non_faulty(
        df, split_log,
        os.path.join(output_dir, "2_non_faulty_tracks.txt"),
        segment_name=segment)

    # ── Test dataset (brief requirement) ──────────────────────────────────────
    print("\n  [Stage 2b] Writing balanced test dataset...")
    test_log = write_test_dataset(df, corrected_df, split_log, segment, output_dir)

    # ── Stages 3-5: validation (length | poly | zone) ─────────────────────────
    summary_df, final_df = None, corrected_df

    if validate == "zone":
        # Stage 3 — corridor zones (auto-generate flow-aligned bands if none drawn)
        print("\n  [Stage 3] Loading corridor zones...")
        corridor_boxes = load_corridor_boxes(output_dir)
        if not corridor_boxes:
            corridor_boxes, orient = make_zones(df)
            with open(os.path.join(output_dir, "corridor_boxes.json"),
                      "w", encoding="utf-8") as f:
                json.dump(corridor_boxes, f, indent=2)
            print(f"  Auto-generated {len(corridor_boxes)} zones ({orient})")
        else:
            print(f"  {len(corridor_boxes)} zones loaded: "
                  f"{[b['label'] for b in corridor_boxes]}")

        # Stage 4 — per-zone degree-4 polynomial reference from good tracks
        print("\n  [Stage 4] Building per-zone polynomial reference...")
        reference, _ref_ids = build_hierarchical_reference(non_faulty_df,
                                                           corridor_boxes)
        save_hierarchical_reference(
            reference, os.path.join(output_dir, "4_reference_bounds.json"))

        # Stage 5 — validate each split segment piece-by-piece against the ref
        print("\n  [Stage 5] Validating split segments (per-zone polynomial)...")
        summary_df, final_df = validate_split_segments_hierarchical(
            corrected_df, split_log, corridor_boxes, reference, output_dir)
    else:
        # Stage 4 (poly only) — flat degree-4 reference threshold from non-faulty
        poly_ref = None
        if validate == "poly":
            print("\n  [Stage 4] Building degree-4 polynomial reference model...")
            flagged   = set(split_log["original_track_id"].astype(int)) if not split_log.empty else set()
            nonfaulty = df[~df["track_id"].isin(flagged)]
            poly_ref  = build_reference(nonfaulty)
            if poly_ref is not None:
                print(f"  Learned fit threshold: {poly_ref['max_thresh']:.0f}px max-residual "
                      f"(degree {poly_ref['degree']}, {poly_ref['n_samples']} samples)")
            else:
                print("  Not enough non-faulty tracks to build a model — using length rule")

        mode = "polynomial fit-to-good" if poly_ref is not None else "length"
        print(f"\n  [Stage 5] Validating split segments ({mode})...")
        summary_df, final_df = validate_split_segments(corrected_df, split_log,
                                                       output_dir, model=poly_ref)

    if summary_df is not None and not summary_df.empty:
        summary_df.to_csv(os.path.join(output_dir, "5_validation.csv"), index=False)
        print(f"  -> 5_validation.csv")
    write_txt(final_df, os.path.join(output_dir, "5_final_corrected_tracks.txt"))

    # ── Stage 6: Evaluate against ground truth ────────────────────────────────
    print("\n  [Stage 6] Evaluating against ground truth...")
    evaluate_against_ground_truth(split_log, segment, output_dir, df)

    # ── Stage 7: Split-based visualizations ───────────────────────────────────
    print("\n  [Stage 7] Generating visualizations...")
    plot_before_after_split(df, corrected_df, split_log, frame_path, output_dir)
    plot_fault_reason_matrix(split_log, df, output_dir)
    plot_scene_overview(df, corrected_df, split_log, output_dir)
    generate_tp_fn_fp_plots(frame_path, txt_path)   # TP / FN / FP overview + grid
    plot_ground_truth_trajectories(df, segment, frame_path, output_dir)
    plot_good_and_recovered(df, corrected_df, non_faulty_df, split_log,
                            summary_df, segment, frame_path, output_dir)
    plot_test_dataset_detection(test_log, segment, output_dir)
    plot_track_accounting(df, split_log, summary_df, final_df, segment, output_dir)

    # Zone plots (only meaningful in --validate zone mode)
    if validate == "zone":
        plot_zones_and_reference(frame_path, txt_path)
        plot_fit_example(txt_path, label=segment[:30])

    print(f"\n  {'-'*50}")
    print(f"  Tracks: {df['track_id'].nunique()} raw -> "
          f"{final_df['corrected_track_id'].nunique()} final")
    print(f"  Output files in: {output_dir}")


def _read_raw(path: str):
    """Read the tracking file WITHOUT class filtering (for class-merge review)."""
    try:
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) < 24:
                    continue
                try:
                    rows.append({"frame": int(p[0]), "track_id": int(p[1]),
                                 "class": p[2],
                                 "x1": float(p[-4]), "y1": float(p[-3]),
                                 "x2": float(p[-2]), "y2": float(p[-1])})
                except (ValueError, IndexError):
                    continue
        return pd.DataFrame(rows) if rows else None
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Detect and correct false trajectory connections.")
    parser.add_argument("--segment", type=int, default=None,
                        help="Index into CAMERA_SEGMENTS (0-based). Omit to process all.")
    parser.add_argument("--validate", choices=["length", "poly", "zone"], default="length",
                        help="Split-half validation: 'length' (default) keeps real "
                             "object paths; 'poly' uses a flat degree-4 fit-to-good "
                             "test; 'zone' uses the corridor-zone per-piece degree-4 "
                             "polynomial reference (the professor's method).")
    parser.add_argument("--tune", action="store_true",
                        help="Run the supervised threshold tuner (needs ground truth) "
                             "first, then self-calibrate from the fresh result.")
    args = parser.parse_args()

    if args.tune:
        global _TUNED
        print("Running supervised threshold tuner...")
        from models import tune
        tune()                              # writes tuned_thresholds.json
        _TUNED = _load_tuned_thresholds()   # reload so this run uses the new values
        print()

    if args.segment is not None:
        if args.segment >= len(CAMERA_SEGMENTS):
            print(f"Error: --segment {args.segment} out of range "
                  f"(0-{len(CAMERA_SEGMENTS)-1})")
            sys.exit(1)
        segments = [CAMERA_SEGMENTS[args.segment]]
    else:
        segments = list(CAMERA_SEGMENTS)

    for frame_path, txt_path in segments:
        run_pipeline(frame_path, txt_path, validate=args.validate)

    print(f"\nAll {len(segments)} segment(s) complete.")


if __name__ == "__main__":
    main()
