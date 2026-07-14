"""
run_batch.py — plug-and-play batch runner for the false-connection pipeline.

Point it at a folder of tracker outputs and a results folder; it runs the full
pipeline on every segment and (optionally) extracts annotated clips and applies the
colour appearance filter. No code edits, no config — everything via arguments.

Expected input layout (each segment in its own subfolder, found recursively):
    <input>/**/<segment>/<segment>.txt          (tracker output, required)
    <input>/**/<segment>/<segment>_frame.jpg    (a reference frame, optional)

Videos (for --clips / --appearance), matched by name, found recursively:
    <videos>/**/<segment>.mp4

Usage:
    # everything in one go (zone validation + appearance filter + clips + confusion)
    python run_batch.py --input DATA --output RESULTS --videos VIDS --all

    # or pick steps individually
    python run_batch.py --input DATA --output RESULTS
    python run_batch.py --input DATA --output RESULTS --videos VIDS --clips --appearance
    python run_batch.py --input DATA --output RESULTS --validate zone
"""
import os, glob, shutil, argparse, csv
from main import run_pipeline
from stage1_parse import read_tracking_file


def _find_segments(input_dir, exclude_dir=None):
    """Return [(segment_name, txt_path, frame_path_or_None), ...].

    A segment is a folder <seg>/ OR <seg>_out/ that contains <seg>.txt (the tracker
    file's basename matches its folder, with or without an '_out' suffix). Files
    inside pipeline_output/ or under exclude_dir (the results folder) are ignored.
    If the same segment name is found more than once (e.g. a stale results/ copy
    still sitting inside the input tree), it is processed only once — preferring the
    copy that ships a reference frame.
    """
    exclude = os.path.abspath(exclude_dir) if exclude_dir else None
    found = {}
    for txt in glob.glob(os.path.join(input_dir, "**", "*.txt"), recursive=True):
        if exclude and os.path.abspath(txt).startswith(exclude):
            continue
        seg = os.path.splitext(os.path.basename(txt))[0]
        parent = os.path.basename(os.path.dirname(txt))
        if parent not in (seg, seg + "_out"):
            continue
        if "pipeline_output" in txt.replace("\\", "/").split("/"):
            continue
        frame = os.path.join(os.path.dirname(txt), seg + "_frame.jpg")
        frame = frame if os.path.isfile(frame) else None
        # keep the first hit for a segment, but upgrade to a copy that has a frame
        if seg not in found or (frame and found[seg][1] is None):
            found[seg] = (txt, frame)
    return sorted((seg, txt, frame) for seg, (txt, frame) in found.items())


def run_batch(input_dir, output_dir, videos=None, validate="length",
              clips=False, appearance=False, confusion=False):
    os.makedirs(output_dir, exist_ok=True)
    segs = _find_segments(input_dir, exclude_dir=output_dir)
    print(f"Found {len(segs)} segments under {input_dir}\n")

    rows = []
    for i, (seg, txt, frame) in enumerate(segs, 1):
        outdir = os.path.join(output_dir, seg)
        os.makedirs(outdir, exist_ok=True)
        txt2 = os.path.join(outdir, seg + ".txt")
        shutil.copyfile(txt, txt2)
        frame2 = os.path.join(outdir, seg + "_frame.jpg")
        if frame:
            shutil.copyfile(frame, frame2)
        try:
            run_pipeline(frame2 if frame else txt2, txt2, validate=validate)
            df = read_tracking_file(txt2)
            ntr = df.track_id.nunique()
            slp = os.path.join(outdir, "pipeline_output", "1_split_log.csv")
            det = 0; rc = {"A": 0, "B": 0, "C": 0, "D": 0}
            if os.path.isfile(slp):
                import pandas as pd
                sl = pd.read_csv(slp)
                if not sl.empty:
                    det = sl["original_track_id"].nunique()
                    for tid, grp in sl.groupby("original_track_id"):
                        reasons = " ".join(grp["reason"].astype(str))
                        for tag in ("Rule A", "Rule B", "Rule C", "Rule D"):
                            if tag in reasons:
                                rc[tag[-1]] += 1; break
            rows.append([seg, ntr, det, rc["A"], rc["B"], rc["C"], rc["D"], "ok"])
            print(f"[{i}/{len(segs)}] {seg[:46]} -> {ntr} tracks, {det} faulty")
        except Exception as e:
            rows.append([seg, "", "", "", "", "", "", f"ERROR: {str(e)[:80]}"])
            print(f"[{i}/{len(segs)}] ERROR {seg[:46]}: {e!r}")

    with open(os.path.join(output_dir, "_SUMMARY.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment", "tracks", "detected", "A", "B", "C", "D", "status"])
        w.writerows(rows)
    tot = sum(int(r[2]) for r in rows if str(r[2]).isdigit())
    print(f"\nPipeline done: {len(rows)} segments, {tot} faults. Summary -> {output_dir}\\_SUMMARY.csv")

    if appearance and videos:
        print("\nStage 8 — applying appearance filter...")
        from stage8_postprocess import appearance_filter
        appearance_filter(output_dir, videos)
    # Confusion / detection matrices are always produced: video-verified when the
    # appearance filter has run, otherwise unverified from the raw detection counts.
    print("\nStage 8 — building confusion matrices...")
    from stage8_postprocess import confusion_matrices
    confusion_matrices(output_dir)
    if clips and videos:
        print("\nStage 8 — extracting clips + data CSVs...")
        from stage8_postprocess import extract_clips
        extract_clips(output_dir, videos)
    elif clips and not videos:
        print("\n(--clips requested but no --videos given; writing data CSVs only)")
        from stage8_postprocess import extract_clips
        extract_clips(output_dir, None)
    print("\nAll done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the false-connection pipeline on a folder of segments.")
    ap.add_argument("--input", required=True, help="folder of segment subfolders (<seg>/<seg>.txt)")
    ap.add_argument("--output", required=True, help="results folder")
    ap.add_argument("--videos", default=None, help="folder of <seg>.mp4 (needed for --clips / --appearance)")
    ap.add_argument("--validate", choices=["length", "poly", "zone"], default="length")
    ap.add_argument("--clips", action="store_true", help="extract annotated clip + CSV per fault")
    ap.add_argument("--appearance", action="store_true", help="colour appearance false-positive filter")
    ap.add_argument("--confusion", action="store_true", help="confusion matrices (needs --appearance)")
    ap.add_argument("--all", dest="do_all", action="store_true",
                    help="run everything: zone validation + appearance + clips + confusion (needs --videos)")
    a = ap.parse_args()
    if a.do_all:
        a.appearance = a.clips = a.confusion = True
        if a.validate == "length":
            a.validate = "zone"
    run_batch(a.input, a.output, a.videos, a.validate, a.clips, a.appearance, a.confusion)
