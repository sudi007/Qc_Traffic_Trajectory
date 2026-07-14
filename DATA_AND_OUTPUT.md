# Data & Output

This note describes the datasets the pipeline was run on and what the `output/`
folder contains. The datasets themselves are large (tracker files, videos, and
generated outputs), so they are hosted on Box rather than in this repository.

## Datasets

| Dataset | What it is | Link |
|---------|-----------|------|
| **Original segments** (with known faulty data) | The reference segments that contain known false connections (ID swaps / merges). Used as a baseline to confirm the pipeline still catches the faults it was designed for. | https://iastate.box.com/s/ho174d7ofee2b5q9t327b1ksh5ew8plh |
| **Unseen data** (`trajectory_data` + `videos_data`) | New segments and their matching videos that were never used to design or tune the rules. This is the generalization test — it measures real-world performance on fresh cameras and traffic. | https://iastate.box.com/s/nds45xphwnefoa2hfx8r7uyk6gwf2zb0 |

- **`trajectory_data`** — tracker outputs (one `<segment>/<segment>.txt` per segment).
- **`videos_data`** — the matching `<segment>.mp4` videos, used for the appearance
  filter and the annotated fault clips.

## Output folder

`output/` holds the results of running the pipeline. Per segment it contains:

- corrected tracks and split logs (which tracks were flagged, at which frame, and why);
- validation results (KEEP / DISCARD per split piece);
- plots (before/after split, scene overview, fault-reason matrix);
- confusion / detection matrices (per segment and overall);
- annotated fault clips (`_clips/<segment>/track<id>.mp4`) and per-frame CSVs, where a
  video was available.

In short: the **original segments** are the known-faulty baseline, and
**`trajectory_data` + `videos_data`** are the unseen data used to test how well the
pipeline generalizes. See `README.md` and `PROJECT_REPORT.docx` for how the pipeline
works and how to run it.
