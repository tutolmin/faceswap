# Proposal

## Why

Extracted face datasets frequently suffer from severe pose imbalance, where common frontal poses dominate the dataset by orders of magnitude while profile or tilted poses appear infrequently. Training a deep-learning face-swap model on an unbalanced dataset leads to overfitting on frontal angles and poor synthesis on rare poses. A dedicated job in the Alignments tool is needed to balance the pose distribution by pruning excess faces from over-represented poses based on a configurable percentile threshold.

## What Changes

- Add a new job `balance-poses` to `tools.py alignments` (`-j balance-poses`).
- Add `--percentile` (alias `-p`) CLI slider option (default: `50.0`, representing the median) to determine the cutoff threshold across non-empty pose bins.
- Add `--dry-run` (alias `-d`) CLI flag to simulate pruning, log detailed statistics, and optionally generate the plot without modifying the `.fsa` file or deleting face images.
- Add `--plot-file` (alias `-P`) CLI argument (`SaveFileFullPaths`) to export a matplotlib-rendered bar chart showing sorted pose distributions, cutoff threshold line, retained vs. pruned segments, and round integer bin ranks on the X-axis (e.g. 10, 20, 30 or 50, 100, 150).
- Enforce that `-c / -faces_folder` is required and matches the loaded alignments before running.
- Quantize yaw and pitch angles to half a degree (0.5°) to form discrete 2D pose bins.
- Randomly select excess faces within over-represented bins for pruning.
- Synchronize removals across both filesystem face images (`.png`) and serialized alignments (`.fsa`), updating PNG EXIF metadata and performing targeted renames only on faces whose index shifted, while eliminating redundant full-dataset renames and self-renaming.

## Capabilities

### New Capabilities
- `alignments-balance-poses`: Pose distribution analysis, percentile cutoff calculation, dry-run simulation, distribution visualization, and synchronized face image and alignment data pruning.

### Modified Capabilities
- `alignments-face-reindex`: Optimize `RemoveFaces._update_png_headers` and `Rename._rename_faces` to skip self-renames (`src == dst`), prevent temporary `.tmp` file churn, and only rename faces whose frame index shifted rather than re-evaluating the entire dataset.

## Impact

- Affected CLI: `tools/alignments/cli.py` (adds `-j balance-poses`, `-p / --percentile`, `-d / --dry-run`, `-P / --plot-file`).
- Affected Tool Logic: `tools/alignments/alignments.py` and `tools/alignments/jobs_faces.py` (new `BalancePoses` class).
- Dependencies: Uses `lib.align.AlignedFace` for pose estimation, `lib.align.Alignments` for data manipulation, and headless `matplotlib` for optional plot rendering.
