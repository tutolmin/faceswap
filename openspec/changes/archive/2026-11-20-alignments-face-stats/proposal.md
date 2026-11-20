# Proposal: Alignments Face Stats and Extraction Sizing Summary

## Why

When preparing a Faceswap project, users need to choose an appropriate training model architecture and resolution (e.g., 256x256 Villain vs 448x448 CLIPv_farl) based on the actual resolution of faces appearing in the target footage. Today, `faceswap.py extract` only reports image and face counts, and there is no tool to inspect face size distributions or mask summaries from an existing `alignments.fsa` file without running a full extract or manual sorting. Users cannot easily determine whether their target video contains close-ups requiring a high-resolution model or only small faces where a lighter model suffices.

## What Changes

- Add a new `stats` job to `tools.py alignments`:
  - Inspects `alignments.fsa` non-destructively without modifying the file.
  - Computes and prints face size statistics in source pixels (bounding box `w, h` and aligned crop ROI size: min, 25th percentile, median, 75th percentile, max).
  - Summarizes face size distribution buckets (<256px, 256–384px, 384–512px, >512px) directly recommending suitable model resolution classes.
  - Reports mask summary (types of masks present, stored dimensions, and face coverage) and frame statistics (frames with no faces, frames with multiple faces).
- Enhance `faceswap.py extract` completion reporting:
  - During `finalize`, calculate and display face size range (min, median, max) from extracted faces alongside total image and face counts.
- Preserve 100% backward compatibility:
  - The `alignments.fsa` file schema remains unchanged. Face sizes and mask information are derived dynamically from existing fields (`x, y, w, h`, `landmarks_xy`, `mask`), avoiding `ValueError` exceptions in older Faceswap versions.

## Capabilities

### New Capabilities
- `alignments-stats`: Defines requirements for reporting face size distributions, mask summaries, and frame metrics from alignments data via `tools.py alignments -j stats` and `faceswap.py extract` completion summaries.

### Modified Capabilities
*(None. Existing capabilities `alignments-balance-poses` and `alignments-from-faces` remain unchanged).*

## Impact

- `tools/alignments/cli.py`: Adds `stats` choice to `-j / --job`.
- `tools/alignments/jobs.py` (or new `jobs_stats.py`): Implements `Stats` job class calculating metrics via `lib.align.AlignedFace` and `Alignments` properties.
- `tools/alignments/alignments.py`: Registers `stats` job in alignments dispatcher.
- `scripts/fs_media.py` / `scripts/extract.py`: Updates `finalize()` or extraction output to compute and display face sizing summary.
- `lib/align/alignments.py`: Optionally adds a `face_stats` helper property for reusable metric calculation.
- Backwards compatibility: Existing `.fsa` files work out of the box; no serialization changes or schema bumps required.
