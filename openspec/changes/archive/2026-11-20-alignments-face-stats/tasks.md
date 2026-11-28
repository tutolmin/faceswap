# Tasks: Alignments Face Stats and Extraction Sizing Summary

## 1. Alignments Stats Job

- [x] 1.1 Add `stats` job choice to `tools/alignments/cli.py` and register `stats` in `_requires_alignments` in `tools/alignments/alignments.py`; verify with `python tools.py alignments -h` showing `stats` option
- [x] 1.2 Implement face size metric calculations (bounding box `max(w, h)` and aligned ROI dimension using `lib.align.AlignedFace` or Umeyama scaling, with min, 25%, median, 75%, 95%, max percentiles and resolution buckets) in `tools/alignments/jobs.py` (or `jobs_stats.py`); verify with unit test computing metrics on sample alignments
- [x] 1.3 Implement mask inventory (types, counts, stored dimensions) and frame counters (total frames, total faces, frames with no faces, frames with multiple faces) in the `Stats` job; verify against test alignments data with mixed masks
- [x] 1.4 Format and print the console output table displaying frame statistics, mask summaries, face size distributions, and model resolution guidance; verify terminal output formatting using mock data
- [x] 1.5 Add test cases in `tests/` covering the `stats` job execution on an alignments file and verify using `py.test tests/`

## 2. Extraction Completion Face Sizing Summary

- [x] 2.1 Update `scripts/fs_media.py:finalize()` to accept optional face size range statistics (min, median, max) and display them in the final extraction summary box; verify output format via unit test
- [x] 2.2 Update `scripts/extract.py` `_finalize_batch` to compute face size statistics from `batch.alignments` and forward them to `finalize()`; verify extraction completion logs include face size metrics
- [x] 2.3 Add test in `tests/` checking `finalize()` behavior with both empty and populated face size distributions; verify with `py.test tests/`

## 3. Verification & Compatibility Checks

- [x] 3.1 Verify serialization compatibility: confirm running `stats` performs zero writes to `.fsa` and that `.fsa` files generated during extraction continue to load cleanly in older `DataclassDict` parsing routines without errors
- [x] 3.2 Run code linting and style checks (`flake8 . --select=E9,F63,F7,F82 --show-source` and `flake8 . --exit-zero`) on all modified files
