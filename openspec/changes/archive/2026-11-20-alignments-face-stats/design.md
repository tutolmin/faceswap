# Design: Alignments Face Stats and Extraction Sizing Summary

## Context

Faceswap's alignments file (`.fsa`) stores frame-by-frame face annotations. Each detected face entry (`FileAlignments` / `PNGAlignments`) contains:
- Detector bounding box coordinates: `x, y, w, h` in source frame pixels.
- 68-point facial landmarks: `landmarks_xy` in source frame pixels.
- Masks dictionary: `mask` with `MaskAlignmentsFile` (containing `stored_size`, `stored_centering`, etc.).

Currently, `faceswap.py extract` logs only the total number of frames and faces detected at completion via `scripts/fs_media.py:finalize()`. Users have no built-in way to inspect the resolution of detected faces without running `tools.py sort -s size` (which requires extracted face images on disk).

Furthermore, `DataclassDict.from_dict` in `lib/align/objects.py` strictly asserts that all keys in a serialized dict must match dataclass field names:
```python
if not inbound.issubset(all_fields):
    raise ValueError(f"Dictionary keys {sorted(inbound)} should be a subset of dataclass params {sorted(all_fields)}")
```
Adding custom fields to `AlignmentsEntry` or `FileAlignments` breaks compatibility with existing Faceswap installations.

## Goals / Non-Goals

**Goals:**
- Provide a dedicated, non-destructive `stats` job in `tools.py alignments`:
  - Calculate face resolution distributions in source pixels (bounding box `w, h` and aligned extraction ROI size: min, 25%, median, 75%, 95%, max).
  - Categorize faces into resolution bins (`<256px`, `256–384px`, `384–512px`, `>512px`) with actionable recommendations for model resolution selection.
  - Summarize mask presence, stored sizes, and frame face counts (0, 1, 2+ faces).
  - Run purely on `alignments.fsa` without requiring original frames or extracted face images.
- Enhance `faceswap.py extract` completion summary to display min, median, and max face sizes.
- Guarantee 100% backward and forward compatibility with all Faceswap versions by keeping the `.fsa` serialization schema intact.

**Non-Goals:**
- Writing persistent stats back into `.fsa` files (avoiding schema conflicts, serialization churn, and stale cache issues).
- Performing deep image analysis (e.g. blur or sharpness) that requires reading image frames from disk.

## Decisions

### Decision 1: Pure on-the-fly calculation vs. storing metadata in `.fsa`
- **Choice**: Calculate all statistics on-the-fly from existing fields (`x, y, w, h`, `landmarks_xy`, `mask`).
- **Rationale**:
  - `DataclassDict` in existing Faceswap releases crashes with `ValueError` if unrecognized keys are introduced in `alignments.fsa`.
  - While top-level `__meta__` could theoretically hold extra keys without crashing during loading, any save from an older version of Faceswap (`_IO.save()`) hardcodes `{"version": self._version}` and erases custom keys.
  - Derived on-the-fly statistics are always accurate and cannot become stale after operations like `remove-faces` or manual alignment adjustments.
- **Alternatives considered**:
  - *Add a new dataclass field to `AlignmentsEntry`*: Rejected because it crashes older Faceswap releases.
  - *Store in top-level `__meta__["stats"]`*: Rejected because older versions wipe it on save, and it risks desynchronization with the actual faces.

### Decision 2: Measuring face resolution via Aligned ROI vs. Bounding Box
- **Choice**: Report both Bounding Box `max(w, h)` and Aligned Extraction ROI size (computed via `AlignedFace(landmarks_xy).original_roi`).
- **Rationale**:
  - The detector bounding box `(w, h)` reflects raw detector bounds, which can vary by detector plugin (e.g., S3FD vs RetinaFace).
  - The aligned extraction ROI represents the exact square bounding box transformed and cropped from the source frame to create the aligned face fed into the neural network (matching `SortSize` in `tools/sort/sort_methods_aligned.py`).
  - Reporting both gives users complete insight into camera framing vs model input scale.
- **Alternatives considered**:
  - *Bounding box only*: Underestimates the actual image patch size extracted due to padding around the face.
  - *Inter-ocular distance (IOD)*: Standard in academic literature, but less intuitive for users choosing model pixel resolutions (256 vs 448).

### Decision 3: Integration into `tools/alignments/`
- **Choice**:
  - Add `stats` choice to `tools/alignments/cli.py`.
  - Add `stats` to `_requires_alignments` in `tools/alignments/alignments.py`.
  - Implement `Stats` class in `tools/alignments/jobs.py` (or a dedicated `tools/alignments/jobs_stats.py` imported in `alignments.py`).
- **Rationale**: Follows the existing architecture used by `Check`, `Export`, `Sort`, and `Spatial`.

### Decision 4: Integration into `faceswap.py extract`
- **Choice**:
  - In `scripts/fs_media.py`, expand `finalize()` to accept optional face size metrics (or alignments reference) and print face size summary.
  - In `scripts/extract.py`, track face sizes or query `batch.alignments` at `_finalize_batch` to pass to `finalize()`.
- **Rationale**: Keeps extract completion output informative without adding performance overhead.

## Risks / Trade-offs

- **[Performance on massive alignment files]**: Computing `AlignedFace.original_roi` for 100,000+ faces in a single process could take several seconds.
  - *Mitigation*: Fast path using vectorized landmark coordinates or sampling if face count exceeds 50,000; or computing ROI side length directly via Umeyama scale factor: `size = base_size / scale`.
- **[Alignments without 68 landmarks]**: Some faces might have bounding boxes but missing or 4-point landmarks.
  - *Mitigation*: Fall back to `max(w, h)` of the bounding box when 68-point landmarks are unavailable.
