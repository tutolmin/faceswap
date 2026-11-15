# Design

## Context

The Alignments tool (`tools.py alignments`) operates on FaceSwap's serialized `.fsa` files and extracted face sets. Existing jobs in `tools/alignments/jobs_faces.py` (such as `RemoveFaces` and `Rename`) implement operations combining alignment metadata manipulation with face PNG file management. 

Face poses are estimated from facial landmarks via Perspective-n-Point (`PoseEstimate` in `lib/align/pose.py` called by `AlignedFace.pose`), returning continuous Euler angles (`yaw`, `pitch`, `roll`).

See `proposal.md` for problem motivation and `specs/alignments-balance-poses/spec.md` for behavioral requirements.

## Goals / Non-Goals

**Goals:**
- Implement `BalancePoses` job in `tools/alignments/jobs_faces.py`.
- Quantize yaw and pitch into half-degree (0.5°) discrete buckets.
- Compute a cutoff threshold across populated pose bins using a percentile (default 50.0%).
- Provide a `--dry-run` flag to preview statistics and plot without modifying data.
- Provide a `--plot-file` option rendering a clear, non-overlapping bar chart using headless Matplotlib.
- Ensure strict filesystem and alignments consistency by reusing `_update_png_headers` and `Rename`.

**Non-Goals:**
- Quality/blurriness-based face pruning (pruning is uniform random within each bucket).
- 3D pose grid interpolation or manifold hull fitting (handled by the standalone `tools/poses` tool).
- Global FaceSwap `--dry-run` support (scoped specifically to the `alignments` tool).

## Decisions

### Decision 1: Inherit from or delegate to `RemoveFaces` with Targeted Reindexing
- **Choice**: Structure `BalancePoses` to reuse the PNG header reindexing and file renaming pipeline from `RemoveFaces`, refactored for targeted execution.
- **Rationale**: When face 0 of a multi-face frame is deleted, remaining faces (face 1, 2, ...) must be re-indexed both in their PNG EXIF `iTXt` metadata and in their filesystem filenames (e.g., `frame_1.png` -> `frame_0.png`). To eliminate unnecessary file I/O on tens of thousands of untouched files, `_update_png_headers` collects `rename_mappings` only for faces whose index actually changed, and `Rename._rename_faces` skips identical source/destination paths (`src == dst`), avoiding temporary `.tmp` file creation. Redundant full-folder `Rename.process()` and `FaceToFile` passes were eliminated from face pruning.
- **Alternatives Considered**: Writing custom deletion logic. Rejected due to code duplication and risk of metadata desynchronization.

### Decision 2: Discretization at 0.5°
- **Choice**: Quantize yaw and pitch angles using `round(angle * 2.0) / 2.0`.
- **Rationale**: Face orientation angles are floating-point numbers. Rounding to 0.5° provides sufficient granularity to distinguish distinct head angles while grouping near-identical poses together into statistical buckets.
- **Alternatives Considered**: Configurable `--bin-size`. Rejected per user decision to keep CLI surface clean and standardize on half-degree bins.

### Decision 3: Percentile calculation on populated bins only
- **Choice**: Compute threshold using `int(np.round(np.percentile(counts, percentile)))` (clamped to at least 1).
- **Rationale**: Evaluating percentiles across all possible theoretical bins in a 180°x180° grid would include thousands of empty (count = 0) bins, artificially dropping the median/percentile to 0. Computing over observed non-empty bins accurately reflects the observed distribution.
- **Alternatives Considered**: Fixed static count limit. Rejected because datasets vary from hundreds to hundreds of thousands of faces.

### Decision 4: Lazy headless Matplotlib plotting
- **Choice**: Import `matplotlib`, call `matplotlib.use("Agg")`, and import `matplotlib.pyplot` strictly inside `_generate_plot()`.
- **Rationale**: FaceSwap runs on headless servers, containers, and diverse GUI backends. Top-level Matplotlib imports can trigger unwanted display initialization or break CI test runners.
- **Plot formatting**: The X-axis represents bins sorted descending by face count. To provide clean readability and avoid meaningless, semi-random angle combinations, bins are numbered by 1-based rank (1 to $N$) and ticks are chosen with `MaxNLocator` using standard round decimal steps (e.g. 10, 20, 30... or 50, 100, 150...). Use stacked bars (retained in blue, pruned in red) with a distinct horizontal cutoff line.

## Risks / Trade-offs

- **[Risk] High dataset reduction**: A 50th percentile (median) cutoff can prune a substantial percentage of faces if frontal poses dominate heavily.
  - **Mitigation**: CLI output logs clear percentages before and after pruning; `--dry-run` allows users to inspect the outcome safely before committing; `--percentile` allows raising the threshold (e.g., 75% or 90%).
- **[Risk] Multiple faces per frame indexing conflict**: Deleting one face from a frame shifts the indices of sibling faces.
  - **Mitigation**: Fully re-run `_update_png_headers()` and `Rename` following deletions, matching `RemoveFaces` behavior.
