**Pose-aware extraction filter (drop orientations absent from the target video)**

**Goal**
Add an extraction-time aligner filter that drops faces whose head orientation (yaw/pitch) lies
outside the region observed in the target video, using the pose document produced by the
existing `poses` tool.

**Depends on**
`tools/poses/` (writes `<alignments_stem>_pose.json`), which stores the yaw×pitch `counts`
histogram and the derived `covered` mask. Its README already states the output is "intended
for filtering faces during training or extraction".

**Problem**
When training a swap for a target video, only head orientations that actually occur in that
target are useful. Today extraction keeps every detected face, so training spends time on
orientations the convert stage will never need.

**Proposed behaviour**
- With aligner filters enabled (`--align-filters`), also drop faces whose (yaw, pitch) is not
  inside the `covered` mask of the pose document.
- Pose is already available in the filter via `batch.aligned.rotation` and
  `Batch3D.yaw`/`Batch3D.pitch`.
- The pose convention must match the `poses` tool's `PoseEstimate`, verified by a test.
- Filtered faces are dropped and counted in the existing filter log, consistent with the
  scale/distance/roll filters. No separate folder.
- Enabling is via `--align-filters` plus a non-empty pose document path.

**Decisions (resolved)**
1. **Retention** — drop filtered faces, matching current v3 filters.
2. **Configuration** — new `--pose` CLI option (`FileFullPaths`, `filetypes="json"`); the GUI
   shows a browse button automatically. Optional `extract_config.py` default (text field, no
   picker).
3. **"Inside the heatmap"** — the stored `covered` mask, not `counts > 0`.
4. **Roll** — the grid is yaw×pitch only; roll is not filtered.

**Requirements**
- Python 3.13.9; installed modules only (numpy + stdlib `json`).
- Reuse the `tools/poses` read path (`HeatmapStore.load`, `GridSpec.indices`, `covered`)
  rather than re-deriving grid geometry.

**Scope**
- Allowed edits (implementation requires them): `lib/infer/align.py` (`AlignedFilter`),
  `plugins/extract/extract_config.py`, `lib/cli/args_extract_convert.py`, `scripts/extract.py`.
- No new tool; do not modify `tools/poses/`; no shared GUI edits (CLI path action covers the
  picker).
- Surface through the existing extract options flow.

**Residual risks**
- Verify the yaw/pitch sign/convention actually matches between `Batch3D` and `PoseEstimate`
  before relying on it.
- Confirm the pose JSON corresponds to the extraction run (the JSON is built from an earlier
  alignments file; frames/faces must align).

**Tests (pytest)**
- Lookup: given a small `_pose.json`, keep/drop poses on and off the `covered` region.
- Malformed/missing/mismatched pose document handled gracefully (disable filter, warn).
- Consistency: one face yields the same yaw/pitch via `batch.aligned.rotation` and the
  `poses` sampler.
