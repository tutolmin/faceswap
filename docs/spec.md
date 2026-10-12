# Pose-aware extract filter — Drop faces outside the target video's pose region

Design / implementation specification for the extraction filter described in
[`BRIEF.md`](../BRIEF.md).

**Status:** Specification only. No production code has been written.
**Branch assumption:** `feature/pose-extract-filter`.
**Depends on:** the `poses` tool (`tools/poses/`), which writes the JSON sidecar this
filter consumes. Its format is frozen and documented in the previous revision of this
file (see `git log -- docs/spec.md`), and summarized in §2.5 below.

---

## 1. Summary

Add an extraction-time **aligner filter** that reads a `poses` document
(`<alignments_stem>_pose.json`) and discards faces whose **yaw/pitch** falls outside the
document's `covered` region. It is the consumer the `poses` tool was designed for: its
README states the output "is intended for filtering faces during training or extraction",
and §3.2 of the poses spec defines a ~10-line consumption recipe for exactly this.

The filter is **not** a new tool and **not** a new plugin category. It extends the single
existing aligner filter, `lib.infer.align.AlignedFilter`, gated by the existing
`--align-filters` switch. Filtered faces are dropped from the batch exactly like the
scale/distance/roll filters already are (`ExtractBatch.apply_mask`); nothing is written to
a separate folder.

### 1.1 Problem → solution

| Problem | Solution |
| --- | --- |
| Training spends time on head orientations the target video never shows | Extraction drops faces outside the pose region the target actually covers |
| The pose knowledge already exists | Consume the `poses` tool's JSON sidecar; no re-detection, no re-sampling |
| "Outside the heatmap" is ambiguous | Use the stored `covered` mask (thresholds **and** region growth already applied by `poses`), never raw `counts > 0` |
| Pose must mean the same thing in both tools | Reproduce `PoseEstimate`'s Euler decomposition (§3.4) so the filter and the heatmap agree; enforced by a parity test |
| Must not add dependencies | stdlib `json` + `numpy` only; no `tools` import from `lib` (§3.5) |

### 1.2 Non-goals

- No new tool, no new plugin, no new filter category.
- No changes to `tools/poses/`.
- No separate "filtered" output folder (the v2 `save_filtered` behaviour no longer exists
  in v3; reintroducing it is explicitly out of scope).
- No roll filtering — the heatmap has no roll axis (§3.3).
- No use of the pose document outside extraction.

---

## 2. Verified facts about the existing codebase

Everything below was read from the working tree; it is the foundation of the design.

### 2.1 Filters are code, not plugins

- `/home/andrei/repos/faceswap/plugins/extract/` holds only `align`, `detect`,
  `identity`, `mask`. There is **no** `filter` category.
- All aligner filtering is the single class `AlignedFilter` at
  `lib/infer/align.py:859`.
- It is built in `Align.__init__` (`lib/infer/align.py:62`) as
  `self._filters = AlignedFilter(filters)` and invoked from `Align.post_process`
  (`lib/infer/align.py:366`) as `self._filters(batch)`.
- Counts are emitted by `Align.output_info` via `self._filters.output_counts()`.

### 2.2 `AlignedFilter` today

`lib/infer/align.py:859-992`:

```python
class AlignedFilter:
    def __init__(self, enabled: bool) -> None:
        self._counts = {"features": 0, "scale": 0, "distance": 0, "roll": 0}
        self._features = cfg.aligner_features()
        self._min_scale = cfg.aligner_min_scale()
        self._max_scale = cfg.aligner_max_scale()
        self._distance = cfg.aligner_distance() / 100.
        self._roll = cfg.aligner_roll()
        self.enabled = enabled or (not self._features and
                                   self._min_scale <= 0.0 and
                                   self._max_scale <= 0.0 and
                                   self._distance <= 0.0 and
                                   self._roll <= 0.0)
        ...

    def __call__(self, batch: ExtractBatch) -> None:
        if not self.enabled or batch.landmarks is None:
            return
        if batch.landmark_type not in (LandmarkType.LM_2D_68, LandmarkType.LM_2D_98):
            logger.warning("[Align filter] Filters are not supported for %s landmarks",
                           batch.landmark_type)
            self.enabled = False
            return
        if self._features:
            self._handle_filtered("features", batch, self._filter_features(...))
        if self._min_scale > 0.0 or self._max_scale > 0.0:
            self._handle_filtered("scale", batch, self._filter_scale(batch))
        if self._distance > 0.0:
            ...
        if self._roll > 0.0:
            r_msk = np.abs(Batch3D.roll(batch.aligned.rotation)) <= self._roll
            self._handle_filtered("roll", batch, r_msk)
```

`_handle_filtered(key, batch, mask)` (`lib/infer/align.py:900`) increments
`self._counts[key]` and calls `batch.apply_mask(mask)`, so a face is removed from the
batch and never written.

`Align.__init__` already imports `extract_config as cfg` (`lib/infer/align.py:17`), and
`ExtractHandler.__init__` calls `load_config(config_file)` (`lib/infer/handler.py:79`)
**before** `AlignedFilter` is constructed, so config values are available.

### 2.3 Batch pose data (`lib/infer/objects.py`)

`ExtractBatchAligned` (`lib/infer/objects.py:40`) exposes, for the current batch:

| Property | Shape / type | Notes |
| --- | --- | --- |
| `landmarks` | `(N, 68, 2) float32 \| None` | frame-space landmarks |
| `landmark_type` | `LandmarkType` | |
| `landmarks_normalized` | `(N, 68, 2) float32` | `batch_transform(matrices, landmarks_68)` — Umeyama legacy space |
| `rotation` | `(N, 3, 1) float32` | `Batch3D.solve_pnp(landmarks_normalized)[0]` (cached) |

`landmark_type` gating (`LM_2D_68` / `LM_2D_98`) is already performed by
`AlignedFilter.__call__` before any filter runs, so the pose filter inherits it.

### 2.4 Pose conventions — the load-bearing subtlety

There are **two** head-pose implementations in the tree and they are **not** numerically
interchangeable:

1. `PoseEstimate` (`lib/align/pose.py:78`) — used by the `poses` tool (via
   `AlignedFace.pose`, `lib/align/aligned_face.py:206`, and `tools/poses/sampler.py`).
   It gets yaw/pitch/roll from
   `cv2.decomposeProjectionMatrix` on the Rodrigues matrix of the `solvePnP` rotation
   (`_get_pitch_yaw_roll`, `lib/align/pose.py:157`), returning `(pitch, yaw, roll)`.
2. `Batch3D.yaw` / `Batch3D.pitch` / `Batch3D.roll` (`lib/align/pose.py:290-337`) —
   hand-rolled `arctan2` formulas on the Rodrigues matrix. The roll filter already uses
   `Batch3D.roll`, but this is **not** guaranteed to equal `PoseEstimate.roll`.

Crucially, the **rotation vector input is the same**:

- `PoseEstimate` is fed `cv2.transform(frame_landmarks, matrices["legacy"])` (via
  `AlignedFace.pose`), computed by `_umeyama(landmarks[17:], MEAN_FACE[LM_2D_51], True)`.
- `ExtractBatchAligned.rotation` is `solvePnP(landmarks_normalized)`, where
  `landmarks_normalized = batch_transform(matrices, landmarks_68)` and `matrices` is
  `batch_umeyama(landmarks_68[:, 17:], MEAN_FACE[LM_2D_51], True)`.

Both `solvePnP` calls use the same mean 3D head (`_MEAN_FACE3D`), the same camera matrix
(`get_camera_matrix()`), the same core landmark indices (`_CORE_LMS`) and the same
`SOLVEPNP_ITERATIVE` flag. Therefore `batch.aligned.rotation` is the same rotation vector
`PoseEstimate` derives internally, and the **only** divergence is the Euler decomposition.
**The filter must reproduce `PoseEstimate`'s decomposition** (§3.4) rather than call
`Batch3D.yaw/pitch`, or the filter and the heatmap disagree.

### 2.5 The pose document (`tools/poses/store.py`)

Default path `<alignments_stem>_pose.json` (`HeatmapStore.default_filename`,
`tools/poses/store.py:70`). Store version `1` (`_STORE_VERSION`,
`tools/poses/store.py:21`). Required keys for a valid document: `grid`, `covered`
(`_REQUIRED_KEYS`, `tools/poses/store.py:24`). Relevant blocks:

```json
{
  "version": 1,
  "grid": { "bin_size": 5.0, "yaw_range": 90.0, "pitch_range": 90.0,
            "yaw_bins": 36, "pitch_bins": 36 },
  "counts":  [[...]],          // (pitch_bins, yaw_bins) raw histogram
  "covered": [[0, 1, ...]]     // (pitch_bins, yaw_bins) 0/1 grown region
}
```

Cell indexing (the frozen consumer contract, `GridSpec.indices`,
`tools/poses/grid.py:104`):

```
col = floor((yaw   + yaw_range)   / bin_size) clipped to [0, yaw_bins   - 1]
row = floor((pitch + pitch_range) / bin_size) clipped to [0, pitch_bins - 1]
covered[row][col]  -> True means keep the face
```

Derived bin counts are `max(1, int(round(2 * range / bin_size)))`. Pitch is the outer
axis. Out-of-range poses are **clipped into the boundary cell**, never dropped.

### 2.6 CLI / GUI plumbing

- Extract options live in `lib/cli/args_extract_convert.py`. The shared
  `ExtractConvertArgs` already claims `-p` for `--alignments`
  (`lib/cli/args_extract_convert.py:53`), so the new option is **long-only** (`--pose`).
- `--align-filters` is declared at `lib/cli/args_extract_convert.py:289` in group
  `"Align"`, `dest="align_filters"`, `store_true`, default `False`.
- `FileFullPaths` with `filetypes="json"` is a valid, GUI-rendering file picker:
  path actions are picked up by `CliOptions._get_sysbrowser`
  (`lib/gui/options.py:349`) and rendered by `FileBrowser`
  (`lib/gui/control_helper.py:1376`); `"json"` is a registered filetype in
  `lib/gui/utils/file_handler.py`. **No shared GUI edit is required.**
- Config items for extract are module-level `ConfigItem`s in
  `plugins/extract/extract_config.py`; the existing aligner-filter items are
  `aligner_min_scale`, `aligner_max_scale`, `aligner_distance`, `aligner_roll`,
  `aligner_features` (group `"align"`). `ConfigItem(datatype=str, ...)` is valid
  (`lib/config/objects.py:75`).
- Wiring point: `scripts/extract.py:290-297` constructs `Align(...)`.

---

## 3. Design decisions (resolving the BRIEF's decisions)

### 3.1 Retention — drop, don't divert

Filtered faces are dropped via `batch.apply_mask`, consistent with every other aligner
filter. No separate folder: v3 removed the old `save_filtered`/filtered-subfolder
behaviour, and reintroducing it would require new output plumbing outside the filter.
The existing filter log line (`[Align filter] Pose (…): N`) makes the drop auditable.

### 3.2 Configuration surface — `--pose` CLI option + config fallback

- **Primary:** a new long-only `--pose` extract option, `action=FileFullPaths`,
  `filetypes="json"`, `dest="pose_filter"`, default `None`, group `"Align"`. Being a path
  action, the GUI renders a **browse button** automatically.
- **Fallback:** a new `pose_filter` `ConfigItem` (datatype `str`, default `""`, group
  `"align"`) so the path can also live in `config/extract.ini`. This shows as a plain text
  field in the Configure Extract popup (plugin config items cannot render a picker).
- **Precedence:** CLI value, else config value, else disabled.

### 3.3 Inside the heatmap — the `covered` mask only

"Inside" means `covered[row][col] == 1`. `covered` already encodes the `min_count` /
`min_fraction` thresholds **and** the `region`/`max_gap` growth chosen in the `poses`
tool. Using raw `counts > 0` would wrongly discard the interpolated intermediates the
`poses` tool deliberately covers. Roll is not consulted; the grid has no roll axis.

### 3.4 Pose computation — reproduce `PoseEstimate` exactly

The filter converts `batch.aligned.rotation` `(N, 3, 1)` to yaw/pitch using the **same
Euler decomposition as `PoseEstimate`** (`lib/align/pose.py:157`), vectorised:

```python
for vec in rotation:                      # vec: (3, 1)
    proj = np.zeros((3, 4), dtype="float32")
    proj[:3, :3] = cv2.Rodrigues(vec)[0]
    euler = cv2.decomposeProjectionMatrix(proj)[-1].squeeze()   # (pitch, yaw, roll)
```

`pitch = euler[0]`, `yaw = euler[1]`. This is deliberately **not** `Batch3D.yaw/pitch`
(§2.4). A tolerance-based parity test (§7.2) is the gate: if it fails, the implementation
must fall back to constructing `PoseEstimate` per face from
`AlignedFace(batch.aligned.landmarks).pose`.

### 3.5 Where the reader lives — no `lib → tools` dependency

The repository has **zero** imports from `lib/` into `tools/` (verified). Importing
`tools.poses.store`/`tools.poses.grid` from `lib/infer/` would introduce the first such
reverse dependency. Instead the filter implements the **frozen, versioned on-disk
contract** (§2.5) directly with stdlib `json` + `numpy` — precisely the consumption
recipe the poses spec publishes. Parity with `tools.poses` is asserted **in the test
layer** (tests may import both), not by a production import.

> Deviation from `BRIEF.md` §Requirements ("Reuse the `tools/poses` read path"): the
> reuse is of the documented format contract and semantics, not the Python module, to
> preserve the dependency direction. Called out explicitly so it can be reversed if
> preferred.

### 3.6 Graceful degradation

A missing, unreadable, wrong-version, malformed, or shape-mismatched document must **not**
abort extraction. `AlignedFilter` catches `FaceswapError` while constructing the reader,
logs one `warning`, and disables only the pose filter; all other filters continue.

---

## 4. File layout / changes

```
lib/infer/pose_filter.py        NEW  PoseCoverage + rotation_pitch_yaw  (json + numpy + cv2)
lib/infer/align.py              EDIT AlignedFilter: load reader, add "pose" filter
plugins/extract/extract_config.py   EDIT  + pose_filter ConfigItem (group "align")
lib/cli/args_extract_convert.py EDIT  + --pose option (group "Align")
scripts/extract.py              EDIT  pass pose_filter into Align(...)

tests/lib/infer/__init__.py              NEW (empty)
tests/lib/infer/pose_filter_test.py      NEW TestPoseCoverage, TestRotationPitchYaw
tests/lib/infer/align_test.py            NEW TestAlignedFilterPose
tests/lib/cli/__init__.py                NEW (empty)
tests/lib/cli/args_extract_convert_test.py NEW TestPoseArgument
```

`lib/infer/pose_filter.py` is a helper module, **not a tool** and not a plugin; it is a
new file under an existing package. It must never import `tools.*` or `plugins.*`.

---

## 5. Specification

### 5.1 `lib/infer/pose_filter.py` (new)

```python
_STORE_VERSION = 1
"""The pose-document schema this reader supports. Must equal
:data:`tools.poses.store._STORE_VERSION`."""

_REQUIRED_KEYS = ("grid", "covered")
"""Keys that a supported document must hold."""


def rotation_pitch_yaw(
        rotation: npt.NDArray[np.float32]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert (N, 3, 1) rotation vectors to (pitch, yaw) in degrees.

    Mirrors :meth:`lib.align.pose.PoseEstimate._get_pitch_yaw_roll` so that the filter
    reports the same angles as the ``poses`` tool.
    """
```

| Symbol | Returns | Behaviour |
| --- | --- | --- |
| `rotation_pitch_yaw(rotation)` | `(pitch, yaw)` `(N,)` float64 arrays | For each `(3, 1)` vector: `proj[:3, :3] = cv2.Rodrigues(vec)[0]`; `euler = cv2.decomposeProjectionMatrix(proj)[-1].squeeze()`; return `(euler[:, 0], euler[:, 1])`. Accepts a single `(3, 1)` or a batch `(N, 3, 1)`; always returns `(N,)` |

```python
class PoseCoverage:
    """Reads a ``poses`` json sidecar and answers pose-containment queries.

    Parameters
    ----------
    file_path
        The full path to the ``<alignments_stem>_pose.json`` document

    Raises
    ------
    :class:`lib.utils.FaceswapError`
        If the file is missing, not valid json, is an unsupported version, is missing a
        required key, or its ``covered`` block does not match the geometry in ``grid``
    """
    def __init__(self, file_path: str) -> None: ...
```

| Member | Returns | Behaviour |
| --- | --- | --- |
| `file` *(property)* | `str` | The path the reader was constructed with |
| `shape` *(property)* | `tuple[int, int]` | `(pitch_bins, yaw_bins)` re-derived from `grid` |
| `contains(yaw, pitch)` | `npt.NDArray[np.bool_]` | Reproduces `GridSpec.indices` exactly (§2.5) and indexes `covered`. Scalars accepted; always returns an array |

`__init__` responsibilities, in order:

1. `os.path.isfile(file_path)` else `FaceswapError` naming the path.
2. `json.load` via `lib.serializer.get_serializer("json").load(file_path)`; wrap
   `ValueError` as `FaceswapError` (mirror `HeatmapStore.load`,
   `tools/poses/store.py:130`).
3. Require `data["version"] == _STORE_VERSION` and the presence of `_REQUIRED_KEYS`,
   else `FaceswapError`.
4. Parse `grid`: `bin_size`, `yaw_range`, `pitch_range` (positive floats); derive
   `yaw_bins = max(1, int(round(2 * yaw_range / bin_size)))` and likewise `pitch_bins`.
5. `self._covered = np.asarray(data["covered"], dtype=bool)`; assert its shape equals
   `(pitch_bins, yaw_bins)` else `FaceswapError` (guards a hand-edited/stale file).

`contains(yaw, pitch)`:

```python
col = np.floor((np.asarray(yaw) + self._yaw_range) / self._bin_size).astype(np.int64)
row = np.floor((np.asarray(pitch) + self._pitch_range) / self._bin_size).astype(np.int64)
col = np.clip(col, 0, self._yaw_bins - 1)
row = np.clip(row, 0, self._pitch_bins - 1)
return self._covered[row, col]
```

`_counts`/`counts` is deliberately **not** exposed: only `covered` decides keep/drop.

Ends with `__all__ = get_module_objects(__name__)`.

### 5.2 `lib/infer/align.py` — `AlignedFilter` changes

Constructor becomes:

```python
def __init__(self, enabled: bool, pose_file: str | None = None) -> None:
```

- Add `"pose": 0` to `self._counts`.
- If `not enabled and pose_file`: log one `warning`
  ("[Align filter] A pose filter file was supplied but aligner filters are disabled") and
  do not construct the reader.
- If `enabled and pose_file`: `try: self._pose = PoseCoverage(pose_file)` except
  `FaceswapError as err:` log `warning` ("[Align filter] Disabling pose filter: %s", err)
  and `self._pose = None`. Otherwise `self._pose = None`.

`__call__` gains, after the roll filter:

```python
if self._pose is not None:
    self._handle_filtered("pose", batch, self._filter_pose(batch))
```

New private method:

```python
def _filter_pose(self, batch: ExtractBatch) -> npt.NDArray[np.bool]:
    """Boolean mask of faces whose pose is inside the covered region."""
    pitch, yaw = rotation_pitch_yaw(batch.aligned.rotation)
    return self._pose.contains(yaw, pitch)
```

`output_counts` needs no change (`"pose"` renders as `Pose (N)`; `_counts` values are
already iterated generically).

`Align.__init__` gains a `pose_file: str | None = None` keyword, resolves
`pose_file = pose_file or cfg.pose_filter() or None`, and passes it:
`self._filters = AlignedFilter(filters, pose_file)`. `Align.__repr__` is unchanged.

### 5.3 `plugins/extract/extract_config.py` — new `ConfigItem`

```python
pose_filter = ConfigItem(
    datatype=str,
    default="",
    group=_("align"),
    info=_(
        "Path to a pose document written by the 'poses' tool (usually "
        "<alignments>_pose.json). When set, and aligner filters are enabled, faces whose "
        "yaw/pitch falls outside the document's covered region are discarded. Leave blank "
        "to disable pose filtering. (Also settable per-run with the --pose option.)"))
```

Appended after `aligner_features`. No `min_max`/`rounding`/`choices` (str item).

### 5.4 `lib/cli/args_extract_convert.py` — `--pose`

Appended to the extract `Align` group, immediately after `--align-filters`
(`args_extract_convert.py:298`). Long-only because `-p` is taken by `--alignments`
(§2.6):

```python
argument_list.append({
    "opts": ("--pose",),
    "action": FileFullPaths,
    "filetypes": "json",
    "dest": "pose_filter",
    "default": None,
    "group": _("Align"),
    "help": _(
        "Optional path to a pose document produced by the 'poses' tool "
        "(<alignments>_pose.json). Requires --align-filters. Faces whose yaw/pitch falls "
        "outside the document's covered region are discarded during extraction.")})
```

`FileFullPaths` is already imported at the top of the module.

### 5.5 `scripts/extract.py` — wiring

In `_load_pipeline`, extend the `Align(...)` call (`scripts/extract.py:291`):

```python
retval = Align(arguments.aligner,
               re_feeds=arguments.re_feed,
               re_align=arguments.re_align,
               normalization=arguments.normalization,
               filters=arguments.align_filters,
               pose_file=arguments.pose_filter,
               compile_model=arguments.compile,
               config_file=conf_file)(retval, profile=profile)
```

No guard is added for `"file"` aligner mode: when `--aligner file` is used, `Align` is not
constructed and `--pose` is inert (consistent with how `--align-filters` behaves).

---

## 6. Command-line arguments

| Opts | dest | Action | Type | Default | Req. | Group | Meaning |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `--pose` | `pose_filter` | `FileFullPaths`, `filetypes="json"` | `str` | `None` | no | Align | Pose document path; only active with `--align-filters` |

Resulting usage line (added to the existing extract usage):

```
[--pose POSE_FILTER]
```

Global options are inherited and must not be redefined; the new option is unique in the
module (asserted by a test, §7.4).

GUI: the option renders in the extract **Align** group as a `Pose` row with a `browse`
button (open-file, `*.json`), driven entirely by `FileFullPaths` — no changes to
`lib/gui/`.

---

## 7. Tests

**Invocation:**

```bash
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU \
  py.test -v tests/lib/infer/ tests/lib/cli/args_extract_convert_test.py
```

**Conventions** (matching `tests/lib/config/config_test.py`,
`tests/tools/poses/store_test.py`): `<module>_test.py`, one `Test<Class>` per SUT class,
`log_setup("DEBUG", f"{__name__}.log", "PyTest, False")` before SUT import with
`# noqa:E402`, full type annotations, `pytest-mock`'s `mocker`, module-level `_PARAMS`/
`_IDS`, `# pylint:disable=protected-access,invalid-name`. No `conftest.py`.

Fixtures build pose documents with `tools.poses` (test-only import — allowed) so the
filter is validated against the real writer, not a hand-rolled duplicate.

### 7.1 `pose_filter_test.py::TestPoseCoverage`

Documents are produced with `Heatmap(spec, thresholds, region)` + `HeatmapStore.save`,
into `tmp_path`.

| Test | Asserts |
| --- | --- |
| `test_init_reads_grid_and_covered` | `shape == (pitch_bins, yaw_bins)` from a saved doc |
| `test_file_property` | Returns the constructed path |
| `test_init_missing_file` | `FaceswapError` naming the path |
| `test_init_corrupt_json` | `FaceswapError`, not a raw `json.JSONDecodeError` |
| `test_init_bad_version` | `version: 2` → `FaceswapError` mentioning the version |
| `test_init_missing_keys` *(parametrised: drop `grid`, drop `covered`)* | `FaceswapError` |
| `test_init_invalid_grid` | `bin_size <= 0` → `FaceswapError` |
| `test_init_covered_shape_mismatch` | A `covered` array inconsistent with `grid` → `FaceswapError` |
| `test_contains_inside` | An observed centre returns `True` |
| `test_contains_outside` | A far, uncovered corner returns `False` |
| `test_contains_clips_out_of_range` | `yaw=+200` / `pitch=-200` clip into the boundary cell (no raise, matches `GridSpec.indices`) |
| `test_contains_vectorised` | `(N,)` in → `(N,)` bool out; equals `N` scalar calls |
| `test_contains_matches_hand_recipe` | The §2.5 recipe, inlined verbatim, agrees for a parametrised pose set |
| `test_contains_matches_heatmap_contains` | **Parity.** For a set of poses, results equal `Heatmap.contains(yaw, pitch)` |
| `test_init_reads_covered_not_counts` | A gap cell with `counts == 0` but `covered == 1` returns `True` — the stored grown region is what is consumed |
| `test_store_version_matches_poses` | `pose_filter._STORE_VERSION == tools.poses.store._STORE_VERSION` |

### 7.2 `pose_filter_test.py::TestRotationPitchYaw`

| Test | Asserts |
| --- | --- |
| `test_scalar_input` | A `(3, 1)` vector returns single-element `(pitch, yaw)` arrays |
| `test_batch_matches_scalar` | `(N, 3, 1)` batch equals the per-vector loop |
| `test_matches_pose_estimate` | **The parity gate (§3.4).** For real 68-point landmarks, `rotation_pitch_yaw(solvePnP(landmarks_normalized))` equals `AlignedFace(landmarks).pose.pitch` / `.yaw` within `atol=0.1` |
| `test_zero_rotation_is_frontal` | A zero rotation vector yields `pitch == yaw == 0.0` |

### 7.3 `align_test.py::TestAlignedFilterPose`

`load_config(None)` is called in a fixture so `cfg.*()` resolves. A minimal `ExtractBatch`
is built with `aligned=ExtractBatchAligned(landmarks=<68-point>, landmark_type=LM_2D_68)`
and the appropriate `images`/`frame_ids` for the scale filter.

| Test | Asserts |
| --- | --- |
| `test_init_no_pose_file` | `_pose is None`; no reader constructed; other filters unchanged |
| `test_init_pose_file_before_filters_enabled` | With `enabled=False` and a path, logs a warning and `_pose is None` |
| `test_init_bad_pose_file_disables_only_pose` | `FaceswapError` from the reader is caught; `_pose is None`; `enabled`/counts for other filters unaffected; one warning logged |
| `test_filter_pose_drops_outside_faces` | Faces outside `covered` are removed from `batch.aligned.landmarks`; `_counts["pose"]` increments by the number dropped |
| `test_filter_pose_keeps_inside_faces` | Inside faces survive untouched |
| `test_filter_pose_no_mutation_when_all_inside` | `apply_mask` not called (batch identity preserved) |
| `test_call_without_pose_file_is_unchanged` | Existing filters behave exactly as before when no path is supplied (regression guard) |
| `test_output_counts_includes_pose` | The info line names `Pose` when faces were dropped |
| `test_pose_filter_requires_68_landmarks` | With `LM_2D_4`, the existing early-return disables filtering; no pose lookup occurs |

### 7.4 `args_extract_convert_test.py::TestPoseArgument`

Parses `ExtractArgs.get_optional_arguments()` directly (no subparser needed for metadata
assertions).

| Test | Asserts |
| --- | --- |
| `test_pose_option_present` | Exactly one dict with `"opts" == ("--pose",)` |
| `test_pose_action_and_filetype` | `action is FileFullPaths`, `filetypes == "json"` |
| `test_pose_default` | `default is None`, `dest == "pose_filter"`, group `"Align"` |
| `test_pose_has_no_short_opt` | The tuple has length 1 — guards the `-p` collision with `--alignments` |
| `test_no_duplicate_opts` | No short/long opt in the list is duplicated |

### 7.5 `config` check

Add one assertion (in `args_extract_convert_test.py` or a small `extract_config_test.py`)
that `plugins.extract.extract_config.pose_filter` exists, is a `ConfigItem`, has
`datatype is str`, `default == ""`, and `group == "align"`.

### 7.6 Coverage target

100% of `lib/infer/pose_filter.py` and of the new branches in `AlignedFilter` and
`Align.__init__`. The `cv2` error path in `rotation_pitch_yaw` is covered by mocking
`cv2.decomposeProjectionMatrix` to raise.

---

## 8. Manual verification

```bash
# 0. Env
export FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU

# 1. Build a pose document from an existing alignments file (the poses tool)
python tools.py poses -a /path/to/target_alignments.fsa -o /tmp/target_pose.json

# 2. Run extraction with the filter enabled
python faceswap.py extract -i /path/to/target.mp4 -o /tmp/faces \
  -A cv2-dnn -g --pose /tmp/target_pose.json

# 3. The filter count must appear in the log:
#    [Align filter] ... Pose (…): N

# 4. A face that the pose document excludes is absent from the output alignments.
#    Compare face counts in the extracted .fsa with/without --pose.

# 5. Graceful degradation: a bad path must warn, not crash
python faceswap.py extract -i /path/to/target.mp4 -o /tmp/faces -A cv2-dnn -g \
  --pose /tmp/does_not_exist.json          # -> warning, extraction completes

# 6. Unit tests
py.test -v tests/lib/infer/ tests/lib/cli/args_extract_convert_test.py

# 7. Lint / typecheck (CI-equivalent)
flake8 lib/infer/pose_filter.py lib/infer/align.py plugins/extract/extract_config.py \
  lib/cli/args_extract_convert.py scripts/extract.py --select=E9,F63,F7,F82 --show-source
flake8 lib/infer/pose_filter.py tests/lib/infer tests/lib/cli --max-line-length=99 \
  --max-complexity=10
mypy lib/infer/pose_filter.py

# 8. GUI: extract tab shows a "Pose" file picker in the Align group
python faceswap.py gui
```

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Pose convention drift vs the `poses` tool | Faces filtered wrongly | Reproduce `PoseEstimate`'s decomposition (§3.4); `test_matches_pose_estimate` is a hard gate |
| Reusing `Batch3D.yaw/pitch` by mistake | Silent, small systematic errors | Explicit spec note (§2.4) and parity test |
| Pose document generated from a different source than the extraction | Wrong faces dropped | Documented workflow (build the doc from the *target*); the doc's `source` block records provenance for the user |
| `lib → tools` import creep | Broken layering / possible cycles | Reader is self-contained stdlib+numpy (§3.5); parity tested in the test layer only |
| Bad/hand-edited JSON aborting extraction | Whole run lost | `AlignedFilter` catches `FaceswapError`, warns, disables only pose filtering (§3.6) |
| `-p` short-opt collision | Parser build failure breaks **all** extract/convert | Option is long-only; `test_pose_has_no_short_opt` |
| Adding a `ConfigItem` shifting config keys | Existing configs misread | Appended (not inserted); `ConfigItem` names are keyed by name, not order |
| `covered` shape inconsistent with `grid` | Index misalignment | `__init__` validates shape; `test_init_covered_shape_mismatch` |
| Non-68/98 landmarks reach the pose filter | Nonsense angles | Existing `AlignedFilter` landmark-type guard runs first; `test_pose_filter_requires_68_landmarks` |

---

## 10. Implementation checklist

1. `lib/infer/pose_filter.py` — `_STORE_VERSION`, `rotation_pitch_yaw`, `PoseCoverage`.
2. `tests/lib/infer/__init__.py`, `tests/lib/infer/pose_filter_test.py` — green before
   continuing.
3. `lib/infer/align.py` — `AlignedFilter(enabled, pose_file)` + `_filter_pose`; `Align`
   keyword.
4. `tests/lib/infer/align_test.py`.
5. `plugins/extract/extract_config.py` — `pose_filter` item.
6. `lib/cli/args_extract_convert.py` — `--pose`.
7. `tests/lib/cli/__init__.py`, `tests/lib/cli/args_extract_convert_test.py`.
8. `scripts/extract.py` — pass `pose_filter`.
9. §8 verification sweep (tests, lint, typecheck, GUI tab).

---

## 11. Out of scope (explicit)

- A separate output folder for rejected faces.
- Any change to `tools/poses/` or its JSON schema.
- Multi-video aggregation, roll filtering, or re-gridding the heatmap at extract time.
- Filtering at the convert stage.
- GUI file-picker support for plugin `ConfigItem`s (the CLI `FileFullPaths` option already
  provides a picker without shared GUI edits).
