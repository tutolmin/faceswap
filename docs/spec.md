# `poses` — Yaw/Pitch Pose Heatmap Tool

Design / implementation specification for the auxiliary tool described in [`BRIEF.md`](../BRIEF.md).

**Status:** Specification only. No production code has been written.
**Branch assumption:** `dev`, as per `AGENTS.md`.

---

## 1. Summary

A new Faceswap auxiliary tool, `poses`, that reads the target video's alignments
(`.fsa`), derives a head-pose estimate for every detected face, bins the poses
into a **yaw × pitch occupancy grid**, applies a tunable coverage rule, and writes:

1. a machine-readable **coverage map** — a filled yaw × pitch region containing every
   observed pose *and* the intermediate poses between them (the artefact a future
   extract-time filter will consume), and
2. an optional **matplotlib** rendering of that map for human inspection, which
   draws the observed samples and the interpolated margin as distinct layers.

The tool is read-only with respect to the alignments file: it never writes to
`.fsa` and never touches extracted faces.

### 1.1 Problem → solution

| Problem | Solution |
| --- | --- |
| Poses absent from the target video waste training time | Occupancy grid built from the target video's own alignments quantifies *which* poses are actually present |
| Pose is not stored in `.fsa`; it must be re-derived | Derive via the existing `AlignedFace.pose` API — cheap (no detection, no image decode) |
| Heatmap must be tunable | All tunables are CLI options **and** the on-disk format is hand-editable |
| Heatmap must be convenient for a future extract filter | JSON sidecar that maps 1:1 onto a 2-D `numpy` array; shipped with a `contains()` lookup API |

---

## 2. Verified facts about the existing codebase

Everything in this section was read from the source on `dev`; it is the load-bearing
foundation for the design and must not be assumed differently.

### 2.1 The tool contract

`tools.py` discovers tools by **directory scan** — there is no registry to edit:

```python
# tools.py
for tool_name in sorted(os.listdir(tools_dir)):
    cli_file = os.path.join(tools_dir, tool_name, "cli.py")
    if os.path.exists(cli_file):
        module = import_module(".".join(("tools", tool_name, "cli")))
        cliarg_class = getattr(module, f"{tool_name.title()}Args")
        help_text = getattr(module, "_HELPTEXT")
        yield tool_name, help_text, cliarg_class
```

`lib/cli/launcher.py` then imports and instantiates the implementation:

```python
mod = ".".join((src, self._command.lower()))   # "tools.poses.poses"
module = import_module(mod)
return getattr(module, self._command.title())  # -> class "Poses"
```

Consequently a new tool **must** satisfy all of:

| Requirement | Enforced by |
| --- | --- |
| Directory name is a **single lowercase word** (`"poses"`) | `.title()` is used to derive both the args-class name and the impl-class name; `"pose-heatmap".title()` → `"Pose-Htmlap"`-style garbage raises `AttributeError` |
| `tools/poses/__init__.py` exists | package marker (all 7 existing tools ship an empty one) |
| `tools/poses/cli.py` defines module-level `_HELPTEXT: str` | `tools.py` |
| `tools/poses/cli.py` defines `PosesArgs(FaceSwapArgs)` | `tools.py` and `lib/gui/options.py` |
| `tools/poses/poses.py` defines `Poses` | `lib/cli/launcher.py` |
| `Poses(arguments).process()` runs the tool | `ScriptExecutor.execute_script` |

> `Poses` / `PosesArgs` were chosen over `Pose` / `PoseArgs` because the tool
> *builds a map of many poses*, not a single pose. `"poses".title()` → `"Poses"`.

### 2.2 The `.fsa` data model (`lib/align/`)

```python
from lib.align import Alignments           # lib/align/alignments.py
alignments = Alignments(folder, filename="alignments")   # -> "<folder>/alignments.fsa"
```

| Member | Type | Notes |
| --- | --- | --- |
| `Alignments.data` | `dict[str, AlignmentsEntry]` | keyed by frame filename |
| `Alignments.file` | `str` | full path to the loaded `.fsa` |
| `Alignments.version` | `float` | currently `2.4` |
| `Alignments.frames_count` / `faces_count` | `int` | convenience counters |
| `Alignments.mask_summary` | `dict[str, int]` | |
| `Alignments.video_meta_data` | `dict \| None` | `pts_time` / `keyframes` |
| `Alignments.yield_faces()` | `Generator[tuple[str, list[FileAlignments], int, str]]` | `(frame_name, faces, face_count, frame_fullname)`; **order is non-deterministic** |

`FileAlignments` (`lib/align/objects.py:277`, extends `PNGAlignments`) fields:

| Field | Type |
| --- | --- |
| `x`, `y`, `w`, `h` | `int` (bounding box) |
| `landmarks_xy` | `npt.NDArray[np.float32]` — **not** `landmarks` |
| `mask` | `dict[str, MaskAlignmentsFile]` |
| `identity` | `dict[str, npt.NDArray[np.float32]]` |
| `thumb` | `npt.NDArray[np.uint8] \| None` |

### 2.3 Pose derivation (`lib/align/pose.py`)

```python
from lib.align import AlignedFace, LandmarkType

face = AlignedFace(alignment.landmarks_xy)   # lib/align/aligned_face.py:137
face.pose.yaw, face.pose.pitch, face.pose.roll      # floats, DEGREES
```

`AlignedFace.pose` (`lib/align/aligned_face.py:206`) does:

```python
lms = np.nan_to_num(cv2.transform(np.expand_dims(self._frame_landmarks, axis=1),
                                  self._matrices["legacy"]).squeeze())
self._cache.pose = PoseEstimate(lms, self._landmark_type)
```

`PoseEstimate` solves PnP against the mean 3-D head (`_MEAN_FACE3D` = 26 of the
68 `MEAN_FACE` points) with `cv2.solvePnP(..., flags=cv2.SOLVEPNP_ITERATIVE)` and
decomposes the projection matrix with `cv2.decomposeProjectionMatrix`.

**Precedent:** `tools/sort/sort_methods_aligned.py` already consumes yaw/pitch/roll
this exact way (`SortYaw` → `aligned_face.pose.yaw`, `SortPitch` → `.pitch`,
`SortRoll` → `.roll`). The `poses` tool therefore produces **numbers identical to
what `sort` shows and what extract-time filtering would later compare against** —
this parity is a hard requirement, not a nicety.

#### ⚠ Critical correctness constraint

`PoseEstimate` returns **`(0.0, 0.0, 0.0)`** for any landmark type other than
`LM_2D_68` / `LM_2D_98`, after logging a one-time warning:

```python
# lib/align/pose.py:183
if self._landmarks_type not in (LandmarkType.LM_2D_68, LandmarkType.LM_2D_98):
    points: np.ndarray = np.empty([])
    rotation = np.array([[0.0], [0.0], [0.0]])
```

Faces extracted with 4-point landmarks would therefore all pile into the
**centre cell** of the heatmap and silently fabricate a false "frontal pose"
peak. `poses` **must** skip such faces. This is spec'd in
`PoseSampler` (§5.3) and tested by `test_excludes_non_68_landmarks`.

### 2.4 GUI integration

`lib/gui/options.py::CliOptions` re-derives the tool list **independently** of
`tools.py`, via its own `os.listdir` over `tools/`:

```python
cli_opts = get_config().cli_opts
for category in cli_opts.categories:                       # ("faceswap", "tools")
    book = self.tools_notebook if category == "tools" else self
    for command in cli_opts.commands[category]:
        book.add(CommandTab(book, category, command), text=command.title())
```

The tab body is auto-generated from argparse metadata:

```python
options = get_config().cli_opts.opts[self.command]
cp_opts = [val.panel_option for val in options.values() if isinstance(val, CliOption)]
ControlPanel(self, cp_opts, label_width=16, option_columns=3, columns=1,
             header_text=options.get("helptext", None), style="CPanel")
```

Two constraints follow:

1. `_get_classes` harvests **every** class in `cli.py` whose name ends in `args`
   (excluding `faceswapargs`/`extractconvertargs`/`guiargs`), and the GUI command
   name is `ClassName.lower()[:-4]`. → `PosesArgs` → `"poses"` → must equal the
   directory name. **Do not define any helper `*Args` class in `cli.py`** or a
   phantom GUI tab appears.
2. `Run` spawns a **subprocess**: `ProcessWrapper._build_args` builds
   `[sys.executable, "-u", "<root>/tools.py", "poses", ...cli_opts..., "-G"]`.

> **Conclusion — GUI integration requires zero edits to existing files.** Shipping
> `tools/poses/cli.py` + `tools/poses/poses.py` yields a **"Poses"** tab under
> **Tools** with a Run button and a Generate button, automatically. This is the
> whole of the GUI integration work and it satisfies BRIEF's "Integrate into
> current GUI" while respecting "Do not modify existing tools and codebase".

Useful CLI-side affordances this gets for free:

- `FileFullPaths` + `"filetypes": "alignments"` → GUI file browser filtered to `*.fsa`
  (`lib/gui/utils/file_handler.py:102`)
- `SaveFileFullPaths` + `"filetypes": "json"` → GUI *save* dialog for `*.json`
  (`lib/gui/utils/file_handler.py:117`)
- `Radio`, `Slider`, `MultiOption` from `lib/cli/actions.py` → radio buttons / sliders
- `"backend": "nvidia"` key in an option dict auto-`SUPPRESS`es it on other backends

### 2.5 Matplotlib availability

`requirements/_requirements_base.txt:11` already declares `matplotlib>=3.10.0`, so
this tool adds **no new dependency**. Note the local interpreter in this
environment has **3.6.3** — below the declared floor. The spec therefore avoids any
API newer than 3.6 (no `layout="constrained"`, no `pcolormesh(shading=...)` corner
cases beyond the documented baseline), and the plot module is written so that
backend selection happens in exactly one place before `pyplot` is imported.

---

## 3. Design decisions (resolving the brief's open questions)

### 3.1 How should the heatmap be defined? — fixed grid, coverage threshold, filled region

Subdivided as: **3.1** the grid geometry (§3.1a) and the seed threshold;
**3.1b** growing the seeds into a region that includes intermediary poses;
**3.1c** the `--region` strategies; **3.1d** how the region is stored.

The brief asks: *fixed grid + coverage threshold, a density cut-off, or something
hand-editable?* — **All three, layered**, because they answer different halves of
the problem:

**Fixed grid.** A uniform, symmetric, configurable yaw × pitch lattice.

- `yaw ∈ [-yaw_range, +yaw_range]`, default `±90°`
- `pitch ∈ [-pitch_range, +pitch_range]`, default `±90°` — **symmetric with yaw**
- uniform bin width `bin_size` on both axes, default `5°`
- → a `36 × 36` grid by default (1296 cells; ~30 KB of JSON). `2 * range / bin_size`
  is an exact integer for the defaults, so the outermost edges land exactly on the range
  limits; a lattice centred on `0` would need `range / bin_size + 1` bins, which spans
  half a bin beyond the nominal range and would break the `indices()` clipping of §5.2

Uniform beats non-uniform here: a uniform lattice `np.bincount`s directly, and it
makes "cell (i, j)" a stable, quotable address that a downstream filter can carry
as a plain `(int, int)` tuple. Extents beyond the ranges are clamped into the
boundary cells rather than dropped, so no face is ever silently lost.

**Why both axes are `±90` rather than a narrower pitch.** This follows the
established convention in the codebase rather than anatomical guesswork.
`tools/sort/sort_methods_aligned.py:150` bins orientation metrics over a full
symmetric range, and `SortYaw` / `SortRoll` inherit that behaviour unchanged:

```python
class SortPitch(SortAlignedMetric):
    def binning(self) -> list[list[str]]:
        """ Create bins from 0 degrees to 180 degrees based on number of bins """
        thresholds = np.linspace(90, -90, self._num_bins + 1)
        ...
        for filename, result in self._result:
            result = np.clip(result, -90.0, 90.0)
```

Three properties of that code are inherited deliberately by `GridSpec`:

1. **Symmetry.** `±90` for yaw *and* pitch. Using a narrower pitch default would
   make `poses` inconsistent with the yaw/pitch numbers a user already sees in
   `sort`, and inconsistent with any future filter that reuses `sort`'s binning.
2. **Clip, don't drop.** `np.clip(result, -90.0, 90.0)` — an out-of-range pose
   lands in the boundary cell and becomes a *visible spike*, whereas dropping it
   would silently shrink `total_faces` and understate coverage. `GridSpec.indices()`
   reproduces this exactly.
3. **Generosity over tightness.** Widening a range costs *storage* (1369 vs 925
   cells), not resolution: bin width is uniform, so cells-per-degree is unchanged
   either way. Since the coverage region (§3.1b) is fitted to the data rather than
   to the grid, a generous grid costs almost nothing and removes a whole class of
   "my video pitches further than the tool's axis" surprises.

Note that `sort`'s docstring says "0 degrees to 180 degrees" while its code uses
`±90`; the code is what matters. `poses` uses the code's semantics.

*Reliability caveat, documented rather than hard-coded:* `solvePnP` with
`SOLVEPNP_ITERATIVE` on the 26 core landmarks becomes ill-conditioned as the face
plane turns edge-on, so estimates degrade near the extremes of both axes. Rather
than bake a limit into the geometry, the reliable envelope is surfaced as a
`stats` field (§3.2) so a consumer can see it and decide.

**Coverage threshold (the "is this pose in my video?" bit).** A cell is a *seed*
when **both**:

```
count_in_cell   >=  min_count      (absolute floor, default 1)
count_in_cell   >=  min_fraction * total_faces   (relative floor, default 0.01 = 1%)
```

The two thresholds are complementary and neither alone is sufficient:

- `min_count` alone lets a 10-hour video look richly covered in 1 % of cells.
- `min_fraction` alone marks a cell covered when a *single* face is present in a
  1-face video.
- Together they say: "this orientation occurs often enough, in absolute terms,
  that it is worth training on."

The thresholds are deliberately split into **seed** selection (§3.1a) and
**region** growth (§3.1b) rather than conflated, so each answers a different
question: "was this orientation actually observed?" vs. "is it inside the region
of orientation the video covers?".

### 3.1b Growing the covered cells into a region that includes intermediary poses

A raw histogram is the wrong thing to filter against, and this is the requirement
that drives most of the design. Consider a person slowly turning their head from
left to right over a take: with a 5° grid the samples land in cells 4, 7 and 11,
leaving cells 5, 6, 8, 9 and 10 empty. Those gaps are artefacts — of binning
quantisation, of `solvePnP` noise, and of frames where detection momentarily
failed — **not** evidence that the video skipped those orientations. Filtering on
the raw mask would discard precisely the training samples that a convert stage
will most likely need, which defeats the entire purpose of the tool.

So the stored coverage must be a **filled region**: it contains every observed
pose, *and* the intermediates between them, bounded by a tolerance the user
controls.

**The primitive is morphological closing, not dilation.** This is the single most
important correction in this revision, and the distinction is not cosmetic:

| Operation | Effect on interior gaps | Effect on the outer boundary |
| --- | --- | --- |
| **Dilation** (grow by *n*) | Fills small gaps ✓ | **Inflates the outline** ✗ |
| **Closing** (grow by *n*, then shrink by *n*) | Fills small gaps ✓ | Leaves the outline where it was ✓ |

Dilation invents poses *outside* the region the video actually reaches, which is
the opposite failure to the one we are fixing: it would make the filter accept
orientations the target video never contains — precisely the waste the brief
opens with. Closing fills the space *between* observations without pushing the
boundary outward. A person at yaw ∈ [-20°, +20°] and pitch ∈ [-5°, +5°] gets a
region of that size, not a larger one.

The gap tolerance is expressed **in degrees, not in cells**, so it means the same
thing regardless of `--bin-size`. `--max-gap` (default `10°`) is the largest empty
span that will be bridged:

- A 3–5° hole between two adjacent bins is closed at the default — good, that is
  binning noise.
- A 40° hole is *not* closed at the default. Two clusters 40° apart are two
  distinct modes of behaviour, and the orientations between them are a genuine
  unknown, not an interpolation. Users who *do* want the whole span bridged raise
  `--max-gap` or switch `--region` to `hull` (§3.1c).

`max_gap = 0°` degenerates to the raw threshold mask, which is what you want for
strict validation.

### 3.1c `--region`: how aggressively to fill

`--region` selects the gap-filling strategy, so the "how much interpolation" question
becomes an explicit, visible choice rather than a hidden default:

| Value | Algorithm | Region contains | When to use |
| --- | --- | --- | --- |
| `none` | Threshold mask only | Only directly observed poses | Strict validation; auditing what was really seen |
| `close` *(default)* | Morphological closing with `--max-gap` | Observed poses + gaps up to `--max-gap` | **Default.** Preserves concavity, so an L-shaped pose distribution stays L-shaped |
| `hull` | Convex hull of the observed bin centres | Observed poses + **everything** geometrically between the outermost poses | Maximum coverage; guarantees one connected region |

All three are **order-independent** and deterministic.

`hull` is the blunt instrument and is offered as an explicit escape hatch. It
answers the requirement literally — every observed pose plus every intermediary —
but it does so *unconditionally*: two well-separated clusters 60° apart become one
blob spanning the 60° between them, and the hull is taken in *angle space*, not on
the sphere, so it can include physically unreachable corners (yaw +80° *and*
pitch +80° simultaneously, which no neck manages). Its virtue is that it is
unimpeachably single-region and trivially explainable; its cost is that it
interpolates confidently where it should not.

`close` is the default because concavity is real information. A performer who only
ever looks slightly left and slightly up has a genuinely L-shaped pose
distribution, and a filter should reflect that rather than fill in the quadrant
where they never turn.

Implementation notes:

- Closing uses a **separable box** structuring element, iterated `max_gap // bin_size`
  times: OR-reduce shifts left/right along the yaw axis, then up/down along the
  pitch axis for the dilate half; AND-reduce the mirrored shifts for the erode
  half. This is `O(iterations × cells)` and needs only `np.roll`.
- **Edges must not wrap.** `np.roll` is circular, so shifts at the boundary are
  masked off rather than allowed to bridge row `pitch_bins-1` back to row `0`.
  Otherwise a video with a slight downward pitch spuriously gains an upward band.
- Degenerate inputs are handled: closing an empty mask yields empty; closing a
  full mask yields full; a 1-cell-wide grid yields the threshold mask unchanged
  (there is no room to grow into).
- `hull` uses Andrew's monotone chain over the observed bin centres in
  `(yaw, pitch)` order — ~25 lines, no scipy dependency, and fully unit-testable.
  Fewer than 3 distinct observed points → degenerate hull → fall back to the
  threshold mask (a hull needs an area) and log at `debug`.

### 3.1d Storage of the region

The stored `covered` array is the **grown region**, i.e. what a future filter must
act on. The raw histogram stays in `counts`, so nothing is lost: `observed` is
recoverable as `counts > 0`, and is not separately stored.

The strategy and its parameters are recorded in the file so it stays
self-describing and a consumer can report *why* a cell is covered:

```json
"coverage": { "region": "close", "max_gap_degrees": 10.0, "observed_cells": 214 }
```

When `--region hull` is used, the hull polygon vertices are additionally stored
in `(yaw, pitch)` degree pairs so the shape is directly usable as a geometric
predicate by a future filter without re-deriving it:

```json
"coverage": {
  "region": "hull",
  "max_gap_degrees": 0.0,
  "observed_cells": 214,
  "polygon": [[-41.2, 3.1], [-12.4, 22.6], [44.8, -8.0]]
}
```

**Hand-editable.** The on-disk file (§3.2) is indented JSON. The tool can be
re-run with only a `-o` path pointed at an edited file, and the interactive
`--show` mode (§5.6) exposes the thresholds *and* the gap tolerance as live
matplotlib sliders, so "hand-editable" is satisfied both by editing the file and
by dragging a slider.

### 3.2 What format should it be stored in? — JSON sidecar

The brief flags this as important, because a later extract-time filter must read it.

**Decision: JSON, sibling to the `.fsa`.** Default filename
`<video_or_alignments_stem>_pose.json`, i.e. next to `target.mp4` →
`target_alignments.fsa` → `target_alignments_pose.json`.

Rejected alternatives and why:

| Format | Verdict |
| --- | --- |
| `.npy` | Not introspectable, not diffable, not hand-editable, and forces numpy on the consumer |
| compressed pickle (`.fsa` style) | Matches the codebase idiom, but is opaque, non-diffable, and unsafe for a file a user is invited to edit |
| **JSON** | **Chosen.** Diffable, hand-editable, `np.array(rows)` loads in one line with no custom loader, and requires only stdlib `json` in a future consumer |

The shape is deliberately **row-major with pitch as the outer axis**, so
`counts[pitch_idx][yaw_idx]` reads like a human-readable table, and so
`np.asarray(data["counts"])` yields a `(pitch_bins, yaw_bins)` array directly.

#### Canonical store schema (version 1)

```json
{
  "version": 1,
  "source": {
    "alignments": "/abs/path/target_alignments.fsa",
    "alignments_version": 2.4,
    "generated": "2026-10-02T11:58:03.412000",
    "frames": 5400,
    "faces": 5400,
    "faces_used": 5400,
    "faces_skipped_no_landmarks": 0
  },
  "grid": {
    "bin_size": 5.0,
    "yaw_range": 90.0,
    "pitch_range": 90.0,
    "yaw_bins": 36,
    "pitch_bins": 36
  },
  "thresholds": { "min_count": 1, "min_fraction": 0.01 },
  "coverage": {
    "region": "close",
    "max_gap_degrees": 10.0,
    "observed_cells": 214,
    "covered_cells": 486
  },
  "stats": {
    "total_cells": 1369,
    "covered_cells": 486,
    "observed_cells": 214,
    "coverage_fraction": 0.3550,
    "observed_fraction": 0.1563,
    "gap_fill_cells": 272,
    "reliable_yaw_range": [-70.0, 70.0],
    "reliable_pitch_range": [-60.0, 65.0],
    "yaw": { "min": -41.2, "max": 44.8, "mean": 1.93, "std": 12.4 },
    "pitch": { "min": -28.1, "max": 22.6, "mean": -1.04, "std": 8.1 },
    "roll": { "min": -6.3, "max": 7.8, "mean": 0.12, "std": 2.9 }
  },
  "counts":   [[0, 3, 11, ...], ...],
  "covered": [[0, 1, 1, ...], ...]
}
```

Design notes:

- `grid` and `thresholds` are stored so the file is **self-describing** — a
  consumer never needs the CLI invocation to interpret it.
- `counts` is the raw observation histogram. `covered` is the **grown region** that
  a filter acts on (§3.1b). They differ wherever gaps were bridged, which is why
  `stats.gap_fill_cells = covered_cells - observed_cells` is recorded explicitly:
  a large value is the honest signal that the video sampled a sparse pose set and
  the region is substantially interpolated.
- `coverage` names the strategy and its parameters, so a consumer can tell *why* a
  cell is covered and report the caveat rather than presenting an interpolated
  region as though it were all observed.
- `stats.reliable_yaw_range` / `reliable_pitch_range` are the envelope over which
  `solvePnP` estimates are trustworthy (§3.1). Consumers may use them to
  additionally discount the grid's extremes; the tool does not enforce them,
  because clipping them would contradict the clip-not-drop policy of §3.1.
- `stats.roll` is recorded but is **not** a grid axis. Roll is a validation
  signal: a face set with `|roll| >> 0` has misaligned landmarks, which
  invalidates the yaw/pitch estimates too. Surfacing it costs nothing and turns
  the tool into a genuine *validation* tool, as the brief's title asks.
- `faces_used` vs `faces` in `source` makes the landmark-skip behaviour of §2.3
  auditable.
- `covered` uses `0`/`1` (not `true`/`false`) so that hand-editing is trivially
  easy and the rows stay compact and unambiguous.

#### Downstream consumption contract

The JSON is designed so that a future extract filter needs ~10 lines:

```python
import json
import numpy as np

with open("target_alignments_pose.json", encoding="utf-8") as f:
    data = json.load(f)

covered = np.array(data["covered"], dtype=bool)      # (pitch_bins, yaw_bins)
bin_size = data["grid"]["bin_size"]
yaw_range, pitch_range = data["grid"]["yaw_range"], data["grid"]["pitch_range"]

# ... given a pose (yaw, pitch):
col = int(np.clip((yaw + yaw_range) / bin_size, 0, covered.shape[1] - 1))
row = int(np.clip((pitch + pitch_range) / bin_size, 0, covered.shape[0] - 1))
keep = covered[row, col]
```

To make that contract testable rather than aspirational, `Heatmap.contains()`
(§5.2) is specified to perform *exactly* this computation, and
`tests/tools/poses/store_test.py::test_consumer_recipe_matches_contains` executes
the snippet above against a real file and asserts parity with `contains()`.

### 3.3 Non-goals

Explicitly out of scope, per BRIEF:

- **No integration with other tools.** Nothing in `lib/`, `plugins/`, or any other
  `tools/*` directory is modified. The extract-time filter is a *future, separate*
  piece of work that consumes the JSON this tool writes.
- **No writing to `.fsa`.** The tool is strictly read-only on alignments.
- **No re-detection, no image/video decode.** Pose comes from stored landmarks alone.
- **No `Batch3D` vectorised fast path.** `lib/align/pose.py::Batch3D` exists and
  would be faster, but it bypasses `AlignedFace`'s legacy-matrix normalisation, and
  numeric divergence from `sort`'s yaw/pitch would break the parity requirement of
  §2.3. Recorded as future optimisation only.
- **No roll axis, no roll filtering.** Recorded as a statistic.

---

## 4. File layout

```
tools/poses/
├── __init__.py          (empty, matching all 7 existing tools)
├── cli.py               PosesArgs + _HELPTEXT          [no lib/ imports of matplotlib]
├── poses.py             Poses entry class (orchestration only)
├── grid.py              GridSpec, Thresholds, Region, Heatmap  [pure numpy]
├── sampler.py           PoseSampler, PoseData          [reads .fsa]
├── store.py             HeatmapStore (JSON I/O)        [pure stdlib + lib.serializer]
└── plot.py              HeatmapPlot, HeatmapTuner      [ONLY module importing matplotlib]

tests/tools/poses/
├── __init__.py
├── cli_test.py          PosesArgs
├── grid_test.py         GridSpec, Thresholds
├── heatmap_test.py      Heatmap
├── sampler_test.py      PoseSampler
├── store_test.py        HeatmapStore
├── plot_test.py         HeatmapPlot, HeatmapTuner
└── poses_test.py        Poses
```

The strict dependency direction is `cli → poses → {grid, sampler, store, plot}`, and
`plot` is the **only** module permitted to import `matplotlib`. Consequence: the
entire analysis path (sampling, binning, coverage, serialisation) is unit-testable
headless, with no display and no matplotlib.

---

## 5. Specification

### 5.1 `tools/poses/cli.py`

```python
#!/usr/bin/env python3
""" Command Line Arguments for tools """
from __future__ import annotations

import gettext
import typing as T

from lib.cli.args import FaceSwapArgs
from lib.cli.actions import FileFullPaths, Radio, SaveFileFullPaths, Slider
from lib.utils import get_module_objects

_LANG = gettext.translation("tools.poses.cli", localedir="locales", fallback=True)
_ = _LANG.gettext

_HELPTEXT = _(
    "This tool builds a yaw/pitch pose heatmap from an alignments file, showing which head "
    "orientations actually occur in your target video.")

class PosesArgs(FaceSwapArgs):
    """ Class to parse the command line arguments for the Poses tool """
```

**Required statics on `PosesArgs`:** `get_info() -> str` and
`get_argument_list() -> list[dict[str, T.Any]]`. `FaceSwapArgs.__init__` is
instantiated twice over a tool's life — once with a real subparser by argparse,
once with `subparser=None` by `CliOptions` — so all option definition must live in
`get_argument_list()` and be pure.

### 5.2 `tools/poses/grid.py` — the heatmap model

#### `GridSpec`

```python
@dataclass
class GridSpec:
    """The geometry of the yaw x pitch lattice."""
    bin_size: float = 5.0
    yaw_range: float = 90.0
    pitch_range: float = 90.0
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `__post_init__()` | `None` | Rejects `bin_size <= 0`, `yaw_range <= 0`, `pitch_range <= 0` with `ValueError` |
| `yaw_bins` *(property)* | `int` | `int(round(2 * yaw_range / bin_size))`, min 1 |
| `pitch_bins` *(property)* | `int` | `int(round(2 * pitch_range / bin_size))`, min 1 |
| `shape` *(property)* | `tuple[int, int]` | `(pitch_bins, yaw_bins)` — the array shape, pitch-major |
| `bin_edges` *(property)* | `dict[str, npt.NDArray]` | `{"yaw": (yaw_bins+1,), "pitch": (pitch_bins+1,)}` edge values |
| `bin_centers` *(property)* | `dict[str, npt.NDArray]` | `{"yaw": (yaw_bins,), "pitch": (pitch_bins,)}` cell midpoints |
| `indices(yaw, pitch)` | `tuple[NDArray[int], NDArray[int]]` | `(row, col)` **0-based, clipped**. `row` indexes pitch, `col` indexes yaw. `floor((pitch + pitch_range) / bin_size)`, clipped to `[0, pitch_bins-1]`; likewise for yaw |
| `gap_cells(max_gap_degrees)` | `int` | `max(0, int(round(max_gap_degrees / bin_size)))` — the closing radius in cells. A gap tolerance smaller than one bin yields `0`, i.e. no growth |
| `to_dict()` | `dict[str, T.Any]` | Serialises `bin_size`/`yaw_range`/`pitch_range` **and** the derived `yaw_bins`/`pitch_bins` |
| `from_dict(data)` | `GridSpec` | Classmethod. Raises `FaceswapError` on missing/invalid keys |

`indices()` is the single source of truth for the coordinate convention, and
reproduces `SortPitch.binning`'s clip-not-drop semantics (§3.1). Clipping rather
than dropping is deliberate: a `solvePnP` outlier at 100° yaw should land in the
boundary cell (visible as a spike) and not vanish from the totals.

`gap_cells()` is where the "tolerance in degrees, not cells" requirement of §3.1b
is implemented, so that changing `--bin-size` does not silently change how much
interpolation `--max-gap` buys.

#### `Thresholds`

```python
@dataclass
class Thresholds:
    """The tunable seed-selection rule (see also :class:`Region`)."""
    min_count: int = 1
    min_fraction: float = 0.01
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `__post_init__()` | `None` | Rejects negative values; `min_fraction` outside `[0, 1]` |
| `to_dict()` | `dict[str, T.Any]` | |
| `from_dict(data)` | `Thresholds` | Classmethod |

#### `Region`

The gap-filling configuration of §3.1b–§3.1c, kept separate from `Thresholds` so
that "what was observed" and "how much did we interpolate" are distinct, tunable,
and separately serialised concepts.

```python
RegionType = T.Literal["none", "close", "hull"]

_REGION_CHOICES: tuple[RegionType, ...] = ("none", "close", "hull")


@dataclass
class Region:
    """How the observed seed cells are grown into a contiguous covered area."""
    region: RegionType = "close"
    max_gap: float = 10.0        # degrees
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `__post_init__()` | `None` | Rejects a `region` not in `_REGION_CHOICES`; rejects `max_gap < 0` |
| `to_dict(spec)` | `dict[str, T.Any]` | `{"region", "max_gap_degrees"}` — renamed to the on-disk spelling |
| `from_dict(data)` | `Region` | Classmethod; falls back to the `RegionType` default if the key is absent, for forward compatibility with `region: null` |

#### `Heatmap`

```python
class Heatmap:
    def __init__(self,
                 spec: GridSpec,
                 thresholds: Thresholds,
                 region: Region | None = None) -> None: ...
```

State: a private `(pitch_bins, yaw_bins)` `int32` counts array; `total_faces`.

| Method | Returns | Behaviour |
| --- | --- | --- |
| `add(yaw, pitch)` | `None` | Vectorised accumulate. Flattens inputs, calls `spec.indices`, runs one `np.bincount` over `row * yaw_bins + col` with `minlength=cell_count`, adds into the counts array. Increments `total_faces`. Accepts scalars or `(N,)` arrays. Raises `ValueError` on length mismatch or empty input |
| `counts()` | `NDArray[int32]` `(pitch_bins, yaw_bins)` | Copy of the raw counts |
| `fractions()` | `NDArray[float64]` | `counts / max(total_faces, 1)` — safe on an empty heatmap |
| `observed()` | `NDArray[bool]` | `counts() > 0` — derived, never stored |
| `seeds()` | `NDArray[bool]` | `_threshold(counts())` — the raw threshold mask before any growth |
| `covered()` | `NDArray[bool]` | `_grow(seeds())` — the filter decision region (§3.1b) |
| `lookup_table()` | `NDArray[bool]` | Alias of `covered()`; the name downstream consumers are expected to use |
| `contains(yaw, pitch)` | `NDArray[bool]` | `lookup_table()[spec.indices(yaw, pitch)]` — **the downstream filter API**, and the reference implementation of the §3.2 consumer recipe |
| `hull_polygon()` | `list[tuple[float, float]]` | The hull vertices in `(yaw, pitch)` degrees, or `[]` when `region != "hull"`. Computed from `observed()` cell centres |
| `total_faces` *(property)* | `int` | Faces added |
| `observed_cells` *(property)* | `int` | `int(observed().sum())` |
| `covered_cells` *(property)* | `int` | `int(covered().sum())` |
| `gap_fill_cells` *(property)* | `int` | `covered_cells - observed_cells`. Negative is impossible by construction |
| `total_cells` *(property)* | `int` | `pitch_bins * yaw_bins` |
| `coverage_fraction` *(property)* | `float` | `covered_cells / total_cells` |

Private morphology, all directly unit-tested:

| Method | Returns | Behaviour |
| --- | --- | --- |
| `_threshold(counts)` | `NDArray[bool]` | `counts >= min_count` AND `counts >= min_fraction * total_faces` |
| `_shift_or(mask, axis, radius)` | `NDArray[bool]` | One dilate step along `axis` for `radius` cells. `np.roll` masked at the array edge so it **cannot wrap** |
| `_shift_and(mask, axis, radius)` | `NDArray[bool]` | The erode mirror of `_shift_or` |
| `_close(mask, radius)` | `NDArray[bool]` | `_shift_and(_shift_or(mask, ...), ...)`. `radius == 0` is the identity. Empty and full masks round-trip unchanged |
| `_hull(mask)` | `NDArray[bool]` | Andrew's monotone chain over the `True` cell centres in `(yaw, pitch)` order; rasterises the resulting polygon back onto the lattice. `True` cells < 3 → returns `mask` unchanged and logs at `debug` |
| `_grow(seeds)` | `NDArray[bool]` | Dispatches on `region.region`: `none` → `seeds`; `close` → `_close(seeds, spec.gap_cells(max_gap))`; `hull` → `_hull(seeds)` |

All `covered`-derived values are computed lazily from the counts, so thresholds
and the gap tolerance can be re-tuned — interactively, without re-reading the
alignments file and without re-sampling poses.

The `--region hull` path stores vertices in degrees so a consumer can use them
directly; `hull_polygon()` exists for exactly that and for `HeatmapTuner` to draw
the outline.

### 5.3 `tools/poses/sampler.py`

```python
@dataclass
class PoseData:
    """Vectorised pose results for every usable face in an alignments file."""
    yaw: npt.NDArray[np.float32]
    pitch: npt.NDArray[np.float32]
    roll: npt.NDArray[np.float32]
    frames: list[str]        # frame_fullname per sample, aligned to the arrays
    faces_total: int         # faces present in the .fsa
    faces_skipped: int       # faces skipped for lacking 68/98 landmarks


class PoseSampler:
    def __init__(self, alignments_file: str) -> None: ...
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `__init__(alignments_file)` | — | Splits the path and instantiates `Alignments(folder, filename=stem)`. Raises `FaceswapError` if the `.fsa` does not exist or `frames_count == 0` |
| `alignments` *(property)* | `Alignments` | |
| `sample()` | `PoseData` | Wraps `sample_iter()` in a `tqdm` bar (description `"Calculating poses"`), then stacks into the dataclass. Logs the skipped-face count once at `warning` if non-zero |
| `sample_iter()` | `Iterator[tuple[str, int, float, float, float]]` | Yields `(frame_fullname, face_index, yaw, pitch, roll)` from `alignments.yield_faces()` |
| `_face_pose(alignment)` | `tuple[float, float, float] \| None` | `None` ⇒ skip. Builds `AlignedFace(alignment.landmarks_xy)`, returns `None` if `aligned_face.landmark_type not in (LandmarkType.LM_2D_68, LandmarkType.LM_2D_98)`, else `(pose.yaw, pose.pitch, pose.roll)` |
| `_get_landmark_type(alignment)` | `LandmarkType` | `LandmarkType.from_shape(alignment.landmarks_xy.shape)`; returns `LM_2D_4` sentinel for unrecognised shapes so `_face_pose` skips rather than raises |

Implementation requirements:

- **`_face_pose` must not construct an `image`** — only `AlignedFace(landmarks)` is
  passed, so no frame decode occurs. This is what makes the tool cheap.
- `yield_faces()` yields in **non-deterministic order**. The tool must not depend on
  ordering; if `frames` provenance is recorded, it is for diagnostics only. The
  counts array is order-independent by construction.
- Any exception raised by `cv2.solvePnP` on a degenerate landmark set (collinear
  points, `NaN`s) must be caught per-face, counted as skipped, and logged once at
  `warning` — one bad face must not abort a 500k-face scan. (Note `AlignedFace.pose`
  already `np.nan_to_num`s its landmarks, so this is a defensive path.)

### 5.4 `tools/poses/store.py`

```python
_STORE_VERSION = 1


class HeatmapStore:
    def __init__(self, file_path: str) -> None: ...
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `default_filename(alignments_file)` *(classmethod)* | `str` | `<dir>/<stem>_pose.json`, where stem is the `.fsa` path minus extension. `.../target_alignments.fsa` → `.../target_alignments_pose.json` |
| `file` *(property)* | `str` | |
| `exists` *(property)* | `bool` | |
| `build(heatmap, pose_data, source)` | `dict[str, T.Any]` | Assembles the full §3.2 document, including the `thresholds`, `coverage` and `stats` blocks. `source` is a dict of `.fsa` provenance (path, version, frame/face counts) |
| `load()` | `dict[str, T.Any]` | Raises `FaceswapError` on missing file, invalid JSON, `version != _STORE_VERSION`, or missing `grid`/`covered` keys |
| `save(data)` | `None` | Serialises via `lib.serializer.get_serializer("json")`; **atomic**: write to `<file>.tmp` then `os.replace`. Logs the final path at `info` |

`build()` responsibilities, in order:

1. `version`, `source` (merged with `PoseData` counts and an ISO-8601 `generated`).
2. `grid` from `spec.to_dict()`; `thresholds` from `Thresholds.to_dict()`;
   `coverage` from `Region.to_dict(spec)` plus `observed_cells`.
3. `coverage["polygon"]` = `heatmap.hull_polygon()` **only** when
   `region == "hull"`; omitted otherwise, so the key's presence unambiguously
   signals that a hull was used.
4. `stats` — see below.
5. `counts` and `covered`, converted to plain nested `int` lists. This conversion
   is not cosmetic: `json.dumps` raises `TypeError` on `numpy` scalars, so a
   missing `.tolist()` breaks saving at the very last step.

`build()` stats:

```python
{"min": float, "max": float, "mean": float, "std": float}
```

computed per axis over the *raw sampled poses* (not the binned ones) for `yaw`,
`pitch` and `roll`, with `std=0.0` for a single sample. Alongside those, the
coverage roll-up that §3.2 calls for:

```python
{
  "total_cells": heatmap.total_cells,
  "covered_cells": heatmap.covered_cells,
  "observed_cells": heatmap.observed_cells,
  "coverage_fraction": heatmap.coverage_fraction,
  "observed_fraction": heatmap.observed_cells / heatmap.total_cells,
  "gap_fill_cells": heatmap.gap_fill_cells,
  "reliable_yaw_range": (-70.0, 70.0),
  "reliable_pitch_range": (-60.0, 65.0)
}
```

`reliable_*_range` are the module-level constants of §3.1, surfaced as data.

`load()` must round-trip a `region: "none"` or absent `coverage` block: it
reconstructs `Thresholds` and `Region` via their `from_dict` classmethods, so a
file written by an older revision still loads.

Atomic write matters because the GUI's Run button can be pressed twice; a partial
JSON file that a future filter tries to read would be worse than no file at all.

### 5.5 `tools/poses/plot.py` — the only matplotlib module

```python
def _pyplot() -> T.Any:
    """Import and return matplotlib.pyplot, selecting a backend first."""
```

| Function | Returns | Behaviour |
| --- | --- | --- |
| `_pyplot()` | `matplotlib.pyplot` | The single backend-selection point. Chooses `"Agg"` when saving with no `DISPLAY` (and on any non-GUI backend), otherwise `"TkAgg"`. **Never** called at module import time |
| `_default_colormap()` | `str` | First entry of `matplotlib.pyplot.colormaps()` |

```python
class HeatmapPlot:
    def __init__(self, heatmap: Heatmap, source: str = "", colormap: str = "magma") -> None: ...
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `build()` | `matplotlib.figure.Figure` | `fig, ax = _pyplot().subplots(figsize=(10, 10))`. Three layers, back to front: (1) `ax.contourf(seeds, levels=[0.5, 1.5], colors=["0.82"], alpha=0.9)` for the raw observed/seed mask; (2) `ax.contourf(covered, levels=[0.5, 1.5], colors=[colormap(0.35)], alpha=0.55)` for the **grown region**; (3) `ax.contourf(fractions, levels=12, cmap=colormap, alpha=0.6)` for continuous density. `hull_polygon()` is overlaid as a dashed `ax.plot(...)` outline when `region == "hull"`. **Axes are set manually, never via `imshow`:** `ax.set_xlim(-0.5, yaw_bins - 0.5)`, `ax.set_ylim(pitch_bins - 0.5, -0.5)` (inverted so +pitch is up), tick labels replaced by the bin centres in degrees via `ax.set_xticks(range(yaw_bins))` / `ax.set_xticklabels(...)`. Labels: `x = "Yaw (degrees)"`, `y = "Pitch (degrees)"`. Title line 1 `f"Pose heatmap: {source}"`; line 2 reports observed vs covered cells and the gap-fill count, so the plot itself discloses how much was interpolated. `ax.grid(...)`, `fig.colorbar(...)`, `fig.tight_layout()`. Raises `FaceswapError` on an unknown colormap name |
| `save(path, dpi=150)` | `str` | Forces the `Agg` backend, builds, `fig.savefig(path, dpi=dpi, bbox_inches="tight")`, `plt.close(fig)`, returns the path. Parent directory is created if missing |
| `show()` | `None` | Forces `TkAgg`, builds, `plt.show()` |

Three colour layers rather than one, because the plot has to answer a question the
JSON alone makes easy to misread. A viewer seeing a solid covered block cannot
otherwise tell whether the video genuinely visited those orientations or whether
closing filled the gaps between sparse samples. Rendering the **seed mask
underneath**, the **grown region** in mid-tone and the **density** on top means the
interpolated margin is visible as a lighter border around the observed core — the
figure tells the truth about its own confidence. The title's second line repeats
it numerically.

Contours (rather than `imshow`) are used so that the mask boundaries land exactly
on cell edges, which keeps the figure consistent with the tick labels and with the
`indices()` convention that the JSON consumer relies on.

```python
class HeatmapTuner:
    """Interactive threshold and gap-tuning on top of a built heatmap."""
    def __init__(self, heatmap: Heatmap, source: str = "", colormap: str = "magma") -> None: ...
```

| Method | Returns | Behaviour |
| --- | --- | --- |
| `show()` | `None` | Requires `TkAgg`; raises `FaceswapError` if unavailable. Four controls: `min_count` (0–100, step 1), `min_fraction` (0–0.1, step 0.001), `max_gap` (0–60°, step 1) and `region` (a `RadioButtons` widget cycling `none`/`close`/`hull`). The `on_changed` callback mutates `heatmap.thresholds` / `heatmap.region` and redraws all three layers. Writes the tuned document with `HeatmapStore` on window close |

Tuning `max_gap` and `region` live is the fastest way to answer the brief's open
question — *how much interpolation is right for this video* — which is precisely
the judgement call that no fixed default can make for an arbitrary target.

> Keeping `HeatmapTuner` in its own class means the tests can exercise `show()`
> with `matplotlib.use("Agg")` forced, verifying the error path and that the
> sliders were constructed, without needing a display.

### 5.6 `tools/poses/poses.py` — entry class

```python
class Poses():
    """Builds a yaw/pitch pose heatmap from an alignments file.

    Parameters
    ----------
    arguments
        The arguments to be passed to the process as generated from Faceswap's
        command line arguments
    """

    def __init__(self, arguments: Namespace) -> None:
        self._args = handle_deprecated_cli_opts(arguments)
        self._spec = GridSpec(bin_size=self._args.bin_size,
                              yaw_range=self._args.yaw_range,
                              pitch_range=self._args.pitch_range)
        self._thresholds = Thresholds(min_count=self._args.min_count,
                                      min_fraction=self._args.min_fraction)
        self._region = Region(region=self._args.region, max_gap=self._args.max_gap)
        logger.debug("Initialized: %s", self.__class__.__name__)

    def process(self) -> None:
        """Entry point for triggering the Poses process.

        Should only be called from :class:`lib.cli.launcher.ScriptExecutor`.
        """
```

`process()` orchestration, in order:

1. `logger.info("Calculating poses from: %s", alignments_file)`
2. `data = PoseSampler(alignments_file).sample()`
3. `if not data.faces_used: raise FaceswapError("No usable faces found...")`
4. `heatmap = Heatmap(self._spec, self._thresholds, self._region)`;
   `heatmap.add(data.yaw, data.pitch)`
5. `store = HeatmapStore(output_path)`; `store.save(store.build(heatmap, data, source))`
6. `logger.info` coverage summary line, **stating both observed and covered cells**
   so a large `gap_fill_cells` is never silently swallowed
7. If `plot_file`: `HeatmapPlot(heatmap, source, colormap).save(plot_file, plot_dpi)`
8. Elif `show`: `HeatmapTuner(heatmap, source, colormap).show()`
9. `logger.debug("Completed %s", self.__class__.__name__)`

The no-usable-faces guard runs **before** the heatmap is built: `Heatmap.add()` raises on an
empty array, so checking afterwards would surface a `ValueError` and a crash report instead of
the intended `FaceswapError`.

There is deliberately **no** skipped-face warning in this class. `PoseSampler.sample()` already
logs the skipped count and the number of remaining faces at `warning`, so a second line here
only repeats it.

The `elif` at step 8 is deliberate: if a figure was written to disk there is nothing
to tune, and the GUI subprocess has no useful interactive lifetime.

Module-private helpers, matching the repo's existing pattern of small tested units:

| Method | Returns | Behaviour |
| --- | --- | --- |
| `_get_alignments_file()` | `str` | Resolves the `.fsa` (see below) |
| `_get_output_file()` | `str` | `args.output` if set, else `HeatmapStore.default_filename(alignments_file)`. Expands `~`, returns an absolute path |
| `_get_source_info(alignments)` | `dict[str, T.Any]` | `{alignments, alignments_version, frames, faces}` |

**Default `.fsa` resolution** (mirrors `tools/alignments/alignments.py::_find_alignments`,
which is private to that tool and must not be reused):

1. explicit `--alignments-file` wins;
2. else `<dir>/alignments.fsa`;
3. else `<video_stem>_alignments.fsa` next to the video.

Because `--alignments-file` is `required=True`, only steps 2–3 are reachable from the
GUI, and they exist so the common single-video case needs one field filled in. On
failure: `logger.error(...)` then `sys.exit(1)` — the established repo convention.

Ends with `__all__ = get_module_objects(__name__)`.

---

## 6. Command-line arguments

`PosesArgs.get_argument_list()` — the complete set. Every entry is reachable from
both argparse and the auto-generated GUI tab.

### 6.1 `data` group

| Opts | dest | Action | Type | Default | Req. | Meaning |
| --- | --- | --- | --- | --- | --- | --- |
| `-a`, `--alignments-file` | `alignments_file` | `FileFullPaths`, `filetypes="alignments"` | `str` | — | **yes** | Path to the `.fsa`. Falls back to `alignments.fsa` / `<video>_alignments.fsa` |
| `-o`, `--output` | `output` | `SaveFileFullPaths`, `filetypes="json"` | `str` | `None` | no | Destination JSON. Defaults to `<alignments_stem>_pose.json` alongside the `.fsa` |

### 6.2 `grid` group

| Opts | dest | Action | min_max / rounding | Default | Meaning |
| --- | --- | --- | --- | --- | --- |
| `-b`, `--bin-size` | `bin_size` | `Slider`, `float` | `(1.0, 30.0)` / `1` | `5.0` | Bin width in degrees, both axes |
| `-y`, `--yaw-range` | `yaw_range` | `Slider`, `float` | `(5.0, 90.0)` / `1` | `90.0` | Symmetric half-extent of the yaw axis |
| `-p`, `--pitch-range` | `pitch_range` | `Slider`, `float` | `(5.0, 90.0)` / `1` | `90.0` | Symmetric half-extent of the pitch axis. Defaults equal to yaw, per §3.1 |

### 6.3 `coverage` group

Seed selection — which cells the video was *observed* to visit:

| Opts | dest | Action | min_max / rounding | Default | Meaning |
| --- | --- | --- | --- | --- | --- |
| `-n`, `--min-count` | `min_count` | `Slider`, `int` | `(0, 1000)` / `1` | `1` | Absolute floor: faces required in a cell |
| `-f`, `--min-fraction` | `min_fraction` | `Slider`, `float` | `(0.0, 1.0)` / `3` | `0.01` | Relative floor: fraction of all faces required in a cell |

Region growth — which intermediate poses count as covered (§3.1b):

| Opts | dest | Action | min_max / rounding | Default | Meaning |
| --- | --- | --- | --- | --- | --- |
| `-r`, `--region` | `region` | `Radio`, `choices=("none", "close", "hull")` | — | `"close"` | Gap-filling strategy: `none` = observed only; `close` = bridge gaps up to `--max-gap`; `hull` = convex hull of observed cells |
| `-g`, `--max-gap` | `max_gap` | `Slider`, `float` | `(0.0, 60.0)` / `1` | `10.0` | Largest empty span, in **degrees**, that `--region close` will bridge. `0` = no growth. Ignored unless `--region close` |

### 6.4 `output` group

| Opts | dest | Action | min_max / rounding | Default | Meaning |
| --- | --- | --- | --- | --- | --- |
| `-P`, `--plot` | `plot_file` | `SaveFileFullPaths`, `filetypes="image"` | — | `None` | Write a PNG of the heatmap. Mutually exclusive with `--show` |
| `--plot-dpi` | `plot_dpi` | `Slider`, `int` | `(50, 300)` / `10` | `150` | DPI for `--plot` |
| `-c`, `--colormap` | `colormap` | `Radio`, `choices=_COLORMAPS` | — | `"magma"` | A curated subset of the matplotlib colour maps (see below) |
| `--show` | `show` | `store_true` | — | `False` | Open an interactive window with live threshold / gap sliders |

> **Opt collision to avoid:** `-p` is taken by `--pitch-range` in the `grid` group,
> and `-r` is a natural shorthand for `--region` but is *not* used by any other
> option here. The plot file therefore uses **`-P`, `--plot`** rather than `-p`;
> argparse would otherwise raise at parser-build time. This is called out because
> that failure mode (`argparse.ArgumentError` raised while `tools.py` builds every
> subparser in one pass) would break **every** tool, not just this one.

**Colormap choices are deliberately curated.** matplotlib registers 166 colormaps, but the
gui renders a `Radio` as one packed button per choice, so offering the full registry would make
the tab unusable. `cli._COLORMAPS` holds 11 names — the perceptually uniform sequential maps
(`magma`, `viridis`, `plasma`, `inferno`, `cividis`), representative sequential maps (`Greys`,
`YlOrRd`, `PuBuGn`) and diverging maps (`RdBu`, `coolwarm`, `BrBG`). The list is a module
constant rather than a live `matplotlib.colormaps()` call so that argparse never pays the
matplotlib import cost, and it is verified against the live registry in the tests.

### 6.5 Resulting help

```
python tools.py poses --help

usage: tools.py poses [-h] [-X [EXCLUDE_GPUS ...]] [-C CONFIG_FILE] [-L LOGLEVEL]
                      [-F LOGFILE] -a ALIGNMENTS_FILE [-o OUTPUT] [-b BIN_SIZE]
                      [-y YAW_RANGE] [-p PITCH_RANGE] [-n MIN_COUNT] [-f MIN_FRACTION]
                      [-r {none,close,hull}] [-g MAX_GAP] [-P PLOT_FILE]
                      [--plot-dpi PLOT_DPI] [-c COLORMAP] [--show]
```

Global options `-X/--exclude-gpus`, `-C/--configfile`, `-L/--loglevel`, `-F/--logfile`
and the hidden `-G/--gui` are inherited from `FaceSwapArgs._get_global_arguments()` and
must **not** be redefined.

### 6.6 GUI tab

Dropping `cli.py` into place produces, with no edits elsewhere:

```
Tools → Poses
  ┌ data ─────────────────────┐  ┌ grid ─────────────────┐  ┌ coverage ───────────────────────┐
  │ Alignments File [....fsa] │  │ Bin Size      5.0     │  │ Min Count        1              │
  │ Output         [....json] │  │ Yaw Range    90.0     │  │ Min Fraction   0.010            │
  └───────────────────────────┘  │ Pitch Range  90.0     │  │ Region     (o) none (•) close   │
  ┌ output ────────────────────┐  └───────────────────────┘  │               ( ) hull         │
  │ Plot  [....png]  DPI  150   │                             │ Max Gap          10.0           │
  │ Colormap (o) magma          │                             └─────────────────────────────────┘
  │ ☐ Show                      │        [ Generate ]  [  Poses  ]
  └───────────────────────────┘
```

`Colormap` renders as one radio button per entry in `_COLORMAPS` (11 buttons for the curated
list), so that block is as tall as the choice list rather than a single row.

Note that `Region` becomes a GUI **radio group** for free (`choices` + `Radio`
action), while `Max Gap` is a float `Slider` — so the two knobs that answer the
brief's "how much interpolation?" question are both directly adjustable from the
GUI without any hand-written widget.

`Run` spawns `python -u tools.py poses -a <fsa> -o <json> -b 5.0 -r close -g 10 … -G`;
`Generate` prints the same command line to the console instead of running it.

---

## 7. Tests

Location `tests/tools/poses/`, with `__init__.py` (as `tests/tools/preview/` has;
`tests/tools/alignments/` is missing one — do not copy that omission).

**Invocation:**

```bash
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU \
  py.test -v tests/tools/poses/
```

**Conventions** (from `tests/tools/alignments/media_test.py`, `tests/tools/preview/viewer_test.py`):

- Filename `<module>_test.py`; one `Test<ClassName>` class per SUT class
- `pytest-mock`'s `mocker` fixture; `MagicMock(spec=...)` for collaborators
- Module-level `_PARAMS` / `_IDS` tuples with explicit `ids=`
- `log_setup("DEBUG", f"{__name__}.log", "PyTest, False")` at import, before the SUT
  import, with `# noqa:E402` on the SUT import
- Full type annotations on fixtures and test args
- `# pylint:disable=protected-access,invalid-name` at the top of the file
- No `conftest.py` exists in this repo — fixtures live in the test module

**Environment note:** `matplotlib` is only imported by `plot.py`, and the `plot`
tests set `matplotlib.use("Agg")` before importing, so no test needs a display. If
the environment lacks matplotlib entirely, skip the plot tests rather than fail:

```python
matplotlib = pytest.importorskip("matplotlib")
```

### 7.1 `grid_test.py`

`class TestGridSpec`

| Test | Asserts |
| --- | --- |
| `test_init` | Defaults are `bin_size=5.0`, `yaw_range=90.0`, `pitch_range=90.0`; derived `yaw_bins == 36`, `pitch_bins == 36`. Asserts the symmetry mandated by §3.1 |
| `test_init_invalid` *(parametrised: `bin_size=0`, `bin_size=-1`, `yaw_range=0`, `pitch_range=-5`)* | `ValueError` raised by `__post_init__` |
| `test_shape` | `(36, 36)` — pitch-major, matching `counts()` orientation |
| `test_bin_edges` | Lengths `yaw_bins + 1` / `pitch_bins + 1`; first/last values `-90.0`/`+90.0` on **both** axes |
| `test_bin_centers` | Length `yaw_bins`/`pitch_bins`; symmetric about 0; `centers == (edges[:-1] + edges[1:]) / 2` |
| `test_indices_centre` | `indices(0.0, 0.0)` → the middle cell on both axes (`row == pitch_bins // 2`, `col == yaw_bins // 2`) |
| `test_indices_extremes` | `indices(-90.0, -90.0)` → `(0, 0)`; `indices(90.0, 90.0)` → `(36, 36)` |
| `test_indices_clipped` *(parametrised: yaw `(-120.0, 0.0)`, `(120.0, 0.0)`; pitch `(-90.0, 0.0)`, `(0.0, 90.0)`)* | Out-of-range values clamp to the boundary cell rather than raising or being dropped — the clip-not-drop parity with `SortPitch.binning` |
| `test_indices_vectorised` | `(N,)` arrays return `(N,)` int arrays; a hand-computed 3-sample case matches exactly |
| `test_indices_matches_sort_binning` | The parity test: for a sample of `(yaw, pitch)` values, `indices()` picks the same bin that `np.digitize` against `np.linspace(90, -90, n+1)` would pick, as used by `SortPitch.binning` |
| `test_gap_cells` *(parametrised: `(5.0, 5.0) → 1`, `(10.0, 5.0) → 2`, `(2.5, 5.0) → 0`, `(0.0, 5.0) → 0`, `(12.0, 5.0) → 2`)* | Degrees→cells conversion, including the sub-bin case rounding to `0` |
| `test_gap_cells_negative_clamped` | `gap_cells(-5.0)` is `0`, never negative |
| `test_to_from_dict_round_trip` | `GridSpec.from_dict(spec.to_dict()) == spec` |
| `test_from_dict_missing_keys` | `FaceswapError` when `bin_size` is absent |
| `test_from_dict_ignores_derived` | A dict carrying a stale `yaw_bins` is recomputed, not trusted |

`class TestThresholds`

| Test | Asserts |
| --- | --- |
| `test_init` | Defaults `min_count=1`, `min_fraction=0.01`. Asserts there is **no** `dilate` field — the growth knob moved to `Region` (§3.1b) |
| `test_init_invalid` *(parametrised)* | `ValueError` for `min_count=-1`, `min_fraction=-0.1`, `min_fraction=1.1` |
| `test_to_from_dict_round_trip` | `Thresholds.from_dict(t.to_dict()) == t` |

`class TestRegion`

| Test | Asserts |
| --- | --- |
| `test_init` | Defaults `region="close"`, `max_gap=10.0` |
| `test_init_invalid_region` *(parametrised: `"growing"`, `"CLOSE"`, `""`)* | `ValueError` naming the valid choices |
| `test_init_invalid_max_gap` *(parametrised: `-1.0`, `-0.5`)* | `ValueError` |
| `test_to_dict_renames_max_gap` | Key is `max_gap_degrees` on disk, not `max_gap` |
| `test_from_dict_round_trip` | `Region.from_dict(r.to_dict()) == r` |
| `test_from_dict_missing_region_falls_back` | Absent/`null` `region` yields the `close` default rather than raising — forward compatibility |

### 7.2 `heatmap_test.py`

`class TestHeatmap`

Fixtures: a `Heatmap` over `bin_size=10.0, yaw_range=40.0, pitch_range=30.0`
(→ `8 × 6 = 48` cells) with `Thresholds(min_count=1, min_fraction=0.0)` and
`Region(region="none")`, so that by default **no growth occurs** and each test opts
into a region explicitly. `test_init_defaults_to_close` overrides this with a
default-constructed `Heatmap`.

| Test | Asserts |
| --- | --- |
| `test_init` | `total_faces == 0`, `covered_cells == 0`, `observed_cells == 0`, `gap_fill_cells == 0`, `total_cells == 48`, `coverage_fraction == 0.0` |
| `test_init_defaults_to_close` | Omitting the `region` argument yields `Region(region="close")`, so the default `Heatmap(spec, thresholds)` does interpolate |
| `test_add_counts` | A known `(yaw, pitch)` set lands in exactly the cells computed by hand; `counts().sum() == total_faces` |
| `test_add_vectorised` | One `add()` call with `(N,)` arrays equals `N` scalar calls |
| `test_add_clipped_contributes_to_boundary` | An out-of-range pose increments the boundary cell and still increments `total_faces` |
| `test_add_empty` | `ValueError` |
| `test_add_length_mismatch` | `ValueError` when `len(yaw) != len(pitch)` |
| `test_fractions` | Sums to 1.0 (for a non-empty heatmap); equals `counts / total_faces` |
| `test_fractions_empty` | All zeros, no `ZeroDivisionError` |
| `test_observed` | `observed()` equals `counts() > 0` |
| `test_threshold_min_count` *(parametrised)* | With `min_count=3`, cells with counts 2 / 3 / 4 → `False` / `True` / `True` |
| `test_threshold_min_fraction` *(parametrised)* | With `total_faces=100`, `min_fraction=0.05`, counts 4 / 5 / 6 → `False` / `True` / `True` |
| `test_threshold_both_required` | A cell passing one threshold but not the other is **not** a seed |
| `test_region_none_is_identity` | `region="none"` → `covered()` is `array_equal` to `seeds()` |
| `test__close_identity` | `_close(mask, radius=0)` returns the mask unchanged |
| `test__close_fills_interior_gap` | **The core requirement.** Two `True` cells either side of a one-cell hole become one connected region; the hole is covered |
| `test__close_fills_larger_interior_gap` | A three-cell hole is bridged at `radius=2` but not at `radius=1` |
| `test__close_does_not_inflate_outline` | **The reason closing replaces dilation.** A lone interior `True` cell is unchanged by `_close`, whereas a bare dilation would grow it into a 3×3 block |
| `test__close_preserves_concavity` | An L-shaped mask stays L-shaped — the property `region="hull"` deliberately sacrifices (§3.1c) |
| `test__close_no_edge_wrap` | A `True` cell on the boundary does **not** wrap to the opposite edge |
| `test__close_empty_and_full_idempotent` | `_close` of an all-`False` mask is all-`False`; of an all-`True` mask is all-`True` |
| `test__close_degenerate_grid` | On a 1-row lattice, `_close` returns the mask unchanged (no room to grow) |
| `test__close_is_idempotent` | `_close(_close(m, r), r)` equals `_close(m, r)` |
| `test__hull_fills_between_clusters` | Two clusters far apart produce one connected region spanning the space between them |
| `test__hull_contains_all_observed` | `hull(observed())` is a superset of `observed()` |
| `test__hull_degenerate_fewer_than_3_cells` | Returns the mask unchanged and logs at `debug` |
| `test__hull_collinear_points` | Collinear observed cells do not crash the monotone chain |
| `test__hull_polygon_vertices` | `hull_polygon()` returns ≥3 `(yaw, pitch)` degree pairs, is counter-clockwise, and is empty when `region != "hull"` |
| `test_covered_monotonic_in_max_gap` | `covered(max_gap=20) ⊇ covered(max_gap=10) ⊇ covered(max_gap=0)` |
| `test_gap_fill_cells_non_negative` | `gap_fill_cells >= 0` across a parametrised sweep of seeds and regions |
| `test_gap_fill_cells_accounting` | `gap_fill_cells == covered_cells - observed_cells` exactly |
| `test_covered_recomputes_on_threshold_change` | Mutating `heatmap.thresholds.min_count` changes `covered()` on the next call without re-`add()`ing |
| `test_covered_recomputes_on_region_change` | Mutating `heatmap.region` from `none` to `close` grows the mask with no re-sampling |
| `test_lookup_table_aliases_covered` | `np.array_equal(lookup_table(), covered())` |
| `test_contains` *(parametrised: covered centre, uncovered corner, out-of-range extreme)* | Booleans match direct `lookup_table()[row, col]` indexing |
| `test_contains_vectorised` | `(N,)` in, `(N,)` bool out |
| `test_contains_covers_intermediary_poses` | **The end-to-end version of the user's requirement.** Poses placed in the gap *between* two observed clusters return `True` under `region="close"` and `False` under `region="none"` |
| `test_contains_matches_hand_recipe` | The §3.2 consumer snippet, inlined verbatim, agrees with `contains()` |
| `test_properties_consistent` | `covered_cells == int(covered().sum())`; `coverage_fraction` matches; `total_cells == spec.pitch_bins * spec.yaw_bins` |
| `test_all_covered` | A dense uniform distribution with `min_count=0` covers every cell and `coverage_fraction == 1.0` |
| `test_deterministic` | Two heatmaps built from identical input are `np.array_equal` |

### 7.3 `sampler_test.py`

`class TestPoseSampler` — `Alignments` is mocked throughout; `sample_iter` is exercised
end-to-end with a real `LandmarkType`-shaped landmark array where practical.

| Test | Asserts |
| --- | --- |
| `test_init` | `Alignments` called once with `(folder, filename=stem)` |
| `test_init_missing_file` | `FaceswapError` for a non-existent path |
| `test_init_empty_alignments` | `FaceswapError` when `frames_count == 0` |
| `test_alignments_property` | Returns the stored `Alignments` instance |
| `test_sample_iter` | `yield_faces()` results `(frame_name, faces, count, fullname)` map to the correct yielded tuples with correct `(yaw, pitch, roll)` ordering |
| `test_sample_iter_multiple_faces_per_frame` | A 3-face frame yields 3 tuples sharing the same `frame_fullname` and distinct `face_index` |
| `test_sample_iter_empty_alignments` | Yields nothing for a frame with zero faces |
| `test_excludes_non_68_landmarks` | A face with a `(4, 2)` `landmarks_xy` is skipped: it appears in neither the output nor `faces_skipped`'s absence — i.e. `faces_skipped == 1` and no `(0.0, 0.0, 0.0)` sample appears |
| `test_excludes_51_point_landmarks` | A `(51, 2)` face is skipped (only 68/98 are solvable) |
| `test_accepts_98_point_landmarks` | A `(98, 2)` face is **kept** |
| `test_unknown_landmark_shape_skipped_not_raised` | A malformed `(7, 3)` array is skipped rather than raising |
| `test_face_pose_returns_none_for_4_point` | `_face_pose()` returns `None` |
| `test_face_pose_values_match_alignedface` | With real `(68, 2)` landmarks, the tuple equals `AlignedFace(lms).pose.{yaw,pitch,roll}` — the **parity** test guarding §2.3 |
| `test_sample` | `PoseData` arrays have length `faces_used`; `faces_total == faces_used + faces_skipped`; dtypes are `float32`; `frames` is parallel to the arrays |
| `test_sample_counts_faces` | `faces_total` equals the summed face counts across `yield_faces()` |
| `test_sample_handles_solve_failure` | `mocker.patch` makes `AlignedFace.pose` raise `cv2.error`; that face is counted as skipped and sampling continues |
| `test_sample_warns_once_on_skips` | `caplog` contains exactly one warning naming the skip mechanism |

### 7.4 `store_test.py`

| Test | Asserts |
| --- | --- |
| `test_init` / `test_file` / `test_exists` | Path handling; `exists` is `False` before write, `True` after |
| `test_default_filename` *(parametrised)* | `.../target_alignments.fsa` → `.../target_alignments_pose.json`; `.../my.vid.mp4_alignments.fsa` → `.../my.vid.mp4_alignments_pose.json`; a bare filename yields a bare filename |
| `test_build_schema` | Exact top-level keys `{"version", "source", "grid", "thresholds", "coverage", "stats", "counts", "covered"}`; `version == 1` |
| `test_build_source` | `source` contains `alignments`, `alignments_version`, `frames`, `faces`, `faces_used`, `faces_skipped`, `generated` (ISO-8601) |
| `test_build_grid` | Carries both tunable and derived bin counts/ranges and round-trips through `GridSpec.from_dict` |
| `test_build_grid_symmetric_by_default` | Default `build()` emits `yaw_range == pitch_range == 90.0` (§3.1) |
| `test_build_thresholds` | Matches `Thresholds.to_dict()`; contains **no** `dilate` key |
| `test_build_coverage_block` | `region`, `max_gap_degrees` and `observed_cells` present and matching the `Region` |
| `test_build_coverage_polygon_absent_unless_hull` *(parametrised: `none`, `close`)* | No `polygon` key |
| `test_build_coverage_polygon_present_for_hull` | `polygon` present, ≥3 `(yaw, pitch)` pairs, round-trips as JSON floats |
| `test_build_counts_shape` | `len(counts) == pitch_bins` and `len(counts[0]) == yaw_bins` |
| `test_build_counts_are_json_types` | Every entry is a plain `int` (not `numpy.int32`) — enforced via `json.dumps` succeeding |
| `test_build_covered_shape` | Same shape as `counts`; values are exactly `0` or `1` |
| `test_build_covered_is_region_not_seeds` | With `region="close"` and a known gap, `covered` has strictly more `1`s than `counts > 0` — the stored artefact is the grown region of §3.1b |
| `test_build_stats_axes` | `stats` has `yaw`/`pitch`/`roll` sub-dicts, each with `min`/`max`/`mean`/`std` |
| `test_build_stats_values` | Hand-computed `min`/`max`/`mean` for a known yaw array; `std == 0.0` for a single sample |
| `test_build_stats_coverage` | `total_cells`, `covered_cells`, `observed_cells`, `coverage_fraction`, `observed_fraction` and `gap_fill_cells` all agree with the `heatmap` |
| `test_build_stats_reliable_ranges` | `reliable_yaw_range` / `reliable_pitch_range` present, each a 2-tuple of floats, and each narrower than the corresponding grid range |
| `test_save_load_round_trip` | `save(build(...))` then `load()` returns an equal dict; the loaded `counts` reload into `np.array_equal` the original |
| `test_save_load_round_trip_all_regions` *(parametrised over `none`/`close`/`hull`)* | Every region serialises and reloads without loss |
| `test_save_creates_parent_dirs` | Nested non-existent destination is created |
| `test_save_is_atomic` | No `.tmp` file remains after save; pre-existing destination content is fully replaced |
| `test_save_overwrites` | A second save replaces the first (the double-Run case) |
| `test_load_missing_file` | `FaceswapError` naming the path |
| `test_load_corrupt_json` | `FaceswapError`, not a raw `json.JSONDecodeError` |
| `test_load_bad_version` | `version: 2` → `FaceswapError` mentioning the version mismatch |
| `test_load_missing_keys` *(parametrised: drop `grid`, drop `covered`)* | `FaceswapError` |
| `test_load_missing_coverage_block_tolerated` | A file with no `coverage` key still loads, defaulting to `close` — forward compatibility |
| `test_hand_edited_file_round_trip` | A hand-written minimal-but-valid document loads; flipping one `covered` cell to `0` survives a save/load cycle — proving hand-editability |
| `test_consumer_recipe_matches_contains` | The §3.2 snippet, inlined, returns the same verdict as `Heatmap.contains()` for a parametrised set of `(yaw, pitch)` cases |
| `test_consumer_recipe_covers_intermediates` | The same snippet returns `True` for a pose landing in a gap cell of the stored `covered` array, even though `counts` there is `0` — the user's requirement, verified through the on-disk artefact rather than in memory |
| `test_serialiser_is_json` | The written file is valid JSON with `indent=2` (matches `_JSONSerializer`) |

### 7.5 `plot_test.py`

All tests run with `matplotlib.use("Agg")` applied before importing `HeatmapPlot`.

| Test | Asserts |
| --- | --- |
| `test_import_does_not_pull_matplotlib` | `plot.py` imports cleanly with `matplotlib` absent from `sys.modules` — i.e. no module-level `pyplot` import |
| `test_build_returns_figure` | `isinstance(fig, matplotlib.figure.Figure)` |
| `test_build_axes_labels` | `xlabel == "Yaw (degrees)"`, `ylabel == "Pitch (degrees)"` |
| `test_build_axes_limits` | `xlim == (-0.5, yaw_bins - 0.5)`, `ylim == (pitch_bins - 0.5, -0.5)` — y inverted so +pitch is up |
| `test_build_tick_labels_are_degrees` | Tick label count equals the bin count; every tick is its bin centre in degrees, so the middle tick is `"2.5"` — an even bin count centres the lattice on a cell boundary, not on `0` |
| `test_build_has_colourbar` | A colourbar axis is present |
| `test_build_renders_three_layers` | `ax.contourf` is called three times — seeds, grown region, then density (§3.1b) |
| `test_build_region_none_matches_seeds` | With `region="none"` the region layer is `array_equal` to the seed mask |
| `test_build_shows_interpolated_margin` | With `region="close"` and a gap, the region layer is a strict superset of the seed layer — the interpolated margin is visible rather than hidden |
| `test_build_draws_hull_outline_when_requested` | With `region="hull"`, `ax.plot` is called with the polygon vertices |
| `test_build_no_hull_outline_otherwise` | With `region="close"`, `ax.plot` is not called for an outline |
| `test_build_title_reports_observed_and_covered` | Title text contains both observed and covered cell counts, so the figure discloses its own interpolation (§3.1b) |
| `test_build_title_contains_source` | `source` string appears in the title |
| `test_build_invalid_colormap` | `FaceswapError` for `"not_a_colormap"` |
| `test_build_uncovered_heatmap` | An all-zero heatmap still builds without error (no divide-by-zero, no empty-array failure) |
| `test_save_writes_file` | File exists at `tmp_path/"heat.png"`, is non-empty, and starts with the PNG magic bytes |
| `test_save_returns_path` | Returns the path it wrote |
| `test_save_creates_parent_dir` | Nested destination directory is created |
| `test_save_closes_figure` | `plt.get_fignums()` does not grow — no leaked figures |
| `test_save_custom_dpi` | `-P ... --plot-dpi 300` path succeeds and the file differs in size from the 150-dpi one |
| `test_show_requires_backend` | With `Agg` forced, `HeatmapTuner.show()` raises `FaceswapError` with a message naming the missing interactive backend |
| `test_tuner_constructs_four_controls` | With `TkAgg` mocked, three `matplotlib.widgets.Slider` instances (`min_count` / `min_fraction` / `max_gap`) plus one `RadioButtons` (`region`) are created |
| `test_tuner_callback_mutates_region` | Invoking the `max_gap` slider callback changes `covered()` without re-sampling — the live-retune requirement |
| `test_tuner_writes_on_close` | The close callback calls `HeatmapStore.save()` once |

### 7.6 `cli_test.py`

| Test | Asserts |
| --- | --- |
| `test_helptext_exists` | `getattr(cli, "_HELPTEXT")` is a non-empty `str` |
| `test_get_info` | Non-empty `str` |
| `test_argument_list_is_list_of_dicts` | Every element is a `dict` with an `"opts"` key |
| `test_expected_dests` | The exact `dest` set: `{alignments_file, output, bin_size, yaw_range, pitch_range, min_count, min_fraction, region, max_gap, plot_file, plot_dpi, colormap, show}` — catches accidental renames and the removal of `dilate` |
| `test_required_options` | Only `alignments_file` has `required: True` |
| `test_alignments_option` | `action is FileFullPaths`, `filetypes == "alignments"` |
| `test_output_option` | `action is SaveFileFullPaths`, `filetypes == "json"` |
| `test_plot_option` | `action is SaveFileFullPaths`; **`filetypes == "image"`**; short opt is **`-P`**, not `-p` |
| `test_region_option` | `action is Radio`; `choices == ("none", "close", "hull")`; `default == "close"` |
| `test_max_gap_option` | `Slider`, `float`, `min_max == (0.0, 60.0)`, `default == 10.0` — expressed in degrees, not cells |
| `test_range_defaults_symmetric` | `yaw_range` and `pitch_range` defaults are both `90.0` (§3.1) |
| `test_slider_bounds` | Each `Slider` option has `min_max` and `rounding`; `min_max` is a 2-tuple with `low <= default <= high` |
| `test_defaults_within_bounds` | Every numeric default sits inside its own `min_max` (catches GUI sliders that would snap) |
| `test_radio_colormap` | `action is Radio`, `choices` non-empty, no duplicates, default present in `choices`, curated to <= 16 entries |
| `test_radio_colormap_names_are_valid` | Every offered name is a real matplotlib colormap, so a plot never fails at render time |
| `test_no_duplicate_short_opts` | Every short opt is unique across the list — the explicit guard for the `-p` collision of §6.4 |
| `test_no_dilate_option` | No option named `--dilate` exists; the growth knob is `--region` / `--max-gap` |
| `test_groups` | Groups are exactly `{"data", "grid", "coverage", "output"}` |
| `test_no_extra_args_classes` | No class other than `PosesArgs` in `cli.py` has a name ending in `args` — the guard against a phantom GUI tab |
| `test_no_global_opt_redefinition` | The list contains no `-C`, `-L`, `-F`, `-X` or `-G` |
| `test_parser_builds` | `FullHelpArgumentParser` + `PosesArgs(subparser, "poses", helptext)` constructs without `argparse.ArgumentError`; `parse_args(["-a", "f.fsa"])` yields the expected namespace |
| `test_read_only_instantiation` | `PosesArgs(None, "poses")` (the GUI's path) populates `argument_list` without touching argparse |

### 7.7 `poses_test.py`

`class TestPoses` — `Heatmap`, `PoseSampler`, `HeatmapPlot` and `HeatmapTuner` are
patched out; the tests are about argument marshalling and orchestration.

| Test | Asserts |
| --- | --- |
| `test_init` | `spec`, `thresholds` and `region` are all built from the namespace values |
| `test_init_handles_deprecated_opts` | `handle_deprecated_cli_opts` is called with the incoming namespace |
| `test_get_output_file_explicit` | Returns `args.output` |
| `test_get_output_file_default` | Falls back to `HeatmapStore.default_filename(alignments_file)` when `args.output` is `None` |
| `test_get_output_file_expands_user` | `~/out.json` expands to an absolute path |
| `test_get_alignments_file_explicit` | Returns `args.alignments_file` when it exists |
| `test_get_alignments_file_default` | Falls back to `<folder>/alignments.fsa` |
| `test_get_alignments_file_missing` | `SystemExit` when no `.fsa` can be resolved |
| `test_get_source_info` | Contains path, `alignments_version`, `frames`, `faces` |
| `test_process` | Sampler called once with the resolved path; `add()` called with the sampled arrays; `HeatmapStore.save()` called once with a document carrying `version == 1` |
| `test_process_passes_region_to_heatmap` | The `Region` built in `__init__` reaches the `Heatmap` constructor |
| `test_process_saved_document_covers_intermediates` | **End-to-end of the user's requirement.** With sparse sampled poses, the document written by `save()` marks a pose *between* two observed samples as covered |
| `test_process_no_output_flag_uses_default` | Store constructed with the default path |
| `test_process_saves_plot_when_requested` | `HeatmapPlot(...).save(plot_file, plot_dpi)` called with the requested dpi |
| `test_process_show_when_no_plot_file` | `HeatmapTuner(...).show()` called once |
| `test_process_plot_takes_precedence_over_show` | With both `--plot` and `--show`, `save()` is called and `show()` is **not** |
| `test_process_no_visual_when_neither_requested` | Neither `HeatmapPlot` nor `HeatmapTuner` is constructed |
| `test_process_raises_on_no_usable_faces` | `FaceswapError` when `faces_used == 0` |
| `test_process_does_not_duplicate_the_skip_warning` | Processing completes with skipped faces present, and the tool logs no second skip warning — the sampler owns that message |
| `test_process_logs_observed_and_covered` | `caplog` info line reports faces, **both** observed and covered cells, and the coverage percentage — so a large gap-fill is never silently swallowed |
| `test_process_does_not_write_alignments` | `Alignments.save` is never called and the `.fsa` mtime/content is unchanged |

### 7.8 Coverage target

100% of `tools/poses/{grid,sampler,store,plot}.py` and `Poses.process` /
`Poses.__init__` in `poses.py`. Branches that cannot be exercised without a display
(the `TkAgg` path in `show()` / `HeatmapTuner.show`) are covered via mocks, as
`test_show_requires_backend` and `test_tuner_constructs_sliders` demonstrate.

---

## 8. Manual verification

Not automated; for the implementer to run once the code lands.

```bash
# 1. Chain sanity: the tool is discovered by tools.py (catches every naming contract)
python tools.py poses --help
python tools.py --help | grep -i poses

# 2. Unit tests
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU py.test -v tests/tools/poses/

# 3. Lint / typecheck (CI-equivalent).
#    flake8 does not read [tool.flake8] from pyproject.toml, so the 99 char / complexity 10
#    limits that the rest of the repo uses have to be passed on the command line. A bare
#    `flake8 tools/poses` reports E501 on 80+ character lines in every pre-existing module
#    too, so it is not a meaningful gate.
flake8 tools/poses tests/tools/poses --select=E9,F63,F7,F82 --show-source
flake8 tools/poses tests/tools/poses --max-line-length=99 --max-complexity=10
mypy tools/poses tests/tools/poses

# 4. Headless end-to-end. Point -a at any real alignments file; `tests/data` ships no
#    .fsa, so extract one first (`python faceswap.py extract`) or generate one.
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU \
  python tools.py poses \
    -a tests/data/vid/test_alignments.fsa \
    -o /tmp/poses/test_pose.json \
    -P /tmp/poses/test_pose.png -b 5.0 -r close -g 10

# 4b. Confirm the region genuinely includes intermediate, unobserved poses:
#     a cell flagged covered must be able to have a count of 0.
#     NOTE: this needs data whose poses leave gaps. With dense poses, or with isolated
#     poses near the lattice edge where a closing is truncated, `close` legitimately
#     covers exactly the observed cells and the assertion below fails for the right
#     reason. `-r hull` over scattered poses always demonstrates the point.
python - <<'PY'
import json, numpy as np
d = json.load(open("/tmp/poses/test_pose.json"))
counts, covered = np.array(d["counts"]), np.array(d["covered"], dtype=bool)
filled = (counts == 0) & covered
print("observed cells :", int((counts > 0).sum()))
print("covered  cells :", int(covered.sum()))
print("gap-filled cells:", int(filled.sum()))
assert covered.sum() > (counts > 0).sum(), "expected region to exceed observation"
assert d["grid"]["yaw_range"] == d["grid"]["pitch_range"] == 90.0
assert d["stats"]["gap_fill_cells"] == d["stats"]["covered_cells"] - d["stats"]["observed_cells"]
PY

# 4c. All three regions must produce valid, distinct output
for r in none close hull; do
  python tools.py poses -a tests/data/vid/test_alignments.fsa \
    -o /tmp/poses/$r.json -r $r
done

# 5. GUI: the "Poses" tab must appear under Tools, with Run and Generate working.
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch python faceswap.py gui

# 5b. The same discovery/control contract, without a display. `CliOptions` is what the
#     gui builds the Tools notebook from, and it needs a Tk root only to create the
#     backing variables, so stubbing those is enough to prove the tab and its controls.
python - <<'PY'
from lib.gui import control_helper

class FakeVar:
    def __init__(self, value=None): self._value = value
    def set(self, value): self._value = value
    def get(self): return self._value
    def trace(self, *args, **kwargs): return "trace"

control_helper.ControlPanelOption.get_tk_var = (
    lambda self, initial_value=None: FakeVar(initial_value))

from lib.gui.options import CliOption, CliOptions
opts = CliOptions()
assert "poses" in opts.commands["tools"], "Poses tab missing from the GUI"
tab = opts.opts["poses"]
# keyed by control title, with each panel_option carrying the group it renders into
controls = {k: v.panel_option for k, v in tab.items()
            if isinstance(v, CliOption) and k != "helptext"}
groups = {}
for title, panel in controls.items():
    groups.setdefault(panel.group, []).append(title)
for group in sorted(groups):
    print(f"{group:16s}: {sorted(groups[group])}")
# 13 documented options plus the 3 inherited global options the gui renders separately
assert set(groups) == {"data", "grid", "coverage", "output", "Global Options"}
assert sum(len(v) for k, v in groups.items() if k != "Global Options") == 13
assert sorted(groups["Global Options"]) == ["Configfile", "Logfile", "Loglevel"]
print("poses controls  :", len(controls))
PY
```

---

## 9. Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| `PoseEstimate` returns `(0, 0, 0)` for non-68/98 landmarks, fabricating a frontal peak | Silently wrong heatmap | `PoseSampler._face_pose` filters by `LandmarkType`; `test_excludes_non_68_landmarks` |
| Numeric drift from `AlignedFace.pose` semantics | Filter disagrees with `sort`'s yaw/pitch | Reuse `AlignedFace(...).pose` verbatim rather than a hand-rolled PnP; `test_face_pose_values_match_alignedface` |
| Grid convention diverging from `sort`'s | Same video yields different bin assignments in two tools | `GridSpec.indices` reproduces `SortPitch.binning`'s `linspace(90, -90)` + clip; `test_indices_matches_sort_binning` |
| A `cv2.error` on one degenerate face kills a long scan | Tool unusable on real data | Per-face try/except, counted and logged once; `test_sample_handles_solve_failure` |
| **Interpolation reads as observation** — a consumer trusts the region as fully sampled | Silent over-training on poses the target never shows, the exact waste the tool exists to prevent | Three defences: the raw histogram stays in `counts`; `stats.gap_fill_cells` and `coverage["region"]` are recorded; the plot renders the seed mask underneath the region. `test_build_covered_is_region_not_seeds`, `test_consumer_recipe_covers_intermediates` |
| `--max-gap` set too high bridges genuinely distinct modes | Filter accepts a whole unvisited arc | `close` preserves concavity so distinct modes stay separate; `hull` is opt-in and its vertices are stored so the shape is auditable |
| `np.roll` wraps at the array edge | A slight downward pitch spuriously gains an upward band | `_shift_or` / `_shift_and` mask the wrapped edge; `test__close_no_edge_wrap` |
| Degenerate hull input (< 3 cells, or collinear) | Crash on a sparse video | Monotone chain returns the mask unchanged and logs at `debug`; `test__hull_degenerate_fewer_than_3_cells` |
| arg short-opt collision (e.g. `-p`) | **All** tools break at import | Distinct short opts; `test_no_duplicate_short_opts` |
| Matplotlib backend selection leaks into headless runs | Crash in CI / over SSH | Single `_pyplot()` selection point; `Agg` when saving; no import-time `pyplot` |
| Local matplotlib 3.6.3 vs declared `>=3.10.0` | Unavailable API | Spec constrained to the 3.6 baseline; `importorskip` in plot tests |
| Interactively-opened windows when launched from the GUI subprocess | Orphaned process | `--show` is opt-in; `--plot` wins over `--show` |
| `os.listdir` over `tools/` means a broken new tool breaks `tools.py` for everyone | Whole CLI unusable | `test_parser_builds` + §8 step 1 in the pre-commit checklist |

---

## 10. Implementation checklist

1. `tools/poses/__init__.py` (empty)
2. `tools/poses/grid.py` — `GridSpec`, `Thresholds`, `Region`, `Heatmap`. No matplotlib.
3. `tests/tools/poses/{__init__.py,grid_test.py,heatmap_test.py}` — green before continuing
4. `tools/poses/sampler.py` — `PoseData`, `PoseSampler`
5. `tests/tools/poses/sampler_test.py`
6. `tools/poses/store.py` — `HeatmapStore`
7. `tests/tools/poses/store_test.py`
8. `tools/poses/plot.py` — `_pyplot`, `HeatmapPlot`, `HeatmapTuner`
9. `tests/tools/poses/plot_test.py`
10. `tools/poses/cli.py` — `_HELPTEXT`, `PosesArgs`
11. `tools/poses/poses.py` — `Poses`
12. `tests/tools/poses/{cli_test.py,poses_test.py}`
13. `locales/tools.poses.cli.pot` (translations; `fallback=True` keeps it optional)
14. §8 verification sweep

## 11. Follow-on work (explicitly *not* in this spec)

Per BRIEF's "Do NOT integrate with other tools", none of the following is in scope:

- An extract-time filter (`plugins/extract/`) that loads the JSON and drops faces
  outside the covered region
- Aggregation of multiple target videos into one combined map
- A roll axis, or roll-based filtering
- Batch mode over a folder of videos (the `tools/alignments`-style
  `multiprocessing.Process` loop)
- The `Batch3D` vectorised pose path (§3.3)
- A Delaunay/alpha-shape region, which would respect the *spherical* nature of the
  pose manifold instead of the planar convex hull of §3.1c. Recorded here because
  it is the principled upgrade to `hull`, but it needs a sparse case handled
  carefully and a dependency the repo does not otherwise require for this path.
- Persisting raw per-face yaw/pitch alongside the histogram, so a future tool could
  regrid at a different `--bin-size` without re-reading the `.fsa`. The histogram is
  already lossless for filtering purposes, so this is a convenience, not a need.