# Development plan — Pose-aware extract filter

Implementation plan derived from [`docs/spec.md`](spec.md). Work is split into
**project structure / models / files / methods / tests**, then ordered into a
**development sequence** with a green-test gate between phases.

**Branch:** `feature/pose-extract-filter`
**Rule of thumb:** every phase ends with `py.test` green for the modules it touched
before the next phase starts. `lib/infer/pose_filter.py` must never import `tools.*`
or `plugins.*` (spec §3.5).

---

## 1. Project structure

### 1.1 New files

| Path | Kind | Purpose | Spec |
| --- | --- | --- | --- |
| `lib/infer/pose_filter.py` | module | Pose-document reader + rotation→yaw/pitch helper | §5.1 |
| `tests/lib/infer/__init__.py` | empty | test package marker | — |
| `tests/lib/infer/pose_filter_test.py` | tests | `PoseCoverage`, `rotation_pitch_yaw` | §7.1–7.2 |
| `tests/lib/infer/align_test.py` | tests | `AlignedFilter` pose integration | §7.3 |
| `tests/lib/cli/__init__.py` | empty | test package marker | — |
| `tests/lib/cli/args_extract_convert_test.py` | tests | `--pose` option + `pose_filter` ConfigItem | §7.4–7.5 |

### 1.2 Edited files

| Path | Change |
| --- | --- |
| `lib/infer/align.py` | `AlignedFilter(enabled, pose_file)`; `_filter_pose`; `Align` keyword |
| `plugins/extract/extract_config.py` | add `pose_filter` `ConfigItem` (group `"align"`) |
| `lib/cli/args_extract_convert.py` | add long-only `--pose` option (`FileFullPaths`, json) |
| `scripts/extract.py` | pass `pose_file=arguments.pose_filter` into `Align(...)` |

### 1.3 Untouched (explicit)

`tools/poses/**`, `lib/gui/**`, `plugins/extract/{align,detect,identity,mask}/**`.
No new plugin category; no new tool.

---

## 2. Models

"Models" here are the classes/functions and the data they own.

| Model | Location | Responsibility |
| --- | --- | --- |
| `rotation_pitch_yaw` | `lib/infer/pose_filter.py` | Pure function: `(N,3,1)` rotation vectors → `(pitch, yaw)` degrees, mirroring `PoseEstimate` |
| `PoseCoverage` | `lib/infer/pose_filter.py` | Loads/validates the JSON sidecar; owns `covered` mask + grid geometry; answers `contains(yaw, pitch)` |
| `AlignedFilter` (extended) | `lib/infer/align.py` | Owns `_pose` (a `PoseCoverage` or `None`); exposes the `"pose"` filter key/count |
| `Align` (extended) | `lib/infer/align.py` | Resolves the pose path (CLI → config → None) and injects it |
| `pose_filter` ConfigItem | `plugins/extract/extract_config.py` | str config fallback for the path |
| `--pose` argparse entry | `lib/cli/args_extract_convert.py` | CLI + GUI file picker surface |

Consumed (not authored) model: `ExtractBatchAligned.rotation` / `landmarks` /
`landmark_type` in `lib/infer/objects.py`.

---

## 3. Files and their methods (spec §5)

### 3.1 `lib/infer/pose_filter.py` (new)

Module constants:
- `_STORE_VERSION = 1` (must equal `tools.poses.store._STORE_VERSION`)
- `_REQUIRED_KEYS = ("grid", "covered")`

| Method | Signature | Behaviour |
| --- | --- | --- |
| `rotation_pitch_yaw` | `(rotation: NDArray[float32]) -> tuple[NDArray, NDArray]` | Per vector: Rodrigues → `proj[:3,:3]`; `decomposeProjectionMatrix(proj)[-1].squeeze()`; return `(euler[:,0], euler[:,1])` |
| `PoseCoverage.__init__` | `(file_path: str) -> None` | exists → serialize-load → version/keys → parse grid → build `covered`; validate shape; raise `FaceswapError` otherwise |
| `PoseCoverage.file` | property `-> str` | Stored path |
| `PoseCoverage.shape` | property `-> tuple[int,int]` | `(pitch_bins, yaw_bins)` |
| `PoseCoverage.contains` | `(yaw, pitch) -> NDArray[bool]` | Reproduce `GridSpec.indices` clip, index `covered` |
| `__all__` | | `get_module_objects(__name__)` |

### 3.2 `lib/infer/align.py` (edit)

| Method | Change |
| --- | --- |
| `AlignedFilter.__init__` | add `pose_file` (str or None, default None); add `"pose": 0` to `_counts`; construct `_pose` guarded by `enabled`; catch `FaceswapError` → warn + `_pose = None` |
| `AlignedFilter._filter_pose` | new: `pitch, yaw = rotation_pitch_yaw(batch.aligned.rotation)`; `return self._pose.contains(yaw, pitch)` |
| `AlignedFilter.__call__` | append `if self._pose is not None: self._handle_filtered("pose", batch, self._filter_pose(batch))` |
| `Align.__init__` | add `pose_file` (str or None, default None); `pose_file = pose_file or cfg.pose_filter() or None`; pass to `AlignedFilter` |
| `Align.__repr__` | unchanged |

`output_counts` unchanged (`"pose"` renders via the existing generic loop).

### 3.3 `plugins/extract/extract_config.py` (edit)

- Add `pose_filter = ConfigItem(datatype=str, default="", group=_("align"), info=...)`
  after `aligner_features`.

### 3.4 `lib/cli/args_extract_convert.py` (edit)

- Append after `--align-filters` (line ~298):
  `{"opts": ("--pose",), "action": FileFullPaths, "filetypes": "json",
   "dest": "pose_filter", "default": None, "group": _("Align"), "help": ...}`
- No short opt (collision with `-p`/`--alignments`).

### 3.5 `scripts/extract.py` (edit)

- In `_load_pipeline`, add `pose_file=arguments.pose_filter` to the `Align(...)` call.

---

## 4. Tests (spec §7)

| File | Class | Cases (summary) |
| --- | --- | --- |
| `pose_filter_test.py` | `TestPoseCoverage` | init reads grid/covered; `file`; missing/corrupt/bad-version/missing-keys/bad-grid/shape-mismatch → `FaceswapError`; `contains` inside/outside/clipped/vectorised; hand-recipe parity; `Heatmap.contains` parity; reads `covered` not `counts`; version constant matches poses |
| `pose_filter_test.py` | `TestRotationPitchYaw` | scalar; batch == scalar; matches `AlignedFace(...).pose` within `atol=0.1`; zero rotation → frontal |
| `align_test.py` | `TestAlignedFilterPose` | no path unchanged; path without `--align-filters` warns; bad file disables only pose; drops outside / keeps inside; no-op when all inside; `output_counts` names `Pose`; `LM_2D_4` guard |
| `args_extract_convert_test.py` | `TestPoseArgument` | `--pose` present; `FileFullPaths` + json; default `None`/dest/group; no short opt; no duplicate opts |
| `args_extract_convert_test.py` | config check | `extract_config.pose_filter` is `ConfigItem`, `str`, `""`, group `align` |

Fixtures: build pose docs with the real `tools.poses` writer (test-only import) so the
reader is validated against the actual producer.

---

## 5. Development sequence

Ordered so each step is independently testable and the risky invariant (pose parity)
is proven before integration.

### Phase 0 — Scaffolding
1. Create `tests/lib/infer/__init__.py` and `tests/lib/cli/__init__.py` (empty).
2. Confirm `lib/infer/` is importable and `py.test tests/lib` collects.

### Phase 1 — Reader model (pure, no integration)
3. Implement `rotation_pitch_yaw` in `lib/infer/pose_filter.py`.
4. Implement `PoseCoverage` (load, validate, `shape`, `contains`).
5. Write `tests/lib/infer/pose_filter_test.py` (§7.1–7.2).
   **Gate:** tests green, including the `AlignedFace.pose` parity test and the
   `Heatmap.contains` parity test.

### Phase 2 — Filter integration
6. Extend `AlignedFilter` (`__init__`, `_filter_pose`, `__call__`, `_counts`).
7. Extend `Align.__init__` with `pose_file` + config fallback.
8. Write `tests/lib/infer/align_test.py` (§7.3).
   **Gate:** tests green; regression test proves no behaviour change without `--pose`.

### Phase 3 — Configuration and CLI surface
9. Add `pose_filter` `ConfigItem` to `plugins/extract/extract_config.py`.
10. Add `--pose` to `lib/cli/args_extract_convert.py`.
11. Write `tests/lib/cli/args_extract_convert_test.py` (§7.4–7.5).
    **Gate:** tests green; no duplicate opts.

### Phase 4 — Pipeline wiring
12. Pass `pose_file=arguments.pose_filter` into `Align(...)` in `scripts/extract.py`.
13. Smoke-check `python faceswap.py extract --help` shows `--pose`.

### Phase 5 — Verification sweep (spec §8)
14. Run unit tests: `tests/lib/infer/` + `tests/lib/cli/args_extract_convert_test.py`.
15. Lint + typecheck: `flake8` (CI select + max-line-length 99 / complexity 10),
    `mypy lib/infer/pose_filter.py`.
16. Headless e2e: build a doc with `tools.py poses`, run `extract -g --pose <doc>`,
    confirm `[Align filter] ... Pose (...): N` and reduced faces; confirm a bad path
    warns without aborting.
17. GUI check: extract tab shows a `Pose` file picker in the Align group.

### Phase 6 — Wrap-up
18. Re-read spec §9 risks against the implementation; update if anything drifted.
19. Report the `BRIEF §Requirements` deviation (§3.5) and the long-only `--pose`
    decision to the maintainer.

---

## 6. Dependencies / critical path

```
pose_filter.py ──> pose_filter_test.py ──> align.py ──> align_test.py
                                                   │
                        extract_config.py ─────────┤
                        args_extract_convert.py ───┼─> cli tests ─> scripts/extract.py
                                                   │
                                              verification sweep
```

Blockers to resolve during implementation (not before starting):
- **Parity gate (§3.4):** if `rotation_pitch_yaw` does not match `PoseEstimate`, fall
  back to constructing `PoseEstimate` per face before proceeding to Phase 2.
- **Version coupling:** `_STORE_VERSION` must track `tools.poses.store`; the test in
  §7.1 catches drift.
