# Tasks

## 1. Add the `-A`/`--aggregate` CLI option

- [x] 1.1 Add an `-A`/`--aggregate` `store_true` argument (`dest="aggregate"`, `default=False`) to `AlignmentsArgs.get_argument_list` in `tools/alignments/cli.py`. The short switch is required so the GUI can merge it into a valid combined switch token (see design). Verify `python tools.py alignments -h` lists both `-A` and `--aggregate`.
- [x] 1.2 Update the `from-faces` help text in the same file to describe the aggregate option and note that multiple files are produced only when it is not set. Verify the option/help render correctly via `python tools.py alignments -j from-faces -h`.

## 2. Implement aggregate filename derivation in `from-faces`

- [x] 2.1 Store `arguments.aggregate` on `FromFaces.__init__` and pass it from `process()` into `FromFaces._get_alignments_filename` in `tools/alignments/jobs_faces.py`. Verify the module imports without error (`python -c "import tools.alignments.jobs_faces"`).
- [x] 2.2 Extend `FromFaces._get_alignments_filename(source_data, aggregate)` to return `"alignments.fsa"` when `aggregate` is true, otherwise the existing per-source derivation. Verify with the unit tests added in group 4.
- [x] 2.3 Update the `FromFaces` and `_get_alignments_filename` docstrings to document the aggregate behaviour and the returns for both modes. Verify the rendered docstrings describe both output modes.

## 3. Restrict the option to the `from-faces` job

- [x] 3.1 Add a guard in `Alignments.__init__` (`tools/alignments/alignments.py`) that exits with an error when `--aggregate` is set with a job other than `from-faces`. Verify `python tools.py alignments -j draw --aggregate -r <frames> -a <alignments>` exits with the error message and performs no work.

## 4. Tests

- [x] 4.1 Add `tests/tools/alignments/jobs_faces_test.py` covering `FromFaces._get_alignments_filename`: aggregate+video -> `alignments.fsa`, aggregate+image -> `alignments.fsa`, default+video -> `<video>_alignments.fsa`, default+image -> `alignments.fsa`. Include the `log_setup(...)` call as in `media_test.py`. Verify with `FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU py.test -v tests/tools/alignments/jobs_faces_test.py`.
- [x] 4.2 Confirm the existing alignments media tests still pass: `FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU py.test -v tests/tools/alignments/`.

## 5. Verification

- [x] 5.1 Lint the changed files: `flake8 tools/alignments/cli.py tools/alignments/jobs_faces.py tools/alignments/alignments.py tests/tools/alignments/jobs_faces_test.py --select=E9,F63,F7,F82 --show-source`.
- [x] 5.2 Typecheck the changed modules: `mypy tools/alignments/jobs_faces.py tools/alignments/alignments.py`.
- [x] 5.3 Manual end-to-end: run `from-faces` on a faces folder containing faces from at least two videos and one image source. Verify the default produces multiple `<video>_alignments.fsa` files, and that `--aggregate` produces a single `alignments.fsa` containing the frames from all sources (load it and confirm frame presence).
- [x] 5.4 GUI check: launch `python faceswap.py gui`, open Tools > Alignments, confirm an "Aggregate" checkbox is present, and that selecting it (alone and together with Batch Mode) generates a command the alignments tool accepts (no argparse error).

## Optional follow-up (not tracked)

- Consider adding a warning in `FromFaces._sort_alignments` when a merged frame contains duplicate face indices, to flag same-named source videos colliding under `--aggregate`. Not required by the specs.

## Workflow follow-up

- Archive the change after review is satisfied.
- Verify the archived result.
