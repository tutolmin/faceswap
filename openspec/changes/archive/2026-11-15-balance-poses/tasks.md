# Tasks

## 1. CLI Arguments & Tool Routing

- [x] 1.1 Add `balance-poses` to `-j / --job` choices, update job help description, and register `-p / --percentile`, `-d / --dry-run`, and `-P / --plot-file` arguments in `tools/alignments/cli.py`. Verify with `python tools.py alignments --help`.
- [x] 1.2 Update `tools/alignments/alignments.py` imports and validation to route `balance-poses` to `BalancePoses`, enforcing that `-c / -faces_folder` is supplied. Verify that invoking `python tools.py alignments -j balance-poses -a dummy.fsa` without `-c` produces a clean error.

## 2. Core Job Implementation

- [x] 2.1 Create `BalancePoses` in `tools/alignments/jobs_faces.py` (subclassing `RemoveFaces` to inherit metadata update utilities), with input validation and cross-check against the alignments file. Verify initialization in isolation.
- [x] 2.2 Implement face pose extraction via `AlignedFace.pose`, half-degree quantization `(round(yaw * 2.0) / 2.0, round(pitch * 2.0) / 2.0)`, and percentile cutoff calculation. Verify with synthetic landmarks.
- [x] 2.3 Implement random pruning selection per bucket and the `--dry-run` simulation branch that logs full statistics without touching files. Verify dry-run output against mock data.
- [x] 2.4 Implement `_generate_plot()` using headless Matplotlib (`matplotlib.use("Agg")`) to produce a sorted stacked bar chart with retained/pruned colors, threshold line, and 1-based integer bin ranks on the X-axis (`MaxNLocator` with decimal steps). Verify image generation when `--plot-file` is set.
- [x] 2.5 Implement physical file deletion, alignment file filtering, EXIF `iTXt` metadata reindexing, targeted file renaming for shifted indices only, and self-rename guards. Verify on test face files.

## 3. Testing & Verification

- [x] 3.1 Add unit tests in `tests/tools/alignments/jobs_faces_test.py` testing quantization, percentile calculation, dry-run safety, pruning synchronization, self-rename skipping, and targeted renames. Verify tests pass via pytest.
- [x] 3.2 Add tests for plot generation verifying file creation and cleanup across multiple bin sizes. Verify with pytest.
- [x] 3.3 Run flake8 linting (`flake8 tools/alignments tests/tools/alignments`) and full alignments unit test suite (`pytest -v tests/tools/alignments`).
