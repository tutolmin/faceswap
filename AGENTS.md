# AGENTS.md

DeepFakes FaceSwap v3: deep-learning face-swapping. Python 3.11-3.13, Keras 3.14 on the torch backend, torch 2.3-2.12. Active development is on the `dev` branch (ongoing migration of losses/optimizers/initializers from Keras to native torch - don't assume Keras-only APIs).

## Run / entry points
- `python faceswap.py <extract|train|convert|gui>`: main CLI (`lib/cli/`). First run generates `config/*.ini`.
- `python tools.py <tool>`: auxiliary tools are auto-discovered from `tools/<name>/cli.py`; a file there must define a `<Tool>Args` argparse class and a `_HELPTEXT` string. No other registration needed.
- `python setup.py --installer --dev --<backend>`: env install. Backend is one of `nvidia|cpu|rocm|apple_silicon`.

## Environment variables (set these before running or testing anything)
- `FACESWAP_BACKEND=cpu` (or `nvidia|rocm|apple_silicon`). If unset and `config/.faceswap` is missing, `lib/utils.get_backend()` blocks on an interactive prompt - always set it in scripts/CI.
- `KERAS_BACKEND=torch` and, for CPU runs, `KERAS_TORCH_DEVICE=CPU`. The torch backend is mandatory; there is no TensorFlow path.
- `lib/utils.py` must never import keras/torch - it is imported before the backend is initialized.

## Verify (lint -> typecheck -> test)
- Lint (matches CI): `flake8 . --select=E9,F63,F7,F82 --show-source` then `flake8 . --exit-zero`. Config lives in `pyproject.toml` (99-char lines, max-complexity 10). Pylint config is also in `pyproject.toml` but not run in CI.
- Typecheck: `mypy .` (CI treats failures as non-blocking).
- Unit tests: `FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU py.test -v tests/` (testpaths and `pythonpath=["."]` are in `pyproject.toml`). Run one test via a node id, e.g. `... tests/lib/utils_test.py::test_get_backend`. GPU-backend test jobs are skipped in CI (no drivers); the CPU env is the dev/test path.
- E2E "simple" tests: `FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU python tests/simple_tests.py`. Runs extract -> sort -> train -> convert on `tests/data`; needs `ffmpeg` on PATH and paths with no blanks. It rewrites `config/train.ini` (autoclip/mixed_precision) via `sed`, so be careful with a dirty worktree.
- `tests/startup_test.py` enforces the library version bounds in `lib/system/system.py` (`VALID_PYTHON`/`VALID_KERAS`/`VALID_TORCH`). When bumping a dependency, update those constants and the `requirements/` files together (numpy is intentionally pinned `<2.5` - known image-metadata bug).

## Architecture
- Feature "plugins" live in `plugins/`: `extract/{align,detect,identity,mask}`, `convert/{color,mask,scaling,writer}`, `train/model`, `train/trainer`. CLI plugin names are kebab-case (`cv2-dnn`) while files/classes are snake_case - `PluginLoader` normalizes `-` -> `_`.
- New training model = new module in `plugins/train/model/` subclassing `ModelBase` PLUS a sibling `<name>_defaults.py` exposing its default-config options (see `_base/` and `lib/model/` for layers, losses, optimizers).
- Extract plugins subclass `ExtractPlugin`/`FacePlugin` in `plugins/extract/base.py`.

## Repo hygiene
- `config/*.ini` is generated at runtime; only `config/.keep` is tracked - never commit the generated files.
- Root-local runtime artifacts (`crash_report.*.log`, `faceswap.log*`, `faceswap_gui.log*`, `*.fsw`, `.fs_cache/`, `session-*.md`, trained models and media) are local user data; do not commit them. Note `.gitignore` re-includes all `*.md`, so GUI session files show up as untracked.
- Docs are Sphinx; build per the comment at the top of `docs/conf.py` (`cd docs && rm -rf _build api && python -m sphinx ...`).