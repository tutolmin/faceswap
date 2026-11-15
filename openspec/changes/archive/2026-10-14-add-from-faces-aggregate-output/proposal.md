# Proposal

## Why

The alignments tool's `from-faces` job currently regenerates one alignments file per source
video (`<video_name>_alignments.fsa`), plus a single `alignments.fsa` for faces that came from
still images. When a faces folder is assembled from many sources this produces a scattering of
files that all have to be handled separately. A workflow that treats the faces folder as a single
set (sort by identity, prune to one identity, train) wants one alignments file describing that
set, regardless of where each face originated.

## What Changes

- Add an opt-in `--aggregate` flag to the alignments tool. When set with the `from-faces` job,
  all faces in the folder are written into a single `alignments.fsa`, whatever their source.
- Default behaviour is unchanged: without the flag, `from-faces` continues to emit
  `<video_name>_alignments.fsa` per source video and `alignments.fsa` for image sources. This
  preserves the naming that extract/convert/mask rely on for automatic alignments discovery.
- The new flag is only meaningful for `from-faces`; using it with another job is rejected.
- The option is defined with a short switch (`-A`) alongside `--aggregate`. The Tkinter GUI
  auto-discovers tool options and renders every `store_true` option as a checkbox, so the flag
  becomes a checkbox on the Alignments tab with no GUI code changes. A short switch is required
  because the GUI merges all selected short switches into one token; a long-only option would
  generate a command that argparse rejects when combined with another flag (e.g. batch mode `-B`).
- `from-faces` help text is updated to describe the aggregate option.

## Capabilities

### New Capabilities
- `alignments-from-faces`: generating alignments files from a folder of Faceswap-extracted faces,
  including how output filenames are derived, the opt-in aggregate output mode, and its exposure
  as a GUI checkbox.

### Modified Capabilities
<!-- None. No existing specs exist in this project. -->

## Impact

- `tools/alignments/cli.py`: new `-A`/`--aggregate` argument (the short switch is required for the
  GUI to generate a valid command); updated `from-faces` help text.
- `tools/alignments/jobs_faces.py`: `FromFaces` reads the flag and derives the output filename
  accordingly; `FromFaces._get_alignments_filename` gains an `aggregate` parameter.
- `tools/alignments/alignments.py`: guard that rejects `--aggregate` for non-`from-faces` jobs.
- Tests: new `tests/tools/alignments/jobs_faces_test.py` covering filename derivation.
- GUI: no changes. The Tkinter GUI auto-discovers the option from `tools/alignments/cli.py` and
  renders it as a checkbox (`lib/gui/options.py`, `lib/gui/control_helper.py`).
- Downstream compatibility: only opted-in runs change; when used, later steps that expect
  `<video>_alignments.fsa` must be given an explicit `-p`/`-a`. No dependency or API changes.
