# Design

## Context

See `proposal.md` - Why, and `specs/alignments-from-faces/spec.md` for the behaviour contract.

The `from-faces` job is implemented by `FromFaces` in `tools/alignments/jobs_faces.py`. During
`process()` each face's PNG header is read and grouped by an output filename produced by
`FromFaces._get_alignments_filename(source_data)`:

```python
is_video = source_data.source_is_video
src_name = source_data.source_filename
prefix = f"{src_name.rpartition('_')[0]}_" if is_video else ""
retval = f"{prefix}alignments.fsa"
```

All downstream grouping (`_sort_alignments`), version selection, and saving (`_save_alignments`)
already key off this filename, so returning a constant is sufficient to collapse output to one
file - no changes are required to those helpers. Saving already calls `Alignments.backup()`
before writing, satisfying the backup requirement.

Three constraints shape the approach:

1. `<video_name>_alignments.fsa` is relied upon by automatic alignments discovery elsewhere
   (`scripts/fs_media.py::Alignments._set_folder_filename` for extract/convert, the alignments
   tool batch scan, and `tools/mask/mask.py`). Changing the default would break those paths, so
   the aggregate behaviour must be opt-in.
2. The faces folder holds PNG `iTXt` headers whose `source_filename` / `source_is_video` values
   are the only record of provenance; they are preserved by the sort tool's file copy/move.
3. The Tkinter GUI builds its controls from the same argparse definitions: `lib/gui/options.py`
   scans `tools/*/cli.py`, maps a `store_true` option to a `bool`, and `lib/gui/control_helper.py`
   renders a `bool` as a `ttk.Checkbutton`. The GUI has no per-option dependency mechanism, so the
   checkbox is always visible for the tool, not conditional on the selected job.

## Goals / Non-Goals

**Goals:**
- Let `from-faces` emit a single `alignments.fsa` for all faces in a folder, on request.
- Keep the current per-source naming as the default so existing workflows are untouched.
- Make the flag inert (and rejected) outside `from-faces`.
- Surface the option as a GUI checkbox without any GUI-side changes.

**Non-Goals:**
- Changing `remove-faces`, `sort`, or training behaviour.
- Compacting/removing frame entries with no faces (not produced by `from-faces`).
- Auto-detecting or resolving collisions between same-named source videos.
- Adding an aggregate mode to other alignments jobs.
- Making the GUI checkbox conditional on the selected `from-faces` job (the GUI has no per-option
  dependency mechanism; the checkbox is always shown, like the existing batch-mode option).

## Decisions

**Opt-in `--aggregate` flag, default off.** Alternatives: hard-override the filename (breaks
video discovery for all users) and opt-in-flag-default-on (still surprises discovery for anyone
who does not read the flag). Default-off is the only option that leaves the established
convention intact while enabling the aggregate workflow.

**Flag is read by `FromFaces`, not by shared helpers.** `FromFaces.__init__` stores
`arguments.aggregate`; the batch dispatcher constructs per-job namespaces via
`Namespace(**self._args.__dict__)`, so the value propagates automatically. This keeps the change
local to the job.

**Filename derivation via an added parameter.**
`FromFaces._get_alignments_filename(source_data, aggregate)` returns `alignments.fsa` when
`aggregate` is true, otherwise the existing logic. Keeping it a classmethod with an explicit
argument preserves the current pure/testable shape and avoids coupling it to instance state.
Alternative: an instance method reading `self._aggregate` - rejected as a larger diff for no
benefit.

**Reject the flag for other jobs.** A guard in `Alignments.__init__` exits with an error when
`--aggregate` is set with a job other than `from-faces`, rather than silently ignoring it.

**Short switch `-A` for the aggregate option.** The GUI's command generator
(`lib/gui/options.py::gen_cli_arguments`) concatenates every selected short switch into a single
token (`switches += switch[1:]`, emitted as `f"-{switches}"`). Every existing option in the
codebase has a short switch; a long-only `--aggregate` would contribute `-aggregate`, which merges
with a selected `-B` (batch mode) into `-B-aggregate` that argparse rejects ("ignored explicit
argument '-aggregate'"). Defining the option as `("-A", "--aggregate")` yields the valid combined
token `-BA`. `-A` is free within the alignments tool (already used: `-j -o -a -c -r -B -N -z -m`).
The GUI checkbox itself needs no GUI-side work: options are auto-discovered and a `store_true`
option is rendered as a checkbox.

## Risks / Trade-offs

- [Two source videos sharing a basename merge under identical frame names, corrupting the
  aggregate and rewriting PNG headers] -> Documented as a known limitation; an optional warning
  in `_sort_alignments` on duplicate face indices within a frame can flag it (see Open Questions).
- [Opted-in runs break video auto-discovery downstream] -> Only affects users who opt in; those
  runs must pass an explicit `-p`/`-a`. Stated in the proposal and spec.
- [Batch mode produces one `alignments.fsa` per faces sub-folder, which could surprise users
  expecting cross-folder aggregation] -> Correct per-job behaviour; each batch sub-folder is an
  independent faces set.
- [A long-only aggregate option breaks GUI command generation when combined with batch mode] ->
  Avoided by defining the option with a short switch (`-A`); verified that the merged token `-BA`
  parses while `-B-aggregate` is rejected by argparse.

## Migration Plan

No migration required. The feature is additive and default-off. Rollback is simply not passing
the flag; no data or config is migrated.

## Open Questions

- Whether to add the optional duplicate-face-index warning in `_sort_alignments`. It is a
  non-behavioural, cheap safeguard but not required by the specs; defer to implementation.
