# alignments-from-faces Specification

## Purpose

Defines how the alignments tool's `from-faces` job generates alignments files from a folder of
Faceswap-extracted faces, including the naming of its output files and the opt-in aggregate mode
that combines faces from all sources into one file.

## Requirements

### Requirement: Default alignments filename derivation for from-faces
The `from-faces` job SHALL derive its output alignments filename from each face's recorded source.
Faces extracted from a video SHALL be written to `<video_name>_alignments.fsa`, where
`<video_name>` is the source video name. Faces extracted from still images SHALL be written to
`alignments.fsa`.

#### Scenario: Faces sourced from a video
- **WHEN** `from-faces` processes faces whose recorded source is the video `movie.mp4`
- **THEN** the job writes `movie_alignments.fsa` into the faces folder

#### Scenario: Faces sourced from still images
- **WHEN** `from-faces` processes faces extracted from still images and the aggregate option is not set
- **THEN** the job writes `alignments.fsa` into the faces folder

#### Scenario: Faces from multiple sources without the aggregate option
- **WHEN** `from-faces` processes a folder of faces originating from two videos and from still images
- **THEN** one `<video_name>_alignments.fsa` is written per source video and `alignments.fsa` is written for the image-sourced faces

### Requirement: Opt-in aggregate output mode
The alignments tool SHALL accept an `--aggregate` option for the `from-faces` job. When enabled,
`from-faces` SHALL write every face in the faces folder into a single `alignments.fsa`,
regardless of whether each face originated from a video or from still images.

#### Scenario: Aggregate enabled with mixed sources
- **WHEN** `--aggregate` is set and the faces folder contains faces from one or more videos and from still images
- **THEN** a single `alignments.fsa` is written into the faces folder containing the frames from all sources

#### Scenario: Aggregate not enabled
- **WHEN** `--aggregate` is not set
- **THEN** the default per-source filename derivation applies

### Requirement: Aggregate option is exposed in the GUI
The Tkinter GUI SHALL present the aggregate option as a checkbox on the Alignments tool and SHALL
include the aggregate switch in the generated command when the checkbox is selected. Selecting the
checkbox together with other options SHALL produce a command that the alignments tool accepts.

#### Scenario: Aggregate checkbox is available
- **WHEN** the Alignments tool is displayed in the GUI
- **THEN** an aggregate checkbox is shown, regardless of which job is selected

#### Scenario: Aggregate checkbox selected
- **WHEN** the aggregate checkbox is selected and a command is generated
- **THEN** the generated command contains the aggregate switch

#### Scenario: Aggregate combined with batch mode
- **WHEN** both the aggregate checkbox and batch mode are selected
- **THEN** the generated command applies both options and is accepted by the alignments tool

### Requirement: Aggregate option is restricted to the from-faces job
The alignments tool SHALL reject the `--aggregate` option when the selected job is not
`from-faces`.

#### Scenario: Aggregate combined with an unsupported job
- **WHEN** `--aggregate` is provided together with a job other than `from-faces`
- **THEN** the tool reports an error and performs no alignments processing

### Requirement: Existing alignments file is backed up before writing
When `from-faces` writes an alignments file to a location where an alignments file already
exists, the existing file SHALL be backed up before the new file is written.

#### Scenario: Destination file already exists
- **WHEN** `from-faces` writes `alignments.fsa` and a file already exists at that path
- **THEN** the existing file is backed up and the newly generated file is written in its place
