# alignments-balance-poses Specification

## Purpose

Provides pose distribution balancing for extracted face sets and alignments, pruning over-represented poses based on a percentile cutoff to improve model generalization.

## Requirements

### Requirement: CLI Arguments and Input Validation
The system SHALL provide a `balance-poses` job in the alignments tool and validate that a valid alignments file and a valid faces folder containing matching extracted faces are provided.

#### Scenario: Valid inputs provided
- **WHEN** user invokes `tools.py alignments -j balance-poses -a alignments.fsa -c /path/to/faces`
- **THEN** system successfully loads the alignments file and faces metadata, and verifies that faces in `/path/to/faces` match frames in `alignments.fsa`

#### Scenario: Missing faces folder
- **WHEN** user invokes `tools.py alignments -j balance-poses -a alignments.fsa` without specifying `-c / -faces_folder`
- **THEN** system logs an error indicating that a faces folder is required and exits with a non-zero status code

#### Scenario: Mismatched faces folder
- **WHEN** user provides a faces folder containing no faces matching any frames in the alignments file
- **THEN** system logs an error indicating no matching faces were found and aborts without modifying files

### Requirement: Pose Estimation and Discrete Binning
The system SHALL compute Euler angles (yaw, pitch) for all matching faces and group them into 2D pose bins quantized to half a degree (0.5°).

#### Scenario: Quantization to half a degree
- **WHEN** face pose estimation yields yaw = 12.34° and pitch = -5.67°
- **THEN** the face is assigned to the discrete pose bin `(12.5, -5.5)`

#### Scenario: Non-empty bins aggregation
- **WHEN** poses are computed for all faces
- **THEN** only pose bins containing at least one face are retained for distribution balancing and threshold calculations

### Requirement: Percentile Cutoff and Pruning Selection
The system SHALL calculate a maximum face threshold across all non-empty pose bins using a user-specified percentile (defaulting to 50.0%) and select excess faces randomly for removal.

#### Scenario: Default 50th percentile (median) cutoff
- **WHEN** user runs `balance-poses` without specifying `--percentile`
- **THEN** system calculates the 50th percentile of face counts across all populated pose bins, rounds to the nearest integer (minimum 1), and marks faces exceeding this threshold for pruning

#### Scenario: Custom percentile cutoff
- **WHEN** user specifies `--percentile 75.0`
- **THEN** system calculates the 75th percentile of face counts as the retention threshold

#### Scenario: Random face selection
- **WHEN** a pose bin contains more faces than the calculated threshold
- **THEN** system randomly selects exactly `count - threshold` faces from that bin for removal

### Requirement: Dry-Run Execution
The system SHALL support a `--dry-run` (`-d`) flag that executes all pose estimations, cutoff calculations, logging, and optional plot generation without deleting any image files or writing changes to the alignments file.

#### Scenario: Dry-run execution
- **WHEN** user passes `--dry-run`
- **THEN** system logs how many faces would be pruned, generates the plot file if requested, and leaves all face PNG files and the `.fsa` file completely untouched

### Requirement: Distribution Plot Export
The system SHALL support an optional `--plot-file` (`-P`) argument to save a graphical bar chart showing the sorted pose distribution and cutoff threshold.

#### Scenario: Plot generation specified
- **WHEN** user passes `--plot-file /path/to/pose_distribution.png`
- **THEN** system generates a bar chart sorted descending by face count, displays retained versus pruned counts, draws a horizontal threshold line, labels key X-axis ticks with 1-based integer bin ranks (e.g. 10, 20, 30... or 50, 100, 150...) horizontally, and saves the image to the specified path

#### Scenario: Plot generation omitted
- **WHEN** user does not provide `--plot-file`
- **THEN** no plot image is created and execution continues without Matplotlib figure rendering

### Requirement: Synchronized Pruning and Metadata Reindexing
The system SHALL delete pruned face image files from disk, remove their records from the alignments file, update EXIF metadata of remaining faces, and perform targeted renaming only on files whose frame face index changed.

#### Scenario: Applying balancing changes
- **WHEN** `balance-poses` runs without `--dry-run` and faces are selected for pruning
- **THEN** pruned `.png` files are deleted from the faces folder, corresponding entries are removed from `alignments.fsa`, remaining face PNG `iTXt` headers are updated for shifted face indices, and only files whose frame face index actually changed are renamed to reflect consecutive indices (skipping self-renames where source and destination filenames match)
