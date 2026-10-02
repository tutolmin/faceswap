# Poses

Calculates the yaw/pitch pose of every face in an alignments file and writes a document
describing which orientations were genuinely observed and which were interpolated between
samples.

The output is intended for filtering faces during training or extraction: poses the source
never showed do not need to be synthesised.

## Running

```bash
python tools.py poses -a /path/to/alignments.fsa
```

By default this writes `<alignments file>_pose.json` alongside the alignments file. If
`-a` points at a file that does not exist, `alignments.fsa` or `<video>_alignments.fsa` is
searched for alongside it, so a single video only needs one field filled in.

The same tool is available from the GUI under **Tools → Poses**.

### Options

| Option | Default | Description |
|---|---|---|
| `-a`, `--alignments-file` | required | Alignments file (`.fsa`) to read |
| `-o`, `--output` | `<alignments>_pose.json` | Json document to write |
| `-b`, `--bin-size` | `5.0` | Heatmap cell size, in degrees |
| `-y`, `--yaw-range` | `90.0` | Yaw axis extent, in degrees |
| `-p`, `--pitch-range` | `90.0` | Pitch axis extent, in degrees |
| `-n`, `--min-count` | `1` | Faces a cell must hold to count as observed |
| `-f`, `--min-fraction` | `0.01` | Fraction of all faces a cell must hold to be observed |
| `-r`, `--region` | `close` | `none`, `close` or `hull` |
| `-g`, `--max-gap` | `10.0` | Largest empty span `close` bridges, in degrees |
| `-P`, `--plot` | — | Write a png of the heatmap |
| `--plot-dpi` | `150` | Resolution for `--plot` |
| `-c`, `--colormap` | `magma` | Colormap for `--plot` |
| `--show` | `False` | Open interactive threshold/gap sliders |

`--plot` needs matplotlib and wins over `--show`, which additionally needs an interactive
display.

### Regions

- `none` — only the poses that were actually observed
- `close` — observed poses plus gaps of up to `--max-gap` degrees
- `hull` — the convex hull of the observed poses

## Output

The document holds the raw `counts` histogram, the `covered` mask, the `thresholds` and
`region` that produced it, and `stats` including `observed_cells`, `covered_cells` and
`gap_fill_cells`. Read `covered`, not `counts`: covered cells with a count of `0` are
interpolated.

## Tests

```bash
FACESWAP_BACKEND=cpu KERAS_BACKEND=torch KERAS_TORCH_DEVICE=CPU py.test -v tests/tools/poses/
```