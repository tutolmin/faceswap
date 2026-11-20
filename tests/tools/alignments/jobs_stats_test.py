#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.alignments.jobs_stats` """
from __future__ import annotations

from argparse import Namespace
from unittest.mock import MagicMock

import numpy as np

from lib.align.constants import LandmarkType, MEAN_FACE
from lib.align.objects import AlignmentsEntry, FileAlignments, MaskAlignmentsFile
from lib.logger import log_setup

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from tools.alignments.jobs_stats import Stats  # noqa:E402


def _make_dummy_landmarks(scale: float = 1.0) -> np.ndarray:
    """ Generate valid 68-point landmarks scaled around a face template. """
    base_51 = MEAN_FACE[LandmarkType.LM_2D_51]
    lms = np.zeros((68, 2), dtype=np.float32)
    lms[17:] = base_51 * (150.0 * scale) + 300.0
    return lms


def _make_mock_alignments(faces_data: list[list[dict]]) -> MagicMock:
    """ Create a mock AlignmentData object with specified frames and faces. """
    mock_align = MagicMock()
    data: dict[str, AlignmentsEntry] = {}

    total_faces = 0
    for frame_idx, faces_list in enumerate(faces_data):
        frame_name = f"frame_{frame_idx:04d}.png"
        alignments_faces: list[FileAlignments] = []
        for f in faces_list:
            total_faces += 1
            mask_dict = {}
            if "masks" in f:
                for m_name, (size, centering) in f["masks"].items():
                    mask_dict[m_name] = MaskAlignmentsFile(
                        mask=b"",
                        affine_matrix=np.eye(3, dtype=np.float32)[:2],
                        interpolator=1,
                        stored_size=size,
                        stored_centering=centering
                    )
            scale = f.get("scale", 1.0)
            lms = f["landmarks"] if "landmarks" in f else _make_dummy_landmarks(scale)
            alignments_faces.append(FileAlignments(
                x=f.get("x", 100),
                y=f.get("y", 100),
                w=f.get("w", 200),
                h=f.get("h", 200),
                landmarks_xy=lms,
                mask=mask_dict
            ))
        data[frame_name] = AlignmentsEntry(faces=alignments_faces)

    mock_align.data = data
    mock_align.frames_count = len(faces_data)
    mock_align.faces_count = total_faces
    mock_align.file = "/mock/path/alignments.fsa"
    mock_align.version = 2.4
    return mock_align


def test_stats_empty_alignments() -> None:
    """ Test compile_stats with zero frames and zero faces. """
    mock_align = _make_mock_alignments([])
    stats_job = Stats(mock_align, Namespace(job="stats"))
    stats = stats_job.compile_stats()

    assert stats["frames"]["total"] == 0
    assert stats["faces"]["total"] == 0
    assert stats["frames"]["no_faces"] == 0
    assert stats["masks"] == {}
    assert stats["sizes"] == {}

    # Check output_stats runs without error
    stats_job.output_stats(stats)


def test_stats_no_faces_in_frames() -> None:
    """ Test compile_stats when frames exist but contain no faces. """
    mock_align = _make_mock_alignments([[], [], []])
    stats_job = Stats(mock_align, Namespace(job="stats"))
    stats = stats_job.compile_stats()

    assert stats["frames"]["total"] == 3
    assert stats["faces"]["total"] == 0
    assert stats["frames"]["no_faces"] == 3
    assert stats["frames"]["single_face"] == 0
    assert stats["frames"]["multi_faces"] == 0
    assert stats["sizes"] == {}


def test_stats_face_metrics_and_masks() -> None:
    """ Test face metrics, mask summaries, and bucket calculations. """
    frames_data = [
        # Frame 0: 1 small face (scale 0.5, bbox 150)
        [{"w": 150, "h": 150, "scale": 0.5,
          "masks": {"components": (128, "face")}}],
        # Frame 1: 1 medium face (scale 1.0, bbox 300)
        [{"w": 300, "h": 300, "scale": 1.0,
          "masks": {"components": (128, "face"),
                    "bisenet-fp": (256, "head")}}],
        # Frame 2: 2 faces (1 large scale 1.5 bbox 450, 1 extreme scale 2.0 bbox 600)
        [{"w": 450, "h": 450, "scale": 1.5,
          "masks": {"bisenet-fp": (256, "head")}},
         {"w": 600, "h": 600, "scale": 2.0}],
        # Frame 3: 0 faces
        []
    ]

    mock_align = _make_mock_alignments(frames_data)
    stats_job = Stats(mock_align, Namespace(job="stats"))
    stats = stats_job.compile_stats()

    assert stats["frames"]["total"] == 4
    assert stats["faces"]["total"] == 4
    assert stats["frames"]["no_faces"] == 1
    assert stats["frames"]["single_face"] == 2
    assert stats["frames"]["multi_faces"] == 1
    assert stats["frames"]["max_faces_in_frame"] == 2

    # Masks verification
    assert "components" in stats["masks"]
    assert stats["masks"]["components"]["count"] == 2
    assert stats["masks"]["components"]["stored_size"] == 128
    assert stats["masks"]["components"]["centering"] == "face"

    assert "bisenet-fp" in stats["masks"]
    assert stats["masks"]["bisenet-fp"]["count"] == 2
    assert stats["masks"]["bisenet-fp"]["stored_size"] == 256
    assert stats["masks"]["bisenet-fp"]["centering"] == "head"

    assert stats["faces"]["no_mask_count"] == 1  # 4th face has no mask

    # Size metrics verification
    sizes = stats["sizes"]
    assert "roi" in sizes
    assert "bbox" in sizes
    assert sizes["bbox"]["min"] == 150
    assert sizes["bbox"]["max"] == 600
    assert sizes["roi"]["min"] < sizes["roi"]["max"]
    assert "buckets" in sizes
    assert "< 256" in sizes["buckets"]
    assert "256 - 384" in sizes["buckets"]
    assert "384 - 512" in sizes["buckets"]
    assert "> 512" in sizes["buckets"]
    assert "recommendation" in sizes

    # Test output_stats and process
    stats_job.process()


def test_stats_fallback_without_landmarks() -> None:
    """ Test fallback to bounding box size when landmarks are absent or None. """
    mock_align = _make_mock_alignments([
        [{"w": 320, "h": 340, "landmarks": None}]
    ])
    stats_job = Stats(mock_align, Namespace(job="stats"))
    stats = stats_job.compile_stats()

    assert stats["faces"]["total"] == 1
    sizes = stats["sizes"]
    assert sizes["bbox"]["max"] == 340
    # Fallback uses max(w, h)
    assert sizes["roi"]["max"] == 340.0


def test_stats_tool_end_to_end_and_immutability(tmp_path) -> None:
    """ Test end-to-end execution of the stats job via Alignments tool and verify immutability. """
    from lib.serializer import get_serializer
    from tools.alignments.alignments import Alignments as AlignmentsTool

    fsa_file = tmp_path / "alignments.fsa"
    serializer = get_serializer("compressed")
    face = FileAlignments(x=10, y=20, w=250, h=250, landmarks_xy=_make_dummy_landmarks(1.0))
    entry = AlignmentsEntry(faces=[face])
    serializer.save(str(fsa_file), {
        "__meta__": {"version": 2.4},
        "__data__": {"frame_0001.png": entry.to_dict()}
    })

    # Read file content and mtime
    with open(fsa_file, "rb") as f:
        before_bytes = f.read()
    before_mtime = fsa_file.stat().st_mtime_ns

    # Run alignments tool with job="stats"
    args = Namespace(
        job="stats",
        alignments_file=str(fsa_file),
        faces_dir=None,
        frames_dir=None,
        batch_mode=False,
        output="console",
        aggregate=False
    )
    tool = AlignmentsTool(args)
    tool.process()

    # Verify file was not modified
    with open(fsa_file, "rb") as f:
        after_bytes = f.read()
    after_mtime = fsa_file.stat().st_mtime_ns

    assert before_bytes == after_bytes
    assert before_mtime == after_mtime


def test_serialization_compatibility_dataclass_dict(tmp_path) -> None:
    """ Verify that alignments saved with FaceSwap can be deserialized strictly via DataclassDict
    without unexpected keys or schema violations. """
    from lib.serializer import get_serializer

    fsa_file = tmp_path / "alignments.fsa"
    serializer = get_serializer("compressed")

    # Construct standard entry
    face = FileAlignments(
        x=15, y=25, w=220, h=220,
        landmarks_xy=_make_dummy_landmarks(1.2),
        mask={"components": MaskAlignmentsFile(
            mask=b"\x78\x9c\x03\x00\x00\x00\x00\x01",
            affine_matrix=np.eye(3, dtype=np.float32)[:2],
            interpolator=1,
            stored_size=128,
            stored_centering="face"
        )}
    )
    raw_entry = AlignmentsEntry(faces=[face]).to_dict()

    serializer.save(str(fsa_file), {
        "__meta__": {"version": 2.4},
        "__data__": {"test_001.png": raw_entry}
    })

    # Strict load through _IO
    loaded_data = serializer.load(str(fsa_file))
    alignments_dict = loaded_data["__data__"]

    # Simulating older/strict from_dict parse
    parsed_entry = AlignmentsEntry.from_dict(alignments_dict["test_001.png"])
    assert len(parsed_entry.faces) == 1
    assert parsed_entry.faces[0].w == 220
    assert "components" in parsed_entry.faces[0].mask
