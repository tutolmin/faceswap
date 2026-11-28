#!/usr/bin python3
""" Pytest unit tests for :mod:`scripts.fs_media` finalize and face size calculation """
from __future__ import annotations

import logging
from unittest.mock import MagicMock

import numpy as np

from lib.align.constants import LandmarkType, MEAN_FACE
from lib.align.objects import AlignmentsEntry, FileAlignments
from lib.logger import log_setup

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from scripts.fs_media import finalize, get_face_sizes  # noqa:E402


def _make_dummy_landmarks(scale: float = 1.0) -> np.ndarray:
    """ Generate valid 68-point landmarks scaled around a face template. """
    base_51 = MEAN_FACE[LandmarkType.LM_2D_51]
    lms = np.zeros((68, 2), dtype=np.float32)
    lms[17:] = base_51 * (150.0 * scale) + 300.0
    return lms


def test_finalize_without_faces(caplog) -> None:
    """ Test finalize when no faces were detected. """
    with caplog.at_level(logging.INFO):
        finalize(10, 0, False, face_sizes=None)
    assert "Images found:        10" in caplog.text
    assert "Faces detected:      0" in caplog.text
    assert "Face sizes" not in caplog.text


def test_finalize_with_tuple_face_sizes(caplog) -> None:
    """ Test finalize with tuple face sizes. """
    with caplog.at_level(logging.INFO):
        finalize(100, 85, False, face_sizes=(152.3, 310.8, 540.1))
    assert "Images found:        100" in caplog.text
    assert "Faces detected:      85" in caplog.text
    assert "Face sizes (pixels): min: 152, median: 311, max: 540" in caplog.text


def test_finalize_with_dict_face_sizes(caplog) -> None:
    """ Test finalize with dictionary face sizes and verify_output. """
    with caplog.at_level(logging.INFO):
        finalize(50, 40, True, face_sizes={"min": 180.0, "median": 290.0, "max": 460.0})
    assert "Faces detected:      40" in caplog.text
    assert "Face sizes (pixels): min: 180, median: 290, max: 460" in caplog.text
    assert "Multiple faces were detected" in caplog.text


def test_get_face_sizes_empty() -> None:
    """ Test get_face_sizes on empty or None alignments. """
    assert get_face_sizes(None) is None
    mock_align = MagicMock()
    mock_align.data = {}
    assert get_face_sizes(mock_align) is None


def test_get_face_sizes_with_data() -> None:
    """ Test get_face_sizes with populated face data. """
    mock_align = MagicMock()
    mock_align.data = {
        "frame_0001.png": AlignmentsEntry(faces=[
            FileAlignments(x=10, y=10, w=150, h=150, landmarks_xy=_make_dummy_landmarks(0.5)),
            FileAlignments(x=50, y=50, w=300, h=300, landmarks_xy=_make_dummy_landmarks(1.0))
        ]),
        "frame_0002.png": AlignmentsEntry(faces=[
            FileAlignments(x=100, y=100, w=500, h=500, landmarks_xy=_make_dummy_landmarks(1.8))
        ]),
        "frame_0003.png": AlignmentsEntry(faces=[])
    }
    result = get_face_sizes(mock_align)
    assert result is not None
    min_sz, med_sz, max_sz = result
    assert min_sz < med_sz < max_sz
    assert min_sz > 0


def test_get_face_sizes_fallback_without_landmarks() -> None:
    """ Test get_face_sizes fallback when landmarks are None. """
    mock_align = MagicMock()
    mock_align.data = {
        "frame_0001.png": AlignmentsEntry(faces=[
            FileAlignments(x=10, y=10, w=220, h=240, landmarks_xy=None)
        ])
    }
    result = get_face_sizes(mock_align)
    assert result is not None
    min_sz, med_sz, max_sz = result
    assert min_sz == med_sz == max_sz == 240.0
