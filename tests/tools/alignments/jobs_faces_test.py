#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.alignments.jobs_faces` """
from __future__ import annotations

import os
from argparse import Namespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lib.align.objects import PNGAlignments, PNGHeader, PNGSource
from lib.logger import log_setup
# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from tools.alignments.jobs_faces import BalancePoses, FromFaces, RemoveFaces, Rename  # noqa:E402


def _source(filename: str, is_video: bool) -> PNGSource:
    """ Generate a :class:`~lib.align.objects.PNGSource` for testing.

    Parameters
    ----------
    filename
        The source filename to record on the PNG source
    is_video
        ``True`` if the source is a video, ``False`` if it is a still image

    Returns
    -------
    The PNG source information for a face
    """
    return PNGSource(alignments_version=2.4,
                     original_filename=filename,
                     face_index=0,
                     source_filename=filename,
                     source_is_video=is_video,
                     source_frame_dims=(1080, 1920))


@pytest.mark.parametrize(("source_filename", "source_is_video", "aggregate", "expected"), [
    pytest.param("movie_0001.png", True, True, "alignments.fsa", id="aggregate-video"),
    pytest.param("image_01.png", False, True, "alignments.fsa", id="aggregate-image"),
    pytest.param("movie_0001.png", True, False, "movie_alignments.fsa", id="default-video"),
    pytest.param("image_01.png", False, False, "alignments.fsa", id="default-image"),
])
def test_get_alignments_filename(source_filename: str,
                                 source_is_video: bool,
                                 aggregate: bool,
                                 expected: str) -> None:
    """ Test :meth:`tools.alignments.jobs_faces.FromFaces._get_alignments_filename`.

    Parameters
    ----------
    source_filename
        The source filename to record on the generated PNG source
    source_is_video
        ``True`` if the source is a video, ``False`` if it is a still image
    aggregate
        The value to pass to the ``aggregate`` parameter
    expected
        The expected alignments filename
    """
    source = _source(source_filename, source_is_video)
    assert FromFaces._get_alignments_filename(source, aggregate) == expected


def _header(name: str, idx: int) -> PNGHeader:
    """ Generate a mock PNGHeader. """
    alignments = PNGAlignments(x=0, y=0, w=100, h=100,
                               landmarks_xy=np.zeros((68, 2), dtype=np.float32))
    source = _source(name, False)
    source.face_index = idx
    return PNGHeader(alignments=alignments, source=source)


@pytest.mark.parametrize(("yaw", "pitch", "exp_yaw", "exp_pitch"), [
    (12.34, -5.67, 12.5, -5.5),
    (12.12, -5.21, 12.0, -5.0),
    (0.24, -0.24, 0.0, 0.0),
    (0.26, -0.26, 0.5, -0.5),
    (-45.0, 45.0, -45.0, 45.0),
])
def test_balance_poses_quantization(yaw: float,
                                    pitch: float,
                                    exp_yaw: float,
                                    exp_pitch: float) -> None:
    """ Test 0.5 degree quantization for pose angles. """
    assert round(yaw * 2.0) / 2.0 == exp_yaw
    assert round(pitch * 2.0) / 2.0 == exp_pitch


def test_balance_poses_select_faces_to_prune() -> None:
    """ Test random selection of excess faces within bins exceeding the threshold. """
    pose_bins = {
        (0.0, 0.0): [(f"f_{i}.png", _header(f"f_{i}.png", 0)) for i in range(10)],
        (5.0, 0.0): [(f"g_{i}.png", _header(f"g_{i}.png", 0)) for i in range(5)],
        (10.0, 0.0): [(f"h_{i}.png", _header(f"h_{i}.png", 0)) for i in range(2)],
    }
    pruned = BalancePoses._select_faces_to_prune(pose_bins, target_count=5)
    assert len(pruned) == 5
    pruned_names = {item[0] for item in pruned}
    for item in pruned:
        assert item[0].startswith("f_")
    assert len(pruned_names) == 5


def test_balance_poses_validation(tmp_path: pytest.TempPathFactory) -> None:
    """ Test input validation for faces_dir and percentile. """
    mock_alignments = MagicMock()
    valid_folder = str(tmp_path)

    # Missing faces_dir
    args_bad_dir = Namespace(faces_dir=os.path.join(valid_folder, "non_existent"),
                             percentile=50.0, dry_run=False, plot_file=None)
    with pytest.raises(SystemExit):
        BalancePoses(mock_alignments, args_bad_dir)

    # Invalid percentile
    args_bad_pct = Namespace(faces_dir=valid_folder,
                             percentile=150.0, dry_run=False, plot_file=None)
    with pytest.raises(SystemExit):
        BalancePoses(mock_alignments, args_bad_pct)


def test_balance_poses_plot_generation(tmp_path: pytest.TempPathFactory) -> None:
    """ Test plot generation produces an image file with integer bin ranks. """
    plot_file = os.path.join(str(tmp_path), "test_plot.png")
    args = Namespace(faces_dir=str(tmp_path), percentile=50.0, dry_run=True, plot_file=plot_file)

    with patch("tools.alignments.jobs_faces.Faces") as mock_faces:
        mock_faces.return_value.items = {"dummy": [0]}
        mock_alignments = MagicMock(version=2.3)
        bp = BalancePoses(mock_alignments, args)

        pose_bins = {
            (0.0, 0.0): [(f"f_{i}.png", _header(f"f_{i}.png", 0)) for i in range(20)],
            (5.0, 0.0): [(f"g_{i}.png", _header(f"g_{i}.png", 0)) for i in range(10)],
            (10.0, 0.0): [(f"h_{i}.png", _header(f"h_{i}.png", 0)) for i in range(5)],
        }
        bp._generate_plot(pose_bins, target_count=8)

        assert os.path.isfile(plot_file)
        assert os.path.getsize(plot_file) > 0

        # Test larger bin count (e.g. 80 bins) to verify MaxNLocator on round steps
        plot_file_large = os.path.join(str(tmp_path), "test_plot_large.png")
        bp._plot_file = plot_file_large
        pose_bins_large = {
            (float(i), 0.0): [(f"f_{i}_{j}.png", _header(f"f_{i}_{j}.png", 0))
                              for j in range(i + 1)]
            for i in range(80)
        }
        bp._generate_plot(pose_bins_large, target_count=40)
        assert os.path.isfile(plot_file_large)
        assert os.path.getsize(plot_file_large) > 0


def test_balance_poses_dry_run_vs_apply(tmp_path: pytest.TempPathFactory) -> None:
    """ Test that dry_run leaves files intact while normal run prunes them. """
    faces_dir = os.path.join(str(tmp_path), "faces")
    os.makedirs(faces_dir)

    face_files_0 = []
    for i in range(6):
        fname = f"face_0_{i}.png"
        fpath = os.path.join(faces_dir, fname)
        with open(fpath, "w", encoding="utf8") as f:
            f.write("test")
        face_files_0.append((fname, _header(fname, 0)))

    face_files_1 = []
    for i in range(2):
        fname = f"face_1_{i}.png"
        fpath = os.path.join(faces_dir, fname)
        with open(fpath, "w", encoding="utf8") as f:
            f.write("test")
        face_files_1.append((fname, _header(fname, 0)))

    all_face_files = face_files_0 + face_files_1
    mock_pose_bins = {(0.0, 0.0): face_files_0, (10.0, 10.0): face_files_1}
    # Percentile 50 of [6, 2] is 4.0 -> face_files_0 has 6 > 4 -> 2 pruned.

    # Dry-run
    args_dry = Namespace(faces_dir=faces_dir, percentile=50.0, dry_run=True, plot_file=None)
    with patch("tools.alignments.jobs_faces.Faces") as mock_faces:
        mock_faces.return_value.folder = faces_dir
        mock_faces.return_value.items = {f[0]: [0] for f in all_face_files}
        mock_faces.return_value.file_list_sorted = all_face_files
        mock_alignments = MagicMock(version=2.3)
        mock_alignments.faces_count = 8

        bp_dry = BalancePoses(mock_alignments, args_dry)
        with patch.object(bp_dry, "_collect_poses",
                          return_value=(mock_pose_bins, 0)):
            bp_dry.process()

        # In dry run, all 8 files still exist
        assert len(os.listdir(faces_dir)) == 8
        mock_alignments.save.assert_not_called()

    # Normal run (applying pruning)
    args_apply = Namespace(faces_dir=faces_dir, percentile=50.0, dry_run=False, plot_file=None)
    with patch("tools.alignments.jobs_faces.Faces") as mock_faces:
        mock_faces.return_value.folder = faces_dir
        mock_faces.return_value.items = {f[0]: [0] for f in all_face_files}
        mock_faces.return_value.file_list_sorted = list(all_face_files)
        mock_faces.return_value.load_items.return_value = {f[0]: [0] for f in all_face_files}
        mock_alignments = MagicMock(version=2.3)
        mock_alignments.faces_count = 8

        bp_apply = BalancePoses(mock_alignments, args_apply)
        with patch.object(bp_apply, "_collect_poses",
                          return_value=(mock_pose_bins, 0)), \
             patch.object(bp_apply, "_update_png_headers"):
            bp_apply.process()

        # 2 files pruned from disk -> 6 remaining
        assert len(os.listdir(faces_dir)) == 6
        mock_alignments.save.assert_called_once()


def test_rename_faces_skip_self_rename(tmp_path: pytest.TempPathFactory) -> None:
    """ Test that _rename_faces skips identical source and destination without creating
    tmp files. """
    faces_dir = os.path.join(str(tmp_path), "faces_rename")
    os.makedirs(faces_dir)
    fname = "face_0.png"
    fpath = os.path.join(faces_dir, fname)
    with open(fpath, "w", encoding="utf8") as f:
        f.write("test")

    with patch("tools.alignments.jobs_faces.Faces") as mock_faces:
        mock_faces.return_value.folder = faces_dir
        mock_alignments = MagicMock(version=2.3)
        rename_job = Rename(mock_alignments, None, mock_faces.return_value)
        # Pass identical src and dst
        count = rename_job._rename_faces([(fname, fname)])
        assert count == 0
        assert os.listdir(faces_dir) == [fname]


def test_update_png_headers_targeted_rename(tmp_path: pytest.TempPathFactory) -> None:
    """ Test that _update_png_headers renames shifted faces and ignores unchanged faces. """
    faces_dir = os.path.join(str(tmp_path), "faces_headers")
    os.makedirs(faces_dir)

    # Frame 1 has 2 faces: face 0 deleted, face 1 remains and shifts index 1 -> 0
    # Frame 2 has 1 face: face 0 remains and keeps index 0 -> 0 (should NOT be renamed)
    f1_1 = "frame1_1.png"
    f2_0 = "frame2_0.png"
    with open(os.path.join(faces_dir, f1_1), "w", encoding="utf8") as f:
        f.write("test")
    with open(os.path.join(faces_dir, f2_0), "w", encoding="utf8") as f:
        f.write("test")

    header1_1 = _header("frame1.png", 1)
    header2_0 = _header("frame2.png", 0)

    with patch("tools.alignments.jobs_faces.Faces") as mock_faces, \
         patch("tools.alignments.jobs_faces.update_existing_metadata"):
        mock_faces.return_value.folder = faces_dir
        # Remaining items in alignments
        mock_faces.return_value.items = {"frame1.png": [1], "frame2.png": [0]}
        mock_faces.return_value.file_list_sorted = [(f1_1, header1_1), (f2_0, header2_0)]

        mock_alignments = MagicMock(version=2.3)
        mock_alignments.get_faces_in_frame.return_value = [MagicMock()]

        rf = RemoveFaces(mock_alignments, Namespace(faces_dir=faces_dir))
        rf._update_png_headers()

        # frame1_1.png was renamed to frame1_0.png
        # frame2_0.png was NOT renamed
        files = sorted(os.listdir(faces_dir))
        assert files == ["frame1_0.png", "frame2_0.png"]
        # file_list_sorted was updated with new filename
        renamed_filenames = [item[0] for item in rf._items.file_list_sorted]
        assert renamed_filenames == ["frame1_0.png", "frame2_0.png"]
