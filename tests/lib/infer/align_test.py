#!/usr/bin python3
""" Pytest unit tests for the pose filter integration with
:class:`lib.infer.align.AlignedFilter` """
from __future__ import annotations
import os
import typing as T

import cv2
import numpy as np
import pytest
import pytest_mock

from lib.logger import log_setup

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from lib.align.constants import MEAN_FACE, LandmarkType  # noqa: E402
from lib.align.pose import _CORE_LMS, get_camera_matrix  # noqa: E402
from lib.infer.align import AlignedFilter  # noqa: E402
from lib.infer.objects import ExtractBatch, ExtractBatchAligned  # noqa: E402
from lib.infer.pose_filter import PoseCoverage, rotation_pitch_yaw  # noqa: E402
from tools.poses.grid import GridSpec, Heatmap, Region, Thresholds  # noqa: E402
from tools.poses.sampler import PoseData  # noqa: E402
from tools.poses.store import HeatmapStore  # noqa: E402

# pylint:disable=protected-access

if T.TYPE_CHECKING:
    import numpy.typing as npt

_SOURCE = {"alignments": "/videos/target_alignments.fsa",
           "alignments_version": 2.4,
           "frames": 3}


def _landmarks(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> npt.NDArray[np.float32]:
    """Generate a valid 68 point landmark set for a face at the given pose

    Parameters
    ----------
    yaw
        The yaw to generate the landmarks for
    pitch
        The pitch to generate the landmarks for
    roll
        The roll to generate the landmarks for

    Returns
    -------
    :class:`numpy.ndarray`
        The generated (68, 2) landmarks
    """
    rotation = cv2.Rodrigues(np.array([pitch, yaw, roll], dtype="float64"))[0]
    points = MEAN_FACE[LandmarkType.LM_3D_26].astype("float64") @ rotation.T
    projected = cv2.projectPoints(points,
                                  np.zeros((3, 1)),
                                  np.array([[0.0], [0.0], [-300.0]]),
                                  get_camera_matrix(),
                                  np.zeros((4, 1)))[0].squeeze()[..., :2]
    retval = np.zeros((68, 2), dtype="float64")
    retval[_CORE_LMS] = projected
    for idx in range(68):
        if idx not in set(_CORE_LMS.tolist()):
            retval[idx] = retval[_CORE_LMS[np.argmin(np.abs(_CORE_LMS - idx))]]
    return T.cast("npt.NDArray[np.float32]",
                  (retval * 200.0 + np.array([256.0, 256.0])).astype("float32"))


def _actual_pose(landmarks: npt.NDArray[np.float32]) -> tuple[float, float]:
    """The (yaw, pitch) that :func:`~lib.infer.pose_filter.rotation_pitch_yaw` solves for
    the given landmarks

    Parameters
    ----------
    landmarks
        The (68, 2) frame space landmarks

    Returns
    -------
    tuple
        The (yaw, pitch), in degrees
    """
    aligned = ExtractBatchAligned(landmarks=landmarks[None],
                                  landmark_type=LandmarkType.LM_2D_68)
    pitch, yaw = rotation_pitch_yaw(aligned.rotation)
    return float(yaw[0]), float(pitch[0])


def _pose_doc(file_path: str, poses: list[tuple[float, float]]) -> None:
    """Save a pose document covering exactly the given `(yaw, pitch)` cells

    Parameters
    ----------
    file_path
        The path to save the document to
    poses
        The (yaw, pitch) pairs to cover with the ``none`` region strategy
    """
    yaw = np.array([item[0] for item in poses], dtype="float32")
    pitch = np.array([item[1] for item in poses], dtype="float32")
    pose_data = PoseData(yaw=yaw, pitch=pitch, roll=np.zeros(len(poses), dtype="float32"),
                         frames=[f"frame_{idx:05d}.png" for idx in range(len(poses))],
                         faces_total=len(poses), faces_skipped=0)
    heatmap = Heatmap(GridSpec(),
                      Thresholds(min_count=1, min_fraction=0.0),
                      Region(region="none", max_gap=10.0))
    heatmap.add(yaw, pitch)
    store = HeatmapStore(file_path)
    store.save(store.build(heatmap, pose_data, _SOURCE))


class TestAlignedFilterPose:
    """ Test the pose filter integration in :class:`~lib.infer.align.AlignedFilter` """
    @pytest.fixture
    def config(self, mocker: pytest_mock.MockerFixture) -> pytest_mock.MockerFixture:
        """ Fixture that disables all non pose aligned filter options

        Parameters
        ----------
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects

        Returns
        -------
        :class:`pytest_mock.MockerFixture`
            The mocker fixture
        """
        mocker.patch("plugins.extract.extract_config.aligner_features", return_value=None)
        mocker.patch("plugins.extract.extract_config.aligner_min_scale", return_value=0.0)
        mocker.patch("plugins.extract.extract_config.aligner_max_scale", return_value=0.0)
        mocker.patch("plugins.extract.extract_config.aligner_distance", return_value=0.0)
        mocker.patch("plugins.extract.extract_config.aligner_roll", return_value=0.0)
        mocker.patch("plugins.extract.extract_config.pose_filter", return_value="")
        return mocker

    @pytest.fixture
    def inside(self) -> list[npt.NDArray[np.float32]]:
        """ Fixture for landmark sets whose solved pose is inside the generated document

        Returns
        -------
        list
            The (68, 2) landmark sets
        """
        return [_landmarks(yaw=yaw) for yaw in (-30.0, -15.0, 0.0, 15.0, 30.0)]

    @pytest.fixture
    def doc_file(self, tmp_path: str, inside: list[npt.NDArray[np.float32]]) -> str:
        """ Fixture for a pose document covering the inside faces' solved poses

        Parameters
        ----------
        tmp_path: str
            pytest temporary path
        inside
            The landmark sets to cover

        Returns
        -------
        str
            The full path to the pose document
        """
        retval = os.path.join(tmp_path, "target_alignments_pose.json")
        _pose_doc(retval, [_actual_pose(item) for item in inside])
        return retval

    @pytest.fixture
    def outside(self, doc_file: str) -> list[npt.NDArray[np.float32]]:
        """ Fixture for landmark sets whose solved pose is *not* covered by the document

        Parameters
        ----------
        doc_file: str
            The full path to the pose document

        Returns
        -------
        list
            The (68, 2) landmark sets
        """
        coverage = PoseCoverage(doc_file)
        retval = []
        for yaw in (-75.0, -60.0, -45.0, 45.0, 60.0, 75.0):
            landmarks = _landmarks(yaw=yaw)
            pitch, yaw_actual = rotation_pitch_yaw(
                ExtractBatchAligned(landmarks=landmarks[None],
                                    landmark_type=LandmarkType.LM_2D_68).rotation)
            if not coverage.contains(yaw_actual[0], pitch[0])[0]:
                retval.append(landmarks)
        assert retval, "No candidate faces solved to a pose outside the covered region"
        return retval

    @staticmethod
    def _make_batch(landmarks: list[npt.NDArray[np.float32]]) -> ExtractBatch:
        """Create an :class:`lib.infer.objects.ExtractBatch` with LM_2D_68 landmarks

        Parameters
        ----------
        landmarks
            The (68, 2) landmark sets for the batch

        Returns
        -------
        :class:`lib.infer.objects.ExtractBatch`
            The created batch
        """
        batch = ExtractBatch()
        count = len(landmarks)
        batch.bboxes = np.zeros((count, 4), dtype=np.int32)
        batch.frame_ids = np.zeros((count, ), dtype=np.int32)
        batch.landmarks = np.asarray(landmarks, dtype="float32")
        batch.landmark_type = LandmarkType.LM_2D_68
        return batch

    # << INIT >> #

    def test_init_no_pose_file(self, config: pytest_mock.MockerFixture) -> None:
        """ Test that without a pose file no reader is constructed

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        filters = AlignedFilter(True)
        assert filters._pose is None
        assert filters.enabled

    def test_init_pose_file_before_filters_enabled(
            self,
            config: pytest_mock.MockerFixture,
            doc_file: str,
            caplog: pytest.LogCaptureFixture) -> None:
        """ Test that a pose file is ignored, with a warning, when filters are disabled

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        caplog.set_level("WARNING")
        filters = AlignedFilter(False, doc_file)
        assert filters._pose is None
        assert any("aligner filters are disabled" in msg for msg in caplog.messages)

    def test_init_bad_pose_file_disables_only_pose(
            self,
            config: pytest_mock.MockerFixture,
            tmp_path: str,
            caplog: pytest.LogCaptureFixture) -> None:
        """ Test that a bad pose file disables only the pose filter with a warning

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        tmp_path: str
            pytest temporary path
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        caplog.set_level("WARNING")
        missing = os.path.join(tmp_path, "missing.json")
        filters = AlignedFilter(True, missing)
        assert filters._pose is None
        assert filters.enabled
        assert any("Disabling pose filter" in msg for msg in caplog.messages)

    # << FILTERING >> #

    def test_filter_pose_drops_outside_faces(self,
                                             config: pytest_mock.MockerFixture,
                                             doc_file: str,
                                             inside: list[npt.NDArray[np.float32]],
                                             outside: list[npt.NDArray[np.float32]]) -> None:
        """ Test that faces outside the covered region are removed from the batch

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        inside
            The landmark sets whose pose is inside the document
        outside
            The landmark sets whose pose is outside the document
        """
        filters = AlignedFilter(True, doc_file)
        batch = self._make_batch(inside + outside)
        filters(batch)
        assert batch.landmarks is not None
        assert batch.landmarks.shape[0] == len(inside)
        assert filters._counts["pose"] == len(outside)

    def test_filter_pose_keeps_inside_faces(self,
                                            config: pytest_mock.MockerFixture,
                                            doc_file: str,
                                            inside: list[npt.NDArray[np.float32]]) -> None:
        """ Test that faces inside the covered region survive untouched

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        inside
            The landmark sets whose pose is inside the document
        """
        filters = AlignedFilter(True, doc_file)
        batch = self._make_batch(inside)
        assert batch.landmarks is not None
        original = batch.landmarks.copy()
        filters(batch)
        assert batch.landmarks is not None
        assert batch.landmarks.shape[0] == len(inside)
        np.testing.assert_array_equal(batch.landmarks, original)

    def test_filter_pose_no_mutation_when_all_inside(
            self,
            config: pytest_mock.MockerFixture,
            doc_file: str,
            inside: list[npt.NDArray[np.float32]],
            mocker: pytest_mock.MockerFixture) -> None:
        """ Test that no masking occurs when every face is inside the region

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        inside
            The landmark sets whose pose is inside the document
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        filters = AlignedFilter(True, doc_file)
        batch = self._make_batch(inside)
        apply_mask = mocker.patch.object(batch, "apply_mask")
        filters(batch)
        apply_mask.assert_not_called()
        assert filters._counts["pose"] == 0

    def test_call_without_pose_file_is_unchanged(
            self,
            config: pytest_mock.MockerFixture,
            inside: list[npt.NDArray[np.float32]],
            mocker: pytest_mock.MockerFixture) -> None:
        """ Test the regression guard: no pose file means no pose filtering occurs

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        inside
            The landmark sets
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        filters = AlignedFilter(True)
        batch = self._make_batch(inside)
        contains = mocker.patch.object(filters, "_filter_pose", wraps=filters._filter_pose)
        filters(batch)
        contains.assert_not_called()
        assert filters._counts["pose"] == 0
        assert batch.landmarks is not None
        assert batch.landmarks.shape[0] == len(inside)

    def test_output_counts_includes_pose(self,
                                         config: pytest_mock.MockerFixture,
                                         doc_file: str,
                                         inside: list[npt.NDArray[np.float32]],
                                         outside: list[npt.NDArray[np.float32]],
                                         caplog: pytest.LogCaptureFixture) -> None:
        """ Test that the filter info line names ``Pose`` when faces were dropped

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        inside
            The landmark sets whose pose is inside the document
        outside
            The landmark sets whose pose is outside the document
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        filters = AlignedFilter(True, doc_file)
        filters(self._make_batch(inside + outside))
        caplog.set_level("INFO")
        filters.output_counts()
        info = [msg for msg in caplog.messages if "[Align filter]" in msg]
        assert info
        assert f"Pose: {len(outside)}" in info[-1]

    def test_pose_filter_requires_68_landmarks(
            self,
            config: pytest_mock.MockerFixture,
            doc_file: str,
            inside: list[npt.NDArray[np.float32]],
            mocker: pytest_mock.MockerFixture) -> None:
        """ Test that the landmark type guard prevents any pose lookup for LM_2D_4

        Parameters
        ----------
        config: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        doc_file: str
            The full path to the pose document
        inside
            The landmark sets
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        filters = AlignedFilter(True, doc_file)
        batch = self._make_batch(inside)
        batch.landmark_type = LandmarkType.LM_2D_4
        conversion = mocker.patch("lib.infer.align.rotation_pitch_yaw")
        filters(batch)
        conversion.assert_not_called()
        assert filters._counts["pose"] == 0
        assert batch.landmarks is not None
        assert batch.landmarks.shape[0] == len(inside)
