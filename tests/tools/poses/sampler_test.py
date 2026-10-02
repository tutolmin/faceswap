#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.poses.sampler` """
from __future__ import annotations
import os
import typing as T

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import pytest_mock

from lib.logger import log_setup
from lib.utils import FaceswapError

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from lib.align import AlignedFace, LandmarkType  # noqa: E402
from lib.align.constants import MEAN_FACE, MAP_2D_68  # noqa: E402
from lib.align.pose import _CORE_LMS, get_camera_matrix  # noqa: E402
from tools.poses.sampler import (PoseData, PoseSampler,  # noqa: E402
                                 _SOLVABLE_LANDMARKS)

# pylint:disable=protected-access

if T.TYPE_CHECKING:
    from collections.abc import Generator

    import numpy.typing as npt

    from lib.align.objects import FileAlignments


def _landmarks(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> npt.NDArray[np.float32]:
    """Generate a valid 68 point landmark set for a face at the given pose

    The 26 core landmarks that :class:`lib.align.pose.PoseEstimate` solves against are projected
    from the mean 3D head, rotated into the requested pose. The remaining landmarks take the
    position of their nearest core point, as they take no part in the solve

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
    projected = cv2.projectPoints(points, np.zeros((3, 1)),
                                  np.array([[0.0], [0.0], [-300.0]]),
                                  get_camera_matrix(),
                                  np.zeros((4, 1)))[0].squeeze()[..., :2]
    landmarks = np.zeros((68, 2), dtype="float64")
    landmarks[_CORE_LMS] = projected
    for idx in range(68):
        if idx not in set(_CORE_LMS.tolist()):
            landmarks[idx] = landmarks[_CORE_LMS[np.argmin(np.abs(_CORE_LMS - idx))]]
    return T.cast("npt.NDArray[np.float32]",
                  (landmarks * 200.0 + np.array([256.0, 256.0])).astype("float32"))


def _landmarks_98() -> npt.NDArray[np.float32]:
    """Generate a valid 98 point landmark set

    The 68 point landmarks are expanded out to 98 points, with the extra points taking the
    position of the nearest mapped landmark

    Returns
    -------
    :class:`numpy.ndarray`
        The generated (98, 2) landmarks
    """
    landmarks = _landmarks(yaw=15.0)
    mapping = MAP_2D_68[LandmarkType.LM_2D_98]
    retval = np.zeros((98, 2), dtype="float32")
    retval[mapping] = landmarks
    for idx in range(98):
        if idx not in set(mapping):
            retval[idx] = retval[mapping[np.argmin(np.abs(np.array(mapping) - idx))]]
    return retval


def _face(landmarks: npt.NDArray[np.float32]) -> FileAlignments:
    """Create a mock alignments file entry holding the given landmarks

    Parameters
    ----------
    landmarks
        The landmarks for the face

    Returns
    :class:`lib.align.objects.FileAlignments`
        The mock face
    """
    return T.cast("FileAlignments", SimpleNamespace(landmarks_xy=landmarks))


class TestPoseSampler:
    """ Test for :class:`~tools.poses.sampler.PoseSampler` """
    @pytest.fixture
    def alignments_file(self, tmp_path: str) -> Generator[str, None, None]:
        """ Fixture for creating a dummy alignments file

        Parameters
        ----------
        tmp_path: str
            pytest temporary path to generate the file in

        Yields
        ------
        str
            Path to a dummy alignments file
        """
        retval = os.path.join(tmp_path, "target_alignments.fsa")
        with open(retval, "w", encoding="utf8") as f_file:
            f_file.write("test")
        yield retval
        os.remove(retval)

    @pytest.fixture
    def frames(self) -> list[tuple[str, list[FileAlignments], int, str]]:
        """ Fixture for the frames yielded by a mocked alignments file

        Yields
        ------
        list
            The frame name, faces, face count and frame full path for 2 frames
        """
        return [("frame_00000.png",
                 [_face(_landmarks(yaw=0.0)), _face(_landmarks(yaw=20.0))],
                 2,
                 os.path.join("/frames", "frame_00000.png")),
                ("frame_00001.png",
                 [_face(_landmarks(yaw=-20.0))],
                 1,
                 os.path.join("/frames", "frame_00001.png"))]

    @pytest.fixture
    def alignments(self,
                   alignments_file: str,
                   frames: list[tuple[str, list[FileAlignments], int, str]],
                   mocker: pytest_mock.MockerFixture) -> pytest_mock.MockerFixture:
        """ Fixture for mocking the :class:`lib.align.Alignments` class

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        frames
            The frames to be yielded by the mock
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects

        Returns
        -------
        :class:`pytest_mock.MockerFixture`
            The mocker fixture
        """
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=len(frames)))
        mocker.patch("tools.poses.sampler.Alignments.yield_faces", return_value=frames)
        mocker.patch("tools.poses.sampler.Alignments.file",
                     new_callable=lambda: mocker.PropertyMock(return_value=alignments_file))
        return mocker

    @staticmethod
    def _side_effects(*results: T.Any) -> T.Any:
        """ Create a :attr:`pose` side effect that raises, or returns, for each read

        Parameters
        ----------
        results
            The exception or value to return for each read of the attribute, in order

        Returns
        :class:`typing.Callable`
            The side effect callable
        """
        iterator = iter(results)

        def _side_effect(*_args: T.Any, **_kwargs: T.Any) -> T.Any:
            item = next(iterator)
            if isinstance(item, Exception):
                raise item
            return item
        return _side_effect

    @staticmethod
    def _mock_faces(mocker: pytest_mock.MockerFixture, landmarks: list[npt.NDArray[np.float32]]
                    ) -> None:
        """ Mock a single frame holding the given faces

        Parameters
        ----------
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        landmarks
            The landmarks for each face in the frame
        """
        faces = [_face(item) for item in landmarks]
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=1))
        mocker.patch("tools.poses.sampler.Alignments.yield_faces",
                     return_value=[("frame_00000.png", faces, len(faces),
                                    os.path.join("/frames", "frame_00000.png"))])

    # << INIT >> #

    def test_init(self,
                  alignments_file: str,
                  mocker: pytest_mock.MockerFixture) -> None:
        """ Test that :class:`~tools.poses.sampler.PoseSampler` initialises
        :class:`lib.align.Alignments` with the file's folder and stem

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        init = mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=1))
        PoseSampler(alignments_file)
        folder, filename = os.path.split(alignments_file)
        init.assert_called_once_with(folder, filename=os.path.splitext(filename)[0])

    def test_init_missing_file(self, tmp_path: str) -> None:
        """ Test that :class:`~tools.poses.sampler.PoseSampler` raises
        :class:`lib.utils.FaceswapError` for a non-existent file

        Parameters
        ----------
        tmp_path: str
            pytest temporary path
        """
        missing = os.path.join(tmp_path, "does_not_exist.fsa")
        with pytest.raises(FaceswapError) as err:
            PoseSampler(missing)
        assert "does_not_exist.fsa" in str(err.value)

    def test_init_empty_alignments(self,
                                   alignments_file: str,
                                   mocker: pytest_mock.MockerFixture) -> None:
        """ Test that :class:`~tools.poses.sampler.PoseSampler` raises
        :class:`lib.utils.FaceswapError` for an alignments file with no frames

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=0))
        with pytest.raises(FaceswapError) as err:
            PoseSampler(alignments_file)
        assert "no frames" in str(err.value)

    @pytest.mark.usefixtures("alignments")
    def test_alignments_property(self, alignments_file: str) -> None:
        """ Test the :attr:`~tools.poses.sampler.PoseSampler.alignments` property

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        """
        assert PoseSampler(alignments_file).alignments is not None
        assert isinstance(PoseSampler(alignments_file).alignments.file, str)

    # << SAMPLE_ITER >> #

    @pytest.mark.usefixtures("alignments")
    def test_sample_iter(self,
                         alignments_file: str,
                         frames: list[tuple[str,
                                            list[FileAlignments],
                                            int,
                                            str]]) -> None:
        """ Test that :meth:`~tools.poses.sampler.PoseSampler.sample_iter` yields
        (frame_fullname, face_index, yaw, pitch, roll) for every face

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        alignments: :class:`pytest_mock.MockerFixture`
            Fixture for mocking :class:`lib.align.Alignments`
        frames
            The frames to be yielded by the mock
        """
        expected = []
        for _, faces, _, fullname in frames:
            for index, face in enumerate(faces):
                pose = AlignedFace(face.landmarks_xy).pose
                expected.append((fullname, index, pose.yaw, pose.pitch, pose.roll))
        results = list(PoseSampler(alignments_file).sample_iter())
        assert len(results) == 3
        for result, expect in zip(results, expected):
            assert result[0:2] == expect[0:2]
            assert result[2:] == pytest.approx(expect[2:])

    @pytest.mark.usefixtures("alignments")
    def test_sample_iter_multiple_faces_per_frame(
            self,
            alignments_file: str,
            frames: list[tuple[str, list[FileAlignments], int, str]]) -> None:
        """ Test that :meth:`~tools.poses.sampler.PoseSampler.sample_iter` yields a distinct
        face index for each face in a frame

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        alignments: :class:`pytest_mock.MockerFixture`
            Fixture for mocking :class:`lib.align.Alignments`
        frames
            The frames to be yielded by the mock
        """
        results = list(PoseSampler(alignments_file).sample_iter())
        first_frame = [item for item in results if item[0] == frames[0][3]]
        assert len(first_frame) == 2
        assert [item[1] for item in first_frame] == [0, 1]

    def test_sample_iter_empty_alignments(self,
                                          alignments_file: str,
                                          mocker: pytest_mock.MockerFixture) -> None:
        """ Test that :meth:`~tools.poses.sampler.PoseSampler.sample_iter` yields nothing
        for a frame with no faces

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=1))
        mocker.patch("tools.poses.sampler.Alignments.yield_faces",
                     return_value=[("frame_00000.png", [], 0, "/frames/frame_00000.png")])
        assert not list(PoseSampler(alignments_file).sample_iter())

    # << LANDMARK HANDLING >> #

    _EXCLUDED: T.Any = ((4, 2), (51, 2), (7, 3))
    _EXCLUDED_IDS: T.Any = [f"landmarks:{s[0]}x{s[1]}" for s in _EXCLUDED]

    @pytest.mark.parametrize("shape", _EXCLUDED, ids=_EXCLUDED_IDS)
    def test_excludes_non_68_landmarks(self,
                                       alignments_file: str,
                                       mocker: pytest_mock.MockerFixture,
                                       shape: tuple[int, int]) -> None:
        """ Test that faces which do not hold 68 or 98 point landmarks are skipped

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        shape
            The shape of the landmark array to test
        """
        landmarks = np.ones(shape, dtype="float32")
        self._mock_faces(mocker, [landmarks])
        pose_data = PoseSampler(alignments_file).sample()
        assert len(pose_data.yaw) == 0
        assert pose_data.faces_skipped == 1
        assert pose_data.faces_total == 1

    def test_excludes_51_point_landmarks(self,
                                         alignments_file: str,
                                         mocker: pytest_mock.MockerFixture) -> None:
        """ Test that 51 point landmark faces are skipped

        51 point landmarks are recognised by
        :class:`lib.align.constants.LandmarkType`, but cannot be solved for a pose

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        self._mock_faces(mocker, [np.ones((51, 2), dtype="float32")])
        pose_data = PoseSampler(alignments_file).sample()
        assert len(pose_data.yaw) == 0
        assert pose_data.faces_skipped == 1

    def test_accepts_98_point_landmarks(self,
                                        alignments_file: str,
                                        mocker: pytest_mock.MockerFixture) -> None:
        """ Test that 98 point landmark faces are sampled

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        landmarks = _landmarks_98()
        self._mock_faces(mocker, [landmarks])
        pose_data = PoseSampler(alignments_file).sample()
        assert len(pose_data.yaw) == 1
        assert pose_data.faces_skipped == 0
        expected = AlignedFace(landmarks).pose
        assert pose_data.yaw[0] == pytest.approx(expected.yaw, abs=1e-4)

    def test_unknown_landmark_shape_skipped_not_raised(self,
                                                       alignments_file: str,
                                                       mocker: pytest_mock.MockerFixture) -> None:
        """ Test that a malformed landmark array is skipped rather than raising

        :meth:`lib.align.aligned_face.AlignedFace.__init__` raises a
        :class:`ValueError` for an unrecognised landmark shape

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        self._mock_faces(mocker, [np.ones((7, 3), dtype="float32")])
        pose_data = PoseSampler(alignments_file).sample()
        assert len(pose_data.yaw) == 0
        assert pose_data.faces_skipped == 1

    def test_face_pose_returns_none_for_4_point(self,
                                                alignments_file: str,
                                                mocker: pytest_mock.MockerFixture) -> None:
        """ Test that :meth:`~tools.poses.sampler.PoseSampler._face_pose` returns ``None``
        for 4 point landmarks

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=1))
        sampler = PoseSampler(alignments_file)
        assert sampler._face_pose(_face(np.zeros((4, 2), dtype="float32"))) is None

    def test_face_pose_values_match_alignedface(self,
                                                alignments_file: str,
                                                mocker: pytest_mock.MockerFixture) -> None:
        """ Test that :meth:`~tools.poses.sampler.PoseSampler._face_pose` returns the same
        (yaw, pitch, roll) ordering as :class:`lib.align.AlignedFace`

        This is the parity test that guards the sampled poses against diverging from the
        poses that `sort` reports for the same face

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        mocker.patch("tools.poses.sampler.Alignments.__init__", return_value=None)
        mocker.patch("tools.poses.sampler.Alignments.frames_count",
                     new_callable=lambda: mocker.PropertyMock(return_value=1))
        sampler = PoseSampler(alignments_file)
        landmarks = _landmarks(yaw=10.0, pitch=5.0, roll=-3.0)
        pose = AlignedFace(landmarks).pose
        # yaw, pitch and roll are all distinct, so a transposed tuple cannot pass
        assert len({pose.yaw, pose.pitch, pose.roll}) == 3
        assert sampler._face_pose(_face(landmarks)) == pytest.approx(
            (pose.yaw, pose.pitch, pose.roll))
        assert LandmarkType.LM_2D_68 in _SOLVABLE_LANDMARKS

    # << SAMPLE >> #

    @pytest.mark.usefixtures("alignments")
    def test_sample(self,
                    alignments_file: str,
                    frames: list[tuple[str, list[FileAlignments], int, str]]) -> None:
        """ Test :meth:`~tools.poses.sampler.PoseSampler.sample`

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        alignments: :class:`pytest_mock.MockerFixture`
            Fixture for mocking :class:`lib.align.Alignments`
        frames
            The frames to be yielded by the mock
        """
        pose_data = PoseSampler(alignments_file).sample()
        assert isinstance(pose_data, PoseData)
        assert len(pose_data.yaw) == len(pose_data.pitch) == len(pose_data.roll) == 3
        assert len(pose_data.frames) == 3
        assert pose_data.frames == [item[3] for item in frames
                                    for _ in range(item[2])]
        for attr in ("yaw", "pitch", "roll"):
            assert getattr(pose_data, attr).dtype == "float32"
        assert pose_data.faces_total == 3
        assert pose_data.faces_total == len(pose_data.yaw) + pose_data.faces_skipped

    @pytest.mark.usefixtures("alignments")
    def test_sample_counts_faces(
            self,
            alignments_file: str,
            frames: list[tuple[str, list[FileAlignments], int, str]]) -> None:
        """ Test that :attr:`~tools.poses.sampler.PoseData.faces_total` is the sum of the face
        counts yielded by the alignments file

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        alignments: :class:`pytest_mock.MockerFixture`
            Fixture for mocking :class:`lib.align.Alignments`
        frames
            The frames to be yielded by the mock
        """
        assert PoseSampler(alignments_file).sample().faces_total == sum(
            item[2] for item in frames)

    def test_sample_handles_solve_failure(self,
                                          alignments_file: str,
                                          mocker: pytest_mock.MockerFixture,
                                          caplog: pytest.LogCaptureFixture) -> None:
        """ Test that a face which fails to solve is counted as skipped and does not abort
        the scan

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        caplog.set_level("WARNING")
        landmarks = [_landmarks(), _landmarks(yaw=20.0)]
        solved = AlignedFace(landmarks[1]).pose
        self._mock_faces(mocker, landmarks)
        pose = mocker.patch("tools.poses.sampler.AlignedFace.pose",
                            new_callable=mocker.PropertyMock)
        pose.side_effect = self._side_effects(cv2.error("degenerate landmarks"), solved)
        pose_data = PoseSampler(alignments_file).sample()
        assert len(pose_data.yaw) == 1
        assert pose_data.faces_skipped == 1
        assert pose_data.faces_total == 2
        assert pose_data.yaw[0] == pytest.approx(solved.yaw, abs=1e-4)

    def test_sample_warns_once_on_skips(self,
                                        alignments_file: str,
                                        mocker: pytest_mock.MockerFixture,
                                        caplog: pytest.LogCaptureFixture) -> None:
        """ Test that skipped faces are reported at warning level, once

        Parameters
        ----------
        alignments_file: str
            The dummy alignments file
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        caplog.set_level("WARNING")
        self._mock_faces(mocker, [np.ones((4, 2), dtype="float32"),
                                  np.ones((4, 2), dtype="float32")])
        PoseSampler(alignments_file).sample()
        warnings = [msg for msg in caplog.messages if "skipped" in msg.lower()]
        assert len(warnings) == 1
        assert "2 faces" in warnings[0]
