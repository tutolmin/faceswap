#!/usr/bin python3
""" Pytest unit tests for :mod:`lib.infer.pose_filter` """
from __future__ import annotations
import os
import typing as T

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
from lib.align.constants import MEAN_FACE  # noqa: E402
from lib.align.pose import _CORE_LMS, get_camera_matrix  # noqa: E402
from lib.infer.objects import ExtractBatchAligned  # noqa: E402
from tools.poses.grid import GridSpec, Heatmap, Region, Thresholds  # noqa: E402
from tools.poses.sampler import PoseData  # noqa: E402
from tools.poses.store import HeatmapStore, _STORE_VERSION  # noqa: E402

from lib.infer.pose_filter import PoseCoverage, rotation_pitch_yaw  # noqa: E402
import lib.infer.pose_filter as pose_filter  # noqa: E402

# pylint:disable=protected-access

if T.TYPE_CHECKING:
    from collections.abc import Generator

    import numpy.typing as npt

_SOURCE = {"alignments": "/videos/target_alignments.fsa",
           "alignments_version": 2.4,
           "frames": 3}
"""The alignments provenance passed to :meth:`~tools.poses.store.HeatmapStore.build`"""

_POSES = ((-20.0, 0.0), (-10.0, 0.0), (0.0, 0.0), (10.0, 0.0), (20.0, 0.0))
"""The (yaw, pitch) pairs that fixture pose data holds. Spaced so that a one cell gap
falls between them, which the default `close` region fills"""


def _pose_data(poses: tuple[tuple[float, float], ...] = _POSES) -> PoseData:
    """Create :class:`~tools.poses.sampler.PoseData` from the given poses

    Parameters
    ----------
    poses
        The (yaw, pitch) pairs to hold. Defaults to :const:`_POSES`

    Returns
    -------
    :class:`~tools.poses.sampler.PoseData`
        The created pose data
    """
    yaw = np.array([item[0] for item in poses], dtype="float32")
    pitch = np.array([item[1] for item in poses], dtype="float32")
    return PoseData(yaw=yaw, pitch=pitch, roll=np.zeros(len(poses), dtype="float32"),
                    frames=[f"frame_{idx:05d}.png" for idx in range(len(poses))],
                    faces_total=len(poses), faces_skipped=0)


def _save_doc(file_path: str,
              poses: tuple[tuple[float, float], ...] = _POSES,
              region: str = "close",
              spec: GridSpec | None = None) -> Heatmap:
    """Build and save a pose document for the given poses

    Parameters
    ----------
    file_path
        The path to save the document to
    poses
        The (yaw, pitch) pairs for the heatmap
    region
        The region strategy to apply
    spec
        The lattice geometry. Defaults to a default :class:`~tools.poses.grid.GridSpec`

    Returns
    -------
    :class:`~tools.poses.grid.Heatmap`
        The heatmap the document was built from
    """
    heatmap = Heatmap(spec if spec is not None else GridSpec(),
                      Thresholds(min_count=1, min_fraction=0.0),
                      Region(region=T.cast("T.Any", region), max_gap=10.0))
    pose_data = _pose_data(poses)
    heatmap.add(pose_data.yaw, pose_data.pitch)
    store = HeatmapStore(file_path)
    store.save(store.build(heatmap, pose_data, _SOURCE))
    return heatmap


def _load_doc(file_path: str) -> dict[str, T.Any]:
    """Load a pose document as raw json for hand manipulation

    Parameters
    ----------
    file_path
        The path of the document

    Returns
    -------
    dict[str, :class:`typing.Any`]
        The loaded document
    """
    from lib.serializer import get_serializer
    return get_serializer("json").load(file_path)


def _landmarks(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> npt.NDArray[np.float32]:
    """Generate a valid 68 point landmark set for a face at the given pose

    The 26 core landmarks that :class:`lib.align.pose.PoseEstimate` solves against are
    projected from the mean 3D head, rotated into the requested pose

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
    landmarks = np.zeros((68, 2), dtype="float64")
    landmarks[_CORE_LMS] = projected
    for idx in range(68):
        if idx not in set(_CORE_LMS.tolist()):
            landmarks[idx] = landmarks[_CORE_LMS[np.argmin(np.abs(_CORE_LMS - idx))]]
    return T.cast("npt.NDArray[np.float32]",
                  (landmarks * 200.0 + np.array([256.0, 256.0])).astype("float32"))


class TestPoseCoverage:
    """ Test for :class:`~lib.infer.pose_filter.PoseCoverage` """
    @pytest.fixture
    def doc_file(self, tmp_path: str) -> Generator[str, None, None]:
        """ Fixture for a saved pose document

        Parameters
        ----------
        tmp_path: str
            pytest temporary path

        Yields
        ------
        str
            The full path to the sidecar
        """
        retval = os.path.join(tmp_path, "target_alignments_pose.json")
        _save_doc(retval)
        yield retval

    # << INIT >> #

    def test_init_reads_grid_and_covered(self, doc_file: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` parses the grid
        geometry and the covered block on construction

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        coverage = PoseCoverage(doc_file)
        assert coverage.shape == (36, 36)

    def test_file_property(self, doc_file: str) -> None:
        """ Test the :attr:`~lib.infer.pose_filter.PoseCoverage.file` property

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        assert PoseCoverage(doc_file).file == doc_file

    def test_init_missing_file(self, tmp_path: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` raises
        :class:`lib.utils.FaceswapError` for a missing file

        Parameters
        ----------
        tmp_path: str
            pytest temporary path
        """
        missing = os.path.join(tmp_path, "missing.json")
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(missing)
        assert "missing.json" in str(err.value)

    def test_init_corrupt_json(self, doc_file: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` raises
        :class:`lib.utils.FaceswapError`, not a raw ``json.JSONDecodeError``

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        with open(doc_file, "w", encoding="utf8") as d_file:
            d_file.write("{not valid json")
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(doc_file)
        assert "unserializing" in str(err.value).lower()

    def test_init_bad_version(self, doc_file: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` rejects a document
        written with an incompatible version

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        data = _load_doc(doc_file)
        data["version"] = 2
        from lib.serializer import get_serializer
        get_serializer("json").save(doc_file, data)
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(doc_file)
        assert "version" in str(err.value).lower()

    _MISSING_KEYS: T.Any = ("grid", "covered")
    _MISSING_IDS: T.Any = [f"key:{item}" for item in _MISSING_KEYS]

    @pytest.mark.parametrize("key", _MISSING_KEYS, ids=_MISSING_IDS)
    def test_init_missing_keys(self, doc_file: str, key: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` requires its keys

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        key: str
            The key to drop from the stored document
        """
        data = _load_doc(doc_file)
        del data[key]
        from lib.serializer import get_serializer
        get_serializer("json").save(doc_file, data)
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(doc_file)
        assert key in str(err.value)

    def test_init_invalid_grid(self, doc_file: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` rejects a grid with a
        non-positive bin size

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        data = _load_doc(doc_file)
        data["grid"]["bin_size"] = 0.0
        from lib.serializer import get_serializer
        get_serializer("json").save(doc_file, data)
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(doc_file)
        assert "bin_size" in str(err.value)

    def test_init_covered_shape_mismatch(self, doc_file: str) -> None:
        """ Test that :class:`~lib.infer.pose_filter.PoseCoverage` rejects a covered block
        that does not match the grid geometry

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        data = _load_doc(doc_file)
        data["covered"] = data["covered"][:-1]
        from lib.serializer import get_serializer
        get_serializer("json").save(doc_file, data)
        with pytest.raises(FaceswapError) as err:
            PoseCoverage(doc_file)
        assert "covered" in str(err.value)
        assert "shape" in str(err.value)

    # << CONTAINS >> #

    def test_contains_inside(self, doc_file: str) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` returns
        ``True`` for an observed pose

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        assert PoseCoverage(doc_file).contains(0.0, 0.0)[0]

    def test_contains_outside(self, doc_file: str) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` returns
        ``False`` for a far, uncovered pose

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        assert not PoseCoverage(doc_file).contains(80.0, 60.0)[0]

    def test_contains_clips_out_of_range(self, doc_file: str) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` clips out of
        range poses into the boundary cell rather than raising

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        coverage = PoseCoverage(doc_file)
        retval = coverage.contains(200.0, -200.0)
        assert retval.shape == (1,)
        assert retval[0] == coverage._covered[0, coverage._yaw_bins - 1]

    def test_contains_vectorised(self, doc_file: str) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` accepts and
        returns arrays

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        coverage = PoseCoverage(doc_file)
        yaw = np.array([0.0, 80.0, -15.0, -90.0])
        pitch = np.array([0.0, 60.0, 0.0, -90.0])
        retval = coverage.contains(yaw, pitch)
        assert retval.shape == (4,)
        assert retval.dtype == np.bool_
        for idx, (y, p) in enumerate(zip(yaw, pitch)):
            assert retval[idx] == coverage.contains(float(y), float(p))[0]

    @pytest.mark.parametrize("yaw, pitch",
                             [(0.0, 0.0), (15.0, -5.0), (-85.0, 85.0), (85.0, 85.0),
                              (150.0, -150.0)],
                             ids=["centre", "observed_right", "corner_tl", "corner_br",
                                  "clipped"])
    def test_contains_matches_hand_recipe(self, doc_file: str,
                                          yaw: float,
                                          pitch: float) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` matches the
        §2.5 consumer recipe, inlined verbatim

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        yaw: float
            The yaw to test
        pitch: float
            The pitch to test
        """
        data = _load_doc(doc_file)
        covered = np.array(data["covered"], dtype=bool)
        bin_size = data["grid"]["bin_size"]
        yaw_range, pitch_range = data["grid"]["yaw_range"], data["grid"]["pitch_range"]
        col = np.floor((yaw + yaw_range) / bin_size).astype(np.int64)
        row = np.floor((pitch + pitch_range) / bin_size).astype(np.int64)
        col = int(np.clip(col, 0, covered.shape[1] - 1))
        row = int(np.clip(row, 0, covered.shape[0] - 1))
        assert bool(covered[row, col]) == bool(PoseCoverage(doc_file).contains(yaw, pitch)[0])

    @pytest.mark.parametrize("yaw, pitch",
                             [(0.0, 0.0), (-15.0, 0.0), (15.0, 0.0), (80.0, 60.0),
                              (-90.0, 90.0)],
                             ids=["observed", "gap", "gap", "outside", "corner"])
    def test_contains_matches_heatmap_contains(self, doc_file: str,
                                               yaw: float,
                                               pitch: float) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage.contains` agrees with
        :meth:`~tools.poses.grid.Heatmap.contains` - the parity gate against the
        producer's own view of the document

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        yaw: float
            The yaw to test
        pitch: float
            The pitch to test
        """
        heatmap = _save_doc(doc_file)  # Re-save so the heatmap object is available
        assert PoseCoverage(doc_file).contains(yaw, pitch)[0] == \
            heatmap.contains(yaw, pitch)[0]

    def test_init_reads_covered_not_counts(self, doc_file: str) -> None:
        """ Test that :meth:`~lib.infer.pose_filter.PoseCoverage` consumes the stored
        `covered` region, not raw counts

        A gap cell with ``counts == 0`` but ``covered == 1`` must read as inside

        Parameters
        ----------
        doc_file: str
            The full path to the sidecar
        """
        data = _load_doc(doc_file)
        counts = np.array(data["counts"], dtype=np.int32)
        covered = np.array(data["covered"], dtype=bool)
        gap = np.logical_and(covered, counts == 0)
        assert gap.any()
        row, col = np.argwhere(gap)[0]
        bin_size = data["grid"]["bin_size"]
        yaw = float((col + 0.5) * bin_size - data["grid"]["yaw_range"])
        pitch = float((row + 0.5) * bin_size - data["grid"]["pitch_range"])
        assert counts[row, col] == 0
        assert PoseCoverage(doc_file).contains(yaw, pitch)[0]

    def test_store_version_matches_poses(self) -> None:
        """ Test that :data:`lib.infer.pose_filter._STORE_VERSION` tracks the producer
        """
        assert pose_filter._STORE_VERSION == _STORE_VERSION == 1


class TestRotationPitchYaw:
    """ Test for :func:`~lib.infer.pose_filter.rotation_pitch_yaw` """
    def test_scalar_input(self) -> None:
        """ Test that a single ``(3, 1)`` vector returns single element arrays """
        vec = np.array([[0.1], [0.2], [0.3]], dtype="float32")
        pitch, yaw = rotation_pitch_yaw(vec)
        assert pitch.shape == (1,)
        assert yaw.shape == (1,)

    def test_batch_matches_scalar(self) -> None:
        """ Test that a ``(N, 3, 1)`` batch equals the per-vector loop """
        rng = np.random.default_rng(42)
        batch = rng.standard_normal((5, 3, 1)).astype("float32")
        pitch, yaw = rotation_pitch_yaw(batch)
        assert pitch.shape == (5,)
        assert yaw.shape == (5,)
        for idx, vec in enumerate(batch):
            p, y = rotation_pitch_yaw(vec)
            assert pitch[idx] == pytest.approx(p[0])
            assert yaw[idx] == pytest.approx(y[0])

    def test_matches_pose_estimate(self) -> None:
        """ Test the parity gate: the filter reports the same angles as
        :class:`lib.align.AlignedFace`'s :class:`lib.align.pose.PoseEstimate`

        Parameters
        ----------
        """
        for yaw, pitch, roll in ((0.0, 0.0, 0.0), (10.0, 5.0, -3.0), (30.0, -20.0, 8.0),
                                 (-40.0, 15.0, 0.0)):
            landmarks = _landmarks(yaw=yaw, pitch=pitch, roll=roll)
            aligned = ExtractBatchAligned(landmarks=landmarks[None],
                                          landmark_type=LandmarkType.LM_2D_68)
            pitch_arr, yaw_arr = rotation_pitch_yaw(aligned.rotation)
            pose = AlignedFace(landmarks).pose
            assert yaw_arr[0] == pytest.approx(pose.yaw, abs=0.1)
            assert pitch_arr[0] == pytest.approx(pose.pitch, abs=0.1)

    def test_zero_rotation_is_frontal(self) -> None:
        """ Test that a zero rotation vector yields a frontal pose """
        zero = np.zeros((3, 1), dtype="float32")
        pitch, yaw = rotation_pitch_yaw(zero)
        assert pitch[0] == pytest.approx(0.0, abs=1e-6)
        assert yaw[0] == pytest.approx(0.0, abs=1e-6)

    def test_empty_batch(self) -> None:
        """ Test that an empty ``(0, 3, 1)`` batch returns empty arrays """
        pitch, yaw = rotation_pitch_yaw(np.empty((0, 3, 1), dtype="float32"))
        assert pitch.shape == (0,)
        assert yaw.shape == (0,)

    def test_cv2_error_raised(self, mocker: pytest_mock.MockerFixture) -> None:
        """ Test that a ``cv2`` failure in the projection is surfaced to the caller

        Parameters
        ----------
        mocker: :class:`pytest_mock.MockerFixture`
            Fixture for mocking objects
        """
        mocker.patch("lib.infer.pose_filter.cv2.decomposeProjectionMatrix",
                     side_effect=cv2.error("decompose failed"))
        with pytest.raises(cv2.error):
            rotation_pitch_yaw(np.array([[0.1], [0.2], [0.3]], dtype="float32"))
