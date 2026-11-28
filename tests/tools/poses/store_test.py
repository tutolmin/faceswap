#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.poses.store` """
from __future__ import annotations
import json
import os
import typing as T

import numpy as np
import pytest

from lib.logger import log_setup
from lib.utils import FaceswapError

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from tools.poses.grid import (GridSpec, Heatmap, Region,  # noqa: E402
                              RegionType, Thresholds)
from tools.poses.sampler import PoseData  # noqa: E402
from tools.poses.store import (HeatmapStore,  # noqa: E402
                               RELIABLE_PITCH_RANGE, RELIABLE_YAW_RANGE,
                               _STORE_VERSION)

# pylint:disable=protected-access

if T.TYPE_CHECKING:
    from collections.abc import Generator

_SOURCE = {"alignments": "/videos/target_alignments.fsa",
           "alignments_version": 2.4,
           "frames": 3}
"""The alignments provenance passed to :meth:`~tools.poses.store.HeatmapStore.build`"""

_POSES = ((-20.0, 0.0), (-10.0, 5.0), (0.0, 0.0), (10.0, -5.0), (20.0, 0.0))
"""The (yaw, pitch) pairs that the fixture poses hold. Deliberately spaced so that a
one cell gap falls between them"""


def _pose_data(yaw: T.Any = None, pitch: T.Any = None, roll: T.Any = None) -> PoseData:
    """Create :class:`~tools.poses.sampler.PoseData` from the given axes

    Parameters
    ----------
    yaw
        The yaw values. Defaults to the yaw of :const:`_POSES`
    pitch
        The pitch values. Defaults to the pitch of :const:`_POSES`
    roll
        The roll values. Defaults to zeroes

    Returns
    -------
    :class:`~tools.poses.sampler.PoseData`
        The created pose data
    """
    yaw = np.array([item[0] for item in _POSES] if yaw is None else yaw, dtype="float32")
    pitch = np.array([item[1] for item in _POSES] if pitch is None else pitch, dtype="float32")
    roll = (np.zeros(len(yaw), dtype="float32") if roll is None
            else np.asarray(roll, dtype="float32"))
    return PoseData(yaw=yaw, pitch=pitch, roll=roll,
                    frames=["frame_00000.png"] * len(yaw),
                    faces_total=len(yaw), faces_skipped=0)


def _heatmap(region: RegionType = "close",
             max_gap: float = 10.0,
             spec: GridSpec | None = None) -> Heatmap:
    """Create a :class:`~tools.poses.grid.Heatmap` populated from :const:`_POSES`

    Parameters
    ----------
    region
        The region strategy to apply
    max_gap
        The gap tolerance, in degrees, to close to
    spec
        The lattice geometry. Defaults to a default :class:`~tools.poses.grid.GridSpec`

    Returns
    -------
    :class:`~tools.poses.grid.Heatmap`
        The created heatmap
    """
    retval = Heatmap(spec if spec is not None else GridSpec(),
                     Thresholds(min_count=1, min_fraction=0.0),
                     Region(region=region, max_gap=max_gap))
    pose_data = _pose_data()
    retval.add(pose_data.yaw, pose_data.pitch)
    return retval


# pylint:disable=too-many-public-methods
class TestHeatmapStore:
    """ Test for :class:`~tools.poses.store.HeatmapStore` """
    @pytest.fixture
    def store_file(self, tmp_path: str) -> Generator[str, None, None]:
        """ Fixture for the path of the json sidecar under test

        Parameters
        ----------
        tmp_path: str
            pytest temporary path to generate the file in

        Yields
        ------
        str
            The full path to the sidecar
        """
        yield os.path.join(tmp_path, "target_alignments_pose.json")

    @pytest.fixture
    def store(self, store_file: str) -> HeatmapStore:
        """ Fixture for a :class:`~tools.poses.store.HeatmapStore`

        Parameters
        ----------
        store_file: str
            The full path to the sidecar

        Returns
        -------
        :class:`~tools.poses.store.HeatmapStore`
            The created store
        """
        return HeatmapStore(store_file)

    # << INIT >> #

    def test_init(self, store_file: str) -> None:
        """ Test that :class:`~tools.poses.store.HeatmapStore` stores the given path

        Parameters
        ----------
        store_file: str
            The full path to the sidecar
        """
        assert HeatmapStore(store_file).file == store_file

    def test_file(self, store: HeatmapStore, store_file: str) -> None:
        """ Test the :attr:`~tools.poses.store.HeatmapStore.file` property

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        store_file: str
            The full path to the sidecar
        """
        assert store.file == store_file

    def test_exists(self, store: HeatmapStore) -> None:
        """ Test the :attr:`~tools.poses.store.HeatmapStore.exists` property

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        assert not store.exists
        store.save(store.build(_heatmap(), _pose_data(), _SOURCE))
        assert store.exists

    _DEFAULT_FILENAMES: T.Any = ("/videos/target_alignments.fsa",
                                 "/videos/my.vid.mp4_alignments.fsa",
                                 "alignments.fsa")
    _DEFAULT_NAMES: T.Any = ("/videos/target_alignments_pose.json",
                             "/videos/my.vid.mp4_alignments_pose.json",
                             "alignments_pose.json")
    _DEFAULT_IDS: T.Any = [os.path.basename(item) for item in _DEFAULT_FILENAMES]

    @pytest.mark.parametrize("alignments_file, expected",
                             list(zip(_DEFAULT_FILENAMES, _DEFAULT_NAMES)),
                             ids=_DEFAULT_IDS)
    def test_default_filename(self, alignments_file: str, expected: str) -> None:
        """ Test :meth:`~tools.poses.store.HeatmapStore.default_filename`

        Parameters
        ----------
        alignments_file: str
            The alignments file to generate the default path for
        expected: str
            The expected default path
        """
        assert HeatmapStore.default_filename(alignments_file) == expected

    # << BUILD >> #

    def test_build_schema(self, store: HeatmapStore) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.build` returns the
        canonical top level schema

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        assert set(data) == {"version", "source", "grid", "thresholds",
                             "coverage", "stats", "counts", "covered"}
        assert data["version"] == _STORE_VERSION == 1

    def test_build_source(self, store: HeatmapStore) -> None:
        """ Test the `source` block of :meth:`~tools.poses.store.HeatmapStore.build`

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        assert data["source"]["alignments"] == _SOURCE["alignments"]
        assert data["source"]["alignments_version"] == _SOURCE["alignments_version"]
        assert data["source"]["frames"] == _SOURCE["frames"]
        assert data["source"]["faces"] == 5
        assert data["source"]["faces_used"] == 5
        assert data["source"]["faces_skipped_no_landmarks"] == 0
        # An ISO-8601 timestamp, e.g. 2026-10-02T11:58:03.412000
        assert len(data["source"]["generated"].split("T")) == 2

    def test_build_grid(self, store: HeatmapStore) -> None:
        """ Test the `grid` block of :meth:`~tools.poses.store.HeatmapStore.build`

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        spec = GridSpec(bin_size=10.0, yaw_range=40.0, pitch_range=30.0)
        data = store.build(_heatmap(spec=spec), _pose_data(), _SOURCE)
        assert data["grid"] == spec.to_dict()
        assert data["grid"]["yaw_bins"] == 8
        assert data["grid"]["pitch_bins"] == 6
        assert GridSpec.from_dict(data["grid"]) == spec

    def test_build_grid_symmetric_by_default(self, store: HeatmapStore) -> None:
        """ Test that a default :meth:`~tools.poses.store.HeatmapStore.build` emits a
        symmetric grid, matching the convention that `sort` bins over

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        grid = store.build(_heatmap(), _pose_data(), _SOURCE)["grid"]
        assert grid["yaw_range"] == grid["pitch_range"] == 90.0
        assert grid["bin_size"] == 5.0
        assert grid["yaw_bins"] == grid["pitch_bins"]

    def test_build_thresholds(self, store: HeatmapStore) -> None:
        """ Test the `thresholds` block of :meth:`~tools.poses.store.HeatmapStore.build`

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        data = store.build(heatmap, _pose_data(), _SOURCE)
        assert data["thresholds"] == heatmap.thresholds.to_dict()
        assert set(data["thresholds"]) == {"min_count", "min_fraction"}
        assert "dilate" not in data["thresholds"]

    def test_build_coverage_block(self, store: HeatmapStore) -> None:
        """ Test the `coverage` block of :meth:`~tools.poses.store.HeatmapStore.build`

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        data = store.build(heatmap, _pose_data(), _SOURCE)
        assert data["coverage"]["region"] == heatmap.region.region
        assert data["coverage"]["max_gap_degrees"] == heatmap.region.max_gap
        assert data["coverage"]["observed_cells"] == heatmap.observed_cells

    _REGIONS: T.Any = ("none", "close")
    _REGION_IDS: T.Any = [f"region:{item}" for item in _REGIONS]

    @pytest.mark.parametrize("region", _REGIONS, ids=_REGION_IDS)
    def test_build_coverage_polygon_absent_unless_hull(self,
                                                       store: HeatmapStore,
                                                       region: RegionType) -> None:
        """ Test that the `coverage` block only holds a `polygon` for a `hull` region

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        region: :class:`tools.poses.grid.RegionType`
            The region strategy to build
        """
        data = store.build(_heatmap(region=region), _pose_data(), _SOURCE)
        assert "polygon" not in data["coverage"]

    def test_build_coverage_polygon_present_for_hull(self, store: HeatmapStore) -> None:
        """ Test the `polygon` of a `hull` region

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap(region="hull")
        data = store.build(heatmap, _pose_data(), _SOURCE)
        polygon = data["coverage"]["polygon"]
        assert len(polygon) >= 3
        for vertex in polygon:
            assert len(vertex) == 2
            assert isinstance(vertex[0], float)
            assert isinstance(vertex[1], float)
        # The polygon must survive a json round trip as floats
        assert json.loads(json.dumps(polygon)) == polygon

    def test_build_counts_shape(self, store: HeatmapStore) -> None:
        """ Test that the `counts` block is row major with pitch as the outer axis

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        assert len(data["counts"]) == data["grid"]["pitch_bins"]
        assert len(data["counts"][0]) == data["grid"]["yaw_bins"]

    def test_build_counts_are_json_types(self, store: HeatmapStore) -> None:
        """ Test that the `counts` block holds plain python ints

        ``json.dumps`` raises a ``TypeError`` on numpy scalars, which would break
        saving at the final step

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        json.dumps(data)
        for row in data["counts"]:
            for value in row:
                assert type(value) is int  # pylint:disable=unidiomatic-typecheck

    def test_build_covered_shape(self, store: HeatmapStore) -> None:
        """ Test that the `covered` block matches the shape of `counts` and holds 0 or 1

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        assert len(data["covered"]) == len(data["counts"])
        for covered_row, counts_row in zip(data["covered"], data["counts"]):
            assert len(covered_row) == len(counts_row)
            for value in covered_row:
                assert value in (0, 1)

    def test_build_covered_is_region_not_seeds(self, store: HeatmapStore) -> None:
        """ Test that `covered` holds the grown region, not just the observed cells

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(region="close"), _pose_data(), _SOURCE)
        covered = np.array(data["covered"], dtype=bool)
        observed = np.array(data["counts"], dtype=np.int32) > 0
        assert covered.sum() > observed.sum()
        # Every observed cell is covered
        assert np.all(np.logical_and(observed, covered) == observed)

    def test_build_stats_axes(self, store: HeatmapStore) -> None:
        """ Test that the `stats` block holds a sub dict for each pose axis

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        stats = store.build(_heatmap(), _pose_data(), _SOURCE)["stats"]
        for axis in ("yaw", "pitch", "roll"):
            assert set(stats[axis]) == {"min", "max", "mean", "std"}

    def test_build_stats_values(self, store: HeatmapStore) -> None:
        """ Test the `stats` values of :meth:`~tools.poses.store.HeatmapStore.build`

        The statistics are calculated over the raw sampled poses, not the binned ones

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        yaw = stats_yaw = store.build(heatmap, _pose_data(), _SOURCE)["stats"]["yaw"]
        assert stats_yaw["min"] == pytest.approx(-20.0)
        assert stats_yaw["max"] == pytest.approx(20.0)
        assert stats_yaw["mean"] == pytest.approx(0.0)
        assert stats_yaw["std"] == pytest.approx(14.1421356, rel=1e-5)
        assert yaw is stats_yaw

        single = _pose_data(yaw=[5.0], pitch=[1.0])
        assert store.build(_heatmap(), single, _SOURCE)["stats"]["yaw"] == {
            "min": 5.0, "max": 5.0, "mean": 5.0, "std": 0.0}

    def test_build_stats_coverage(self, store: HeatmapStore) -> None:
        """ Test the coverage roll-up of the `stats` block

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        stats = store.build(heatmap, _pose_data(), _SOURCE)["stats"]
        assert stats["total_cells"] == heatmap.total_cells
        assert stats["covered_cells"] == heatmap.covered_cells
        assert stats["observed_cells"] == heatmap.observed_cells
        assert stats["coverage_fraction"] == pytest.approx(heatmap.coverage_fraction)
        assert stats["observed_fraction"] == pytest.approx(heatmap.observed_cells /
                                                           heatmap.total_cells)
        assert stats["gap_fill_cells"] == heatmap.gap_fill_cells

    def test_build_stats_reliable_ranges(self, store: HeatmapStore) -> None:
        """ Test that the `stats` block surfaces the reliable `solvePnP` envelope

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        grid = store.build(_heatmap(), _pose_data(), _SOURCE)["grid"]
        stats = store.build(_heatmap(), _pose_data(), _SOURCE)["stats"]
        assert stats["reliable_yaw_range"] == list(RELIABLE_YAW_RANGE)
        assert stats["reliable_pitch_range"] == list(RELIABLE_PITCH_RANGE)
        for key, grid_key in (("reliable_yaw_range", "yaw_range"),
                              ("reliable_pitch_range", "pitch_range")):
            assert len(stats[key]) == 2
            assert all(isinstance(item, float) for item in stats[key])
            assert stats[key][0] > -grid[grid_key]
            assert stats[key][1] < grid[grid_key]

    # << SAVE / LOAD >> #

    def test_save_load_round_trip(self, store: HeatmapStore) -> None:
        """ Test that a saved document loads back unchanged

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        data = store.build(heatmap, _pose_data(), _SOURCE)
        store.save(data)
        loaded = store.load()
        assert loaded == data
        assert np.array_equal(np.array(loaded["counts"], dtype=np.int32),
                              heatmap.counts())

    _ROUND_TRIP_REGIONS: T.Any = ("none", "close", "hull")
    _ROUND_TRIP_IDS: T.Any = [f"region:{item}" for item in _ROUND_TRIP_REGIONS]

    @pytest.mark.parametrize("region", _ROUND_TRIP_REGIONS, ids=_ROUND_TRIP_IDS)
    def test_save_load_round_trip_all_regions(self,
                                              store: HeatmapStore,
                                              region: RegionType) -> None:
        """ Test that every region serialises and reloads without loss

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        region: :class:`tools.poses.grid.RegionType`
            The region strategy to round trip
        """
        data = store.build(_heatmap(region=region), _pose_data(), _SOURCE)
        store.save(data)
        assert store.load() == data

    def test_save_creates_parent_dirs(self, tmp_path: str) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.save` creates missing folders

        Parameters
        ----------
        tmp_path: str
            pytest temporary path
        """
        store = HeatmapStore(os.path.join(tmp_path, "one", "two", "target_alignments_pose.json"))
        assert not os.path.exists(os.path.dirname(store.file))
        store.save(store.build(_heatmap(), _pose_data(), _SOURCE))
        assert os.path.isfile(store.file)

    def test_save_is_atomic(self, store: HeatmapStore) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.save` leaves no temporary
        file and fully replaces any existing destination

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        with open(store.file, "w", encoding="utf8") as s_file:
            s_file.write("stale content that must not survive")
        store.save(store.build(_heatmap(), _pose_data(), _SOURCE))
        assert not os.path.exists(f"{store.file}.tmp")
        with open(store.file, encoding="utf8") as s_file:
            assert "stale" not in s_file.read()

    def test_save_overwrites(self, store: HeatmapStore) -> None:
        """ Test that a second save replaces the first, as the gui allows a double run

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        store.save(store.build(_heatmap(), _pose_data(), _SOURCE))
        first = store.load()
        heatmap = _heatmap(region="hull")
        store.save(store.build(heatmap, _pose_data(), _SOURCE))
        second = store.load()
        assert first != second
        assert second["coverage"]["region"] == "hull"
        assert len(second["coverage"]["polygon"]) >= 3

    def test_load_missing_file(self, store: HeatmapStore) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.load` raises
        :class:`lib.utils.FaceswapError` for a missing file

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        with pytest.raises(FaceswapError) as err:
            store.load()
        assert store.file in str(err.value)

    def test_load_corrupt_json(self, store: HeatmapStore) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.load` raises
        :class:`lib.utils.FaceswapError`, not a raw ``json.JSONDecodeError``

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        with open(store.file, "w", encoding="utf8") as s_file:
            s_file.write("{not valid json")
        with pytest.raises(FaceswapError) as err:
            store.load()
        # The serialiser's error, rather than a raw json.JSONDecodeError
        assert "unserializing" in str(err.value).lower()

    def test_load_bad_version(self, store: HeatmapStore) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.load` rejects a document
        written by an incompatible revision

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        data["version"] = 2
        store.save(data)
        with pytest.raises(FaceswapError) as err:
            store.load()
        assert "version" in str(err.value).lower()

    _MISSING_KEYS: T.Any = ("grid", "covered")
    _MISSING_IDS: T.Any = [f"key:{item}" for item in _MISSING_KEYS]

    @pytest.mark.parametrize("key", _MISSING_KEYS, ids=_MISSING_IDS)
    def test_load_missing_keys(self, store: HeatmapStore, key: str) -> None:
        """ Test that :meth:`~tools.poses.store.HeatmapStore.load` requires its keys

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        key: str
            The key to drop from the stored document
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        del data[key]
        store.save(data)
        with pytest.raises(FaceswapError) as err:
            store.load()
        assert key in str(err.value)

    def test_load_missing_coverage_block_tolerated(self, store: HeatmapStore) -> None:
        """ Test that a document with no `coverage` block still loads

        A file written by an earlier revision may not hold a coverage block, so it must
        fall back to the default region rather than raising

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        data = store.build(_heatmap(), _pose_data(), _SOURCE)
        del data["coverage"]
        store.save(data)
        assert store.load() == data
        assert Region.from_dict(data.get("coverage")).region == "close"

    def test_hand_edited_file_round_trip(self, store: HeatmapStore) -> None:
        """ Test that a hand written document loads and that hand edits survive saving

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        spec = GridSpec(bin_size=10.0, yaw_range=20.0, pitch_range=20.0)
        minimal = {"version": _STORE_VERSION,
                   "grid": spec.to_dict(),
                   "counts": [[0] * spec.yaw_bins for _ in range(spec.pitch_bins)],
                   "covered": [[0] * spec.yaw_bins for _ in range(spec.pitch_bins)]}
        store.save(minimal)
        loaded = store.load()
        assert loaded == minimal
        loaded["covered"][0][0] = 1
        store.save(loaded)
        assert store.load()["covered"][0][0] == 1

    def test_consumer_recipe_matches_contains(self, store: HeatmapStore) -> None:
        """ Test that the documented consumer recipe matches
        :meth:`~tools.poses.grid.Heatmap.contains`

        The recipe is inlined verbatim from the specification, so that the file is
        proven to be interpretable by a future extract filter

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap()
        data = store.build(heatmap, _pose_data(), _SOURCE)
        store.save(data)
        with open(store.file, encoding="utf-8") as f_file:
            loaded = json.load(f_file)
        covered = np.array(loaded["covered"], dtype=bool)
        bin_size = loaded["grid"]["bin_size"]
        yaw_range, pitch_range = loaded["grid"]["yaw_range"], loaded["grid"]["pitch_range"]
        for yaw, pitch in ((-20.0, 0.0), (-15.0, 0.0), (0.0, 0.0), (55.0, 55.0), (-90.0, 90.0)):
            col = int(np.clip((yaw + yaw_range) / bin_size, 0, covered.shape[1] - 1))
            row = int(np.clip((pitch + pitch_range) / bin_size, 0, covered.shape[0] - 1))
            assert bool(covered[row, col]) == bool(heatmap.contains(yaw, pitch)[0])

    def test_consumer_recipe_covers_intermediates(self, store: HeatmapStore) -> None:
        """ Test that the stored region covers an unobserved intermediary pose

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        heatmap = _heatmap(region="close")
        data = store.build(heatmap, _pose_data(), _SOURCE)
        store.save(data)
        with open(store.file, encoding="utf-8") as f_file:
            loaded = json.load(f_file)
        counts = np.array(loaded["counts"], dtype=np.int32)
        covered = np.array(loaded["covered"], dtype=bool)
        gap = np.logical_and(covered, counts == 0)
        assert gap.any()
        bin_size = loaded["grid"]["bin_size"]
        for row, col in zip(*np.where(gap)):
            yaw = float((col + 0.5) * bin_size - loaded["grid"]["yaw_range"])
            pitch = float((row + 0.5) * bin_size - loaded["grid"]["pitch_range"])
            col = int(np.clip((yaw + loaded["grid"]["yaw_range"]) / bin_size,
                              0, covered.shape[1] - 1))
            row = int(np.clip((pitch + loaded["grid"]["pitch_range"]) / bin_size,
                              0, covered.shape[0] - 1))
            assert covered[row, col]

    def test_serialiser_is_json(self, store: HeatmapStore) -> None:
        """ Test that the document is written as indented json

        Parameters
        ----------
        store: :class:`~tools.poses.store.HeatmapStore`
            The store under test
        """
        store.save(store.build(_heatmap(), _pose_data(), _SOURCE))
        with open(store.file, encoding="utf8") as s_file:
            raw = s_file.read()
        assert store.file.endswith(".json")
        assert json.loads(raw)
        # _JSONSerializer marshals with indent=2
        assert raw.splitlines()[1].startswith('  "')
