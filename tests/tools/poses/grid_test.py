#!/usr/bin python3
""" Pytest unit tests for :mod:`tools.poses.grid` """
from __future__ import annotations
import typing as T

import numpy as np
import pytest

from lib.logger import log_setup
from lib.utils import FaceswapError

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
# pylint:disable=unused-import
from tools.poses.grid import (GridSpec, Region,  # noqa: E402
                              RegionType,
                              Thresholds)

# pylint:disable=protected-access,invalid-name


class TestGridSpec:
    """ Test for :class:`~tools.poses.grid.GridSpec` """
    @pytest.fixture
    def spec(self) -> GridSpec:
        """ Fixture for a default constructed :class:`~tools.poses.grid.GridSpec`

        Returns
        -------
        GridSpec
            The default grid geometry
        """
        return GridSpec()

    def test_init(self, spec: GridSpec) -> None:
        """ Test :class:`~tools.poses.grid.GridSpec` defaults and derived bin counts

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        assert spec.bin_size == 5.0
        assert spec.yaw_range == 90.0
        assert spec.pitch_range == 90.0
        # Symmetry is mandated: both axes span +/- 90 at a uniform 5 degrees,
        # which is 36 cells per axis
        assert spec.yaw_bins == 36
        assert spec.pitch_bins == 36

    _PARAMS: T.Any = ((0.0, 90.0, 90.0),
                      (-1.0, 90.0, 90.0),
                      (5.0, 0.0, 90.0),
                      (5.0, 90.0, -5.0))
    _IDS: T.Any = [f"bin_size:{b},yaw_range:{y},pitch_range:{p}" for b, y, p in _PARAMS]

    @pytest.mark.parametrize("bin_size, yaw_range, pitch_range", _PARAMS, ids=_IDS)
    def test_init_invalid(self, bin_size: float, yaw_range: float,
                          pitch_range: float) -> None:
        """ Test that :class:`~tools.poses.grid.GridSpec` rejects invalid geometry

        Parameters
        ----------
        bin_size: float
            The requested bin width
        yaw_range: float
            The requested yaw range
        pitch_range: float
            The requested pitch range
        """
        with pytest.raises(ValueError):
            GridSpec(bin_size=bin_size, yaw_range=yaw_range, pitch_range=pitch_range)

    def test_shape(self, spec: GridSpec) -> None:
        """ Test that :attr:`~tools.poses.grid.GridSpec.shape` is pitch major

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        assert spec.shape == (spec.pitch_bins, spec.yaw_bins) == (36, 36)

    def test_bin_edges(self, spec: GridSpec) -> None:
        """ Test :attr:`~tools.poses.grid.GridSpec.bin_edges`

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        edges = spec.bin_edges
        for axis in ("yaw", "pitch"):
            assert edges[axis].shape == (getattr(spec, f"{axis}_bins") + 1, )
            assert edges[axis][0] == pytest.approx(-90.0)
            assert edges[axis][-1] == pytest.approx(90.0)
            assert np.allclose(np.diff(edges[axis]), spec.bin_size)

    def test_bin_centers(self, spec: GridSpec) -> None:
        """ Test :attr:`~tools.poses.grid.GridSpec.bin_centers`

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        centers = spec.bin_centers
        edges = spec.bin_edges
        for axis in ("yaw", "pitch"):
            assert centers[axis].shape == (getattr(spec, f"{axis}_bins"), )
            assert np.allclose(centers[axis], (edges[axis][:-1] + edges[axis][1:]) / 2)
            assert centers[axis][0] == pytest.approx(-centers[axis][-1])

    def test_indices_centre(self, spec: GridSpec) -> None:
        """ Test :meth:`~tools.poses.grid.GridSpec.indices` for a centred pose

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        row, col = spec.indices(0.0, 0.0)
        assert row[0] == spec.pitch_bins // 2
        assert col[0] == spec.yaw_bins // 2

    def test_indices_extremes(self, spec: GridSpec) -> None:
        """ Test :meth:`~tools.poses.grid.GridSpec.indices` at the range limits

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        row, col = spec.indices(-90.0, -90.0)
        assert (row[0], col[0]) == (0, 0)
        row, col = spec.indices(90.0, 90.0)
        assert (row[0], col[0]) == (spec.pitch_bins - 1, spec.yaw_bins - 1)

    _PARAMS = ((-120.0, 0.0, 0, 18),
               (120.0, 0.0, 35, 18),
               (0.0, -90.0, 18, 0),
               (0.0, 90.0, 18, 35))
    _IDS = [f"yaw:{y},pitch:{p}" for y, p, _, _ in _PARAMS]

    @pytest.mark.parametrize("yaw, pitch, exp_col, exp_row", _PARAMS, ids=_IDS)
    def test_indices_clipped(self, spec: GridSpec, yaw: float, pitch: float,
                             exp_col: int, exp_row: int) -> None:
        """ Test that :meth:`~tools.poses.grid.GridSpec.indices` clips, not drops

        An out of range pose must land in the boundary cell, so that it is
        retained as a visible spike rather than silently vanishing from the
        totals

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        yaw: float
            The yaw value
        pitch: float
            The pitch value
        exp_col: int
            The expected clipped yaw index
        exp_row: int
            The expected clipped pitch index
        """
        row, col = spec.indices(yaw, pitch)
        assert (row[0], col[0]) == (exp_row, exp_col)

    def test_indices_vectorised(self, spec: GridSpec) -> None:
        """ Test that :meth:`~tools.poses.grid.GridSpec.indices` is vectorised

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        yaw = np.array([-90.0, 0.0, 90.0], dtype=np.float64)
        pitch = np.array([0.0, 90.0, -90.0], dtype=np.float64)
        row, col = spec.indices(yaw, pitch)
        assert row.shape == col.shape == (3, )
        assert row.dtype.kind == col.dtype.kind == "i"
        assert np.array_equal(col, np.array([0, 18, 35]))
        assert np.array_equal(row, np.array([18, 35, 0]))

    def test_indices_matches_sort_binning(self, spec: GridSpec) -> None:
        """ Test parity of :meth:`~tools.poses.grid.GridSpec.indices` with the sort tool

        :meth:`~tools.sort.sort_methods_aligned.SortPitch.binning` bins over a
        descending `numpy.linspace(90, -90, num_bins + 1)` and clips every pose
        to +/- 90 before binning it. This asserts that the lattice is built from
        the same edges and that an identical pose is assigned an identical cell,
        otherwise the two tools would disagree about the bin of a given video

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        num_bins = spec.yaw_bins
        thresholds = np.linspace(90, -90, num_bins + 1)
        assert np.allclose(spec.bin_edges["yaw"], thresholds[::-1])
        assert np.allclose(spec.bin_edges["pitch"], thresholds[::-1])
        values = (-90.0, -87.5, -12.5, 0.0, 2.5, 45.0, 87.4, 89.9, 120.0, -120.0)
        for value in values:
            clipped = float(np.clip(value, -90.0, 90.0))
            sort_bin = int(np.clip(np.digitize(clipped, thresholds[::-1]) - 1,
                                   0, num_bins - 1))
            assert int(spec.indices(value, 0.0)[1][0]) == sort_bin

    _PARAMS = ((5.0, 5.0, 1),
               (10.0, 5.0, 2),
               (2.5, 5.0, 0),
               (0.0, 5.0, 0),
               (12.0, 5.0, 2))
    _IDS = [f"max_gap:{g},bin_size:{b}" for g, b, _ in _PARAMS]

    @pytest.mark.parametrize("max_gap, bin_size, expected", _PARAMS, ids=_IDS)
    def test_gap_cells(self, max_gap: float, bin_size: float, expected: int) -> None:
        """ Test :meth:`~tools.poses.grid.GridSpec.gap_cells`

        Parameters
        ----------
        max_gap: float
            The gap tolerance, in degrees
        bin_size: float
            The bin width, in degrees
        expected: int
            The expected closing radius, in cells
        """
        assert GridSpec(bin_size=bin_size).gap_cells(max_gap) == expected

    def test_gap_cells_negative_clamped(self, spec: GridSpec) -> None:
        """ Test that :meth:`~tools.poses.grid.GridSpec.gap_cells` never goes negative

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        assert spec.gap_cells(-5.0) == 0

    def test_to_from_dict_round_trip(self, spec: GridSpec) -> None:
        """ Test a :class:`~tools.poses.grid.GridSpec` dict round trip

        Parameters
        ----------
        spec: GridSpec
            The default grid geometry
        """
        data = spec.to_dict()
        assert data == {"bin_size": 5.0,
                        "yaw_range": 90.0,
                        "pitch_range": 90.0,
                        "yaw_bins": 36,
                        "pitch_bins": 36}
        assert GridSpec.from_dict(data) == spec

    def test_from_dict_missing_keys(self) -> None:
        """ Test that :meth:`~tools.poses.grid.GridSpec.from_dict` requires keys

        """
        with pytest.raises(FaceswapError):
            GridSpec.from_dict({"yaw_range": 90.0, "pitch_range": 90.0})

    def test_from_dict_ignores_derived(self) -> None:
        """ Test that :meth:`~tools.poses.grid.GridSpec.from_dict` recalculates

        A stale `yaw_bins` within the stored data must not be trusted

        """
        data = {"bin_size": 10.0, "yaw_range": 40.0, "pitch_range": 30.0,
                "yaw_bins": 999, "pitch_bins": 999}
        spec = GridSpec.from_dict(data)
        assert spec.yaw_bins == 8
        assert spec.pitch_bins == 6


class TestThresholds:
    """ Test for :class:`~tools.poses.grid.Thresholds` """
    def test_init(self) -> None:
        """ Test :class:`~tools.poses.grid.Thresholds` defaults """
        thresholds = Thresholds()
        assert thresholds.min_count == 1
        assert thresholds.min_fraction == 0.01
        # The growth knob moved to Region, so it must not linger here
        assert not hasattr(thresholds, "dilate")

    _PARAMS = ((-1, 0.01),
               (1, -0.1),
               (1, 1.1))
    _IDS = [f"min_count:{c},min_fraction:{f}" for c, f in _PARAMS]

    @pytest.mark.parametrize("min_count, min_fraction", _PARAMS, ids=_IDS)
    def test_init_invalid(self, min_count: int, min_fraction: float) -> None:
        """ Test that :class:`~tools.poses.grid.Thresholds` rejects invalid values

        Parameters
        ----------
        min_count: int
            The requested absolute floor
        min_fraction: float
            The requested relative floor
        """
        with pytest.raises(ValueError):
            Thresholds(min_count=min_count, min_fraction=min_fraction)

    def test_to_from_dict_round_trip(self) -> None:
        """ Test a :class:`~tools.poses.grid.Thresholds` dict round trip """
        thresholds = Thresholds(min_count=3, min_fraction=0.05)
        assert thresholds.to_dict() == {"min_count": 3, "min_fraction": 0.05}
        assert Thresholds.from_dict(thresholds.to_dict()) == thresholds


class TestRegion:
    """ Test for :class:`~tools.poses.grid.Region` """
    @pytest.fixture
    def spec(self) -> GridSpec:
        """ Fixture for a default constructed :class:`~tools.poses.grid.GridSpec`

        Returns
        -------
        GridSpec
            The default grid geometry
        """
        return GridSpec()

    def test_init(self) -> None:
        """ Test :class:`~tools.poses.grid.Region` defaults """
        region = Region()
        assert region.region == "close"
        assert region.max_gap == 10.0

    _PARAMS: T.Any = ("growing", "CLOSE", "")
    _IDS: T.Any = [f"region:{r}" for r in _PARAMS]

    @pytest.mark.parametrize("region", _PARAMS, ids=_IDS)
    def test_init_invalid_region(self, region: str) -> None:
        """ Test that :class:`~tools.poses.grid.Region` rejects unknown strategies

        Parameters
        ----------
        region: str
            The requested region strategy
        """
        with pytest.raises(ValueError) as exc:
            Region(region=T.cast("RegionType", region))
        assert "close" in str(exc.value) and "hull" in str(exc.value)

    _PARAMS = (-1.0, -0.5)
    _IDS = [f"max_gap:{g}" for g in _PARAMS]

    @pytest.mark.parametrize("max_gap", _PARAMS, ids=_IDS)
    def test_init_invalid_max_gap(self, max_gap: float) -> None:
        """ Test that :class:`~tools.poses.grid.Region` rejects a negative tolerance

        Parameters
        ----------
        max_gap: float
            The requested gap tolerance
        """
        with pytest.raises(ValueError):
            Region(max_gap=max_gap)

    def test_to_dict_renames_max_gap(self, spec: GridSpec) -> None:
        """ Test :meth:`~tools.poses.grid.Region.to_dict`

        Parameters
        ----------
        spec: GridSpec
            The grid geometry that the region applies to
        """
        data = Region(max_gap=12.0).to_dict(spec)
        assert data == {"region": "close", "max_gap_degrees": 12.0}
        assert "max_gap" not in data

    def test_from_dict_round_trip(self) -> None:
        """ Test a :class:`~tools.poses.grid.Region` dict round trip """
        for region in ("none", "close", "hull"):
            item = Region(region=T.cast("RegionType", region), max_gap=20.0)
            assert Region.from_dict(item.to_dict()) == item

    _PARAMS = ({},
               {"region": None},
               {"max_gap_degrees": 0.0})
    _IDS = ["empty", "null-region", "no-region-key"]

    @pytest.mark.parametrize("data", _PARAMS, ids=_IDS)
    def test_from_dict_missing_region_falls_back(
            self, data: dict[str, T.Any]) -> None:
        """ Test that :meth:`~tools.poses.grid.Region.from_dict` falls back

        A document written by an earlier revision must still load

        Parameters
        ----------
        data: dict[str, typing.Any]
            The stored coverage block
        """
        assert Region.from_dict(data).region == "close"
