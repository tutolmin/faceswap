#!/usr/bin python3
""" Pytest unit tests for :class:`tools.poses.grid.Heatmap` """
from __future__ import annotations
import typing as T

import numpy as np
import pytest

from lib.logger import log_setup

# Need to setup logging to avoid trace/verbose errors
log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

# pylint:disable=wrong-import-position
from tools.poses.grid import (GridSpec, Heatmap, Region,  # noqa: E402
                              Thresholds)

# pylint:disable=protected-access,invalid-name

if T.TYPE_CHECKING:
    import numpy.typing as npt


def _mask(shape: tuple[int, int],
          cells: tuple[tuple[int, int], ...]) -> npt.NDArray[np.bool_]:
    """Obtain a boolean mask of the given `(row, column)` cells

    Parameters
    ----------
    shape: tuple[int, int]
        The `(rows, columns)` shape of the mask
    cells: tuple[tuple[int, int], ...]
        The `(row, column)` cells to set

    Returns
    -------
    :class:`numpy.ndarray`
        The requested mask
    """
    retval = np.zeros(shape, dtype=bool)
    for row, col in cells:
        retval[row, col] = True
    return retval


# pylint:disable=too-many-public-methods
class TestHeatmap:
    """ Test for :class:`~tools.poses.grid.Heatmap`

    The fixture is a lattice of 8 x 6 cells with no region growth, so that every
    test opts into a region explicitly
    """
    @pytest.fixture
    def spec(self) -> GridSpec:
        """ Fixture for the lattice under test

        Returns
        -------
        GridSpec
            An 8 x 6 cell lattice
        """
        return GridSpec(bin_size=10.0, yaw_range=40.0, pitch_range=30.0)

    @pytest.fixture
    def heatmap(self, spec: GridSpec) -> Heatmap:
        """ Fixture for a :class:`~tools.poses.grid.Heatmap` with no region growth

        Parameters
        ----------
        spec: GridSpec
            The lattice under test

        Returns
        -------
        Heatmap
            An empty heatmap that seeds every observed cell
        """
        return Heatmap(spec, Thresholds(min_count=1, min_fraction=0.0),
                       Region(region="none"))

    def test_init(self, heatmap: Heatmap) -> None:
        """ Test :class:`~tools.poses.grid.Heatmap` on an empty heatmap

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        assert heatmap.total_faces == 0
        assert heatmap.covered_cells == 0
        assert heatmap.observed_cells == 0
        assert heatmap.gap_fill_cells == 0
        assert heatmap.total_cells == 48
        assert heatmap.coverage_fraction == 0.0
        assert heatmap.counts().shape == (6, 8)

    def test_init_defaults_to_close(self, spec: GridSpec) -> None:
        """ Test that omitting `region` interpolates

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        """
        heatmap = Heatmap(spec, Thresholds(min_count=1, min_fraction=0.0))
        assert heatmap.region == Region(region="close", max_gap=10.0)
        # A closing radius of 2 cells at a 10 degree bin size
        assert spec.gap_cells(heatmap.region.max_gap) == 1

    def test_add_counts(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.add`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, -35.0, 0.0, 35.0]),
                    np.array([-25.0, -25.0, 5.0, 25.0]))
        counts = heatmap.counts()
        assert counts[0, 0] == 2
        assert counts[3, 4] == 1
        assert counts[5, 7] == 1
        assert counts.sum() == heatmap.total_faces == 4
        assert int(counts.sum()) == 4

    def test_add_vectorised(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.add` is vectorised

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        yaw = np.array([-35.0, -15.0, 5.0, 25.0])
        pitch = np.array([-25.0, -5.0, 15.0, 25.0])
        vectorised = Heatmap(heatmap.spec, heatmap.thresholds, heatmap.region)
        scalar = Heatmap(heatmap.spec, heatmap.thresholds, heatmap.region)
        vectorised.add(yaw, pitch)
        for y_val, p_val in zip(yaw, pitch):
            scalar.add(y_val, p_val)
        assert np.array_equal(vectorised.counts(), scalar.counts())
        assert vectorised.total_faces == scalar.total_faces == 4

    def test_add_clipped_contributes_to_boundary(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.add` retains out of range poses

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-400.0, 400.0]), np.array([-200.0, 200.0]))
        counts = heatmap.counts()
        assert counts[0, 0] == 1
        assert counts[5, 7] == 1
        assert heatmap.total_faces == 2

    def test_add_empty(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.add` rejects no values

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        with pytest.raises(ValueError):
            heatmap.add(np.array([]), np.array([]))

    def test_add_length_mismatch(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.add` rejects mismatched input

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        with pytest.raises(ValueError):
            heatmap.add(np.array([1.0, 2.0]), np.array([1.0]))

    def test_fractions(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.fractions`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0, 0.0, 0.0, 10.0]), np.zeros(4))
        fractions = heatmap.fractions()
        assert fractions.sum() == pytest.approx(1.0)
        assert fractions[3, 4] == pytest.approx(0.75)
        assert np.allclose(fractions, heatmap.counts() / heatmap.total_faces)

    def test_fractions_empty(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.fractions` on an empty heatmap

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        fractions = heatmap.fractions()
        assert fractions.shape == (6, 8)
        assert not fractions.any()

    def test_observed(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.observed`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0, 0.0]), np.array([0.0, 10.0]))
        assert np.array_equal(heatmap.observed(), heatmap.counts() > 0)
        assert heatmap.observed().sum() == 2

    _PARAMS: T.Any = ((1, 2, True),
                      (2, 2, True),
                      (3, 2, False),
                      (3, 3, True),
                      (3, 4, True))
    _IDS: T.Any = [f"min_count:{c},faces:{f},seed:{s}" for c, f, s in _PARAMS]

    @pytest.mark.parametrize("min_count, faces, expected", _PARAMS, ids=_IDS)
    def test_threshold_min_count(self, spec: GridSpec, min_count: int,
                                 faces: int, expected: bool) -> None:
        """ Test the absolute floor within :attr:`~tools.poses.grid.Heatmap.thresholds`

        Cells holding 2, 3 and 4 faces are seeds at an absolute floor of 3,
        except for the cell holding 2

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        min_count: int
            The absolute floor to apply
        faces: int
            The number of faces to place within a single cell
        expected: bool
            Whether that cell is expected to be a seed
        """
        heatmap = Heatmap(spec, Thresholds(min_count=min_count, min_fraction=0.0),
                          Region(region="none"))
        heatmap.add(np.zeros(faces), np.zeros(faces))
        assert heatmap.counts()[3, 4] == faces
        assert bool(heatmap.seeds()[3, 4]) is expected

    _PARAMS = ((0.05, 4, False),
               (0.05, 5, True),
               (0.05, 6, True),
               (0.06, 5, False))
    _IDS = [f"min_fraction:{f},faces:{n},seed:{s}" for f, n, s in _PARAMS]

    @pytest.mark.parametrize("min_fraction, faces, expected", _PARAMS, ids=_IDS)
    def test_threshold_min_fraction(self, spec: GridSpec, min_fraction: float,
                                    faces: int, expected: bool) -> None:
        """ Test the relative floor within :attr:`~tools.poses.grid.Heatmap.thresholds`

        Of 100 sampled faces, a cell holding 4, 5 or 6 faces is a seed at a
        relative floor of 5%, except for the cell holding 4

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        min_fraction: float
            The relative floor to apply
        faces: int
            The number of faces to place within the cell under test. The
            remainder are placed in a second cell
        expected: bool
            Whether the cell under test is expected to be a seed
        """
        heatmap = Heatmap(spec,
                          Thresholds(min_count=1, min_fraction=min_fraction),
                          Region(region="none"))
        heatmap.add(np.concatenate((np.zeros(faces), np.zeros(100 - faces) + 35.0)),
                    np.zeros(100))
        assert heatmap.total_faces == 100
        assert heatmap.counts()[3, 4] == faces
        assert bool(heatmap.seeds()[3, 4]) is expected

    def test_threshold_both_required(self, spec: GridSpec) -> None:
        """ Test that both thresholds must be met for a cell to be a seed

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        """
        heatmap = Heatmap(spec, Thresholds(min_count=20, min_fraction=0.05),
                          Region(region="none"))
        heatmap.add(np.concatenate((np.zeros(10), np.zeros(25) + 35.0)),
                    np.zeros(35))
        seeds = heatmap.seeds()
        # Passes the relative floor of 5 faces, but not the absolute floor of 20
        assert not seeds[3, 4]
        # Passes both floors
        assert seeds[3, 7]

    def test_region_none_is_identity(self, heatmap: Heatmap) -> None:
        """ Test that `region: "none"` performs no growth

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0, 35.0]), np.array([0.0, 0.0]))
        assert np.array_equal(heatmap.covered(), heatmap.seeds())

    def test__close_identity(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._close` at a zero radius

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        mask = _mask(heatmap.spec.shape, ((2, 1), (2, 2), (3, 3)))
        assert np.array_equal(heatmap._close(mask, 0), mask)

    def test__close_fills_interior_gap(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._close` bridging a one cell hole

        This is the core requirement: a gap that is an artefact of binning
        quantisation must not be reported as a pose the video never reached

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        mask = _mask(heatmap.spec.shape,
                     ((2, 2), (3, 2), (4, 2), (2, 4), (3, 4), (4, 4)))
        closed = heatmap._close(mask, 1)
        assert closed[3, 3]
        assert closed.shape == mask.shape
        # The hole is the only cell that is added
        assert np.argwhere(np.logical_and(closed, np.logical_not(mask))
                           ).tolist() == [[2, 3], [3, 3], [4, 3]]
        assert np.all(np.logical_and(mask, closed) == mask)

    def test__close_fills_larger_interior_gap(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._close` respects the radius

        A three cell hole is bridged at a radius of 2, but not at a radius of 1

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        cells = tuple((row, col) for row in (1, 2, 3, 4) for col in (1, 5))
        mask = _mask(heatmap.spec.shape, cells)
        assert not heatmap._close(mask, 1)[3, 3]
        closed = heatmap._close(mask, 2)
        assert closed[3, 3]

    def test__close_does_not_inflate_outline(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._close` does not dilate

        A lone interior cell must survive untouched, where a dilation would grow
        it into a 3 x 3 block and invent poses the video never reached

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        mask = _mask(heatmap.spec.shape, ((3, 3), ))
        closed = heatmap._close(mask, 1)
        assert np.array_equal(closed, mask)
        assert int(closed.sum()) == 1

    def test__close_preserves_concavity(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._close` leaves an `L` an `L`

        This is the property that `region: "hull"` deliberately sacrifices

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        mask = _mask(heatmap.spec.shape,
                     ((2, 2), (2, 3), (2, 4), (3, 2), (4, 2)))
        closed = heatmap._close(mask, 1)
        assert not closed[3, 3]
        assert np.array_equal(closed, mask)

    def test__close_no_edge_wrap(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._close` does not wrap

        A pose at the edge of the pitch or yaw range must not gain a band at the
        opposite edge of the lattice

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        shape = heatmap.spec.shape
        bottom = heatmap._close(_mask(shape, ((shape[0] - 1, 3), )), 1)
        assert not bottom[0].any()
        assert np.array_equal(bottom, _mask(shape, ((shape[0] - 1, 3), )))
        right = heatmap._close(_mask(shape, ((3, shape[1] - 1), )), 1)
        assert not right[:, 0].any()
        assert np.array_equal(right, _mask(shape, ((3, shape[1] - 1), )))

    def test__close_empty_and_full_idempotent(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._close` for degenerate masks

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        empty = np.zeros(heatmap.spec.shape, dtype=bool)
        full = np.ones(heatmap.spec.shape, dtype=bool)
        assert not heatmap._close(empty, 1).any()
        assert heatmap._close(full, 1).all()

    def test__close_degenerate_grid(self) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._close` on a single row lattice

        There is no room to grow into, so the mask is returned unchanged

        """
        spec = GridSpec(bin_size=10.0, yaw_range=40.0, pitch_range=10.0)
        heatmap = Heatmap(spec, Thresholds(min_count=1, min_fraction=0.0),
                          Region(region="none"))
        mask = _mask(spec.shape, ((0, 3), ))
        assert np.array_equal(heatmap._close(mask, 1), mask)

    _PARAMS = (1, 2, 3)
    _IDS = [f"radius:{r}" for r in _PARAMS]

    @pytest.mark.parametrize("radius", _PARAMS, ids=_IDS)
    def test__close_is_idempotent(self, heatmap: Heatmap, radius: int) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._close` is idempotent

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        radius: int
            The closing radius, in cells
        """
        cells = ((2, 1), (2, 2), (3, 3), (3, 4), (4, 1), (5, 6))
        mask = _mask(heatmap.spec.shape, cells)
        once = heatmap._close(mask, radius)
        assert np.array_equal(heatmap._close(once, radius), once)
        # Closing is extensive: an observed pose is never dropped
        assert np.all(np.logical_and(mask, once) == mask)

    def test__hull_fills_between_clusters(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._hull` spanning two clusters

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        first = tuple((row, 1) for row in (1, 2, 3))
        second = tuple((row, 6) for row in (1, 2, 3))
        mask = _mask(heatmap.spec.shape, first + second)
        hull = heatmap._hull(mask)
        # Everything geometrically between the two clusters is spanned
        assert hull[2, 3] and hull[2, 4]
        assert int(hull.sum()) == 18
        assert not hull[0, 0]

    def test__hull_contains_all_observed(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap._hull` is a superset of its input

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        cells = ((1, 1), (1, 4), (2, 6), (3, 2), (4, 5), (5, 1), (0, 3))
        mask = _mask(heatmap.spec.shape, cells)
        hull = heatmap._hull(mask)
        assert np.all(np.logical_and(mask, hull) == mask)
        assert int(hull.sum()) > int(mask.sum())

    def test__hull_degenerate_fewer_than_3_cells(self, heatmap: Heatmap,
                                                 caplog: pytest.LogCaptureFixture
                                                 ) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._hull` for a degenerate hull

        Fewer than three cells cannot bound an area, so the mask is returned
        unchanged rather than raising

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        caplog: :class:`pytest.LogCaptureFixture`
            Fixture for capturing log messages
        """
        mask = _mask(heatmap.spec.shape, ((3, 1), (3, 6)))
        caplog.set_level("DEBUG")
        assert np.array_equal(heatmap._hull(mask), mask)
        assert any("hull" in msg.lower() for msg in caplog.messages)

    def test__hull_collinear_points(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap._hull` for collinear cells

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        mask = _mask(heatmap.spec.shape, ((3, 1), (3, 3), (3, 5)))
        assert np.array_equal(heatmap._hull(mask), mask)

    def test_hull_polygon_vertices(self, spec: GridSpec) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.hull_polygon`

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        """
        heatmap = Heatmap(spec, Thresholds(min_count=1, min_fraction=0.0),
                          Region(region="none"))
        heatmap.add(np.array([-35.0, 35.0, 0.0]), np.array([-25.0, 25.0, 5.0]))
        assert heatmap.hull_polygon() == []
        heatmap.region = Region(region="hull", max_gap=0.0)
        polygon = heatmap.hull_polygon()
        assert len(polygon) >= 3
        assert all(isinstance(val, float) for point in polygon for val in point)
        # Counter clockwise: the signed area of the hull is positive
        area = sum(point[0] * nxt[1] - nxt[0] * point[1]
                   for point, nxt in zip(polygon, polygon[1:] + polygon[:1]))
        assert area > 0

    def test_covered_monotonic_in_max_gap(self, heatmap: Heatmap) -> None:
        """ Test that a larger gap tolerance never shrinks the covered region

        Two bars that are three cells apart are left alone at the default
        tolerance and bridged at 20 degrees

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        yaw = np.array([-25.0] * 6 + [15.0] * 6)
        pitch = np.array([-25.0, -15.0, -5.0, 5.0, 15.0, 25.0] * 2)
        heatmap.add(yaw, pitch)
        zero = _covered_with(heatmap, 0.0)
        ten = _covered_with(heatmap, 10.0)
        twenty = _covered_with(heatmap, 20.0)
        assert np.all(np.logical_and(zero, ten) == zero)
        assert np.all(np.logical_and(ten, twenty) == ten)
        assert int(zero.sum()) == 12
        assert int(twenty.sum()) == 18

    _PARAMS = (("none", 0.0), ("none", 10.0), ("close", 0.0), ("close", 10.0),
               ("close", 30.0), ("hull", 0.0))
    _IDS = [f"region:{r},max_gap:{g}" for r, g in _PARAMS]

    @pytest.mark.parametrize("region, max_gap", _PARAMS, ids=_IDS)
    def test_gap_fill_cells_non_negative(self,
                                         heatmap: Heatmap,
                                         region: str,
                                         max_gap: float) -> None:
        """ Test :attr:`~tools.poses.grid.Heatmap.gap_fill_cells` across regions

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        region: str
            The region strategy to apply
        max_gap: float
            The gap tolerance to apply
        """
        heatmap.add(np.array([-35.0, -15.0, 35.0, 5.0]),
                    np.array([5.0, 5.0, -5.0, 25.0]))
        heatmap.region = Region(region=T.cast("T.Any", region), max_gap=max_gap)
        assert heatmap.gap_fill_cells >= 0

    def test_gap_fill_cells_accounting(self, heatmap: Heatmap) -> None:
        """ Test :attr:`~tools.poses.grid.Heatmap.gap_fill_cells` accounting

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, -15.0, 35.0]), np.array([5.0, 5.0, 5.0]))
        heatmap.region = Region(region="close", max_gap=20.0)
        assert heatmap.gap_fill_cells == (heatmap.covered_cells
                                          - heatmap.observed_cells)

    def test_covered_recomputes_on_threshold_change(self,
                                                    heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.covered` re-tunes lazily

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0, 10.0, 10.0]), np.zeros(3))
        assert heatmap.covered_cells == 2
        heatmap.thresholds.min_count = 2
        assert heatmap.covered_cells == 1

    def test_covered_recomputes_on_region_change(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.covered` re-tunes lazily

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, -15.0]), np.array([5.0, 5.0]))
        assert heatmap.covered_cells == 2
        heatmap.region = Region(region="close", max_gap=10.0)
        assert heatmap.covered_cells == 3

    def test_lookup_table_aliases_covered(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.lookup_table`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0]), np.array([0.0]))
        assert np.array_equal(heatmap.lookup_table(), heatmap.covered())

    _PARAMS = ((0.0, 0.0, True),
               (-35.0, 5.0, True),
               (-25.0, 5.0, False),
               (25.0, 5.0, False),
               (400.0, 400.0, False))
    _IDS = [f"yaw:{y},pitch:{p},expected:{e}" for y, p, e in _PARAMS]

    @pytest.mark.parametrize("yaw, pitch, expected", _PARAMS, ids=_IDS)
    def test_contains(self, heatmap: Heatmap, yaw: float, pitch: float,
                      expected: bool) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.contains`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        yaw: float
            The yaw value to look up
        pitch: float
            The pitch value to look up
        expected: bool
            Whether the pose is expected to be covered
        """
        heatmap.add(np.array([-35.0, 0.0]), np.array([5.0, 0.0]))
        row, col = heatmap.spec.indices(yaw, pitch)
        assert bool(heatmap.contains(yaw, pitch)[0]) is expected
        assert bool(heatmap.contains(yaw, pitch)[0]) is bool(
            heatmap.lookup_table()[row[0], col[0]])

    def test_contains_vectorised(self, heatmap: Heatmap) -> None:
        """ Test that :meth:`~tools.poses.grid.Heatmap.contains` is vectorised

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([0.0]), np.array([0.0]))
        retval = heatmap.contains(np.array([0.0, 25.0]), np.array([0.0, 5.0]))
        assert retval.shape == (2, )
        assert retval.dtype == np.bool_
        assert list(retval) == [True, False]

    def test_contains_covers_intermediary_poses(self, heatmap: Heatmap) -> None:
        """ Test that an unobserved intermediary pose is covered

        This is the end to end version of the requirement: a pose landing in a
        binned gap must be accepted under `close` and rejected under `none`

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, -15.0]), np.array([5.0, 5.0]))
        assert not heatmap.observed()[3, 1]
        assert not heatmap.contains(-25.0, 5.0)[0]
        heatmap.region = Region(region="close", max_gap=10.0)
        assert heatmap.contains(-25.0, 5.0)[0]
        assert not heatmap.contains(-25.0, -25.0)[0]

    def test_contains_matches_hand_recipe(self, heatmap: Heatmap) -> None:
        """ Test :meth:`~tools.poses.grid.Heatmap.contains` against the stored recipe

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, -15.0]), np.array([5.0, 5.0]))
        heatmap.region = Region(region="close", max_gap=10.0)
        data = {"grid": heatmap.spec.to_dict(),
                "covered": heatmap.to_dict()["covered"]}
        for yaw, pitch in ((-35.0, 5.0), (-25.0, 5.0), (0.0, 0.0), (35.0, 25.0)):
            covered = np.array(data["covered"], dtype=bool)
            bin_size = data["grid"]["bin_size"]
            yaw_range = data["grid"]["yaw_range"]
            pitch_range = data["grid"]["pitch_range"]
            col = int(np.clip((yaw + yaw_range) / bin_size, 0, covered.shape[1] - 1))
            row = int(np.clip((pitch + pitch_range) / bin_size,
                              0, covered.shape[0] - 1))
            assert bool(covered[row, col]) is bool(heatmap.contains(yaw, pitch)[0])

    def test_properties_consistent(self, heatmap: Heatmap) -> None:
        """ Test that the heatmap's properties agree with its arrays

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        heatmap.add(np.array([-35.0, 0.0, 35.0]), np.array([5.0, 0.0, -5.0]))
        heatmap.region = Region(region="close", max_gap=20.0)
        covered = heatmap.covered()
        assert heatmap.covered_cells == int(covered.sum())
        assert heatmap.coverage_fraction == heatmap.covered_cells / heatmap.total_cells
        assert heatmap.total_cells == (heatmap.spec.pitch_bins
                                       * heatmap.spec.yaw_bins)

    def test_all_covered(self, spec: GridSpec) -> None:
        """ Test a fully covered lattice

        A dense, uniform distribution holds at least one face in every cell, so
        every cell is a seed

        Parameters
        ----------
        spec: GridSpec
            The lattice under test
        """
        heatmap = Heatmap(spec, Thresholds(min_count=1, min_fraction=0.0),
                          Region(region="none"))
        for row in range(spec.pitch_bins):
            for col in range(spec.yaw_bins):
                heatmap.add(spec.bin_centers["yaw"][col],
                            spec.bin_centers["pitch"][row])
        assert heatmap.total_faces == 48
        assert heatmap.coverage_fraction == 1.0
        assert heatmap.covered().all()

    def test_deterministic(self, heatmap: Heatmap) -> None:
        """ Test that identical input produces an identical heatmap

        Parameters
        ----------
        heatmap: Heatmap
            The heatmap under test
        """
        yaw = np.array([35.0, -35.0, 0.0, 5.0, -15.0])
        pitch = np.array([25.0, 25.0, 5.0, -5.0, 5.0])
        first = Heatmap(heatmap.spec, heatmap.thresholds,
                        Region(region="close", max_gap=10.0))
        second = Heatmap(heatmap.spec, heatmap.thresholds,
                         Region(region="close", max_gap=10.0))
        first.add(yaw, pitch)
        second.add(yaw[::-1], pitch[::-1])
        assert np.array_equal(first.counts(), second.counts())
        assert np.array_equal(first.covered(), second.covered())
        assert first.stats() == second.stats()


def _covered_with(heatmap: Heatmap, max_gap: float) -> npt.NDArray[np.bool_]:
    """Obtain the covered region of the given heatmap at the given gap tolerance

    Parameters
    ----------
    heatmap: Heatmap
        The heatmap to read
    max_gap: float
        The gap tolerance to apply, in degrees

    Returns
    -------
    :class:`numpy.ndarray`
        The covered region
    """
    heatmap.region = Region(region="close", max_gap=max_gap)
    return heatmap.covered()
