#!/usr/bin/env python3
"""Grid geometry, thresholds and the pose heatmap engine for the poses tool"""
from __future__ import annotations
import logging
import typing as T

from dataclasses import dataclass

import numpy as np

from lib.utils import FaceswapError, get_module_objects

if T.TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

RegionType = T.Literal["none", "close", "hull"]
"""The supported gap filling strategies for the covered region"""

_REGION_CHOICES: tuple[RegionType, ...] = ("none", "close", "hull")
"""The valid values for :attr:`Region.region`"""

_ShiftPair = tuple[tuple[slice, slice], tuple[slice, slice]]
"""A `(destination, source)` pair of 2D slice indices, for shifting a mask by one cell"""


@dataclass
class GridSpec:
    """The geometry of the yaw x pitch lattice

    Both axes are symmetric about zero, matching the convention that
    :class:`~tools.sort.sort_methods_aligned.SortPitch` uses for binning.

    Parameters
    ----------
    bin_size
        The width, in degrees, of a single cell on both axes. Default: `5.0`
    yaw_range
        The maximum absolute yaw, in degrees, that the lattice spans.
        Default: `90.0`
    pitch_range
        The maximum absolute pitch, in degrees, that the lattice spans.
        Default: `90.0`
    """
    bin_size: float = 5.0
    yaw_range: float = 90.0
    pitch_range: float = 90.0

    def __post_init__(self) -> None:
        """Validate the requested geometry

        Raises
        ------
        ValueError
            If any of the given values is not a positive magnitude
        """
        for name in ("bin_size", "yaw_range", "pitch_range"):
            value = getattr(self, name)
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero. Given: {value}")

    @property
    def yaw_bins(self) -> int:
        """int: The number of cells on the yaw axis"""
        retval = max(1, int(round(2 * self.yaw_range / self.bin_size)))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def pitch_bins(self) -> int:
        """int: The number of cells on the pitch axis"""
        retval = max(1, int(round(2 * self.pitch_range / self.bin_size)))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def shape(self) -> tuple[int, int]:
        """tuple[int, int]: The `(rows, columns)` shape of the lattice.

        Pitch is the outer axis, so that `counts[pitch][yaw]` reads like a table
        """
        return self.pitch_bins, self.yaw_bins

    @property
    def bin_edges(self) -> dict[str, npt.NDArray[np.float64]]:
        """dict[str, :class:`numpy.ndarray`]: The inclusive outer edge value of
        every cell, keyed by axis"""
        retval = {
            "yaw": np.linspace(-self.yaw_range, self.yaw_range, self.yaw_bins + 1),
            "pitch": np.linspace(-self.pitch_range, self.pitch_range, self.pitch_bins + 1)}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def bin_centers(self) -> dict[str, npt.NDArray[np.float64]]:
        """dict[str, :class:`numpy.ndarray`]: The midpoint, in degrees, of every
        cell, keyed by axis"""
        retval = {key: (val[:-1] + val[1:]) / 2
                  for key, val in self.bin_edges.items()}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def indices(self,
                yaw: float | npt.NDArray[np.float64],
                pitch: float | npt.NDArray[np.float64]
                ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """Obtain the `(row, column)` cell index for the given poses.

        `row` indexes pitch and `column` indexes yaw. Out of range values are
        clipped into the boundary cells rather than being dropped, so that a
        `solvePnP` outlier lands in a boundary cell as a visible spike and still
        contributes to the totals.

        Parameters
        ----------
        yaw
            The yaw value(s), in degrees
        pitch
            The pitch value(s), in degrees

        Returns
        -------
        row
            The clipped pitch index for each given value
        col
            The clipped yaw index for each given value
        """
        row_vals = np.atleast_1d(np.asarray(pitch, dtype=np.float64))
        col_vals = np.atleast_1d(np.asarray(yaw, dtype=np.float64))
        row = np.floor((row_vals + self.pitch_range) / self.bin_size).astype(np.int64)
        col = np.floor((col_vals + self.yaw_range) / self.bin_size).astype(np.int64)
        row = np.clip(row, 0, self.pitch_bins - 1)
        col = np.clip(col, 0, self.yaw_bins - 1)
        logger.trace("rows: %s, cols: %s", row, col)  # type:ignore[attr-defined]
        return row, col

    def gap_cells(self, max_gap_degrees: float) -> int:
        """The closing radius, in cells, for the given gap tolerance.

        The tolerance is held in degrees rather than cells so that the amount of
        interpolation that a tolerance buys does not change with `bin_size`.

        Parameters
        ----------
        max_gap_degrees
            The largest empty span, in degrees, that is bridged

        Returns
        -------
        int
            The equivalent radius in cells. Sub-bin tolerances return `0`
        """
        retval = max(0, int(round(max_gap_degrees / self.bin_size)))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def to_dict(self) -> dict[str, T.Any]:
        """Serialise the grid geometry, including the derived bin counts

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The geometry as a json serializable dict
        """
        retval = {"bin_size": self.bin_size,
                  "yaw_range": self.yaw_range,
                  "pitch_range": self.pitch_range,
                  "yaw_bins": self.yaw_bins,
                  "pitch_bins": self.pitch_bins}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @classmethod
    def from_dict(cls, data: dict[str, T.Any]) -> GridSpec:
        """Obtain a :class:`GridSpec` from a stored `grid` block

        Derived values within the given dict are ignored and recalculated, so a
        hand-edited or stale `yaw_bins` cannot disagree with the geometry.

        Parameters
        ----------
        data
            The stored grid block

        Returns
        -------
        GridSpec
            The grid geometry

        Raises
        ------
        FaceswapError
            If any of the required keys are missing or hold invalid values
        """
        if not isinstance(data, dict):
            raise FaceswapError(f"Grid data is not a dict: {type(data)}")
        for key in ("bin_size", "yaw_range", "pitch_range"):
            if key not in data:
                raise FaceswapError(f"Grid data is missing required key: '{key}'")
        try:
            retval = cls(bin_size=float(data["bin_size"]),
                         yaw_range=float(data["yaw_range"]),
                         pitch_range=float(data["pitch_range"]))
        except (TypeError, ValueError) as err:
            raise FaceswapError(f"Invalid grid data: {err}") from err
        logger.debug("Created %s from stored data", retval)  # type:ignore[attr-defined]
        return retval


@dataclass
class Thresholds:
    """The tunable seed selection rule.

    A cell is a seed when it holds at least `min_count` faces *and* at least
    `min_fraction` of all sampled faces. The two floors are complementary:
    `min_count` alone lets a long video look richly covered in a handful of
    cells, `min_fraction` alone marks a cell covered by a single face in a
    single face video.

    Parameters
    ----------
    min_count
        The absolute floor of faces within a cell. Default: `1`
    min_fraction
        The relative floor of all faces within a cell. Default: `0.01`
    """
    min_count: int = 1
    min_fraction: float = 0.01

    def __post_init__(self) -> None:
        """Validate the requested thresholds

        Raises
        ------
        ValueError
            If `min_count` is negative or `min_fraction` is not a ratio
        """
        if self.min_count < 0:
            raise ValueError(
                f"min_count cannot be negative. Given: {self.min_count}")
        if not 0 <= self.min_fraction <= 1:
            raise ValueError(
                "min_fraction must be between 0 and 1. "
                f"Given: {self.min_fraction}")

    def to_dict(self) -> dict[str, T.Any]:
        """Serialise the thresholds

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The thresholds as a json serializable dict
        """
        retval = {"min_count": self.min_count,
                  "min_fraction": self.min_fraction}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @classmethod
    def from_dict(cls, data: dict[str, T.Any] | None) -> Thresholds:
        """Obtain :class:`Thresholds` from a stored `thresholds` block

        A missing or null block falls back to the default thresholds, so that a
        document written by an earlier revision still loads.

        Parameters
        ----------
        data
            The stored thresholds block

        Returns
        -------
        Thresholds
            The seed selection thresholds

        Raises
        ------
        FaceswapError
            If the given data is not a dict or holds invalid values
        """
        if not data:
            return cls()
        if not isinstance(data, dict):
            raise FaceswapError(f"Threshold data is not a dict: {type(data)}")
        try:
            retval = cls(min_count=int(data.get("min_count", 1)),
                         min_fraction=float(data.get("min_fraction", 0.01)))
        except (TypeError, ValueError) as err:
            raise FaceswapError(f"Invalid threshold data: {err}") from err
        logger.debug("Created %s from stored data", retval)  # type:ignore[attr-defined]
        return retval


@dataclass
class Region:
    """How the observed seed cells are grown into a contiguous covered area

    Kept separate from :class:`Thresholds` so that "what was observed" and "how
    much did we interpolate" remain distinct, separately tunable and separately
    serialised concepts.

    Parameters
    ----------
    region
        The gap filling strategy. `none` returns the threshold mask unchanged,
        `close` applies morphological closing with `max_gap` and `hull` takes
        the convex hull of the seed cells. Default: `"close"`
    max_gap
        The largest empty span, in degrees, that `close` will bridge.
        Default: `10.0`
    """
    region: RegionType = "close"
    max_gap: float = 10.0

    def __post_init__(self) -> None:
        """Validate the requested region configuration

        Raises
        ------
        ValueError
            If `region` is not a known strategy or `max_gap` is negative
        """
        if self.region not in _REGION_CHOICES:
            raise ValueError(
                f"Unknown region: '{self.region}'. "
                f"Valid regions: {list(_REGION_CHOICES)}")
        if self.max_gap < 0:
            raise ValueError(f"max_gap cannot be negative. Given: {self.max_gap}")

    def to_dict(self, spec: GridSpec | None = None) -> dict[str, T.Any]:
        """Serialise the region configuration

        Parameters
        ----------
        spec
            The grid geometry that the region will be applied to. Used for
            logging only. Default: `None`

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The region as a json serializable dict. `max_gap` is renamed to its
            on-disk spelling
        """
        if spec is not None:
            logger.debug("Region '%s' with a closing radius of %s cells",
                         self.region, spec.gap_cells(self.max_gap))
        retval = {"region": self.region,
                  "max_gap_degrees": self.max_gap}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @classmethod
    def from_dict(cls, data: dict[str, T.Any] | None) -> Region:
        """Obtain :class:`Region` from a stored `coverage` block

        A missing or null `region` falls back to the default strategy, so that a
        document written by an earlier revision still loads.

        Parameters
        ----------
        data
            The stored coverage block

        Returns
        -------
        Region
            The gap filling configuration

        Raises
        ------
        FaceswapError
            If the given data is not a dict or holds invalid values
        """
        if not data:
            return cls()
        if not isinstance(data, dict):
            raise FaceswapError(f"Region data is not a dict: {type(data)}")
        region = data.get("region") or "close"
        try:
            retval = cls(region=T.cast("RegionType", region),
                         max_gap=float(data.get("max_gap_degrees", 10.0)))
        except (TypeError, ValueError) as err:
            raise FaceswapError(f"Invalid region data: {err}") from err
        logger.debug("Created %s from stored data", retval)  # type:ignore[attr-defined]
        return retval


class Heatmap:  # pylint:disable=too-many-public-methods
    """The pose heatmap.

    Holds a raw observation histogram over a :class:`GridSpec` lattice. Every
    derived value - seeds, the covered region, the hull and the coverage
    statistics - is recalculated from the histogram on demand, so thresholds
    and the gap tolerance can be re-tuned without re-sampling the poses.

    Parameters
    ----------
    spec
        The geometry of the lattice
    thresholds
        The seed selection rule
    region
        The gap filling configuration. Default: `Region()`, which is `close`
    """
    def __init__(self,
                 spec: GridSpec,
                 thresholds: Thresholds,
                 region: Region | None = None) -> None:
        logger.debug("Initializing %s: (spec: %s, thresholds: %s, region: %s)",
                     self.__class__.__name__, spec, thresholds, region)
        self.spec = spec
        self.thresholds = thresholds
        self.region = region if region is not None else Region()
        self._counts = np.zeros(self.spec.shape, dtype=np.int32)
        self._total_faces = 0
        logger.debug("Initialized %s", self.__class__.__name__)

    # << PROPERTIES >> #

    @property
    def total_faces(self) -> int:
        """int: The number of faces that have been added to the heatmap"""
        logger.trace(self._total_faces)  # type:ignore[attr-defined]
        return self._total_faces

    @property
    def observed_cells(self) -> int:
        """int: The number of cells that hold at least one face"""
        retval = int(self.observed().sum())
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def covered_cells(self) -> int:
        """int: The number of cells in the covered region"""
        retval = int(self.covered().sum())
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def gap_fill_cells(self) -> int:
        """int: The number of cells that are covered but were never observed"""
        retval = self.covered_cells - self.observed_cells
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def total_cells(self) -> int:
        """int: The total number of cells in the lattice"""
        retval = self.spec.pitch_bins * self.spec.yaw_bins
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @property
    def coverage_fraction(self) -> float:
        """float: The proportion of the lattice that is covered"""
        retval = self.covered_cells / self.total_cells if self.total_cells else 0.0
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    # << PUBLIC >> #

    def add(self,
            yaw: float | npt.NDArray[np.float32] | npt.NDArray[np.float64],
            pitch: float | npt.NDArray[np.float32] | npt.NDArray[np.float64]) -> None:
        """Accumulate the given poses into the histogram

        Accepts either scalars or `(N,)` arrays and performs a single
        :func:`numpy.bincount` for the whole batch.

        Parameters
        ----------
        yaw
            The yaw value(s), in degrees
        pitch
            The pitch value(s), in degrees

        Raises
        ------
        ValueError
            If no values are given, or if `yaw` and `pitch` differ in length
        """
        yaw_arr = np.ravel(np.asarray(yaw, dtype=np.float64))
        pitch_arr = np.ravel(np.asarray(pitch, dtype=np.float64))
        if not yaw_arr.size or not pitch_arr.size:
            raise ValueError("Cannot add poses to the heatmap: no values given")
        if yaw_arr.size != pitch_arr.size:
            raise ValueError(
                "Cannot add poses to the heatmap: yaw and pitch must be the "
                f"same length. Given: {yaw_arr.size} and {pitch_arr.size}")
        row, col = self.spec.indices(yaw_arr, pitch_arr)
        flat = row * self.spec.yaw_bins + col
        binned = np.bincount(flat, minlength=self.total_cells)
        self._counts += binned.reshape(self.spec.shape).astype(np.int32)
        self._total_faces += int(yaw_arr.size)
        logger.debug("Added %s faces. Total faces: %s",  # type:ignore[attr-defined]
                     yaw_arr.size, self._total_faces)

    def counts(self) -> npt.NDArray[np.int32]:
        """The raw observation histogram

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` copy of the counts
        """
        retval = self._counts.copy()
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def fractions(self) -> npt.NDArray[np.float64]:
        """The proportion of all sampled faces that each cell holds

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` array of ratios that sums to `1.0` for a
            non-empty heatmap
        """
        retval = self.counts() / max(self._total_faces, 1)
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def observed(self) -> npt.NDArray[np.bool_]:
        """The cells that hold at least one face

        Derived from the histogram rather than stored, so that it can never
        disagree with :meth:`counts`

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` boolean mask
        """
        retval = self.counts() > 0
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def seeds(self) -> npt.NDArray[np.bool_]:
        """The threshold mask, prior to any region growth

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` boolean mask
        """
        retval = self._threshold(self.counts())
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def covered(self) -> npt.NDArray[np.bool_]:
        """The region that a downstream filter acts on

        This is the grown region, so it contains every observed pose *and* the
        intermediary poses between them.

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` boolean mask
        """
        retval = self._grow(self.seeds())
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def lookup_table(self) -> npt.NDArray[np.bool_]:
        """The covered region, named for downstream consumers

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` boolean mask
        """
        retval = self.covered()
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def contains(self,
                 yaw: float | npt.NDArray[np.float64],
                 pitch: float | npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """Whether the given poses fall within the covered region

        This is the downstream filter api, and the reference implementation of
        the consumption recipe that :class:`~tools.poses.store.HeatmapStore`
        documents.

        Parameters
        ----------
        yaw
            The yaw value(s), in degrees
        pitch
            The pitch value(s), in degrees

        Returns
        -------
        :class:`numpy.ndarray`
            A boolean for each given pose
        """
        row, col = self.spec.indices(yaw, pitch)
        retval = self.lookup_table()[row, col]
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def hull_polygon(self) -> list[tuple[float, float]]:
        """The convex hull of the observed cells, in `(yaw, pitch)` degrees

        Returns
        -------
        list[tuple[float, float]]
            The counter clockwise hull vertices, or an empty list if the region
            is not `hull`
        """
        if self.region.region != "hull":
            return []
        retval = [(float(yaw), float(pitch))
                  for yaw, pitch in self._chain(self._points(self.observed()))]
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def stats(self) -> dict[str, T.Any]:
        """The coverage roll-up for the current thresholds and region

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The cell counts and fractions of the current covered region
        """
        retval = {"total_cells": self.total_cells,
                  "covered_cells": self.covered_cells,
                  "observed_cells": self.observed_cells,
                  "coverage_fraction": self.coverage_fraction,
                  "observed_fraction": self.observed_cells / self.total_cells,
                  "gap_fill_cells": self.gap_fill_cells}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def to_dict(self) -> dict[str, T.Any]:
        """The histogram and the covered region as json serializable lists

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The `counts` and `covered` blocks. `covered` holds `0`/`1` rather
            than `true`/`false` so that the rows stay compact and are trivial to
            hand edit
        """
        retval = {"counts": self.counts().tolist(),
                  "covered": self.covered().astype(np.int32).tolist()}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    # << PRIVATE >> #

    def _threshold(self, counts: npt.NDArray[np.int32]) -> npt.NDArray[np.bool_]:
        """The seed selection mask for the given counts

        Parameters
        ----------
        counts
            The observation histogram

        Returns
        -------
        :class:`numpy.ndarray`
            A boolean mask of the cells that hold both the absolute and the
            relative minimum number of faces
        """
        retval = ((counts >= self.thresholds.min_count)
                  & (counts >= self.thresholds.min_fraction * self._total_faces))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _grow(self, seeds: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """Apply the configured region strategy to the given seeds

        Parameters
        ----------
        seeds
            The threshold mask

        Returns
        -------
        :class:`numpy.ndarray`
            The grown region
        """
        if self.region.region == "none":
            retval = np.array(seeds, dtype=bool, copy=True)
        elif self.region.region == "hull":
            retval = self._hull(seeds)
        else:
            retval = self._close(seeds, self.spec.gap_cells(self.region.max_gap))
        logger.debug("Region '%s': %s seeds -> %s covered cells",
                     self.region.region, int(np.sum(seeds)), int(np.sum(retval)))
        return retval

    def _shift_or(self,
                  mask: npt.NDArray[np.bool_],
                  axis: int,
                  radius: int) -> npt.NDArray[np.bool_]:
        """Dilate the given mask by `radius` cells along `axis`

        The structuring element is a separable box, so one cell at a time is
        enough. Cells that would be shifted beyond the edge of the lattice are
        dropped rather than wrapped, so a pose at the top of the pitch range
        cannot bridge to the bottom of it.

        Parameters
        ----------
        mask
            The mask to dilate
        axis
            `1` for the yaw axis, `0` for the pitch axis
        radius
            The number of cells to dilate by. `0` is the identity

        Returns
        -------
        :class:`numpy.ndarray`
            The dilated mask
        """
        retval = np.array(mask, dtype=bool, copy=True)
        length = retval.shape[axis]
        if radius <= 0 or length < 2:
            return retval
        for _ in range(radius):
            previous = retval
            retval = previous.copy()
            for dst, src in _shift_slices(axis, length):
                retval[dst] |= previous[src]
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _shift_and(self,
                   mask: npt.NDArray[np.bool_],
                   axis: int,
                   radius: int) -> npt.NDArray[np.bool_]:
        """Erode the given mask by `radius` cells along `axis`

        The mirror of :meth:`_shift_or`. A cell at the edge of the lattice has
        no neighbour beyond it to erode against, so the edge of the axis is
        cleared rather than being left in place.

        Parameters
        ----------
        mask
            The mask to erode
        axis
            `1` for the yaw axis, `0` for the pitch axis
        radius
            The number of cells to erode by. `0` is the identity

        Returns
        -------
        :class:`numpy.ndarray`
            The eroded mask
        """
        retval = np.array(mask, dtype=bool, copy=True)
        length = retval.shape[axis]
        if radius <= 0 or length < 2:
            return retval
        for _ in range(radius):
            previous = retval
            retval = previous.copy()
            for dst, src in _shift_slices(axis, length):
                retval[dst] &= previous[src]
            if axis == 0:
                retval[0, :] = False
                retval[-1, :] = False
            else:
                retval[:, 0] = False
                retval[:, -1] = False
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _close(self, mask: npt.NDArray[np.bool_], radius: int) -> npt.NDArray[np.bool_]:
        """Morphologically close the given mask

        Dilating and then eroding by the same box fills gaps up to `radius` cells
        wide without pushing the outer boundary outwards, which is what
        separates a closing from a dilation: a dilation invents poses outside
        the region the video actually reaches.

        The given mask is unioned back into the result. Erosion has nothing to
        erode a cell at the edge of the lattice against, so without this a pose
        on the boundary of the pitch or yaw range could be dropped from a region
        that is required to contain every observed pose.

        Truncating the structure at the edge of the lattice is what keeps the
        region from growing outwards, but it does mean that a larger radius can
        interpolate less along an axis that the lattice has no room for.

        Parameters
        ----------
        mask
            The mask to close
        radius
            The closing radius, in cells. `0` is the identity

        Returns
        -------
        :class:`numpy.ndarray`
            The closed mask. Always a superset of the given mask
        """
        retval = self._shift_or(mask, 1, radius)
        retval = self._shift_or(retval, 0, radius)
        retval = self._shift_and(retval, 1, radius)
        retval = self._shift_and(retval, 0, radius)
        retval |= np.asarray(mask, dtype=bool)
        logger.debug("Closed a mask of %s cells to a radius of %s: %s cells",
                     int(np.sum(mask)), radius, int(np.sum(retval)))
        return retval

    def _hull(self, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
        """The convex hull of the given mask's cell centres

        Parameters
        ----------
        mask
            The mask to take the hull of

        Returns
        -------
        :class:`numpy.ndarray`
            A mask of the rasterised hull. Fewer than three cells cannot bound
            an area, so the mask is returned unchanged
        """
        points = self._points(mask)
        if len(points) < 3:
            logger.debug("Cannot hull %s cells. Returning the mask unchanged",
                         len(points))
            return np.array(mask, dtype=bool, copy=True)
        polygon = self._chain(points)
        if len(polygon) < 3:
            logger.debug("Hull of %s cells is degenerate. "
                         "Returning the mask unchanged", len(points))
            return np.array(mask, dtype=bool, copy=True)
        retval = self._rasterize(polygon)
        logger.debug("Hulled %s cells to %s cells",
                     int(np.sum(mask)), int(np.sum(retval)))
        return retval

    def _points(self, mask: npt.NDArray[np.bool_]) -> list[tuple[float, float]]:
        """The `(yaw, pitch)` centre of every set cell, in `(yaw, pitch)` order

        Parameters
        ----------
        mask
            The mask to read

        Returns
        -------
        list[tuple[float, float]]
            One `(yaw, pitch)` degree pair per set cell, sorted by yaw
        """
        row, col = np.nonzero(mask)
        centers = self.spec.bin_centers
        retval = [(float(centers["yaw"][c]), float(centers["pitch"][r]))
                  for r, c in sorted(zip(row, col), key=lambda idx: idx[1])]
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    @staticmethod
    def _chain(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Andrew's monotone chain convex hull over the given `(yaw, pitch)` points

        Parameters
        ----------
        points
            The points to hull. Duplicates are dropped

        Returns
        -------
        list[tuple[float, float]]
            The hull vertices in counter clockwise order
        """
        unique = sorted(set(points))
        if len(unique) <= 2:
            return unique

        def half(sequence: T.Iterable[tuple[float, float]]
                 ) -> list[tuple[float, float]]:
            """Build one side of the hull over the given sequence"""
            chain: list[tuple[float, float]] = []
            for point in sequence:
                while len(chain) >= 2:
                    (ox, oy), (ax, ay) = chain[-2], chain[-1]
                    if (ax - ox) * (point[1] - ay) - (ay - oy) * (point[0] - ax) <= 0:
                        chain.pop()
                    else:
                        break
                chain.append(point)
            return chain

        lower = half(unique)
        upper = half(reversed(unique))
        retval = lower[:-1] + upper[:-1]
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _rasterize(self, polygon: list[tuple[float, float]]) -> npt.NDArray[np.bool_]:
        """Rasterise a convex `(yaw, pitch)` polygon back onto the lattice

        A cell is covered when its centre falls on or inside every edge of the
        polygon.

        Parameters
        ----------
        polygon
            The counter clockwise polygon vertices

        Returns
        -------
        :class:`numpy.ndarray`
            A `(pitch_bins, yaw_bins)` boolean mask
        """
        vertices = np.array(polygon, dtype=np.float64)
        centers = self.spec.bin_centers
        grid_yaw, grid_pitch = np.meshgrid(centers["yaw"], centers["pitch"])
        points_yaw = grid_yaw.ravel()
        points_pitch = grid_pitch.ravel()
        inside = np.ones(points_yaw.shape, dtype=bool)
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            edge_yaw = end[0] - start[0]
            edge_pitch = end[1] - start[1]
            inside &= ((edge_yaw * (points_pitch - start[1])
                        - edge_pitch * (points_yaw - start[0])) >= 0)
        retval = inside.reshape(self.spec.shape)
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval


def _shift_slices(axis: int, length: int) -> tuple[_ShiftPair, _ShiftPair]:
    """The `(destination, source)` slice pairs that shift a mask by one cell

    Parameters
    ----------
    axis
        The axis to shift along
    length
        The length of that axis

    Returns
    -------
    tuple[tuple[:class:`slice`, :class:`slice`], tuple[:class:`slice`, :class:`slice`]]
        The forward and backward index pairs
    """
    head = slice(0, length - 1)
    tail = slice(1, None)
    whole = slice(None)
    if axis == 0:
        forward: _ShiftPair = ((head, whole), (tail, whole))
        backward: _ShiftPair = ((tail, whole), (head, whole))
    else:
        forward = ((whole, head), (whole, tail))
        backward = ((whole, tail), (whole, head))
    retval = (forward, backward)
    logger.trace(retval)  # type:ignore[attr-defined]
    return retval


__all__ = get_module_objects(__name__)
