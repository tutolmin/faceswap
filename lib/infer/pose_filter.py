#!/usr/bin/env python3
"""Pose document reader and pose conversion helper for the extract aligner filter

This module is self-contained, consuming only the frozen on-disk contract published by
the ``poses`` tool with stdlib ``json`` and ``numpy``. It must never import from
``tools`` or ``plugins`` so that the ``lib`` package keeps its dependency direction.
"""
from __future__ import annotations

import logging
import os
import typing as T

import cv2
import numpy as np

from lib.serializer import get_serializer
from lib.utils import FaceswapError, get_module_objects

if T.TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)

_STORE_VERSION = 1
"""The pose-document schema this reader supports. Must equal
:data:`tools.poses.store._STORE_VERSION`."""

_REQUIRED_KEYS = ("grid", "covered")
"""Keys that a supported document must hold."""


def rotation_pitch_yaw(
        rotation: npt.NDArray[np.float32]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert ``(N, 3, 1)`` rotation vectors to ``(pitch, yaw)`` in degrees.

    Mirrors :meth:`lib.align.pose.PoseEstimate._get_pitch_yaw_roll` so that the filter
    reports the same angles as the ``poses`` tool, rather than the hand-rolled
    :class:`lib.align.pose.Batch3D` formulas.

    Parameters
    ----------
    rotation
        The ``(N, 3, 1)`` rotation vectors, or a single ``(3, 1)`` vector

    Returns
    -------
    tuple
        The ``(N, )`` pitch and yaw, in degrees
    """
    vectors = np.asarray(rotation, dtype="float32").reshape(-1, 3, 1)
    if not vectors.shape[0]:
        empty = np.empty(0, dtype="float64")
        return empty, empty

    euler = np.empty((vectors.shape[0], 3), dtype="float64")
    for idx, vec in enumerate(vectors):
        proj = np.zeros((3, 4), dtype="float32")
        proj[:3, :3] = cv2.Rodrigues(vec)[0]
        euler[idx] = cv2.decomposeProjectionMatrix(proj)[-1].squeeze()
    logger.trace("euler: %s", euler)  # type:ignore[attr-defined]
    return euler[:, 0], euler[:, 1]


class PoseCoverage:
    """Reads a ``poses`` json sidecar and answers pose-containment queries.

    Parameters
    ----------
    file_path
        The full path to the ``<alignments_stem>_pose.json`` document

    Raises
    ------
    :class:`lib.utils.FaceswapError`
        If the file is missing, not valid json, is an unsupported version, is missing a
        required key, or its ``covered`` block does not match the geometry in ``grid``
    """
    def __init__(self, file_path: str) -> None:
        logger.debug("Initializing %s: (file_path: '%s')",
                     self.__class__.__name__, file_path)
        self._file = file_path
        data = self._load(file_path)
        self._bin_size, self._yaw_range, self._pitch_range = self._parse_grid(data["grid"])
        self._yaw_bins = max(1, int(round(2 * self._yaw_range / self._bin_size)))
        self._pitch_bins = max(1, int(round(2 * self._pitch_range / self._bin_size)))
        self._covered = self._parse_covered(data["covered"])
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    # << PROPERTIES >> #

    @property
    def file(self) -> str:
        """str: The path the reader was constructed with"""
        return self._file

    @property
    def shape(self) -> tuple[int, int]:
        """tuple[int, int]: The ``(pitch_bins, yaw_bins)`` shape of the covered region"""
        return self._pitch_bins, self._yaw_bins

    # << PUBLIC METHODS >> #

    def contains(self,
                 yaw: float | npt.NDArray[np.float64],
                 pitch: float | npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        """Whether the given poses fall within the document's covered region

        Reproduces :meth:`tools.poses.grid.GridSpec.indices` exactly. Out of range values
        are clipped into the boundary cells rather than being dropped.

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
        row_vals = np.atleast_1d(np.asarray(pitch, dtype=np.float64))
        col_vals = np.atleast_1d(np.asarray(yaw, dtype=np.float64))
        row = np.floor((row_vals + self._pitch_range) / self._bin_size).astype(np.int64)
        col = np.floor((col_vals + self._yaw_range) / self._bin_size).astype(np.int64)
        row = np.clip(row, 0, self._pitch_bins - 1)
        col = np.clip(col, 0, self._yaw_bins - 1)
        retval = self._covered[row, col]
        logger.trace("rows: %s, cols: %s, contains: %s",  # type:ignore[attr-defined]
                     row, col, retval)
        return retval

    # << PRIVATE METHODS >> #

    @staticmethod
    def _load(file_path: str) -> dict[str, T.Any]:
        """Load and validate the top level structure of the document

        Parameters
        ----------
        file_path
            The full path to the document

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The loaded document

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the file is missing, not valid json, the wrong version or missing a key
        """
        if not os.path.isfile(file_path):
            raise FaceswapError(f"Pose data does not exist: '{file_path}'")
        try:
            retval = get_serializer("json").load(file_path)
        except ValueError as err:
            raise FaceswapError(f"Pose data is not valid json: '{file_path}' ({err})") from err
        if not isinstance(retval, dict):
            raise FaceswapError(f"Pose data is not a json object: '{file_path}'")
        version = retval.get("version")
        if version != _STORE_VERSION:
            raise FaceswapError(f"Pose data was written with an incompatible version: "
                                f"'{file_path}' (expected: {_STORE_VERSION}, found: {version})")
        for key in _REQUIRED_KEYS:
            if key not in retval:
                raise FaceswapError(f"Pose data is missing required key '{key}': '{file_path}'")
        return retval

    @staticmethod
    def _parse_grid(grid: T.Any) -> tuple[float, float, float]:
        """Parse and validate the ``grid`` block

        Parameters
        ----------
        grid
            The stored ``grid`` block

        Returns
        -------
        tuple
            The ``(bin_size, yaw_range, pitch_range)`` geometry

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the grid is not a dict, is missing a key or holds a non-positive value
        """
        if not isinstance(grid, dict):
            raise FaceswapError(f"Grid data is not a dict: {type(grid)}")
        retval: dict[str, float] = {}
        for key in ("bin_size", "yaw_range", "pitch_range"):
            if key not in grid:
                raise FaceswapError(f"Grid data is missing required key: '{key}'")
            try:
                retval[key] = float(grid[key])
            except (TypeError, ValueError) as err:
                raise FaceswapError(f"Invalid grid data for '{key}': {err}") from err
            if retval[key] <= 0:
                raise FaceswapError(f"Grid data for '{key}' must be greater than zero. "
                                    f"Given: {retval[key]}")
        return retval["bin_size"], retval["yaw_range"], retval["pitch_range"]

    def _parse_covered(self, covered: T.Any) -> npt.NDArray[np.bool_]:
        """Parse and validate the ``covered`` block against the grid geometry

        Parameters
        ----------
        covered
            The stored ``covered`` block

        Returns
        -------
        :class:`numpy.ndarray`
            The ``(pitch_bins, yaw_bins)`` boolean covered mask

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the covered block does not match the grid geometry
        """
        retval = np.asarray(covered, dtype=bool)
        if retval.shape != self.shape:
            raise FaceswapError(f"Pose data 'covered' block does not match the grid geometry: "
                                f"'{self._file}' (expected: {self.shape}, found: {retval.shape})")
        return retval

    def __repr__(self) -> str:
        """String representation of the class.

        Returns
        -------
        str
            The string representation
        """
        return f"{self.__class__.__name__}(file: '{self._file}', shape: {self.shape})"


__all__ = get_module_objects(__name__)
