#!/usr/bin/env python3
"""JSON sidecar storage for the poses tool heatmap"""
from __future__ import annotations

import datetime
import logging
import math
import os
import typing as T

from lib.serializer import get_serializer
from lib.utils import FaceswapError, get_module_objects

from .grid import GridSpec, Heatmap, Region, Thresholds

if T.TYPE_CHECKING:
    from .sampler import PoseData

logger = logging.getLogger(__name__)

_STORE_VERSION = 1
"""The version of the store schema written by this revision"""

_REQUIRED_KEYS = ("grid", "covered")
"""Keys that any loaded document must hold"""

RELIABLE_YAW_RANGE = (-70.0, 70.0)
"""The yaw envelope over which :func:`cv2.solvePnP` estimates are trustworthy"""

RELIABLE_PITCH_RANGE = (-60.0, 65.0)
"""The pitch envelope over which :func:`cv2.solvePnP` estimates are trustworthy"""


class HeatmapStore:
    """Reads and writes the json sidecar that holds a pose heatmap

    The sidecar lives next to the alignments file it was generated from, so that a
    future extract filter can find it by convention rather than configuration. It is
    written atomically, because the gui can trigger a run twice and a half written
    document would be read by a later run as though it were complete.

    Parameters
    ----------
    file_path
        The full path to the json file to read from and write to
    """
    def __init__(self, file_path: str) -> None:
        logger.debug("Initializing %s: (file_path: '%s')",
                     self.__class__.__name__, file_path)
        self._file = file_path
        self._serializer = get_serializer("json")
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    # << PROPERTIES >> #

    @property
    def file(self) -> str:
        """str: The full path to the json sidecar"""
        return self._file

    @property
    def exists(self) -> bool:
        """bool: ``True`` if the json sidecar exists on disk otherwise ``False``"""
        retval = os.path.isfile(self._file)
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    # << PUBLIC METHODS >> #

    @classmethod
    def default_filename(cls, alignments_file: str) -> str:
        """The default sidecar path for the given alignments file

        Parameters
        ----------
        alignments_file
            The path to the ``.fsa`` alignments file that poses are sampled from

        Returns
        -------
        str
            The full path to the sidecar: the alignments file's folder, its stem and
            `_pose.json`
        """
        folder, filename = os.path.split(alignments_file)
        stem, _ = os.path.splitext(filename)
        retval = os.path.join(folder, f"{stem}_pose.json")
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def build(self,
              heatmap: Heatmap,
              pose_data: PoseData,
              source: dict[str, T.Any]) -> dict[str, T.Any]:
        """Assemble the store document for the given heatmap

        Parameters
        ----------
        heatmap
            The heatmap that has been sampled and covered
        pose_data
            The poses that the heatmap was generated from
        source
            Provenance for the alignments file that the poses were sampled from, such as
            its path, version and frame count

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The store document, ready to be serialized
        """
        coverage = heatmap.region.to_dict(heatmap.spec)
        coverage["observed_cells"] = heatmap.observed_cells
        coverage["covered_cells"] = heatmap.covered_cells
        if heatmap.region.region == "hull":
            coverage["polygon"] = [[yaw, pitch] for yaw, pitch in heatmap.hull_polygon()]
        retval = {"version": _STORE_VERSION,
                  "source": self._build_source(source, pose_data),
                  "grid": heatmap.spec.to_dict(),
                  "thresholds": heatmap.thresholds.to_dict(),
                  "coverage": coverage,
                  "stats": self._build_stats(heatmap, pose_data),
                  "counts": heatmap.counts().tolist(),
                  "covered": heatmap.covered().astype(int).tolist()}
        logger.debug("Built store document: (total_cells: %s, covered_cells: %s)",
                     # type:ignore[attr-defined]
                     retval["stats"]["total_cells"], retval["stats"]["covered_cells"])
        return retval

    def load(self) -> dict[str, T.Any]:
        """Load the store document from disk

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The loaded document

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the file does not exist, does not hold valid json, was written by an
            incompatible revision, or is missing a required key
        """
        if not self.exists:
            raise FaceswapError(f"Pose data does not exist: '{self._file}'")
        try:
            retval = self._serializer.load(self._file)
        except ValueError as err:
            raise FaceswapError(f"Pose data is not valid json: '{self._file}' "
                                f"({err})") from err
        version = retval.get("version") if isinstance(retval, dict) else None
        if version != _STORE_VERSION:
            raise FaceswapError(f"Pose data was written with an incompatible version: "
                                f"'{self._file}' (expected: {_STORE_VERSION}, "
                                f"found: {version})")
        for key in _REQUIRED_KEYS:
            if key not in retval:
                raise FaceswapError(f"Pose data is missing required key '{key}': '{self._file}'")
        self._reconstruct(retval)
        logger.debug("Loaded pose data: '%s'", self._file)  # type:ignore[attr-defined]
        return retval

    def save(self, data: dict[str, T.Any]) -> None:
        """Save the given store document to disk

        The document is written to a temporary file which then replaces the destination,
        so an interrupted write cannot leave a partially written document in place of a
        complete one

        Parameters
        ----------
        data
            The document to write
        """
        folder = os.path.dirname(self._file)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_file = f"{self._file}.tmp"
        try:
            self._serializer.save(tmp_file, data)
            os.replace(tmp_file, self._file)
        except (OSError, FaceswapError) as err:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
            raise FaceswapError(f"Could not write pose data: '{self._file}' ({err})") from err
        logger.info("Saved pose data: '%s'", self._file)

    # << PRIVATE METHODS >> #

    def _reconstruct(self, data: dict[str, T.Any]) -> None:
        """Reconstruct the geometry, thresholds and region from a loaded document

        A document with an absent, or null, `coverage` block falls back to the default
        region, so that a file written by an earlier revision still loads

        Parameters
        ----------
        data
            The loaded document
        """
        GridSpec.from_dict(data["grid"])
        Thresholds.from_dict(data.get("thresholds"))
        Region.from_dict(data.get("coverage"))

    def _build_source(self,
                      source: dict[str, T.Any],
                      pose_data: PoseData) -> dict[str, T.Any]:
        """Merge the given provenance with the sampled face counts

        Parameters
        ----------
        source
            Provenance for the alignments file that poses were sampled from
        pose_data
            The poses that the heatmap was generated from

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The `source` block
        """
        retval = dict(source)
        retval["generated"] = datetime.datetime.now().isoformat()
        retval["faces"] = pose_data.faces_total
        retval["faces_used"] = len(pose_data.yaw)
        retval["faces_skipped_no_landmarks"] = pose_data.faces_skipped
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _build_stats(self,
                     heatmap: Heatmap,
                     pose_data: PoseData) -> dict[str, T.Any]:
        """Assemble the `stats` block

        The axis statistics are calculated over the raw sampled poses rather than the
        binned ones, as binning destroys information that a consumer may want to
        validate a training set with

        Parameters
        ----------
        heatmap
            The heatmap that has been sampled and covered
        pose_data
            The poses that the heatmap was generated from

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The `stats` block
        """
        retval = heatmap.stats()
        retval["reliable_yaw_range"] = list(RELIABLE_YAW_RANGE)
        retval["reliable_pitch_range"] = list(RELIABLE_PITCH_RANGE)
        for axis in ("yaw", "pitch", "roll"):
            retval[axis] = self._axis_stats(getattr(pose_data, axis))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _axis_stats(self, values: T.Any) -> dict[str, float]:
        """Calculate the min, max, mean and standard deviation of a pose axis

        Parameters
        ----------
        values
            The sampled values for a single axis

        Returns
        -------
        dict[str, float]
            The statistics for the given axis. The standard deviation is the population
            standard deviation, so a single sample has a standard deviation of `0.0`
        """
        values = [float(item) for item in values]
        minimum = min(values) if values else 0.0
        maximum = max(values) if values else 0.0
        mean = (sum(values) / len(values)) if values else 0.0
        variance = (sum((item - mean) ** 2 for item in values) / len(values)) if values else 0.0
        retval = {"min": minimum, "max": maximum, "mean": mean, "std": math.sqrt(variance)}
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def __repr__(self) -> str:
        """String representation of the class.

        Returns
        -------
        str
            The string representation
        """
        return f"{self.__class__.__name__}(file: '{self._file}')"


__all__ = get_module_objects(__name__)
