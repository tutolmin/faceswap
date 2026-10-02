#!/usr/bin/env python3
"""The entry point for the poses tool"""
from __future__ import annotations

import logging
import os
import sys
import typing as T

from argparse import Namespace

from lib.utils import FaceswapError, get_module_objects, handle_deprecated_cli_opts

from .grid import GridSpec, Heatmap, Region, Thresholds
from .plot import HeatmapPlot, HeatmapTuner
from .sampler import PoseData, PoseSampler
from .store import HeatmapStore

if T.TYPE_CHECKING:
    from lib.align import Alignments

logger = logging.getLogger(__name__)

_DEFAULT_ALIGNMENTS = "alignments.fsa"
"""The alignments file name that is searched for when a path is not supplied"""

_ALIGNMENTS_SUFFIX = "_alignments.fsa"
"""The suffix that a video's own alignments file carries"""

_ALIGNMENTS_STEM = "_alignments"
"""The stem suffix of a video's own alignments file"""


class Poses:
    """Builds a yaw/pitch pose heatmap from an alignments file.

    Parameters
    ----------
    arguments
        The arguments to be passed to the process as generated from Faceswap's command line
        arguments
    """
    def __init__(self, arguments: Namespace) -> None:
        logger.debug("Initializing %s: (arguments: %s)", self.__class__.__name__, arguments)
        self._args = handle_deprecated_cli_opts(arguments)
        self._spec = GridSpec(bin_size=self._args.bin_size,
                              yaw_range=self._args.yaw_range,
                              pitch_range=self._args.pitch_range)
        self._thresholds = Thresholds(min_count=self._args.min_count,
                                      min_fraction=self._args.min_fraction)
        self._region = Region(region=self._args.region, max_gap=self._args.max_gap)
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    def process(self) -> None:
        """The entry point for triggering the Poses process.

        Should only be called from :class:`lib.cli.launcher.ScriptExecutor`.
        """
        alignments_file = self._get_alignments_file()
        logger.info("Calculating poses from: %s", alignments_file)
        sampler = PoseSampler(alignments_file)
        # the sampler owns the skipped face warning, including the remaining count
        data = sampler.sample()
        if not data.faces_used:
            raise FaceswapError("No usable faces found in the alignments file. Faces must "
                                "hold 68 or 98 point landmarks to have a pose solved for "
                                "them.")
        heatmap = Heatmap(self._spec, self._thresholds, self._region)
        heatmap.add(data.yaw, data.pitch)
        source = self._get_source_info(sampler.alignments)
        output_file = self._get_output_file()
        store = HeatmapStore(output_file)
        store.save(store.build(heatmap, data, source))
        self._log_summary(heatmap, data, source)
        if self._args.plot_file:
            HeatmapPlot(heatmap, source["alignments"],
                        self._args.colormap).save(self._args.plot_file, self._args.plot_dpi)
        elif self._args.show:
            HeatmapTuner(heatmap, source["alignments"],
                         self._args.colormap,
                         file_path=output_file).show()
        logger.debug("Completed %s", self.__class__.__name__)  # type:ignore[attr-defined]

    # << PRIVATE >> #

    def _get_alignments_file(self) -> str:
        """The alignments file to calculate poses from.

        The given path wins if it is a valid alignments file. Otherwise `alignments.fsa`, or
        `<video>_alignments.fsa`, is searched for alongside it, so that the common single
        video case only needs one field filled in.

        Returns
        -------
        str
            The full path to the alignments file

        Raises
        ------
        :class:`SystemExit`
            If a valid alignments file cannot be located
        """
        fname = self._args.alignments_file
        if fname and os.path.isfile(fname) and fname.lower().endswith(".fsa"):
            return fname
        folder = os.path.dirname(fname) if fname else os.getcwd()
        stem = os.path.splitext(os.path.basename(fname))[0] if fname else ""
        candidates = [os.path.join(folder, _DEFAULT_ALIGNMENTS)]
        if stem.endswith(_ALIGNMENTS_STEM):
            candidates.insert(0, os.path.join(folder, f"{stem}{_ALIGNMENTS_SUFFIX}"))
        else:
            candidates.append(os.path.join(folder, f"{stem}{_ALIGNMENTS_SUFFIX}"))
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        logger.error("No valid alignments file found. Looked for: %s",
                     ", ".join(candidates))
        sys.exit(1)

    def _get_output_file(self) -> str:
        """The json document to write.

        Returns
        -------
        str
            The absolute path to the output document
        """
        output = self._args.output
        if not output:
            output = HeatmapStore.default_filename(self._get_alignments_file())
        retval = os.path.abspath(os.path.expanduser(output))
        logger.trace(retval)  # type:ignore[attr-defined]
        return retval

    def _get_source_info(self, alignments: Alignments) -> dict[str, T.Any]:
        """The provenance for the alignments file that the poses were sampled from.

        Parameters
        ----------
        alignments
            The alignments that the poses were sampled from

        Returns
        -------
        dict[str, :class:`typing.Any`]
            The `alignments`, `alignments_version`, `frames` and `faces` of the source
        """
        retval = {"alignments": alignments.file,
                  "alignments_version": alignments.version,
                  "frames": alignments.frames_count,
                  "faces": alignments.faces_count}
        logger.debug("Source: %s", retval)  # type:ignore[attr-defined]
        return retval

    def _log_summary(self,
                     heatmap: Heatmap,
                     data: PoseData,
                     source: dict[str, T.Any]) -> None:
        """Report the face count and both cell counts.

        The observed and the covered cell counts are both reported, as well as the
        interpolated cell count, so that a large gap fill is never silently swallowed.

        Parameters
        ----------
        heatmap
            The heatmap that was sampled and covered
        data
            The poses that the heatmap was generated from
        source
            The provenance of the alignments file that the poses were sampled from
        """
        logger.info("Sampled %s face(s) from %s frame(s)",
                    data.faces_used, source["frames"])
        logger.info("Heatmap: %s observed cell(s), %s covered cell(s) (%.1f%%), "
                    "%s interpolated cell(s) with region '%s' and a max gap of %s degrees",
                    heatmap.observed_cells,
                    heatmap.covered_cells,
                    heatmap.coverage_fraction * 100,
                    heatmap.gap_fill_cells,
                    self._region.region,
                    self._region.max_gap)


__all__ = get_module_objects(__name__)
