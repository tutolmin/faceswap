#!/usr/bin/env python3
""" Command Line Arguments for tools """
from __future__ import annotations

import gettext
import typing as T

from lib.cli.actions import FileFullPaths, Radio, SaveFileFullPaths, Slider
from lib.cli.args import FaceSwapArgs
from lib.utils import get_module_objects

# LOCALES
_LANG = gettext.translation("tools.poses.cli", localedir="locales", fallback=True)
_ = _LANG.gettext


_HELPTEXT = _("This command lets you calculate a yaw/pitch pose heatmap from an alignments "
              "file.")

_COLORMAPS = ("magma", "viridis", "plasma", "inferno", "cividis", "Greys", "YlOrRd", "PuBuGn",
              "RdBu", "coolwarm", "BrBG")
"""The colormaps offered for rendering the heatmap.

Every matplotlib name is valid, but a ``Radio`` packs one button per choice, so the full
166 entry registry would make the gui tab unusable. These are the perceptually uniform
sequential maps, plus representative sequential and diverging maps
"""


class PosesArgs(FaceSwapArgs):
    """ Class to parse the command line arguments for Poses tool """

    @staticmethod
    def get_info() -> str:
        """ Obtain command information.

        Returns
        -------
        str
            The help text for displaying in argparses help output
         """
        return _("Poses tool\nThis tool calculates the yaw/pitch pose of every face in an "
                 "alignments file and generates a json document describing which orientations "
                 "the source genuinely visited, and which were interpolated between samples.")

    @staticmethod
    def get_argument_list() -> list[dict[str, T.Any]]:
        """ Collect the argparse argument options.

        Returns
        -------
        list[dict[str, :class:`typing.Any`]]
            The argparse command line options for processing by argparse
        """
        # pylint:disable=too-many-statements
        # -p is taken by --pitch-range, so the plot file uses -P
        output_opts = _(" Use the output option (-o) to specify the destination of the json "
                        "document.")
        argument_list: list[dict[str, T.Any]] = []
        argument_list.append({
            "opts": ("-a", "--alignments-file"),
            "action": FileFullPaths,
            "dest": "alignments_file",
            "type": str,
            "group": _("data"),
            "required": True,
            "filetypes": "alignments",
            "help": _("Full path to the alignments file (.fsa) to calculate poses from. If "
                      "the given file does not exist then 'alignments.fsa', or "
                      "'<video>_alignments.fsa', will be searched for alongside it.")})
        argument_list.append({
            "opts": ("-o", "--output"),
            "action": SaveFileFullPaths,
            "dest": "output",
            "type": str,
            "group": _("data"),
            "default": None,
            "filetypes": "json",
            "help": _("Full path to the json document to write.{0} If not provided then "
                      "'<alignments file>_pose.json' will be written alongside the "
                      "alignments file.").format(output_opts)})
        argument_list.append({
            "opts": ("-b", "--bin-size"),
            "action": Slider,
            "type": float,
            "dest": "bin_size",
            "min_max": (1.0, 30.0),
            "rounding": 1,
            "default": 5.0,
            "group": _("grid"),
            "help": _("The size, in degrees, of each heatmap cell on both the yaw and the "
                      "pitch axis.")})
        argument_list.append({
            "opts": ("-y", "--yaw-range"),
            "action": Slider,
            "type": float,
            "dest": "yaw_range",
            "min_max": (5.0, 90.0),
            "rounding": 1,
            "default": 90.0,
            "group": _("grid"),
            "help": _("The symmetric extent, in degrees, of the yaw axis.")})
        argument_list.append({
            "opts": ("-p", "--pitch-range"),
            "action": Slider,
            "type": float,
            "dest": "pitch_range",
            "min_max": (5.0, 90.0),
            "rounding": 1,
            "default": 90.0,
            "group": _("grid"),
            "help": _("The symmetric extent, in degrees, of the pitch axis. Defaults to the "
                      "same value as the yaw range.")})
        argument_list.append({
            "opts": ("-n", "--min-count"),
            "action": Slider,
            "type": int,
            "dest": "min_count",
            "min_max": (0, 1000),
            "rounding": 1,
            "default": 1,
            "group": _("coverage"),
            "help": _("The minimum number of faces that a cell must hold for it to be "
                      "considered observed.")})
        argument_list.append({
            "opts": ("-f", "--min-fraction"),
            "action": Slider,
            "type": float,
            "dest": "min_fraction",
            "min_max": (0.0, 1.0),
            "rounding": 3,
            "default": 0.01,
            "group": _("coverage"),
            "help": _("The minimum fraction of all sampled faces that a cell must hold for it "
                      "to be considered observed.")})
        argument_list.append({
            "opts": ("-r", "--region"),
            "action": Radio,
            "type": str,
            "dest": "region",
            "choices": ("none", "close", "hull"),
            "default": "close",
            "group": _("coverage"),
            "help": _(
                "R|How the observed cells are grown into a covered area:"
                "\nL|none: Only the cells that were actually observed are covered."
                "\nL|close: Empty gaps of up to --max-gap degrees are bridged."
                "\nL|hull: The convex hull of the observed cells is covered.")})
        argument_list.append({
            "opts": ("-g", "--max-gap"),
            "action": Slider,
            "type": float,
            "dest": "max_gap",
            "min_max": (0.0, 60.0),
            "rounding": 1,
            "default": 10.0,
            "group": _("coverage"),
            "help": _("The largest empty span, in degrees, that the 'close' region will "
                      "bridge. Set to 0 for no growth. Ignored unless --region is 'close'.")})
        argument_list.append({
            "opts": ("-P", "--plot"),
            "action": SaveFileFullPaths,
            "dest": "plot_file",
            "type": str,
            "filetypes": "image",
            "default": None,
            "group": _("output"),
            "help": _("Full path to write a png image of the heatmap to. Cannot be used at the "
                      "same time as --show.")})
        argument_list.append({
            "opts": ("--plot-dpi", ),
            "action": Slider,
            "type": int,
            "dest": "plot_dpi",
            "min_max": (50, 300),
            "rounding": 10,
            "default": 150,
            "group": _("output"),
            "help": _("The resolution to render the --plot image at.")})
        argument_list.append({
            "opts": ("-c", "--colormap"),
            "action": Radio,
            "type": str,
            "dest": "colormap",
            "choices": _COLORMAPS,
            "default": "magma",
            "group": _("output"),
            "help": _("The colormap to render the --plot image with. These are the "
                      "perceptually uniform sequential colormaps, plus representative "
                      "sequential and diverging maps.")})
        argument_list.append({
            "opts": ("--show", ),
            "action": "store_true",
            "dest": "show",
            "default": False,
            "group": _("output"),
            "help": _("Open an interactive window with live sliders for tuning the coverage "
                      "thresholds and gap tolerance. Cannot be used at the same time as "
                      "--plot.")})
        return argument_list


__all__ = get_module_objects(__name__)
