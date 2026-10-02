#!/usr/bin/env python3
"""Unit tests for the command line arguments of the poses tool"""
from __future__ import annotations

import os
import typing as T

import pytest

from lib.cli.actions import FileFullPaths, Radio, SaveFileFullPaths, Slider
from lib.cli.args import FaceSwapArgs, FullHelpArgumentParser
from lib.logger import log_setup

from tools.poses import cli
from tools.poses.cli import PosesArgs

log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

_EXPECTED_DESTS = {"alignments_file",
                   "output",
                   "bin_size",
                   "yaw_range",
                   "pitch_range",
                   "min_count",
                   "min_fraction",
                   "region",
                   "max_gap",
                   "plot_file",
                   "plot_dpi",
                   "colormap",
                   "show"}
"""Every ``dest`` that the tool is contracted to expose"""

_EXPECTED_GROUPS = {"data", "grid", "coverage", "output"}
"""The argument groups that the gui tab is built from"""

_GLOBAL_OPTS = ("-C", "-L", "-F", "-X", "-G")
"""Options that are inherited from :class:`lib.cli.args.FaceSwapArgs` and must not be redefined"""


def _by_dest(args: list[dict[str, T.Any]]) -> dict[str, dict[str, T.Any]]:
    """The tool's argument list, keyed by ``dest``.

    Parameters
    ----------
    args
        The tool's argument list

    Returns
    -------
    dict[str, dict[str, :class:`typing.Any`]]
        Each argument's option dictionary, keyed by its ``dest``
    """
    retval = {}
    for item in args:
        retval[item.get("dest", item["opts"][-1].strip("-").replace("-", "_"))] = item
    return retval


@pytest.fixture(name="args")
def args_fixture() -> list[dict[str, T.Any]]:
    """The argument list as the gui and argparse see it.

    Returns
    -------
    list[dict[str, :class:`typing.Any`]]
        The argparse options for the tool
    """
    return PosesArgs.get_argument_list()


class TestCli:
    """Test for :mod:`tools.poses.cli`"""

    def test_helptext_exists(self) -> None:
        """Test that the module level ``_HELPTEXT`` that ``tools.py`` reads is a non-empty
        string
        """
        assert isinstance(getattr(cli, "_HELPTEXT"), str)
        assert getattr(cli, "_HELPTEXT")

    def test_get_info(self) -> None:
        """Test that the tool's summary information is a non-empty string"""
        assert isinstance(PosesArgs.get_info(), str)
        assert PosesArgs.get_info()

    def test_argument_list_is_list_of_dicts(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the argument list is a list of option dictionaries

        Parameters
        ----------
        args
            The tool's argument list
        """
        assert isinstance(args, list)
        assert all(isinstance(item, dict) for item in args)
        assert all("opts" in item for item in args)

    def test_expected_dests(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the exact set of ``dest`` values is exposed, catching renames and the
        removal of the superseded ``dilate`` option

        Parameters
        ----------
        args
            The tool's argument list
        """
        assert set(_by_dest(args)) == _EXPECTED_DESTS

    def test_required_options(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the alignments file is the only required option

        Parameters
        ----------
        args
            The tool's argument list
        """
        required = [item for item in args if item.get("required")]
        assert len(required) == 1
        assert required[0]["dest"] == "alignments_file"

    def test_alignments_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test the alignments file option

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["alignments_file"]
        assert option["action"] is FileFullPaths
        assert option["filetypes"] == "alignments"
        assert option["type"] is str

    def test_output_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test the output option

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["output"]
        assert option["action"] is SaveFileFullPaths
        assert option["filetypes"] == "json"
        assert option["default"] is None

    def test_plot_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test the plot option, in particular that it takes ``-P`` rather than ``-p``, which
        is held by ``--pitch-range``

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["plot_file"]
        assert option["action"] is SaveFileFullPaths
        assert option["filetypes"] == "image"
        assert "-P" in option["opts"]
        assert "-p" not in option["opts"]
        assert option["default"] is None

    def test_region_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test the region option

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["region"]
        assert option["action"] is Radio
        assert option["choices"] == ("none", "close", "hull")
        assert option["default"] == "close"

    def test_max_gap_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the gap tolerance is expressed in degrees, not cells

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["max_gap"]
        assert option["action"] is Slider
        assert option["type"] is float
        assert option["min_max"] == (0.0, 60.0)
        assert option["default"] == 10.0

    def test_range_defaults_symmetric(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the yaw and pitch ranges default to the same symmetric value

        Parameters
        ----------
        args
            The tool's argument list
        """
        dests = _by_dest(args)
        assert dests["yaw_range"]["default"] == 90.0
        assert dests["pitch_range"]["default"] == 90.0

    def test_slider_bounds(self, args: list[dict[str, T.Any]]) -> None:
        """Test that every slider is bounded, and that its default sits inside its own bounds

        Parameters
        ----------
        args
            The tool's argument list
        """
        sliders = [item for item in args if item.get("action") is Slider]
        assert len(sliders) == 7
        for option in sliders:
            min_max = option["min_max"]
            assert isinstance(min_max, tuple)
            assert len(min_max) == 2
            assert min_max[0] <= option["default"] <= min_max[1]
            assert option["rounding"] > 0

    def test_defaults_within_bounds(self, args: list[dict[str, T.Any]]) -> None:
        """Test that every numeric default sits inside its own bounds, so that a gui slider
        does not snap the value to something the user did not ask for

        Parameters
        ----------
        args
            The tool's argument list
        """
        for option in (item for item in args if "min_max" in item):
            low, high = option["min_max"]
            assert low <= option["default"] <= high

    def test_radio_colormap(self, args: list[dict[str, T.Any]]) -> None:
        """Test the colormap option

        Parameters
        ----------
        args
            The tool's argument list
        """
        option = _by_dest(args)["colormap"]
        assert option["action"] is Radio
        assert option["choices"]
        assert option["default"] in option["choices"]
        assert "magma" in option["choices"]
        # a Radio packs a button per choice, so the list must stay curated
        assert len(option["choices"]) <= 16
        assert len(option["choices"]) == len(set(option["choices"]))

    def test_radio_colormap_names_are_valid(self, args: list[dict[str, T.Any]]) -> None:
        """Test that every offered colormap is a real matplotlib name, so a plot never fails
        at render time
        """
        matplotlib = pytest.importorskip("matplotlib")
        unknown = [name for name in _by_dest(args)["colormap"]["choices"]
                   if name not in matplotlib.colormaps()]
        assert unknown == []

    def test_no_duplicate_short_opts(self, args: list[dict[str, T.Any]]) -> None:
        """Test that no two options share a short opt, the explicit guard for the ``-p``
        collision that would otherwise break every tool's parser

        Parameters
        ----------
        args
            The tool's argument list
        """
        short_opts = [opt
                      for item in args
                      for opt in item["opts"]
                      if opt.startswith("-") and not opt.startswith("--")]
        assert len(short_opts) == len(set(short_opts))

    def test_no_dilate_option(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the superseded ``--dilate`` option does not exist

        Parameters
        ----------
        args
            The tool's argument list
        """
        opts = [opt for item in args for opt in item["opts"]]
        assert "--dilate" not in opts
        assert "-d" not in opts

    def test_groups(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the groups are exactly the four that the gui tab is built from

        Parameters
        ----------
        args
            The tool's argument list
        """
        assert {item["group"] for item in args} == _EXPECTED_GROUPS

    def test_no_extra_args_classes(self) -> None:
        """Test that no other arguments class is defined, which would create a phantom gui tab"""
        classes = [name for name in dir(cli)
                   if name.endswith("args") and name != "PosesArgs"]
        assert classes == []

    def test_no_global_opt_redefinition(self, args: list[dict[str, T.Any]]) -> None:
        """Test that the inherited global options are not redefined

        Parameters
        ----------
        args
            The tool's argument list
        """
        opts = [opt for item in args for opt in item["opts"]]
        for opt in _GLOBAL_OPTS:
            assert opt not in opts


class TestParser:
    """Test that :class:`tools.poses.cli.PosesArgs` builds a working parser"""

    def test_parser_builds(self) -> None:
        """Test that the option set builds a parser, and parses an alignments file"""
        parser = FullHelpArgumentParser()
        subparser = parser.add_subparsers()
        PosesArgs(subparser, "poses", "Poses tool")
        arguments = parser.parse_args(["poses", "-a", "f.fsa"])
        assert arguments.alignments_file == os.path.abspath("f.fsa")
        assert arguments.bin_size == 5.0
        assert arguments.yaw_range == 90.0
        assert arguments.pitch_range == 90.0
        assert arguments.min_count == 1
        assert arguments.min_fraction == 0.01
        assert arguments.region == "close"
        assert arguments.max_gap == 10.0
        assert arguments.output is None
        assert arguments.plot_file is None
        assert arguments.plot_dpi == 150
        assert arguments.colormap == "magma"
        assert arguments.show is False

    def test_read_only_instantiation(self) -> None:
        """Test that the arguments class can be populated for the gui without touching
        argparse
        """
        instance = PosesArgs(None, "poses")
        assert isinstance(instance, FaceSwapArgs)
        assert instance.argument_list
        assert not hasattr(instance, "parser")

    def test_parser_value_types(self) -> None:
        """Test that the supplied values keep the types the grid, coverage and output stages
        are written against. ``Slider`` bounds are a gui concern only, so the value is passed
        through untouched rather than clamped
        """
        parser = FullHelpArgumentParser()
        subparser = parser.add_subparsers()
        PosesArgs(subparser, "poses", "Poses tool")
        arguments = parser.parse_args(["poses",
                                       "-a", "f.fsa",
                                       "-b", "7.5",
                                       "-g", "3.0",
                                       "-n", "12",
                                       "-f", "0.25",
                                       "--plot-dpi", "300",
                                       "--show"])
        assert isinstance(arguments.bin_size, float)
        assert arguments.bin_size == 7.5
        assert isinstance(arguments.max_gap, float)
        assert arguments.max_gap == 3.0
        assert isinstance(arguments.min_count, int)
        assert arguments.min_count == 12
        assert arguments.min_fraction == 0.25
        assert arguments.plot_dpi == 300
        assert arguments.show is True
