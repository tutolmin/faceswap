#!/usr/bin/env python3
"""Unit tests for the ``--pose`` extract CLI option and the ``pose_filter`` configuration item"""
from __future__ import annotations

import os
import typing as T

import pytest

from lib.cli.actions import FileFullPaths
from lib.cli.args import FullHelpArgumentParser
from lib.cli.args_extract_convert import ExtractArgs
from lib.config import ConfigItem
from lib.logger import log_setup

from plugins.extract import extract_config

log_setup("DEBUG", f"{__name__}.log", "PyTest, False")


def _by_dest(args: list[dict[str, T.Any]]) -> dict[str, dict[str, T.Any]]:
    """The argument list, keyed by ``dest``.

    Parameters
    ----------
    args
        The tool's argument list

    Returns
    -------
    dict[str, dict[str, :class:`typing.Any`]]
        Each argument's option dictionary, keyed by its ``dest``
    """
    return {item.get("dest", item["opts"][-1].strip("-").replace("-", "_")): item for item in args}


@pytest.fixture(name="options")
def options_fixture() -> dict[str, dict[str, T.Any]]:
    """The extract optional arguments, keyed by ``dest``.

    Returns
    -------
    dict[str, dict[str, :class:`typing.Any`]]
        Each argument's option dictionary, keyed by its ``dest``
    """
    return _by_dest(ExtractArgs.get_optional_arguments())


class TestPoseOption:
    """Tests for the ``--pose`` CLI option"""

    def test_pose_option_exists(self, options: dict[str, dict[str, T.Any]]) -> None:
        """Test that the pose option is exposed with the ``pose_filter`` dest

        Parameters
        ----------
        options
            The extract optional arguments keyed by dest
        """
        assert "pose_filter" in options

    def test_pose_option_properties(self, options: dict[str, dict[str, T.Any]]) -> None:
        """Test the pose option's definition

        Parameters
        ----------
        options
            The extract optional arguments keyed by dest
        """
        option = options["pose_filter"]
        assert option["opts"] == ("--pose",)
        assert option["action"] is FileFullPaths
        assert option["filetypes"] == "json"
        assert option["default"] is None
        assert option["group"] == "Align"

    def test_pose_option_is_long_only(self, options: dict[str, dict[str, T.Any]]) -> None:
        """Test that the pose option has no short form, so it cannot collide with the other
        ``-`` flagged align options

        Parameters
        ----------
        options
            The extract optional arguments keyed by dest
        """
        opts = options["pose_filter"]["opts"]
        assert all(opt.startswith("--") for opt in opts)

    def test_parser_parses_pose(self) -> None:
        """Test that a given pose file is parsed into ``pose_filter``"""
        parser = FullHelpArgumentParser()
        subparser = parser.add_subparsers()
        ExtractArgs(subparser, "extract", "Test extract")
        arguments = parser.parse_args(["extract", "-i", "input", "--pose", "grid.json"])
        assert arguments.pose_filter == os.path.abspath("grid.json")

    def test_parser_pose_default(self) -> None:
        """Test that ``pose_filter`` defaults to ``None``"""
        parser = FullHelpArgumentParser()
        subparser = parser.add_subparsers()
        ExtractArgs(subparser, "extract", "Test extract")
        arguments = parser.parse_args(["extract", "-i", "input"])
        assert arguments.pose_filter is None


def _read_only_pose_option() -> dict[str, T.Any]:
    """The pose option as the GUI sees it, via a read-only (``subparser=None``) instantiation"""
    instance = ExtractArgs(None, "extract")
    assert hasattr(instance, "optional_arguments")
    assert not hasattr(instance, "parser")
    return _by_dest(instance.optional_arguments)["pose_filter"]


class TestPoseFilterConfig:
    """Tests for the ``pose_filter`` configuration item"""

    def test_gui_read_only_instantiation(self) -> None:
        """Test that a GUI-style (read-only) instantiation exposes the pose option, from which
        the GUI builds its file picker
        """
        option = _read_only_pose_option()
        assert option["action"] is FileFullPaths
        assert option["group"] == "Align"

    def test_config_item_exists(self) -> None:
        """Test that a ``pose_filter`` config item is exposed by the extract config"""
        assert hasattr(extract_config, "pose_filter")
        assert isinstance(extract_config.pose_filter, ConfigItem)

    def test_config_item_type(self) -> None:
        """Test the pose filter config item's datatype and default"""
        item = extract_config.pose_filter
        assert item.datatype is str
        assert item.default == ""
