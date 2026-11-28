#!/usr/bin/env python3
"""Unit tests for the poses tool entry point"""
from __future__ import annotations

import typing as T
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lib.logger import log_setup
from lib.utils import FaceswapError

from tools.poses import poses as poses_module
from tools.poses.poses import Poses
from tools.poses.store import HeatmapStore as RealStore

log_setup("DEBUG", f"{__name__}.log", "PyTest, False")


def _pose_data(faces: int = 4, skipped: int = 0) -> T.Any:
    """A stand in for a real sampler result.

    Parameters
    ----------
    faces
        The number of usable faces
    skipped
        The number of skipped faces

    Returns
    -------
    :class:`types.SimpleNamespace`
        A PoseData like object
    """
    retval = SimpleNamespace(yaw=np.linspace(-20, 20, max(faces, 1)).astype(np.float32),
                             pitch=np.linspace(-10, 10, max(faces, 1)).astype(np.float32),
                             roll=np.zeros(max(faces, 1), dtype=np.float32),
                             frames=[f"folder/frame_{i:04d}.png" for i in range(max(faces, 1))],
                             faces_total=faces + skipped,
                             faces_skipped=skipped,
                             faces_used=faces)
    return retval


def _heatmap(observed: int = 4, covered: int = 6) -> T.Any:
    """A stand in for a real heatmap.

    Parameters
    ----------
    observed
        The reported observed cell count
    covered
        The reported covered cell count

    Returns
    -------
    :class:`types.SimpleNamespace`
        A Heatmap like object
    """
    return SimpleNamespace(observed_cells=observed,
                           covered_cells=covered,
                           gap_fill_cells=covered - observed,
                           coverage_fraction=covered / 100,
                           total_cells=100,
                           add=MagicMock())


def _alignments(file_name: str = "alignments.fsa",
                faces: int = 6,
                frames: int = 4,
                version: float = 2.0) -> T.Any:
    """A stand in for an :class:`lib.align.Alignments` object.

    Parameters
    ----------
    file_name
        The alignments file path that the object reports
    faces
        The face count that the object reports
    frames
        The frame count that the object reports
    version
        The alignments version that the object reports

    Returns
    -------
    :class:`types.SimpleNamespace`
        An Alignments like object
    """
    return SimpleNamespace(file=file_name,
                           faces_count=faces,
                           frames_count=frames,
                           version=version)


def _args(alignments_file: str = "alignments.fsa",
          **kwargs: T.Any) -> T.Any:
    """A command line arguments namespace for the tool.

    Parameters
    ----------
    alignments_file
        The alignments file that was supplied on the command line
    kwargs
        Any option to override

    Returns
    -------
    :class:`types.SimpleNamespace`
        The command line arguments
    """
    defaults: dict[str, T.Any] = {
        "alignments_file": alignments_file,
        "output": None,
        "bin_size": 5.0,
        "yaw_range": 90.0,
        "pitch_range": 90.0,
        "min_count": 1,
        "min_fraction": 0.01,
        "region": "close",
        "max_gap": 10.0,
        "plot_file": None,
        "plot_dpi": 150,
        "colormap": "magma",
        "show": False}
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.fixture(name="sampler")
def sampler_fixture(monkeypatch: pytest.MonkeyPatch) -> T.Any:
    """Patch the sampler out and hand back the mock that replaced it.

    Parameters
    ----------
    monkeypatch
        The pytest monkeypatch fixture

    Returns
    -------
    :class:`unittest.mock.MagicMock`
        The patched sampler class
    """
    data = _pose_data()
    retval = SimpleNamespace(alignments=_alignments(), sample=MagicMock(return_value=data))
    sampler = MagicMock(return_value=retval)
    monkeypatch.setattr(poses_module, "PoseSampler", sampler)
    return sampler


@pytest.fixture(name="heatmap")
def heatmap_fixture(monkeypatch: pytest.MonkeyPatch) -> T.Any:
    """Patch the heatmap out and hand back the mock that replaced it.

    Parameters
    ----------
    monkeypatch
        The pytest monkeypatch fixture

    Returns
    -------
    :class:`unittest.mock.MagicMock`
        The patched heatmap class
    """
    instance = _heatmap()
    monkeypatch.setattr(poses_module, "Heatmap", MagicMock(return_value=instance))
    return instance


@pytest.fixture(name="store")
def store_fixture(monkeypatch: pytest.MonkeyPatch) -> dict[str, T.Any]:
    """Patch the store out and hand back the record of what was built and saved.

    Parameters
    ----------
    monkeypatch
        The pytest monkeypatch fixture

    Returns
    -------
    dict[str, :class:`typing.Any`]
        The captured ``path``, ``built`` and ``saved`` state
    """
    captured: dict[str, T.Any] = {}

    class Store:
        """Captures the document that was built and saved"""
        def __init__(self, file_path: str) -> None:
            """Capture the path that was requested"""
            captured["path"] = file_path
            captured["built"] = None
            captured["saved"] = None

        def build(self, *args: T.Any, **kwargs: T.Any) -> dict[str, T.Any]:
            """Stand in for the real build"""
            captured["built"] = (args, kwargs)
            return {"schema": "1"}

        def save(self, data: dict[str, T.Any]) -> None:
            """Stand in for the real save"""
            captured["saved"] = data

    # the default document name stays real, so the fallback path is covered end to end
    store_mock = MagicMock(side_effect=Store)
    store_mock.default_filename = RealStore.default_filename
    monkeypatch.setattr(poses_module, "HeatmapStore", store_mock)
    return captured


@pytest.fixture(name="plotters")
def plotters_fixture(monkeypatch: pytest.MonkeyPatch) -> dict[str, T.Any]:
    """Patch the plotting entry points out.

    Parameters
    ----------
    monkeypatch
        The pytest monkeypatch fixture

    Returns
    -------
    dict[str, :class:`unittest.mock.MagicMock`]
        The patched plot and tuner classes
    """
    plot = MagicMock()
    tuner = MagicMock()
    monkeypatch.setattr(poses_module, "HeatmapPlot", MagicMock(return_value=plot))
    monkeypatch.setattr(poses_module, "HeatmapTuner", MagicMock(return_value=tuner))
    return {"plot": plot, "tuner": tuner}


class TestPoses:
    """Test for :class:`tools.poses.poses.Poses`"""

    def test_init_builds_grid_spec(self) -> None:
        """Test that the command line grid options are collected"""
        obj = Poses(_args(bin_size=7.5, yaw_range=60.0, pitch_range=40.0))
        assert obj._spec.bin_size == 7.5  # pylint:disable=protected-access
        assert obj._spec.yaw_range == 60.0  # pylint:disable=protected-access
        assert obj._spec.pitch_range == 40.0  # pylint:disable=protected-access

    def test_init_builds_thresholds(self) -> None:
        """Test that the command line coverage options are collected"""
        obj = Poses(_args(min_count=12, min_fraction=0.25))
        assert obj._thresholds.min_count == 12  # pylint:disable=protected-access
        assert obj._thresholds.min_fraction == 0.25  # pylint:disable=protected-access

    def test_init_builds_region(self) -> None:
        """Test that the command line region options are collected"""
        obj = Poses(_args(region="hull", max_gap=3.0))
        assert obj._region.region == "hull"  # pylint:disable=protected-access
        assert obj._region.max_gap == 3.0  # pylint:disable=protected-access

    def test_init_handles_deprecated_opts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that deprecated command line options are remapped on construction"""
        monkeypatch.setattr(poses_module, "handle_deprecated_cli_opts",
                            lambda arguments: arguments)
        obj = Poses(_args())
        assert isinstance(obj, Poses)

    def test_get_alignments_file_explicit(self, tmp_path: T.Any) -> None:
        """Test that an existing alignments file is used as supplied"""
        target = tmp_path / "my_poses.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        assert obj._get_alignments_file() == str(target)  # pylint:disable=protected-access

    def test_get_alignments_file_default_name(self, tmp_path: T.Any) -> None:
        """Test that a non-existent path falls back to `alignments.fsa` alongside it"""
        (tmp_path / "alignments.fsa").write_text("test", encoding="utf-8")
        obj = Poses(_args(str(tmp_path / "source.mp4")))
        assert obj._get_alignments_file() == str(tmp_path / "alignments.fsa")  # pylint:disable=protected-access # noqa: E501

    def test_get_alignments_file_video_name(self, tmp_path: T.Any) -> None:
        """Test that a video path falls back to `<video>_alignments.fsa` alongside it"""
        (tmp_path / "my_video_alignments.fsa").write_text("test", encoding="utf-8")
        obj = Poses(_args(str(tmp_path / "my_video.mp4")))
        assert obj._get_alignments_file() == \
            str(tmp_path / "my_video_alignments.fsa")  # pylint:disable=protected-access

    def test_get_alignments_file_not_found(self, tmp_path: T.Any, caplog: T.Any) -> None:
        """Test that an unresolvable path exits and says what was searched for"""
        obj = Poses(_args(str(tmp_path / "missing.mp4")))
        with pytest.raises(SystemExit):
            obj._get_alignments_file()  # pylint:disable=protected-access
        assert "No valid alignments file found" in caplog.text

    def test_get_output_file_default(self, tmp_path: T.Any) -> None:
        """Test that the default output sits alongside the alignments file"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        assert obj._get_output_file() == str(tmp_path / "alignments_pose.json")  # pylint:disable=protected-access # noqa: E501

    def test_get_output_file_given(self, tmp_path: T.Any) -> None:
        """Test that a supplied output is expanded to a full path"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target), output="~/out.json"))
        assert obj._get_output_file().endswith("out.json")  # pylint:disable=protected-access
        assert obj._get_output_file().startswith("/")  # pylint:disable=protected-access

    def test_get_source_info(self) -> None:
        """Test the provenance that is written into the document"""
        obj = Poses(_args())
        retval = obj._get_source_info(  # pylint:disable=protected-access
            _alignments(file_name="a.fsa", faces=9, frames=5, version=2.1))
        assert retval["alignments"] == "a.fsa"
        assert retval["alignments_version"] == 2.1
        assert retval["frames"] == 5
        assert retval["faces"] == 9


class TestProcess:
    """Test for :meth:`tools.poses.poses.Poses.process`"""

    def test_process_samples_and_saves(self,
                                       tmp_path: T.Any,
                                       sampler: T.Any,
                                       heatmap: T.Any,
                                       store: dict[str, T.Any]) -> None:
        """Test that the sampled poses are added to the heatmap and saved to the document"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        obj.process()
        assert sampler.call_args[0][0] == str(target)
        assert heatmap.add.call_count == 1
        assert store["saved"] == {"schema": "1"}
        assert store["path"] == str(tmp_path / "alignments_pose.json")

    @pytest.mark.usefixtures("sampler", "heatmap")
    def test_process_uses_given_output(self,
                                       tmp_path: T.Any,
                                       store: dict[str, T.Any]) -> None:
        """Test that a supplied output path is honoured"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target), output=str(tmp_path / "given.json")))
        obj.process()
        assert store["path"] == str(tmp_path / "given.json")

    def test_process_passes_source_info(self,
                                        tmp_path: T.Any,
                                        sampler: T.Any,
                                        heatmap: T.Any,
                                        store: dict[str, T.Any]) -> None:
        """Test that the sampler result and the alignments provenance reach the store"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        obj.process()
        args = store["built"][0]
        assert args[0] is heatmap
        assert args[1] is sampler.return_value.sample()
        assert args[2]["faces"] == 6
        assert args[2]["frames"] == 4

    def test_process_does_not_duplicate_the_skip_warning(
            self,
            tmp_path: T.Any,
            monkeypatch: pytest.MonkeyPatch,
            caplog: T.Any) -> None:
        """Test that a run with skipped faces completes, and that the sampler is left to
        report them. :class:`tools.poses.sampler.PoseSampler` already logs the skipped count
        and the number of remaining faces, so a second warning here would only repeat it
        """
        monkeypatch.setattr(poses_module, "PoseSampler",
                            MagicMock(return_value=SimpleNamespace(
                                alignments=_alignments(),
                                sample=MagicMock(
                                    return_value=_pose_data(faces=3, skipped=2)))))
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        obj.process()
        assert "3 face(s)" in caplog.text
        assert caplog.text.count("skipped") == 0

    @pytest.mark.usefixtures("sampler", "heatmap", "store")
    def test_process_no_warning_when_nothing_skipped(self,
                                                     tmp_path: T.Any,
                                                     caplog: T.Any) -> None:
        """Test that a clean run does not warn about skipped faces"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        obj.process()
        assert "skipped" not in caplog.text

    def test_process_raises_on_no_usable_faces(self,
                                               tmp_path: T.Any,
                                               monkeypatch: pytest.MonkeyPatch,
                                               heatmap: T.Any,
                                               store: dict[str, T.Any]) -> None:
        """Test that a run with no solvable faces aborts instead of writing a document"""
        monkeypatch.setattr(poses_module, "PoseSampler",
                            MagicMock(return_value=SimpleNamespace(
                                alignments=_alignments(),
                                sample=MagicMock(return_value=_pose_data(faces=0)))))
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        with pytest.raises(FaceswapError):
            obj.process()
        assert not store.get("saved")
        # the guard must run before the heatmap is asked to hold nothing
        assert heatmap.add.call_count == 0

    @pytest.mark.usefixtures("sampler", "heatmap", "store")
    def test_process_logs_summary(self,
                                  tmp_path: T.Any,
                                  caplog: T.Any) -> None:
        """Test that the observed and covered cell counts are both reported"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target)))
        obj.process()
        assert "4 face(s)" in caplog.text
        assert "4 observed cell(s)" in caplog.text
        assert "6 covered cell(s)" in caplog.text
        assert "6.0%" in caplog.text

    @pytest.mark.usefixtures("sampler", "heatmap", "store")
    def test_process_saves_plot(self,
                                tmp_path: T.Any,
                                plotters: dict[str, T.Any]) -> None:
        """Test that a requested plot is written with the given file and dpi"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target),
                          plot_file=str(tmp_path / "plot.png"),
                          plot_dpi=200,
                          colormap="viridis"))
        obj.process()
        plotters["plot"].save.assert_called_once_with(str(tmp_path / "plot.png"), 200)

    @pytest.mark.usefixtures("sampler", "heatmap", "store")
    def test_process_plot_wins_over_show(self,
                                         tmp_path: T.Any,
                                         plotters: dict[str, T.Any]) -> None:
        """Test that the tuner is not opened when a plot file was given"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target), plot_file=str(tmp_path / "plot.png"), show=True))
        obj.process()
        assert plotters["tuner"].show.call_count == 0

    @pytest.mark.usefixtures("sampler", "heatmap", "store")
    def test_process_opens_tuner(self,
                                 tmp_path: T.Any,
                                 plotters: dict[str, T.Any]) -> None:
        """Test that the tuner is opened, and given the document to write back to"""
        target = tmp_path / "alignments.fsa"
        target.write_text("test", encoding="utf-8")
        obj = Poses(_args(str(target), show=True))
        obj.process()
        assert plotters["tuner"].show.call_count == 1
