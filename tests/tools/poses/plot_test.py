#!/usr/bin/env python3
"""Unit tests for the poses tool plotting"""
from __future__ import annotations

import os
import subprocess
import sys
import typing as T

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

# pylint:disable=wrong-import-position
# matplotlib ships no type information, so it is untyped as far as mypy is concerned
import matplotlib  # noqa: E402
matplotlib.use("Agg")

from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from lib.logger import log_setup  # noqa: E402
from lib.utils import FaceswapError  # noqa: E402
from tools.poses.grid import (GridSpec,  # noqa: E402
                              Heatmap,
                              Region,
                              RegionType,
                              Thresholds)
from tools.poses.plot import (HeatmapPlot,  # noqa: E402
                              HeatmapTuner, _default_colormap, _pyplot)
from tools.poses.store import HeatmapStore  # noqa: E402


if T.TYPE_CHECKING:
    import numpy.typing as npt

log_setup("DEBUG", f"{__name__}.log", "PyTest, False")

_SPEC = GridSpec()
"""The default grid geometry, which every fixture is built on"""

_FIGURE_SIZE = (10, 10)
"""The size, in inches, of the figures that the plot builds"""

_PNG_MAGIC = b"\x89PNG"
"""The magic bytes at the start of a png file"""

_POSES = ((0, 0), (5, 0), (10, 5), (-10, -5), (0, 20), (40, -20))
"""Six poses that leave gaps between them, so that interpolation is visible"""


def _heatmap(region: RegionType = "close", max_gap: float = 20.0) -> Heatmap:
    """Create a heatmap with a few observed poses and gaps between them

    Parameters
    ----------
    region
        The gap filling strategy for the heatmap. Default: `"close"`
    max_gap
        The gap tolerance, in degrees, for the `close` strategy. Default: `20.0`

    Returns
    -------
    :class:`tools.poses.grid.Heatmap`
        The populated heatmap
    """
    heatmap = Heatmap(_SPEC, Thresholds(min_count=1, min_fraction=0.0),
                      Region(region=region, max_gap=max_gap))
    for yaw, pitch in _POSES:
        heatmap.add(yaw, pitch)
    return heatmap


def _empty_pose_data() -> T.Any:
    """An empty pose sample, for building a store document

    Returns
    -------
    :class:`tools.poses.sampler.PoseData`
        A `PoseData` holding no samples
    """
    from tools.poses.sampler import PoseData  # pylint:disable=import-outside-toplevel
    empty: npt.NDArray[np.float32] = np.empty((0, ), dtype=np.float32)
    return PoseData(yaw=empty, pitch=empty.copy(), roll=empty.copy(), frames=[],
                    faces_total=0, faces_skipped=0)


def _slider_callback(sliders: T.Any, label: str) -> T.Any:
    """Obtain the callback that a tuner registered for the named slider

    Parameters
    ----------
    sliders
        The mocked :class:`matplotlib.widgets.Slider`
    label
        The name of the slider to obtain the callback for

    Returns
    -------
    :obj:`callable`
        The registered `on_changed` callback
    """
    idx = [call.args[1] for call in sliders.call_args_list].index(
        next(item for item in (call.args[1] for call in sliders.call_args_list)
             if item.startswith(label)))
    return sliders.return_value.on_changed.call_args_list[idx].args[0]


@pytest.fixture(name="heatmap", autouse=False)
def heatmap_fixture() -> Heatmap:
    """A heatmap with six observed cells and gaps between them

    Returns
    -------
    :class:`tools.poses.grid.Heatmap`
        The test heatmap
    """
    return _heatmap()


@pytest.fixture(name="hull_heatmap")
def hull_heatmap_fixture() -> Heatmap:
    """A heatmap configured for `hull` region filling

    Returns
    -------
    :class:`tools.poses.grid.Heatmap`
        The test heatmap
    """
    return _heatmap(region="hull")


@pytest.fixture(name="empty_heatmap")
def empty_heatmap_fixture() -> Heatmap:
    """A heatmap that holds no faces at all

    Returns
    -------
    :class:`tools.poses.grid.Heatmap`
        The test heatmap
    """
    return Heatmap(_SPEC, Thresholds())


@pytest.fixture(name="plot")
def plot_fixture(heatmap: Heatmap) -> HeatmapPlot:
    """A plot for the standard test heatmap

    Parameters
    ----------
    heatmap
        The heatmap to plot

    Returns
    -------
    :class:`tools.poses.plot.HeatmapPlot`
        The test plot
    """
    return HeatmapPlot(heatmap, source="test_alignments.fsa")


@pytest.fixture(name="contourf_spy")
def contourf_spy_fixture(mocker: T.Any) -> T.Any:
    """Spy on `Axes.contourf`, delegating to the real implementation

    Parameters
    ----------
    mocker
        The mocker fixture

    Returns
    -------
    :class:`unittest.mock.MagicMock`
        The patched method, whose `call_args_list` holds one entry per layer
    """
    return mocker.patch.object(Axes, "contourf", autospec=True,
                               side_effect=Axes.contourf)


@pytest.fixture(name="plot_spy")
def plot_spy_fixture(mocker: T.Any) -> T.Any:
    """Spy on `Axes.plot`, so that the hull outline can be identified

    Parameters
    ----------
    mocker
        The mocker fixture

    Returns
    -------
    :class:`unittest.mock.MagicMock`
        The patched method
    """
    return mocker.patch.object(Axes, "plot", autospec=True)


@pytest.fixture(name="tuner")
def tuner_fixture(mocker: T.Any, heatmap: Heatmap) -> T.Any:
    """A tuner with its gui mocked out, so that no display is required

    The backend check, the pyplot module, the sliders and the radio buttons are all
    replaced, leaving the layer drawing and the callback logic under test.

    Parameters
    ----------
    mocker
        The mocker fixture
    heatmap
        The heatmap to tune

    Returns
    -------
    :class:`types.SimpleNamespace`
        Holds the `tuner`, plus the mocked `sliders` and `buttons`
    """
    mocker.patch("tools.poses.plot._is_interactive", return_value=True)
    mocker.patch("tools.poses.plot._pyplot", return_value=mocker.MagicMock())
    sliders = mocker.patch("matplotlib.widgets.Slider")
    buttons = mocker.patch("matplotlib.widgets.RadioButtons")
    return SimpleNamespace(tuner=HeatmapTuner(heatmap, source="test_alignments.fsa"),
                           sliders=sliders,
                           buttons=buttons)


@pytest.fixture(name="_close_figures", autouse=True)
def close_figures_fixture() -> T.Iterator[None]:
    """Close any figures that a test left open

    Yields
    ------
    None
        Nothing, for pytest to yield into the test
    """
    yield
    plt = _pyplot()
    plt.close("all")


class TestPlot:
    """Test for :mod:`tools.poses.plot`"""

    def test_import_does_not_pull_matplotlib(self) -> None:
        """Test that importing the plot module does not import matplotlib, so that the
        backend can be selected before pyplot is loaded
        """
        code = ("import sys, tools.poses.plot; "
                "print('matplotlib' in sys.modules)")
        root = os.path.abspath(os.path.join(__file__, *[os.pardir] * 4))
        result = subprocess.run([sys.executable, "-c", code],
                                check=True,
                                capture_output=True,
                                text=True,
                                cwd=root)
        assert result.stdout.strip() == "False"

    def test_default_colormap(self) -> None:
        """Test that a colormap name is read from the matplotlib registry"""
        assert isinstance(_default_colormap(), str)
        assert _default_colormap()

    def test_pyplot_selects_agg(self) -> None:
        """Test that the headless path selects the non-interactive backend"""
        assert _pyplot().get_backend().lower() == "agg"

    def test_build_returns_figure(self, plot: HeatmapPlot) -> None:
        """Test that :meth:`~tools.poses.plot.HeatmapPlot.build` returns a figure

        Parameters
        ----------
        plot
            The test plot
        """
        assert isinstance(plot.build(), Figure)

    def test_build_figure_size(self, plot: HeatmapPlot) -> None:
        """Test that the figure is built at the specified size

        Parameters
        ----------
        plot
            The test plot
        """
        assert tuple(round(item, 3)
                     for item in plot.build().get_size_inches()) == _FIGURE_SIZE

    def test_build_axes_labels(self, plot: HeatmapPlot) -> None:
        """Test that the axes are labelled in degrees

        Parameters
        ----------
        plot
            The test plot
        """
        axes = plot.build().axes[0]
        assert axes.get_xlabel() == "Yaw (degrees)"
        assert axes.get_ylabel() == "Pitch (degrees)"

    def test_build_axes_limits(self, plot: HeatmapPlot) -> None:
        """Test that the limits span the cells and that positive pitch is up

        Parameters
        ----------
        plot
            The test plot
        """
        axes = plot.build().axes[0]
        assert axes.get_xlim() == (-0.5, _SPEC.yaw_bins - 0.5)
        assert axes.get_ylim() == (_SPEC.pitch_bins - 0.5, -0.5)

    def test_build_tick_labels_are_degrees(self, plot: HeatmapPlot) -> None:
        """Test that every cell is ticked and labelled with its centre in degrees.

        The spec's `37 x 37` prose (section 3.1) disagrees with its own normative
        `int(round(2 * range / bin_size))` formula (section 5.2), which yields 36 bins and
        centres the lattice on a cell boundary rather than on `0`. The formula governs, so
        the middle tick is the middle bin's centre.

        Parameters
        ----------
        plot
            The test plot
        """
        axes = plot.build().axes[0]
        labels = [item.get_text() for item in axes.get_xticklabels()]
        assert len(labels) == _SPEC.yaw_bins
        assert len([item.get_text() for item in axes.get_yticklabels()]) == _SPEC.pitch_bins
        assert labels[0] == f"{_SPEC.bin_centers['yaw'][0]:.1f}"
        assert labels[len(labels) // 2] == f"{_SPEC.bin_centers['yaw'][18]:.1f}"
        assert labels[-1] == f"{_SPEC.bin_centers['yaw'][-1]:.1f}"

    def test_build_has_colourbar(self, plot: HeatmapPlot) -> None:
        """Test that a labelled colorbar axis is added alongside the plot axes

        Parameters
        ----------
        plot
            The test plot
        """
        fig = plot.build()
        assert len(fig.axes) == 2
        assert fig.axes[1].get_ylabel() == "Face fraction"

    def test_build_renders_three_layers(self,
                                        plot: HeatmapPlot,
                                        contourf_spy: T.Any) -> None:
        """Test that the seeds, the grown region and the density are drawn, in that order

        Parameters
        ----------
        plot
            The test plot
        contourf_spy
            The spy on `Axes.contourf`
        """
        plot.build()
        assert contourf_spy.call_count == 3
        layers = [call.args[1] for call in contourf_spy.call_args_list]
        assert [item.shape for item in layers] == [_SPEC.shape] * 3
        assert [item.dtype for item in layers[:2]] == ["bool"] * 2

    def test_build_region_none_matches_seeds(self, contourf_spy: T.Any) -> None:
        """Test that a `none` region layer is exactly the seed mask

        Parameters
        ----------
        contourf_spy
            The spy on `Axes.contourf`
        """
        heatmap = _heatmap(region="none")
        HeatmapPlot(heatmap).build()
        assert contourf_spy.call_count == 3
        assert np.array_equal(contourf_spy.call_args_list[1].args[1], heatmap.seeds())

    def test_build_shows_interpolated_margin(self,
                                             contourf_spy: T.Any,
                                             heatmap: Heatmap) -> None:
        """Test that the grown region is a strict superset of the observed core, so that the
        interpolated margin is visible rather than hidden

        Parameters
        ----------
        contourf_spy
            The spy on `Axes.contourf`
        heatmap
            The test heatmap
        """
        assert heatmap.gap_fill_cells > 0
        HeatmapPlot(heatmap).build()
        seeds = contourf_spy.call_args_list[0].args[1]
        region = contourf_spy.call_args_list[1].args[1]
        assert np.all(region[seeds])
        assert region.sum() > seeds.sum()

    def test_build_draws_hull_outline_when_requested(self,
                                                     hull_heatmap: Heatmap,
                                                     plot_spy: T.Any) -> None:
        """Test that the hull polygon is outlined when the region is `hull`

        Parameters
        ----------
        hull_heatmap
            The hull test heatmap
        plot_spy
            The spy on `Axes.plot`
        """
        polygon = hull_heatmap.hull_polygon()
        assert len(polygon) > 2
        HeatmapPlot(hull_heatmap).build()
        assert plot_spy.call_count == 1
        assert plot_spy.call_args_list[0].args[1] == [item[0]
                                                      for item in [*polygon, polygon[0]]]
        assert plot_spy.call_args_list[0].kwargs["linestyle"] == "--"

    def test_build_no_hull_outline_otherwise(self,
                                             heatmap: Heatmap,
                                             plot_spy: T.Any) -> None:
        """Test that no outline is drawn when the region is not `hull`

        Parameters
        ----------
        heatmap
            The test heatmap
        plot_spy
            The spy on `Axes.plot`
        """
        assert heatmap.hull_polygon() == []
        HeatmapPlot(heatmap).build()
        assert plot_spy.call_count == 0

    def test_build_title_reports_observed_and_covered(self,
                                                      plot: HeatmapPlot,
                                                      heatmap: Heatmap) -> None:
        """Test that the title discloses the observed, covered and interpolated counts

        Parameters
        ----------
        plot
            The test plot
        heatmap
            The test heatmap
        """
        title = plot.build().axes[0].get_title()
        assert f"observed: {heatmap.observed_cells}" in title
        assert f"covered: {heatmap.covered_cells}" in title
        assert f"interpolated: {heatmap.gap_fill_cells}" in title

    def test_build_title_contains_source(self, plot: HeatmapPlot) -> None:
        """Test that the source label appears in the title

        Parameters
        ----------
        plot
            The test plot
        """
        assert plot.source in plot.build().axes[0].get_title()

    def test_build_invalid_colormap(self, heatmap: Heatmap) -> None:
        """Test that an unknown colormap raises a `FaceswapError`

        Parameters
        ----------
        heatmap
            The test heatmap
        """
        with pytest.raises(FaceswapError) as err:
            HeatmapPlot(heatmap, colormap="not_a_colormap").build()
        assert "Unknown colormap" in str(err.value)
        assert "not_a_colormap" in str(err.value)

    def test_build_uncovered_heatmap(self, empty_heatmap: Heatmap) -> None:
        """Test that a heatmap holding no faces still builds, without dividing by zero

        Parameters
        ----------
        empty_heatmap
            The empty test heatmap
        """
        fig = HeatmapPlot(empty_heatmap).build()
        assert empty_heatmap.covered_cells == 0
        assert len(fig.axes) == 2


class TestSave:
    """Test for :meth:`tools.poses.plot.HeatmapPlot.save`"""

    def test_save_writes_file(self, plot: HeatmapPlot, tmp_path: T.Any) -> None:
        """Test that a png is written to the given path

        Parameters
        ----------
        plot
            The test plot
        tmp_path
            The temporary test folder
        """
        output = tmp_path / "heat.png"
        plot.save(str(output))
        assert output.is_file()
        assert output.stat().st_size > 0
        assert output.read_bytes()[:len(_PNG_MAGIC)] == _PNG_MAGIC

    def test_save_returns_path(self, plot: HeatmapPlot, tmp_path: T.Any) -> None:
        """Test that the path that was written is returned

        Parameters
        ----------
        plot
            The test plot
        tmp_path
            The temporary test folder
        """
        output = tmp_path / "heat.png"
        assert plot.save(str(output)) == str(output)

    def test_save_creates_parent_dir(self, plot: HeatmapPlot, tmp_path: T.Any) -> None:
        """Test that a missing parent folder is created

        Parameters
        ----------
        plot
            The test plot
        tmp_path
            The temporary test folder
        """
        output = tmp_path / "nested" / "folder" / "heat.png"
        assert plot.save(str(output)) == str(output)
        assert output.is_file()

    def test_save_closes_figure(self, plot: HeatmapPlot, tmp_path: T.Any) -> None:
        """Test that saving does not leak figures

        Parameters
        ----------
        plot
            The test plot
        tmp_path
            The temporary test folder
        """
        before = list(_pyplot().get_fignums())
        plot.save(str(tmp_path / "heat.png"))
        assert list(_pyplot().get_fignums()) == before

    def test_save_custom_dpi(self, plot: HeatmapPlot, tmp_path: T.Any) -> None:
        """Test that a custom resolution renders a larger file

        Parameters
        ----------
        plot
            The test plot
        tmp_path
            The temporary test folder
        """
        default = tmp_path / "heat.png"
        high = tmp_path / "heat_300.png"
        plot.save(str(default), dpi=150)
        plot.save(str(high), dpi=300)
        assert high.stat().st_size > default.stat().st_size


class TestTuner:
    """Test for :class:`tools.poses.plot.HeatmapTuner`"""

    def test_show_requires_backend(self,
                                   heatmap: Heatmap,
                                   mocker: T.Any) -> None:
        """Test that the tuner refuses to open without an interactive backend

        Parameters
        ----------
        heatmap
            The test heatmap
        mocker
            The mocker fixture
        """
        mocker.patch("matplotlib.get_backend", return_value="agg")
        with pytest.raises(FaceswapError) as err:
            HeatmapTuner(heatmap).show()
        assert "TkAgg" in str(err.value)
        assert "agg" in str(err.value)

    def test_tuner_constructs_four_controls(self, tuner: SimpleNamespace) -> None:
        """Test that three sliders and one set of radio buttons are created

        Parameters
        ----------
        tuner
            The test tuner
        """
        tuner.tuner.show()
        assert tuner.sliders.call_count == 3
        assert tuner.buttons.call_count == 1
        labels = [call.args[1] for call in tuner.sliders.call_args_list]
        assert labels[0].startswith("min_count")
        assert labels[1].startswith("min_fraction")
        assert labels[2].startswith("max_gap")
        assert tuner.sliders.return_value.on_changed.call_count == 3
        assert tuner.buttons.return_value.on_clicked.call_count == 1

    def test_tuner_callback_mutates_region(self,
                                           tuner: SimpleNamespace,
                                           heatmap: Heatmap) -> None:
        """Test that moving the `max_gap` slider regrows the region without re-sampling

        Parameters
        ----------
        tuner
            The test tuner
        heatmap
            The test heatmap
        """
        tuner.tuner.show()
        before = heatmap.covered_cells
        total = heatmap.total_faces
        _slider_callback(tuner.sliders, "max_gap")(45.0)
        assert heatmap.region.max_gap == 45.0
        assert heatmap.covered_cells > before
        assert heatmap.total_faces == total

    def test_tuner_callback_mutates_thresholds(self,
                                               tuner: SimpleNamespace,
                                               heatmap: Heatmap) -> None:
        """Test that the threshold sliders write through to the heatmap

        Parameters
        ----------
        tuner
            The test tuner
        heatmap
            The test heatmap
        """
        tuner.tuner.show()
        _slider_callback(tuner.sliders, "min_count")(5)
        _slider_callback(tuner.sliders, "min_fraction")(0.05)
        assert heatmap.thresholds.min_count == 5
        assert heatmap.thresholds.min_fraction == pytest.approx(0.05)

    def test_tuner_region_buttons_mutate_region(self,
                                                tuner: SimpleNamespace,
                                                heatmap: Heatmap) -> None:
        """Test that clicking a region button switches the region

        Parameters
        ----------
        tuner
            The test tuner
        heatmap
            The test heatmap
        """
        tuner.tuner.show()
        tuner.buttons.return_value.on_clicked.call_args.args[0]("hull")
        assert heatmap.region.region == "hull"
        assert len(heatmap.hull_polygon()) > 2

    def test_tuner_writes_on_close(self,
                                   tuner: SimpleNamespace,
                                   heatmap: Heatmap,
                                   tmp_path: T.Any,
                                   mocker: T.Any) -> None:
        """Test that closing the tuner window writes the tuned document once

        Parameters
        ----------
        tuner
            The test tuner
        heatmap
            The test heatmap
        tmp_path
            The temporary test folder
        mocker
            The mocker fixture
        """
        tuner.tuner.file_path = str(tmp_path / "tuned.json")
        save = mocker.patch.object(HeatmapStore, "save")
        tuner.tuner.show()
        assert save.call_count == 1
        data = save.call_args.args[0]
        assert data["thresholds"] == heatmap.thresholds.to_dict()
        assert len(data["covered"]) == heatmap.spec.pitch_bins

    def test_tuner_no_write_without_path(self,
                                         tuner: SimpleNamespace,
                                         tmp_path: T.Any,
                                         mocker: T.Any) -> None:
        """Test that no document is written when no file path was given

        Parameters
        ----------
        tuner
            The test tuner
        tmp_path
            The temporary test folder
        mocker
            The mocker fixture
        """
        save = mocker.patch.object(HeatmapStore, "save")
        tuner.tuner.show()
        assert not save.called
        assert not list(tmp_path.iterdir())

    def test_tuner_writes_updated_document(self,
                                           tuner: SimpleNamespace,
                                           heatmap: Heatmap,
                                           tmp_path: T.Any) -> None:
        """Test that an existing store is updated in place rather than rebuilt

        Parameters
        ----------
        tuner
            The test tuner
        heatmap
            The test heatmap
        tmp_path
            The temporary test folder
        """
        output = str(tmp_path / "tuned.json")
        store = HeatmapStore(output)
        store.save(store.build(heatmap, _empty_pose_data(), {"path": "test.fsa"}))
        tuner.tuner.file_path = output
        tuner.tuner.show()
        _slider_callback(tuner.sliders, "max_gap")(45.0)
        tuner.tuner.save()
        data = HeatmapStore(output).load()
        assert data["thresholds"]["min_count"] == heatmap.thresholds.to_dict()["min_count"]
        assert data["coverage"]["max_gap_degrees"] == pytest.approx(45.0)
        assert sum(sum(row) for row in data["covered"]) == heatmap.covered_cells
