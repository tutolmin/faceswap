#!/usr/bin/env python3
"""Plotting of the poses tool heatmap

This is the only module in the tool that touches matplotlib, and it does so lazily. Backend
selection happens in exactly one place - :func:`_pyplot` - which is only ever called from
inside a method, never at import time, so importing this module never pulls in a gui
backend.
"""
# matplotlib is deliberately imported inside functions, so that the backend can be selected
# before pyplot is loaded
# pylint:disable=import-outside-toplevel
from __future__ import annotations

import logging
import os
import sys
import typing as T

import numpy as np

from lib.utils import FaceswapError, get_module_objects

from .grid import GridSpec, Heatmap, Region
from .sampler import PoseData
from .store import HeatmapStore

if T.TYPE_CHECKING:
    import numpy.typing as npt
    from matplotlib.figure import Figure

    from .grid import RegionType

logger = logging.getLogger(__name__)

_REGION_CHOICES = ("none", "close", "hull")
"""The region options offered by :class:`HeatmapTuner`"""

_INTERACTIVE_BACKENDS = ("tkagg", "gtkagg", "qtagg", "wxagg", "macosx")
"""The matplotlib backends that can host the :class:`HeatmapTuner` widgets"""

_SLIDERS: dict[str, tuple[str, str, float, float, float, str]] = {
    "min_count": ("thresholds", "min_count", 0.0, 100.0, 1.0, " faces"),
    "min_fraction": ("thresholds", "min_fraction", 0.0, 0.1, 0.001, ""),
    "max_gap": ("region", "max_gap", 0.0, 60.0, 1.0, "\N{DEGREE SIGN}")}
"""`<label>: (<owner, attribute, minimum, maximum, step, label suffix>)` per slider"""

_DEFAULT_BACKEND = "Agg"
"""The non-interactive backend used for headless operation"""

_DEFAULT_INTERACTIVE_BACKEND = "TkAgg"
"""The interactive backend used by :meth:`HeatmapPlot.show`"""


def _pyplot(interactive: bool = False) -> T.Any:
    """Import and return :mod:`matplotlib.pyplot`, selecting a backend first.

    This is the single backend-selection point in the tool. ``"Agg"`` is used for headless
    operation - which covers every :meth:`HeatmapPlot.save` and any session without a
    display - otherwise ``"TkAgg"`` is selected for the gui.

    Parameters
    ----------
    interactive
        Whether an interactive gui backend is required. Default: `False`

    Returns
    -------
    :mod:`matplotlib.pyplot`
        The imported pyplot module

    Raises
    ------
    :class:`lib.utils.FaceswapError`
        If an interactive backend was requested but is not available
    """
    import matplotlib
    import matplotlib.pyplot as plt

    interactive = interactive and _has_display()
    backend = _DEFAULT_INTERACTIVE_BACKEND if interactive else _DEFAULT_BACKEND
    try:
        matplotlib.use(backend, force=True)
    except ImportError as err:
        raise FaceswapError(f"Interactive matplotlib backend '{backend}' is not "
                            f"available: {str(err)}") from err
    logger.debug("Selected matplotlib backend: %s", backend)
    return plt


def _has_display() -> bool:
    """Whether a display is likely to be available for an interactive backend.

    Returns
    -------
    bool
        `True` if an interactive backend can be attempted
    """
    if sys.platform.startswith(("win32", "darwin")):  # pylint:disable=W0212
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _is_interactive() -> bool:
    """Whether the currently active matplotlib backend can host gui widgets.

    Returns
    -------
    bool
        `True` if the active backend is an interactive one
    """
    import matplotlib
    return matplotlib.get_backend().lower() in _INTERACTIVE_BACKENDS


def _colormap(name: str) -> T.Any:
    """Obtain a colormap by name.

    Parameters
    ----------
    name
        The name of the colormap, such as `"magma"`

    Returns
    -------
    :class:`matplotlib.colors.Colormap`
        The requested colormap

    Raises
    ------
    :class:`lib.utils.FaceswapError`
        If the colormap is not a known matplotlib colormap
    """
    import matplotlib
    try:
        return matplotlib.colormaps[name]
    except KeyError as err:
        raise FaceswapError(f"Unknown colormap: '{name}'") from err


def _default_colormap() -> str:
    """The first colormap in the matplotlib colormap registry.

    Returns
    -------
    str
        The name of the default colormap
    """
    retval = next(iter(_pyplot().colormaps()))
    logger.trace(retval)  # type:ignore[attr-defined]
    return retval


def _draw_layers(heatmap: Heatmap,
                 ax: T.Any,
                 colormap: str,
                 source: str) -> T.Any:
    """Draw the three heatmap layers onto the given axes.

    Back to front: the raw observed mask, the grown covered region and the continuous face
    density, followed by the hull outline where the region is `hull`.

    Parameters
    ----------
    heatmap
        The heatmap to draw
    ax
        The axes to draw onto
    colormap
        The name of the colormap to use for the density layer
    source
        A label for the title, typically the alignments file name

    Returns
    -------
    :class:`matplotlib.contour.QuadContourSet`
        The density layer, which the caller requires for the colorbar
    """
    cmap = _colormap(colormap)
    ax.contourf(heatmap.seeds(), levels=[0.5, 1.5], colors=["0.82"], alpha=0.9)
    ax.contourf(heatmap.covered(), levels=[0.5, 1.5], colors=[cmap(0.35)], alpha=0.55)
    density = ax.contourf(heatmap.fractions(), levels=12, cmap=cmap, alpha=0.6)
    polygon = heatmap.hull_polygon()
    if polygon:
        closed = [*polygon, polygon[0]]
        ax.plot([item[0] for item in closed],
                [item[1] for item in closed],
                linestyle="--",
                linewidth=1.0,
                color="w")
    _set_axes(ax, heatmap.spec)
    ax.grid(color="0.6", linewidth=0.4, linestyle="--", alpha=0.5)
    ax.set_title(_title(heatmap, source))
    return density


def _set_axes(ax: T.Any, spec: GridSpec) -> None:
    """Set the axis limits, tick labels and axis labels.

    The y axis is inverted so that positive pitch is up, and the ticks are the bin centres
    in degrees, so that the labels stay consistent with :meth:`~tools.poses.grid.GridSpec.indices`.

    Parameters
    ----------
    ax
        The axes to label
    spec
        The grid geometry of the heatmap being drawn
    """
    ax.set_xlim(-0.5, spec.yaw_bins - 0.5)
    ax.set_ylim(spec.pitch_bins - 0.5, -0.5)
    ax.set_xticks(range(spec.yaw_bins))
    ax.set_xticklabels([f"{item:.1f}" for item in spec.bin_centers["yaw"]])
    ax.set_yticks(range(spec.pitch_bins))
    ax.set_yticklabels([f"{item:.1f}" for item in spec.bin_centers["pitch"]])
    ax.set_xlabel("Yaw (degrees)")
    ax.set_ylabel("Pitch (degrees)")


def _title(heatmap: Heatmap, source: str) -> str:
    """The two line title, the second of which discloses the interpolation.

    Parameters
    ----------
    heatmap
        The heatmap being drawn
    source
        A label for the title, typically the alignments file name

    Returns
    -------
    str
        The title text
    """
    return (f"Pose heatmap: {source}\n"
            f"observed: {heatmap.observed_cells}, "
            f"covered: {heatmap.covered_cells}, "
            f"interpolated: {heatmap.gap_fill_cells}")


class HeatmapPlot:
    """Renders a :class:`~tools.poses.grid.Heatmap` as a three layer figure.

    The layers are drawn back to front: the raw observed mask, the grown covered region and
    the continuous face density. The interpolated margin is therefore visible as a lighter
    border around the observed core, and the title repeats the numbers, so the figure
    discloses how much of the region was filled in rather than sampled.

    Contours are used in preference to ``imshow`` so that mask boundaries land exactly on
    cell edges, keeping the figure consistent with the tick labels and with the
    :meth:`~tools.poses.grid.GridSpec.indices` convention that the json consumer relies on.

    Parameters
    ----------
    heatmap
        The heatmap to render
    source
        A label for the title, typically the alignments file name. Default: `""`
    colormap
        The name of the colormap to use for the density layer. Default: `"magma"`
    """
    def __init__(self,
                 heatmap: Heatmap,
                 source: str = "",
                 colormap: str = "magma") -> None:
        logger.debug("Initializing %s: (source: '%s', colormap: '%s')",
                     self.__class__.__name__, source, colormap)
        self.heatmap = heatmap
        self.source = source
        self.colormap = colormap
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    def build(self) -> Figure:
        """Build the heatmap figure.

        Returns
        -------
        :class:`matplotlib.figure.Figure`
            The populated figure, ready to be saved or shown

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the requested colormap is unknown
        """
        plt = _pyplot()
        fig, ax = plt.subplots(figsize=(10, 10))
        density = _draw_layers(self.heatmap, ax, self.colormap, self.source)
        fig.colorbar(density, ax=ax, label="Face fraction")
        fig.tight_layout()
        logger.debug("Built heatmap figure: (source: '%s', colormap: '%s')",
                     self.source, self.colormap)  # type:ignore[attr-defined]
        return fig

    def save(self, path: str, dpi: int = 150) -> str:
        """Write the heatmap figure to the given path.

        Parameters
        ----------
        path
            The file to write. Parent folders are created if they do not exist
        dpi
            The resolution to render at. Default: `150`

        Returns
        -------
        str
            The path that was written
        """
        plt = _pyplot()
        fig = self.build()
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved heatmap plot to: '%s'", path)  # type:ignore[attr-defined]
        return path

    def show(self) -> None:
        """Display the heatmap figure in an interactive window."""
        plt = _pyplot(interactive=True)
        self.build()
        plt.show()
        logger.debug("Displayed heatmap plot")  # type:ignore[attr-defined]


class HeatmapTuner:
    """Interactive threshold and gap tuning on top of a built heatmap.

    Tuning ``max_gap`` and ``region`` live is the fastest way to answer how much
    interpolation is right for a given video, which is a judgement call that no fixed default
    can make. The tuned document is written back through :class:`HeatmapStore` when the window
    is closed.

    Parameters
    ----------
    heatmap
        The heatmap to tune. It is mutated in place as the controls are moved
    source
        A label for the title, typically the alignments file name. Default: `""`
    colormap
        The name of the colormap to use for the density layer. Default: `"magma"`
    file_path
        The json sidecar to write the tuned heatmap to on close. Default: `None`, which
        disables the write-back
    """
    # pylint:disable=too-many-instance-attributes
    def __init__(self,
                 heatmap: Heatmap,
                 source: str = "",
                 colormap: str = "magma",
                 file_path: str | None = None) -> None:
        logger.debug("Initializing %s: (source: '%s', colormap: '%s', file_path: '%s')",
                     self.__class__.__name__, source, colormap, file_path)
        self.heatmap = heatmap
        self.source = source
        self.colormap = colormap
        self.file_path = file_path
        self.figure: T.Any = None
        self.axes: T.Any = None
        self._density: T.Any = None
        logger.debug("Initialized %s", self.__class__.__name__)  # type:ignore[attr-defined]

    def show(self) -> None:
        """Display the tuner window, then write back the tuned heatmap on close.

        Raises
        ------
        :class:`lib.utils.FaceswapError`
            If the active matplotlib backend is not interactive
        """
        if not _is_interactive():
            import matplotlib
            raise FaceswapError(
                "HeatmapTuner requires an interactive backend, such as "
                f"'{_DEFAULT_INTERACTIVE_BACKEND}'. Current backend is "
                f"'{matplotlib.get_backend()}'")
        from matplotlib import widgets

        plt = _pyplot(interactive=True)
        self.figure = plt.figure(figsize=(10, 10))
        self.axes = self.figure.add_subplot(111)
        self._density = _draw_layers(self.heatmap, self.axes, self.colormap, self.source)
        self.figure.colorbar(self._density, ax=self.axes, label="Face fraction")
        self._add_controls(widgets)
        plt.show()
        self.save()
        logger.debug("Displayed heatmap tuner")  # type:ignore[attr-defined]

    # << PRIVATE >> #

    def _add_controls(self, widgets: T.Any) -> None:
        """Add the three sliders and the region radio buttons to the figure.

        Parameters
        ----------
        widgets
            The :mod:`matplotlib.widgets` module
        """
        for idx, (label, spec) in enumerate(_SLIDERS.items()):
            self._add_slider(widgets, label, spec, left=0.05 + (idx * 0.18))
        self._add_region_buttons(widgets)

    def _add_slider(self,
                    widgets: T.Any,
                    label: str,
                    spec: tuple[str, str, float, float, float, str],
                    left: float) -> None:
        """Add a single slider to the figure.

        Parameters
        ----------
        widgets
            The :mod:`matplotlib.widgets` module
        label
            The name of the slider
        spec
            The `(owner attribute, minimum, maximum, step, label suffix)` for the slider
        left
            The left hand position of the slider, in figure coordinates
        """
        owner, name, valmin, valmax, step, suffix = spec
        widget = widgets.Slider(self.figure.add_axes((left, 0.02, 0.15, 0.03)),
                                f"{label}{suffix}",
                                valmin,
                                valmax,
                                valinit=float(getattr(getattr(self.heatmap, owner), name)),
                                valstep=step)
        widget.on_changed(self._on_changed(owner, name))

    def _add_region_buttons(self, widgets: T.Any) -> None:
        """Add the region radio buttons to the figure.

        Parameters
        ----------
        widgets
            The :mod:`matplotlib.widgets` module
        """
        widget = widgets.RadioButtons(self.figure.add_axes((0.75, 0.02, 0.15, 0.12)),
                                      _REGION_CHOICES,
                                      active=_REGION_CHOICES.index(
                                          self.heatmap.region.region))
        widget.on_clicked(self._on_region_clicked)

    def _on_changed(self, owner: str, name: str) -> T.Callable[[float], None]:
        """Obtain the callback for the given slider.

        Parameters
        ----------
        owner
            The :class:`~tools.poses.grid.Heatmap` attribute that owns the tunable value
        name
            The name of the value to update

        Returns
        -------
        :obj:`callable`
            The slider callback
        """
        def on_changed(value: float) -> None:
            """Handle a slider move.

            Parameters
            ----------
            value
                The new value of the slider
            """
            setattr(getattr(self.heatmap, owner), name, value)
            self._redraw()
        return on_changed

    def _on_region_clicked(self, label: str) -> None:
        """Handle a region radio button click.

        Parameters
        ----------
        label
            The name of the selected region
        """
        self.heatmap.region = Region(region=T.cast("RegionType", label),
                                     max_gap=self.heatmap.region.max_gap)
        self._redraw()

    def _redraw(self) -> None:
        """Redraw all three layers from the current thresholds and region."""
        if self.axes is None:
            return
        self.axes.clear()
        self._density = _draw_layers(self.heatmap, self.axes, self.colormap, self.source)
        logger.debug("Redrew heatmap tuner layers")  # type:ignore[attr-defined]

    def save(self) -> None:
        """Write the tuned document, if a file path was given.

        Called on window close so that a tuning session is not lost.
        """
        if not self.file_path:
            logger.debug("No file path given for tuner write-back")
            return
        store = HeatmapStore(self.file_path)
        if store.exists:
            data = store.load()
            data["thresholds"] = self.heatmap.thresholds.to_dict()
            data["coverage"] = self.heatmap.region.to_dict(self.heatmap.spec)
            data["covered"] = self.heatmap.covered().astype(int).tolist()
            data["stats"] = self.heatmap.stats()
        else:
            data = store.build(self.heatmap, _empty_pose_data(), {})
        store.save(data)
        logger.info("Saved tuned heatmap to: '%s'", self.file_path)  # type:ignore[attr-defined]


def _empty_pose_data() -> PoseData:
    """An empty :class:`~tools.poses.sampler.PoseData`, for a tuner write-back with no store.

    Returns
    -------
    :class:`~tools.poses.sampler.PoseData`
        A `PoseData` holding no samples
    """
    empty: npt.NDArray[np.float32] = np.empty((0, ), dtype=np.float32)
    return PoseData(yaw=empty, pitch=empty.copy(), roll=empty.copy(), frames=[],
                    faces_total=0, faces_skipped=0)


__all__ = get_module_objects(__name__)
