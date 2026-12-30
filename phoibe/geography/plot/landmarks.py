"""Overlay and plot landmarks."""

import math
import typing
import warnings

import cartopy.feature
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

SCALES = typing.Literal["10m", "50m", "110m"]

LAYERS = {
    "lakes": {"style": {"color": "#aadaff", "edgecolor": "#6baed6", "linewidth": 0.5, "zorder": 1}},
    "rivers": {"style": {"color": "#6baed6", "linewidth": 1.2, "zorder": 2}},
    "roads": {"style": {"color": "#d9d9d9", "linewidth": 1.0, "zorder": 3}},
    "railways": {"style": {"color": "#666666", "linewidth": 0.9, "linestyle": "--", "zorder": 4}},
    "borders": {"style": {"color": "#e31a1c", "linewidth": 0.5, "linestyle": "-.", "zorder": 5}, "is_boundary": True},
}


@typing.runtime_checkable
class Area(typing.Protocol):
    """Area type."""

    @property
    def west(self) -> float:
        """West bound."""

    @property
    def south(self) -> float:
        """South bound."""

    @property
    def east(self) -> float:
        """East bound."""

    @property
    def north(self) -> float:
        """North bound."""


def plot_landmarks(
    landmarks: dict,
    layers: dict = LAYERS,
    bbox: Area | tuple[float, float, float, float] | None = None,
    ax: Axes | None = None,
    **plot_kwargs,
) -> tuple[Figure | SubFigure, Axes]:
    """Plot landmarks as overlay or on a new map.

    Parameters
    ----------
    landmarks
        Mapping of landmark types to Geodataframes.
    layers
        Plot configuration.
    bbox
        Bounding box of the plot. If `None` rely on automatic features.
    ax
        Ax object to be plotted on. Generated if `None`.
    plot_kwargs
        Keyword arguments are passed to figure and ax generation.

    Returns
    -------
    figure, ax
        Figure and ax of the plot.
    """
    if isinstance(bbox, Area):
        bbox = (bbox.west, bbox.south, bbox.east, bbox.north)
    if bbox is not None:
        west, south, east, north = bbox
        central_latitude = (north + south) / 2
    else:
        central_latitude = None
    standalone = ax is None
    figsize = plot_kwargs.pop("figsize", (13, 7))

    figure, ax = _create_figure_axes(ax=ax, latitude=central_latitude, figsize=figsize)
    if ax.has_data():
        ax.autoscale(enable=False)

    aspect = "auto" if standalone and bbox is None else None

    for name, specification in layers.items():
        gdf = landmarks.get(name)
        if gdf is None or gdf.empty:
            continue
        geometries = gdf.geometry
        if specification.get("is_boundary"):
            is_area = geometries.geom_type.isin(["Polygon", "MultiPolygon"])
            geometries = pd.concat([geometries[is_area].boundary, geometries[~is_area]])
        geometries.plot(ax=ax, aspect=aspect, **specification["style"])

    if bbox is not None:
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
    return figure, ax


@warnings.deprecated("`plot_landmarks_to_map` is deprecated. Switch to `plot_landmarks`.")
def plot_landmarks_to_map(ax, with_scale: SCALES = "10m") -> Axes:
    """To a `GeoAxes`, add landmarks.

    Parameters
    ----------
    ax
        Ax object to add the landmarks to.
    with_scale
        Scale at which landmarks are added.

    Returns
    -------
    ax
        Ax object w/ added landmarks.
    """
    ax.add_feature(cartopy.feature.OCEAN, facecolor="blue")
    ax.add_feature(cartopy.feature.LAKES.with_scale(with_scale), facecolor="dodgerblue")
    ax.add_feature(cartopy.feature.RIVERS.with_scale(with_scale), edgecolor="dodgerblue")

    ax.add_feature(cartopy.feature.COASTLINE)

    ax.add_feature(cartopy.feature.BORDERS.with_scale(with_scale))
    ax.add_feature(cartopy.feature.LAND.with_scale(with_scale))

    return ax


def _create_figure_axes(
    ax: Axes, latitude: float | None, figsize: tuple[float, float] = (13, 7)
) -> tuple[Figure | SubFigure, Axes]:

    if ax is not None:
        figure = ax.figure
    else:
        figure, ax = plt.subplots(figsize=figsize, layout="tight")
        if latitude is not None:
            ax.set_aspect(1 / math.cos(math.radians(latitude)))
        ax.set_axis_off()
    return figure, ax
