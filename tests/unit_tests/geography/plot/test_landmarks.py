import math
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely.geometry
from matplotlib.collections import LineCollection

from phoibe.geography.plot import plot_landmarks


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def base_ax():
    _, ax = plt.subplots()
    ax.imshow(np.zeros((2, 2)), extent=(0, 1, 0, 1))
    return ax


def frame(geometry):
    return gpd.GeoDataFrame(geometry=[geometry], crs=4326)


LARGE = {"lakes": frame(shapely.geometry.box(-5, -5, 20, 60))}


def test_line_border_stays_a_line():
    _, ax = plot_landmarks({"borders": frame(shapely.geometry.LineString([(0, 0), (1, 1)]))})
    assert isinstance(ax.collections[0], LineCollection)


def test_new_map_uses_bbox():
    area = SimpleNamespace(west=10, south=47, east=12, north=49)
    _, ax = plot_landmarks(LARGE, bbox=area)
    assert ax.axis() == (10, 12, 47, 49)
    assert ax.get_aspect() == pytest.approx(1 / math.cos(math.radians(48)))


def test_new_map_without_bbox_shows_everything():
    _, ax = plot_landmarks(LARGE)
    assert ax.get_xlim()[0] <= -5 and ax.get_xlim()[1] >= 20


def test_overlay_keeps_limits_and_aspect(base_ax):
    before = base_ax.axis(), base_ax.get_aspect()
    plot_landmarks(LARGE, ax=base_ax)
    assert (base_ax.axis(), base_ax.get_aspect()) == before


def test_overlay_bbox_overrides_limits(base_ax):
    plot_landmarks(LARGE, bbox=(-5, -4, 5, 4), ax=base_ax)
    assert base_ax.axis() == (-5, 5, -4, 4)
