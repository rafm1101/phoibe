"""Known defects around missing elevations and duplicate identifiers (INI-002).

Every test states the target behaviour and is expected to fail today. `strict=True` turns an
unexpected pass into a failure, so the mark has to be removed together with the fix.
`raises` restricts the expected failure to the described defect; any other error is reported.

The handling of incomplete rays is not decided yet. The tests accept both candidates:
a `ValueError`, or a result that does not look valid.
"""

import geopandas as gpd
import numpy as np
import pytest
import shapely.geometry
import xarray

from phoibe.geography.complexity.rix.analyzer import TRIXAnalyzer

VALID_CLASSES = {0, 1, 2}
SLOPE_X = 0.1
"""Slope of the DEM in x direction [m/m]."""


@pytest.fixture
def analyzer():
    config = {
        "name": "T-RIX assessment",
        "version": "1.0",
        "description": "test config",
        "parameters": {"n_angles": 4, "R_km": 0.5, "dr_km": 0.05, "slope_critical": 0.033, "crs": None},
        "sampler": {"interpolation_method": "linear"},
    }
    return TRIXAnalyzer(config=config)


@pytest.fixture
def dem():
    """Plane rising in x, covering +-2000 m. Rays to E and W are steep, rays to N and S are flat: RIX = 0.5."""
    x = np.arange(-2000, 2001, 50, dtype=float)
    y = np.arange(-2000, 2001, 50, dtype=float)
    xx, _ = np.meshgrid(x, y)
    return xarray.DataArray(data=SLOPE_X * xx, coords={"x": x, "y": y}, dims=("y", "x"), name="dem")


def _make_locations(ids, coordinates):
    return gpd.GeoDataFrame({"site_id": ids}, geometry=[shapely.geometry.Point(xy) for xy in coordinates])


def _run_or_none(analyzer, **kwargs):
    """Return the result, or None if the analyzer rejects the input with a `ValueError`."""
    try:
        return analyzer.run(**kwargs)
    except ValueError:
        return None


# =============================================================================
# Control: the same setup works with complete data
# =============================================================================


def test_rix_is_half_when_all_rays_are_inside_dem(analyzer, dem):
    """Integration: Reference value for the tests below."""
    result = analyzer.run(dem=dem, locations_site=_make_locations(["inside"], [(0, 0)]))
    assert result.summary.loc["inside", "rix"] == pytest.approx(0.5)


# =============================================================================
# Defect 1: no T-RIX, but a transferability class
# =============================================================================


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INI-002, defect 1: site outside DEM gets class 2")
@pytest.mark.parametrize(
    "xy_site, xy_reference",
    [((50_000, 0), (0, 0)), ((0, 0), (50_000, 0))],
    ids=["site_outside", "reference_outside"],
)
def test_no_valid_class_when_location_is_outside_dem(analyzer, dem, xy_site, xy_reference):
    """Integration: A location without elevation data must not be classified."""
    result = _run_or_none(
        analyzer,
        dem=dem,
        locations_site=_make_locations(["site"], [xy_site]),
        locations_reference=_make_locations(["reference"], [xy_reference]),
    )
    if result is not None:
        assert not result.trix_table["transferability"].isin(VALID_CLASSES).any()


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INI-002, defect 1: RIX is 0 without any data")
def test_rix_is_not_zero_when_location_is_outside_dem(analyzer, dem):
    """Integration: Without elevations there is no RIX; 0 would mean flat terrain."""
    result = _run_or_none(analyzer, dem=dem, locations_site=_make_locations(["outside"], [(50_000, 0)]))
    if result is not None:
        assert np.isnan(result.summary.loc["outside", "rix"])


# =============================================================================
# Defect 2: missing segments count as flat
# =============================================================================


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INI-002, defect 2: NaN segments count as not steep")
def test_rix_is_not_lowered_when_ray_leaves_dem(analyzer, dem):
    """Integration: The E ray is cut in half by the DEM border; the terrain is as steep as in the control."""
    result = _run_or_none(analyzer, dem=dem, locations_site=_make_locations(["border"], [(1750, 0)]))
    if result is not None:
        rix = result.summary.loc["border", "rix"]
        assert np.isnan(rix) or rix == pytest.approx(0.5)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="INI-002, defect 2: NaN segments count as not steep")
def test_rix_is_not_lowered_when_ray_crosses_data_gap(analyzer, dem):
    """Integration: A gap inside the DEM must not lower RIX either."""
    dem_with_gap = dem.where(~((dem.x >= 200) & (dem.x <= 300)))
    result = _run_or_none(analyzer, dem=dem_with_gap, locations_site=_make_locations(["gap"], [(0, 0)]))
    if result is not None:
        rix = result.summary.loc["gap", "rix"]
        assert np.isnan(rix) or rix == pytest.approx(0.5)


# =============================================================================
# Defect 3: duplicates in the column site_id
# =============================================================================


@pytest.mark.xfail(
    strict=True, raises=pytest.fail.Exception, reason="INI-002, defect 3: uniqueness is checked before set_index"
)
def test_raises_when_site_id_column_has_duplicates(analyzer, dem):
    """Integration: Duplicate sites are rejected instead of overwriting each other."""
    with pytest.raises(ValueError, match="must be unique"):
        analyzer.run(dem=dem, locations_site=_make_locations(["a", "a"], [(0, 0), (100, 0)]))


@pytest.mark.xfail(
    strict=True,
    raises=(pytest.fail.Exception, AssertionError),
    reason="INI-002, defect 3: uniqueness is checked before set_index",
)
def test_raises_when_reference_id_has_duplicates(analyzer, dem):
    """Integration: Duplicate references are rejected with a message that names the cause."""
    with pytest.raises(ValueError, match="must be unique"):
        analyzer.run(
            dem=dem,
            locations_site=_make_locations(["a"], [(0, 0)]),
            locations_reference=_make_locations(["r", "r"], [(100, 0), (200, 0)]),
        )
