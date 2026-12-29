"""Convert Mappings of Geodataframes to a different CRS."""

import typing

import geopandas as gpd
import pyproj


def landmarks_to_crs(
    landmarks: typing.Mapping[str, gpd.GeoDataFrame], crs: pyproj.CRS | int | str
) -> dict[str, gpd.GeoDataFrame]:
    """Reproject given landmarks to a different CRS.

    Parameters
    ----------
    landmarks
        Mapping of landmark types to Geodataframes, from osmnx EPSG:4326.
    crs
        CRS to reproject to.

    Returns
    -------
    landmarks_reprojected
        Landmarks in the passed CRS.
    """
    landmarks_reprojected = {key: gdf.to_crs(crs) for key, gdf in landmarks.items()}
    return landmarks_reprojected
