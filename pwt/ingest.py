"""Real-data ingest: USGS 3DEP lidar terrain, Sentinel-2 imagery, Open-Meteo weather.

Everything is fetched without an account (Microsoft Planetary Computer and Open-Meteo)
and cached under data/work so later stages run offline.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import requests
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling

from .config import BBOX_LONLAT, END, SITE_LAT, SITE_LON, START, WORK, Grid

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def _catalog():
    return pystac_client.Client.open(STAC, modifier=pc.sign_inplace)


def mosaic(hrefs: list[str], grid: Grid, resampling=Resampling.average, band: int = 1) -> np.ndarray:
    """Reproject several rasters onto one grid; earlier hrefs win where they overlap."""
    out = np.full((grid.n, grid.n), np.nan, np.float32)
    for href in hrefs:
        with rasterio.open(href) as src, WarpedVRT(
                src, crs=grid.crs, transform=grid.transform, width=grid.n, height=grid.n,
                resampling=resampling, src_nodata=src.nodata, nodata=np.nan, dtype="float32") as vrt:
            tmp = vrt.read(band)          # only the COG blocks under the grid are fetched
        fill = np.isnan(out) & ~np.isnan(tmp)
        out[fill] = tmp[fill]
    return out


def lidar_dtm(grid: Grid, survey: str = "2019") -> np.ndarray:
    """Bare-earth lidar elevation (m) from USGS 3DEP, mosaicked onto `grid`."""
    cache = WORK / f"dtm_{survey}_{grid.n}.npy"
    if cache.exists():
        return np.load(cache)
    items = list(_catalog().search(collections=["3dep-lidar-dtm"], bbox=BBOX_LONLAT).items())
    if survey == "2019":
        items = [i for i in items if "2018" in i.id]
    else:
        items = [i for i in items if "2013" in i.id]
    if not items:
        raise RuntimeError(f"no 3DEP lidar for survey {survey}")
    z = mosaic([i.assets["data"].href for i in items], grid)
    if np.isnan(z).any() and survey == "2019":            # patch gaps with Copernicus 30 m
        cop = list(_catalog().search(collections=["cop-dem-glo-30"], bbox=BBOX_LONLAT).items())
        zc = mosaic([i.assets["data"].href for i in cop], grid, Resampling.bilinear)
        z = np.where(np.isnan(z), zc, z)
    np.save(cache, z)
    return z


def sentinel2_rgb(grid: Grid, season: str = "2024-06-15/2024-09-30", max_items: int = 6) -> np.ndarray:
    """Cloud-free median true-colour composite, reflectance 0..1, shape (n, n, 3)."""
    cache = WORK / f"s2_{grid.n}.npy"
    if cache.exists():
        return np.load(cache)
    items = list(_catalog().search(collections=["sentinel-2-l2a"], bbox=BBOX_LONLAT, datetime=season,
                                   query={"eo:cloud_cover": {"lt": 3}}, max_items=40).items())
    # keep scenes whose tile fully contains the site (both T12TUK and T12TVK touch it)
    items = sorted(items, key=lambda i: i.properties["eo:cloud_cover"])[:max_items * 2]
    stack = []
    for it in items:
        bands = []
        for b in ("B04", "B03", "B02"):
            a = mosaic([it.assets[b].href], grid, Resampling.bilinear)
            bands.append(a)
        img = np.stack(bands, -1)
        if np.isnan(img).mean() < 0.02:
            stack.append(img)
        if len(stack) >= max_items:
            break
    if not stack:
        raise RuntimeError("no complete Sentinel-2 scene")
    rgb = np.nanmedian(np.stack(stack), 0)
    rgb = np.clip((rgb - 1000.0) / 10000.0, 0, 1)   # L2A BOA offset since baseline 04.00
    np.save(cache, rgb.astype(np.float32))
    return rgb.astype(np.float32)


def weather() -> pd.DataFrame:
    """Daily precipitation, snowfall and temperature from the ERA5-based Open-Meteo archive."""
    cache = WORK / "weather.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
        "latitude": SITE_LAT, "longitude": SITE_LON, "start_date": START, "end_date": END,
        "daily": "precipitation_sum,rain_sum,snowfall_sum,temperature_2m_mean",
        "timezone": "America/Denver"})
    r.raise_for_status()
    d = r.json()["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"]), "precip_mm": d["precipitation_sum"],
                       "rain_mm": d["rain_sum"], "snow_cm": d["snowfall_sum"],
                       "t_mean": d["temperature_2m_mean"]}).fillna(0.0)
    df.to_csv(cache, index=False)
    return df


def provenance() -> dict:
    return {
        "terrain": "USGS 3DEP lidar bare-earth DTM, 2 m (UT Central QL2 2018, flown 2019), via Microsoft Planetary Computer",
        "terrain_2013": "USGS 3DEP lidar DTM, UT Wasatch L4 2013",
        "imagery": "Copernicus Sentinel-2 L2A, median of clear summer 2024 scenes",
        "weather": "Open-Meteo historical archive (ERA5 reanalysis), daily, 2023-2024",
    }


if __name__ == "__main__":
    print(json.dumps(provenance(), indent=1))
