"""Site and grid definition shared by every stage of the pipeline."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
WEB = ROOT / "web" / "data"
for p in (RAW, WORK, WEB):
    p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Grid:
    """A square north-up grid in UTM."""
    crs: str
    x0: float          # west edge (m)
    y1: float          # north edge (m)
    size_m: float
    n: int

    @property
    def res(self) -> float:
        return self.size_m / self.n

    @property
    def transform(self):
        from rasterio.transform import from_origin
        return from_origin(self.x0, self.y1, self.res, self.res)

    def resample(self, n: int) -> "Grid":
        return Grid(self.crs, self.x0, self.y1, self.size_m, n)

    def centres(self):
        c = self.x0 + (np.arange(self.n) + 0.5) * self.res
        r = self.y1 - (np.arange(self.n) + 0.5) * self.res
        return np.meshgrid(c, r)


# Bingham Canyon open pit, Oquirrh Mountains, Utah.
SITE_NAME = "Bingham Canyon"
SITE_LAT, SITE_LON = 40.5230, -112.1500
CRS = "EPSG:32612"  # UTM zone 12N
_x, _y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(SITE_LON, SITE_LAT)
SIZE_M = 5504.0

ANALYSIS = Grid(CRS, _x - SIZE_M / 2, _y + SIZE_M / 2, SIZE_M, 256)   # 21.5 m cells
RENDER = ANALYSIS.resample(512)                                        # 10.75 m mesh
TEXTURE = ANALYSIS.resample(2048)                                      # 2.7 m texture

BBOX_LONLAT = (-112.186, 40.497, -112.114, 40.549)

# Monitoring window driven by real weather (2023 was a record snow year in Utah).
START, END = "2023-01-01", "2024-12-31"
REVISIT_DAYS = 12  # Sentinel-1 single-satellite repeat
