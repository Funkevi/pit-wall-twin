"""Slope mechanics driven by real terrain and real weather.

Chain:  weather -> snowpack + recharge -> groundwater (linear reservoir) -> pore-pressure ratio r_u
        terrain -> inter-ramp slope, pit depth, downslope direction
        strength field (c', phi') with a weak structural zone
        -> infinite-slope factor of safety per cell, every day
        -> creep rate v = v_ref * exp(-k (FoS - 1)) with strain softening of c'
        -> progressive failure where softening drives FoS below 1 (tertiary creep, Voight-type)
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter, label

GAMMA = 26.0          # rock unit weight, kN/m^3
H_FAIL = 45.0         # equivalent depth of the sliding mass, m
V_FAIL = 150.0        # mm/day at which the mass is taken to have failed


# ---------------------------------------------------------------- terrain
def fill_depressions(z: np.ndarray) -> np.ndarray:
    """Priority-flood sink filling (Barnes et al. 2014). Returns the filled surface."""
    n, m = z.shape
    filled = np.full_like(z, np.inf)
    seen = np.zeros(z.shape, bool)
    pq: list = []
    for i in range(n):
        for j in (0, m - 1):
            heapq.heappush(pq, (z[i, j], i, j)); seen[i, j] = True
    for j in range(m):
        for i in (0, n - 1):
            if not seen[i, j]:
                heapq.heappush(pq, (z[i, j], i, j)); seen[i, j] = True
    while pq:
        h, i, j = heapq.heappop(pq)
        filled[i, j] = h
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m and not seen[a, b]:
                seen[a, b] = True
                heapq.heappush(pq, (max(z[a, b], h), a, b))
    return filled


@dataclass
class Terrain:
    z: np.ndarray
    res: float
    slope_deg: np.ndarray = field(init=False)       # inter-ramp angle (benches smoothed out)
    face_deg: np.ndarray = field(init=False)        # local slope incl. bench faces
    aspect: np.ndarray = field(init=False)          # downslope azimuth, rad from north
    down: np.ndarray = field(init=False)            # unit downslope displacement vector (E, N, U)
    depth: np.ndarray = field(init=False)           # depth below the pit rim, m
    pit: np.ndarray = field(init=False)
    curvature: np.ndarray = field(init=False)
    normal: np.ndarray = field(init=False)          # surface normal (E, N, U)

    def __post_init__(self):
        z, r = self.z, self.res
        zs = gaussian_filter(z, 60.0 / r)              # ~ inter-ramp scale
        gy, gx = np.gradient(zs, r)
        gy = -gy                                       # rows run north -> south
        g = np.hypot(gx, gy)
        self.slope_deg = np.degrees(np.arctan(g))
        fy, fx = np.gradient(z, r)
        self.face_deg = np.degrees(np.arctan(np.hypot(fx, fy)))
        self.aspect = np.arctan2(-gx, -gy) % (2 * np.pi)
        th = np.radians(self.slope_deg)
        e, nn = np.sin(self.aspect), np.cos(self.aspect)
        self.down = np.stack([e * np.cos(th), nn * np.cos(th), -np.sin(th)], -1)
        nz = 1 / np.sqrt(1 + g ** 2)
        self.normal = np.stack([-gx * nz, -gy * nz, nz], -1)
        self.depth = fill_depressions(gaussian_filter(z, 1.0)) - z
        self.pit = self.depth > 8.0
        self.curvature = gaussian_filter(np.gradient(np.gradient(zs, r, axis=0), r, axis=0)
                                         + np.gradient(np.gradient(zs, r, axis=1), r, axis=1), 1)


# ---------------------------------------------------------------- hydrology
def groundwater(wx: pd.DataFrame, ddf: float = 3.5, tau: float = 75.0, eff: float = 0.35) -> pd.DataFrame:
    """Degree-day snowpack + linear-reservoir groundwater. Returns daily recharge and head index 0..~1."""
    swe, h = 0.0, 0.0
    rows = []
    for p, t in zip(wx.precip_mm.values, wx.t_mean.values):
        if t <= 0.5:
            swe += p; rain = 0.0
        else:
            rain = p
        melt = min(swe, max(0.0, ddf * (t - 0.0)))
        swe -= melt
        rec = eff * (rain + melt)
        h += rec - h / tau
        rows.append((swe, melt, rec, h))
    out = wx.copy()
    out[["swe_mm", "melt_mm", "recharge_mm", "head_mm"]] = np.array(rows)
    out["head_idx"] = out.head_mm / max(1.0, out.head_mm.quantile(0.98))
    return out


# ---------------------------------------------------------------- strength + FoS
@dataclass
class Params:
    seed: int = 7
    c_cov: float = 0.25           # spatial variability of the design FoS (x0.3, log-normal)
    phi_mean: float = 36.0        # deg
    weak_centre: tuple = (0.60, 0.33)   # (col, row) as fraction of the grid
    weak_radius: tuple = (0.07, 0.045)  # (col, row) half-axes as fraction
    weak_factor: float = 0.87     # strength multiplier at the centre of the weak zone
    ru0: float = 0.12             # background pore-pressure ratio
    ru_gain: float = 0.30         # added r_u at a full head index
    v_ref: float = 2.0            # mm/day at FoS = 1
    k_rate: float = 25.0          # rate sensitivity
    soften: float = 0.60          # fraction of c' lost at the critical strain
    d_crit: float = 400.0          # mm of displacement for full softening
    target_fos: float = 1.55      # dry design factor of safety of the walls


def strength(t: Terrain, p: Params):
    """Cohesion back-calculated from a design factor of safety, as a slope designer would set it.

    Each cell gets a dry design FoS of `target_fos` with log-normal spatial variability
    (correlation length ~130 m); the weak structural zone scales that FoS down. Friction angle
    varies by +-2 deg. Cohesion is then solved from the infinite-slope equation.
    """
    rng = np.random.default_rng(p.seed)
    n = t.z.shape[0]
    f = gaussian_filter(rng.standard_normal(t.z.shape), 6)
    f /= f.std() + 1e-9
    g = gaussian_filter(rng.standard_normal(t.z.shape), 8)
    phi = np.clip(p.phi_mean + 2.0 * g / (g.std() + 1e-9), 30, 44)
    jj, ii = np.meshgrid(np.arange(n) / n, np.arange(n) / n)
    d2 = ((jj - p.weak_centre[0]) / p.weak_radius[0]) ** 2 + ((ii - p.weak_centre[1]) / p.weak_radius[1]) ** 2
    weak = 1 - (1 - p.weak_factor) * np.exp(-d2)
    fos_design = p.target_fos * np.exp(p.c_cov * 0.3 * f) * weak
    th = np.radians(np.clip(t.slope_deg, 3, 75))
    gh = GAMMA * H_FAIL
    c = fos_design * gh * np.sin(th) * np.cos(th) - gh * np.cos(th) ** 2 * (1 - p.ru0) * np.tan(np.radians(phi))
    return np.maximum(c, 25.0), phi, weak


def fos(c, phi_deg, slope_deg, ru):
    th = np.radians(np.clip(slope_deg, 3, 75))
    gh = GAMMA * H_FAIL
    return (c + gh * np.cos(th) ** 2 * (1 - ru) * np.tan(np.radians(phi_deg))) / (gh * np.sin(th) * np.cos(th))


# ---------------------------------------------------------------- simulation
@dataclass
class Run:
    disp: np.ndarray        # (days, n, n) cumulative displacement magnitude, mm
    vel: np.ndarray         # (days, n, n) mm/day
    fos: np.ndarray         # (days, n, n)
    failed_day: np.ndarray  # (n, n) first day v > V_FAIL, -1 if never
    ru: np.ndarray          # (days,) pit-average r_u
    weak: np.ndarray


def simulate(t: Terrain, hyd: pd.DataFrame, p: Params, store_every: int = 1) -> Run:
    c0, phi, weak = strength(t, p)
    days = len(hyd)
    depth_n = np.clip(t.depth / max(1.0, np.percentile(t.depth[t.pit], 95)), 0, 1)
    ru_field = (0.35 + 0.65 * depth_n) * t.pit
    disp = np.zeros_like(t.z, dtype=np.float64)
    failed = np.full(t.z.shape, -1, int)
    unload = np.ones_like(t.z)
    D, V, F, R = [], [], [], []
    for d in range(days):
        ru = p.ru0 + p.ru_gain * hyd.head_idx.values[d] * ru_field
        c = c0 * (1 - p.soften * np.clip(disp / p.d_crit, 0, 1))
        fs = gaussian_filter(fos(c, phi, t.slope_deg, ru), 2.5) * unload   # mass-averaged
        v = p.v_ref * np.exp(np.clip(-p.k_rate * (fs - 1.0), -40, 8)) * (t.slope_deg > 8)
        v = np.where(failed >= 0, 0.0, v)                     # failed ground has moved off the wall
        if (v > V_FAIL).any():
            # the slide leaves as one body: every connected cell moving > 5 mm/day goes with it
            lab, _ = label(v > 5.0)
            ids = np.unique(lab[v > V_FAIL]); ids = ids[ids > 0]
            mass = np.isin(lab, ids) & (failed < 0)
            failed[mass] = d
            disp[mass] += 3000.0                               # run-out, for the record
            ring = binary_dilation(failed >= 0, iterations=4) & (failed < 0)
            unload[ring] = np.maximum(unload[ring], 1.25)      # backscarp unloaded by the slide
            v[mass] = 0.0
        disp += np.minimum(v, 1000.0)
        if d % store_every == 0:
            D.append(disp.astype(np.float32)); V.append(v.astype(np.float32)); F.append(fs.astype(np.float32))
        R.append(float(np.mean(ru[t.pit])))
    return Run(np.stack(D), np.stack(V), np.stack(F), failed, np.array(R), weak)
