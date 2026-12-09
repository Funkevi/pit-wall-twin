"""Sentinel-1 InSAR observation model and the corrections a processing chain applies.

Forward model (what the satellite would record):
  true 3-D displacement -> line-of-sight (LOS) for each track
  + stratified troposphere (delay proportional to elevation, seasonal) + turbulent troposphere
  + noise; pixels lost to radar shadow, layover, low coherence and phase aliasing.
Inverse steps (what an analyst does):
  per-epoch elevation-delay regression, referencing to stable ground, short temporal filter,
  and ascending + descending decomposition into east-west and vertical motion.
"""
from __future__ import annotations

from dataclasses import dataclass

import warnings

import numpy as np
from scipy.ndimage import gaussian_filter

WAVELENGTH = 55.46        # mm, Sentinel-1 C-band
ALIAS = WAVELENGTH / 4    # max unambiguous LOS change between two acquisitions, mm


@dataclass(frozen=True)
class Track:
    name: str
    heading_deg: float    # satellite flight direction, clockwise from north
    incidence_deg: float

    @property
    def los(self) -> np.ndarray:
        """Unit vector from ground to satellite (E, N, U). Sentinel-1 looks right."""
        look_az = np.radians(self.heading_deg + 90.0)
        inc = np.radians(self.incidence_deg)
        return np.array([-np.sin(inc) * np.sin(look_az), -np.sin(inc) * np.cos(look_az), np.cos(inc)])


ASC = Track("ascending", -12.5, 39.0)    # Utah, relative orbit ~20
DSC = Track("descending", 192.5, 36.0)   # relative orbit ~100


def visibility(normal: np.ndarray, track: Track):
    """Local incidence, shadow and layover masks from terrain normals (E, N, U)."""
    los = track.los
    cos_li = normal @ los
    local_inc = np.degrees(np.arccos(np.clip(cos_li, -1, 1)))
    shadow = local_inc > 85.0
    # slope facing the sensor steeper than the incidence angle -> layover
    horiz = -los[:2] / np.linalg.norm(los[:2])            # ground range direction, away from sensor
    tilt_toward = -(normal[..., :2] @ horiz) / np.maximum(normal[..., 2], 1e-3)
    layover = np.degrees(np.arctan(np.maximum(tilt_toward, 0))) > track.incidence_deg
    return local_inc, shadow, layover


def coherence(local_inc: np.ndarray, face_deg: np.ndarray, depth: np.ndarray, rng) -> np.ndarray:
    """Long-term coherence: foreshortening, steep bench faces and active haulage on the pit floor reduce it."""
    g = 0.88 * np.exp(-((local_inc - 35.0) / 45.0) ** 2)
    g *= np.clip(1.15 - face_deg / 75.0, 0.3, 1.0)
    floor = depth > np.percentile(depth[depth > 8], 92) if (depth > 8).any() else depth > 1e9
    g = np.where(floor, g * 0.35, g)                     # shovels and trucks resurface the floor
    g *= np.clip(1 + 0.12 * gaussian_filter(rng.standard_normal(g.shape), 2) * 3, 0.5, 1.2)
    return np.clip(g, 0, 1)


def turbulent_screen(n: int, rng, std_mm: float, res: float, beta: float = 8 / 3) -> np.ndarray:
    """Fractal atmospheric phase screen with a power-law spectrum P(k) ~ k^-beta."""
    k = np.fft.fftfreq(n, d=res)
    kk = np.hypot(*np.meshgrid(k, k))
    kk[0, 0] = np.inf
    amp = kk ** (-beta / 2)
    f = np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))).real
    return (f - f.mean()) / (f.std() + 1e-12) * std_mm


def epochs(n_days: int, revisit: int) -> np.ndarray:
    return np.arange(0, n_days, revisit)


@dataclass
class Stack:
    track: Track
    days: np.ndarray        # day index of each acquisition
    raw: np.ndarray         # (k, n, n) LOS displacement as observed, mm (NaN = lost)
    corrected: np.ndarray   # (k, n, n) after atmosphere correction and filtering
    truth: np.ndarray       # (k, n, n) true LOS displacement
    coh: np.ndarray         # (n, n)
    valid: np.ndarray       # (n, n) geometry and coherence mask
    lost_day: np.ndarray    # (n, n) acquisition index where aliasing broke the series, -1 never


def observe(disp_mag: np.ndarray, terrain, track: Track, revisit: int, seed: int = 0,
            failed_day: np.ndarray | None = None) -> Stack:
    """disp_mag: (days, n, n) cumulative downslope displacement, mm."""
    rng = np.random.default_rng(seed)
    n = disp_mag.shape[1]
    days = epochs(disp_mag.shape[0], revisit)
    proj = terrain.down @ track.los                              # LOS share of downslope motion
    truth = disp_mag[days] * proj
    li, shadow, layover = visibility(terrain.normal, track)
    coh = coherence(li, terrain.face_deg, terrain.depth, rng)
    valid = ~shadow & ~layover & (coh > 0.35)

    z = terrain.z
    zc = z - np.median(z)
    raw = np.empty_like(truth)
    for k, d in enumerate(days):
        season = np.cos(2 * np.pi * (d - 200) / 365.25)
        k_strat = (6.0 + 4.0 * season + rng.normal(0, 2.0)) / 1000.0          # mm per m of relief
        aps = k_strat * zc + turbulent_screen(n, rng, 3.0, terrain.res)
        noise = rng.normal(0, 1.5, (n, n)) / np.maximum(coh, 0.2)
        raw[k] = truth[k] + aps + noise
    raw -= raw[0]

    # phase aliasing: a jump of more than lambda/4 between acquisitions cannot be unwrapped
    step = np.abs(np.diff(truth, axis=0, prepend=truth[:1]))
    broke = step > ALIAS
    lost = np.where(broke.any(0), broke.argmax(0), -1)
    if failed_day is not None:
        fk = np.where(failed_day >= 0, np.searchsorted(days, failed_day), -1)
        lost = np.where((fk >= 0) & ((lost < 0) | (fk < lost)), fk, lost)
    idx = np.arange(len(days))[:, None, None]
    raw = np.where(valid[None] & ((lost[None] < 0) | (idx < lost[None])), raw, np.nan)

    return Stack(track, days, raw, correct(raw, z, terrain.pit), truth, coh, valid, lost)


def correct(raw: np.ndarray, z: np.ndarray, pit: np.ndarray) -> np.ndarray:
    """Remove elevation-correlated delay per epoch, reference to stable ground, then filter in time."""
    out = np.empty_like(raw)
    zc = z - np.median(z)
    for k in range(raw.shape[0]):
        a = raw[k]
        m = np.isfinite(a)
        if m.sum() < 50:
            out[k] = a; continue
        A = np.c_[zc[m], np.ones(m.sum())]
        coef, *_ = np.linalg.lstsq(A, a[m], rcond=None)
        r = a - (coef[0] * zc + coef[1])
        ref = np.isfinite(r) & ~pit
        out[k] = r - (np.nanmedian(r[ref]) if ref.any() else 0.0)
    # 3-acquisition centred moving average suppresses the remaining turbulent delay
    f = out.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f[1:-1] = np.nanmean(np.stack([out[:-2], out[1:-1], out[2:]]), 0)
    f[~np.isfinite(out)] = np.nan
    return f


def decompose(asc: Stack, dsc: Stack) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares east-west and vertical motion from two LOS geometries (north is unresolvable)."""
    G = np.array([[asc.track.los[0], asc.track.los[2]], [dsc.track.los[0], dsc.track.los[2]]])
    Ginv = np.linalg.inv(G)
    east = Ginv[0, 0] * asc.corrected + Ginv[0, 1] * dsc.corrected
    up = Ginv[1, 0] * asc.corrected + Ginv[1, 1] * dsc.corrected
    return east, up
