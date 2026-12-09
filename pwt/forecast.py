"""Time-of-failure forecasting from slope-stability-radar (SSR) displacement.

Voight (1988): dv/dt = A v^alpha. For alpha = 2 the inverse velocity 1/v falls linearly to
zero at the failure time (Fukuzono 1985). We estimate alpha from the data, fit 1/v over a
moving window, and bootstrap the fit for an uncertainty band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def velocity(disp: np.ndarray, win: int = 3, dt: float = 1.0) -> np.ndarray:
    """Least-squares slope over a trailing window (robust to single-reading noise)."""
    v = np.full(len(disp), np.nan)
    x = np.arange(win) * dt
    xc = x - x.mean()
    for i in range(win - 1, len(disp)):
        y = disp[i - win + 1:i + 1]
        if np.isfinite(y).all():
            v[i] = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    return v


def voight_alpha(t: np.ndarray, v: np.ndarray) -> float:
    """alpha from the slope of log(acceleration) against log(velocity)."""
    a = np.gradient(v, t)
    m = (v > 0) & (a > 0) & np.isfinite(a)
    if m.sum() < 5:
        return np.nan
    return float(np.polyfit(np.log(v[m]), np.log(a[m]), 1)[0])


@dataclass
class Forecast:
    t_now: float
    tf: float | None          # median predicted failure time
    lo: float | None          # 5th percentile
    hi: float | None          # 95th percentile
    r2: float
    alpha: float
    n: int
    window: tuple[float, float] | None
    fit: tuple[float, float] | None   # slope, intercept of 1/v = m t + b


def inverse_velocity(t: np.ndarray, v: np.ndarray, t_now: float, window: float = 21.0,
                     min_v: float = 1.0, n_boot: int = 400, seed: int = 0) -> Forecast:
    m = (t <= t_now) & (t > t_now - window) & (v > min_v) & np.isfinite(v)
    tt, iv = t[m], 1.0 / v[m]
    if len(tt) < 6:
        return Forecast(t_now, None, None, None, 0.0, np.nan, len(tt), None, None)
    slope, icpt = np.polyfit(tt, iv, 1)
    pred = slope * tt + icpt
    ss = ((iv - iv.mean()) ** 2).sum()
    r2 = 1 - ((iv - pred) ** 2).sum() / ss if ss > 0 else 0.0
    alpha = voight_alpha(t[(t <= t_now) & (t > t_now - window)], v[(t <= t_now) & (t > t_now - window)])
    if slope >= 0 or r2 < 0.5:
        return Forecast(t_now, None, None, None, float(r2), alpha, len(tt), (tt[0], tt[-1]), (slope, icpt))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(tt), len(tt))
        if np.ptp(tt[i]) == 0:
            continue
        s, b = np.polyfit(tt[i], iv[i], 1)
        if s < 0:
            boots.append(-b / s)
    boots = np.array(boots)
    boots = boots[np.isfinite(boots) & (boots > t_now - 1)]
    tf = -icpt / slope
    lo, hi = (np.percentile(boots, [5, 95]) if len(boots) > 20 else (tf, tf))
    return Forecast(t_now, float(tf), float(lo), float(hi), float(r2), alpha, len(tt),
                    (float(tt[0]), float(tt[-1])), (float(slope), float(icpt)))


def ssr_series(disp_mag: np.ndarray, noise_mm: float = 0.3, seed: int = 0) -> np.ndarray:
    """Daily SSR readings of downslope displacement (SSR sees full motion when aimed down the wall)."""
    rng = np.random.default_rng(seed)
    return disp_mag + rng.normal(0, noise_mm, disp_mag.shape)
