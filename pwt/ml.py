"""Machine learning on InSAR observables.

1. Monte Carlo: many realisations of the physics on the real terrain and weather, each with a
   different weak zone (position, size, strength) and random strength field.
2. Features per pixel and acquisition come only from what an operator would have: corrected LOS
   velocities and accelerations on both tracks, loss of coherence, terrain, and recent recharge.
3. Gradient-boosted classifier for "fails within 60 days", validated with GroupKFold by realisation
   (no leakage between neighbouring pixels of the same slide), scored by ROC-AUC, PR-AUC, Brier
   and warning lead time.
4. Isolation Forest trained on the first months as an unsupervised anomaly baseline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from . import geomech as G
from . import insar as I

HORIZON = 60   # days
FEATURES = ["v36_asc", "v36_dsc", "v96_asc", "v96_dsc", "acc_asc", "acc_dsc", "lost_asc", "lost_dsc",
            "coh_asc", "coh_dsc", "slope", "face", "depth", "curv", "rech30", "rech90", "head"]


@dataclass
class Realisation:
    params: G.Params
    run: G.Run
    asc: I.Stack
    dsc: I.Stack


def random_params(t: G.Terrain, rng) -> G.Params:
    n = t.z.shape[0]
    cand = np.argwhere(t.pit & (t.slope_deg > 30) & (t.slope_deg < 46) & (t.depth > 120))
    r, c = cand[rng.integers(len(cand))]
    return G.Params(seed=int(rng.integers(1e6)), weak_centre=(c / n, r / n),
                    weak_radius=(rng.uniform(0.04, 0.08), rng.uniform(0.03, 0.06)),
                    weak_factor=float(rng.uniform(0.84, 0.95)))


def realise(t, hyd, p: G.Params, revisit: int, seed: int) -> Realisation:
    run = G.simulate(t, hyd, p)
    a = I.observe(run.disp, t, I.ASC, revisit, seed=seed, failed_day=run.failed_day)
    d = I.observe(run.disp, t, I.DSC, revisit, seed=seed + 1, failed_day=run.failed_day)
    return Realisation(p, run, a, d)


def _rates(s: I.Stack, k: int):
    c = s.corrected
    def rate(a, b, days):
        return (c[a] - c[b]) / days * 365.25 if b >= 0 else np.full(c.shape[1:], np.nan)
    rev = int(s.days[1] - s.days[0])
    v36 = rate(k, k - 3, 3 * rev)
    v96 = rate(k, k - 8, 8 * rev)
    prev = rate(k - 3, k - 6, 3 * rev) if k >= 6 else np.full_like(v36, np.nan)
    lost = ((s.lost_day >= 0) & (s.lost_day <= k)).astype(np.float32)
    return v36, v96, v36 - prev, lost


def epoch_features(r: Realisation, t: G.Terrain, hyd: pd.DataFrame, k: int) -> np.ndarray:
    day = int(r.asc.days[k])
    va = _rates(r.asc, k); vd = _rates(r.dsc, k)
    rec = hyd.recharge_mm.values
    rech30 = rec[max(0, day - 30):day + 1].sum(); rech90 = rec[max(0, day - 90):day + 1].sum()
    ones = np.ones_like(t.z, dtype=np.float32)
    cols = [va[0], vd[0], va[1], vd[1], va[2], vd[2], va[3], vd[3],
            np.where(r.asc.valid, r.asc.coh, np.nan), np.where(r.dsc.valid, r.dsc.coh, np.nan),
            t.slope_deg, t.face_deg, t.depth, t.curvature * 1e3,
            rech30 * ones, rech90 * ones, hyd.head_idx.values[day] * ones]
    return np.stack([np.asarray(c, np.float32) for c in cols], -1)


def labels(r: Realisation, k: int):
    day = int(r.asc.days[k])
    fd = r.run.failed_day
    y = (fd > day) & (fd <= day + HORIZON)
    alive = (fd < 0) | (fd > day)
    return y, alive


def sample(r: Realisation, t, hyd, rng, n_neg: int = 6000, k0: int = 6):
    X, Y = [], []
    cand = t.pit & (t.slope_deg > 15)
    for k in range(k0, len(r.asc.days)):
        y, alive = labels(r, k)
        m = cand & alive
        F = epoch_features(r, t, hyd, k)
        pos = np.argwhere(m & y)
        neg = np.argwhere(m & ~y)
        neg = neg[rng.choice(len(neg), min(len(neg), n_neg // (len(r.asc.days) - k0) + 1), replace=False)]
        for idx, lab in ((pos, 1), (neg, 0)):
            if len(idx):
                X.append(F[idx[:, 0], idx[:, 1]]); Y.append(np.full(len(idx), lab))
    return np.concatenate(X), np.concatenate(Y)


def model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)   # unweighted: probabilities stay calibrated


def cross_validate(Xs, Ys, groups, n_splits=5):
    X, y, g = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(groups)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, g):
        oof[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return {"roc_auc": float(roc_auc_score(y, oof)), "pr_auc": float(average_precision_score(y, oof)),
            "base_rate": float(y.mean()), "brier": float(brier_score_loss(y, oof)),
            "n_samples": int(len(y)), "n_positive": int(y.sum())}


def probability_maps(clf, r: Realisation, t, hyd) -> np.ndarray:
    out = np.zeros((len(r.asc.days),) + t.z.shape, np.float32)
    for k in range(len(r.asc.days)):
        F = epoch_features(r, t, hyd, k).reshape(-1, len(FEATURES))
        p = clf.predict_proba(F)[:, 1].reshape(t.z.shape)
        _, alive = labels(r, k)
        out[k] = np.where(t.pit & alive, p, 0)
    return out


def lead_time(prob: np.ndarray, r: Realisation, thr: float = 0.5):
    """Days of warning: from the first acquisition after which the failing mass stays above `thr`
    at every acquisition until the failure. None if it never fails, 0 if the alarm never holds."""
    fd = r.run.failed_day
    if not (fd >= 0).any():
        return None
    day_f = fd[fd >= 0].min()
    mass = fd == day_f
    before = [k for k, d in enumerate(r.asc.days) if d < day_f]
    on = [float(np.nanmax(prob[k][mass])) >= thr for k in before]
    start = None
    for k, flag in zip(before, on):
        start = (k if start is None else start) if flag else None
    return int(day_f - r.asc.days[start]) if start is not None else 0


def false_alarm_rate(prob: np.ndarray, r: Realisation, t, thr: float = 0.5) -> float:
    """Share of acquisitions with any stable-wall pixel (never failing) above `thr`."""
    stable = t.pit & (r.run.failed_day < 0) & (r.run.weak > 0.97)
    return float(np.mean([(prob[k][stable] >= thr).any() for k in range(prob.shape[0])]))


def anomaly_scores(r: Realisation, t, hyd, baseline_epochs=range(3, 9)) -> np.ndarray:
    cols = [0, 1, 4, 5]   # velocities and accelerations on both tracks
    def F(k):
        f = epoch_features(r, t, hyd, k)[..., cols].reshape(-1, len(cols))
        return np.nan_to_num(f, nan=0.0)
    m = (t.pit & (t.slope_deg > 15)).ravel()
    base = np.concatenate([F(k)[m] for k in baseline_epochs])
    iso = IsolationForest(n_estimators=200, contamination=0.005, random_state=0).fit(base)
    out = np.zeros((len(r.asc.days),) + t.z.shape, np.float32)
    for k in range(len(r.asc.days)):
        s = -iso.score_samples(F(k))           # higher = more anomalous
        out[k] = np.where(m, s, 0).reshape(t.z.shape)
    lo, hi = np.percentile(out[:, t.pit], [50, 99.9])
    return np.clip((out - lo) / (hi - lo), 0, 1) * t.pit
