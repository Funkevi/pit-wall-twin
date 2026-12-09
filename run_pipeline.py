"""End-to-end pipeline: real data -> physics -> InSAR -> ML -> web twin assets.

    python run_pipeline.py              # full run (~10 min after the first data download)
    python run_pipeline.py --quick      # 8 Monte Carlo realisations instead of 32
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from pwt import export as X
from pwt import forecast as FC
from pwt import geomech as G
from pwt import ingest, insar as I, ml
from pwt.config import ANALYSIS, RENDER, REVISIT_DAYS, SITE_NAME, TEXTURE, WORK


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.0f}s] {msg}", flush=True)


def main(n_real: int):
    # ---------------- real data
    wx = ingest.weather()
    z = ingest.lidar_dtm(ANALYSIS)
    z_render = ingest.lidar_dtm(RENDER)
    log("terrain and weather loaded")
    T = G.Terrain(z, ANALYSIS.res)
    hyd = G.groundwater(wx)

    # ---------------- reference realisation (the one the twin shows) + Monte Carlo
    rng = np.random.default_rng(2024)
    ref, kept, Xs, Ys, gs = None, {}, [], [], []
    for i in range(n_real):
        p = G.Params() if i == 0 else ml.random_params(T, rng)
        r = ml.realise(T, hyd, p, REVISIT_DAYS, seed=1000 + i)
        Xi, yi = ml.sample(r, T, hyd, rng)
        Xs.append(Xi); Ys.append(yi); gs.append(np.full(len(yi), i))
        failed = (r.run.failed_day >= 0).any()
        if i == 0:
            ref = r
        elif failed and len(kept) < 6:
            # keep only what the lead-time test needs (~130 MB less per realisation)
            r.run.disp = r.run.vel = r.run.fos = None
            for s in (r.asc, r.dsc):
                s.raw = s.truth = None
            kept[i] = r
        log(f"realisation {i + 1}/{n_real}: weak factor {p.weak_factor:.2f}, "
            f"failed={'yes' if failed else 'no'}, samples {len(yi)}")

    cv = ml.cross_validate(Xs, Ys, gs, n_splits=5)
    log(f"cross-validated (by realisation): {cv}")

    # lead time on held-out realisations: retrain without each failing realisation in turn
    leads, fars = [], []
    for j, rj in kept.items():
        tr = [k for k in range(n_real) if k != j]
        clf = ml.model().fit(np.concatenate([Xs[k] for k in tr]), np.concatenate([Ys[k] for k in tr]))
        pm = ml.probability_maps(clf, rj, T, hyd)
        leads.append(ml.lead_time(pm, rj)); fars.append(ml.false_alarm_rate(pm, rj, T))
    log(f"sustained warning lead (days, p>=0.5) on held-out failures: {leads}; false-alarm share {fars}")

    clf = ml.model().fit(np.concatenate(Xs[1:]), np.concatenate(Ys[1:]))   # reference held out
    prob = ml.probability_maps(clf, ref, T, hyd)
    ref_lead = ml.lead_time(prob, ref)
    anom = ml.anomaly_scores(ref, T, hyd)
    log(f"reference: model lead time {ref_lead} days")

    # permutation-free importance: gain proxy via single-feature drop in AUC on reference sample
    Xr, yr = Xs[0], Ys[0]
    from sklearn.metrics import roc_auc_score
    base = roc_auc_score(yr, clf.predict_proba(Xr)[:, 1])
    imp = {}
    prng = np.random.default_rng(0)
    for c, name in enumerate(ml.FEATURES):
        Xp = Xr.copy(); Xp[:, c] = prng.permutation(Xp[:, c])
        imp[name] = round(float(base - roc_auc_score(yr, clf.predict_proba(Xp)[:, 1])), 4)
    log(f"permutation importance: {imp}")

    # ---------------- SSR forecast at the hotspot (for the record; the page recomputes it live)
    run = ref.run
    fd = run.failed_day
    day_f = int(fd[fd >= 0].min()) if (fd >= 0).any() else None
    mass = fd == day_f if day_f is not None else run.weak < 0.9
    ii, jj = np.argwhere(mass).mean(0).round().astype(int)
    ssr_pt = FC.ssr_series(run.disp[:, ii, jj], seed=3)
    v = FC.velocity(ssr_pt, 3)
    days = np.arange(len(v))
    checkpoints = {}
    for lead in (21, 14, 7, 3):
        if day_f and day_f - lead > 0:
            f = FC.inverse_velocity(days, v, day_f - lead)
            checkpoints[lead] = None if f.tf is None else [round(f.tf, 1), round(f.lo, 1), round(f.hi, 1)]
    log(f"SSR inverse-velocity forecasts (lead: [tf, p5, p95]) vs actual {day_f}: {checkpoints}")

    # ---------------- export
    f2 = 2
    n_web = ANALYSIS.n // f2
    exports = {}
    zmin = float(np.nanmin(z_render))
    exports["terrain"] = X.write("terrain.bin", np.round((z_render - zmin) * 10).astype("<u2"))
    exports["los_asc"] = X.write("los_asc.bin", X.int16_mm(X.block(ref.asc.corrected, f2)))
    exports["los_dsc"] = X.write("los_dsc.bin", X.int16_mm(X.block(ref.dsc.corrected, f2)))
    exports["prob"] = X.write("prob.bin", X.u8(X.block(prob, f2, np.nanmax)))
    exports["anom"] = X.write("anom.bin", X.u8(X.block(anom, f2, np.nanmax)))
    fos_ep = run.fos[ref.asc.days]
    exports["fos"] = X.write("fos.bin", X.u8(X.block(np.where(T.pit, fos_ep, np.nan), f2), 0.8, 2.0))
    exports["coh_asc"] = X.write("coh_asc.bin", X.u8(X.block(np.where(ref.asc.valid, ref.asc.coh, 0), f2)))
    exports["coh_dsc"] = X.write("coh_dsc.bin", X.u8(X.block(np.where(ref.dsc.valid, ref.dsc.coh, 0), f2)))
    fdw = X.block(np.where(fd >= 0, fd, 99999).astype(float), f2, np.nanmin)
    exports["failed"] = X.write("failed.bin", np.where(fdw > 9999, -1, fdw).astype("<i2"))

    # SSR scan box: the failure area plus a margin, daily readings for every web cell inside it
    rows, cols = np.where(X.block(mass.astype(float), f2) > 0)
    r0, r1 = max(0, rows.min() - 6), min(n_web, rows.max() + 7)
    c0, c1 = max(0, cols.min() - 6), min(n_web, cols.max() + 7)
    ssr_box = X.block(run.disp, f2)[:, r0:r1, c0:c1]
    ssr_box = FC.ssr_series(ssr_box, seed=5)
    exports["ssr"] = X.write("ssr.bin", np.clip(np.round(ssr_box * 10), 0, 65535).astype("<u2"))
    X.texture(ingest.sentinel2_rgb(ANALYSIS.resample(1024)), ingest.lidar_dtm(TEXTURE), TEXTURE.res)

    dates = hyd.date.dt.strftime("%Y-%m-%d").tolist()
    X.meta({
        "site": SITE_NAME, "provenance": ingest.provenance(),
        "grid": {"n": n_web, "size_m": ANALYSIS.size_m, "render_n": RENDER.n, "z_min": zmin,
                 "z_max": float(np.nanmax(z_render))},
        "dates": dates, "epochs": ref.asc.days.tolist(), "revisit": REVISIT_DAYS,
        "weather": {k: np.round(hyd[k].values, 2).tolist() for k in
                    ("precip_mm", "melt_mm", "swe_mm", "recharge_mm", "head_idx", "t_mean")},
        "ru": np.round(run.ru, 3).tolist(),
        "tracks": {t.name: {"los": np.round(t.los, 4).tolist(), "heading": t.heading_deg,
                            "incidence": t.incidence_deg} for t in (I.ASC, I.DSC)},
        "failure": None if day_f is None else {
            "day": day_f, "date": dates[day_f], "area_ha": round(float(mass.sum() * ANALYSIS.res ** 2 / 1e4), 1),
            "cell": [int(ii // f2), int(jj // f2)]},
        "ssr_box": [int(r0), int(r1), int(c0), int(c1)],
        "ssr_checkpoints": checkpoints,
        "ml": {**cv, "lead_times": leads, "false_alarm": round(float(np.mean(fars)), 3) if fars else None, "reference_lead": ref_lead, "horizon_days": ml.HORIZON,
               "realisations": n_real, "importance": imp, "features": ml.FEATURES},
        "files": exports,
    })
    (WORK / "summary.json").write_text(json.dumps({"cv": cv, "leads": leads, "ssr": checkpoints,
                                                   "failure_day": day_f}, indent=1))
    log("web assets written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(8 if a.quick else 32)
