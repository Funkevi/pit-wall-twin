import numpy as np
import pandas as pd
import pytest

from pwt import forecast as FC
from pwt import geomech as G
from pwt import insar as I


# ------------------------------------------------------------- forecasting
def voight_series(tf=100.0, A=0.02, days=95):
    t = np.arange(days, dtype=float)
    v = 1.0 / (A * (tf - t))           # alpha = 2  ->  1/v linear in t
    return t, v


def test_inverse_velocity_recovers_failure_time():
    t, v = voight_series()
    f = FC.inverse_velocity(t, v, t_now=90)
    assert f.tf == pytest.approx(100.0, abs=0.5)
    assert f.r2 > 0.99


def test_inverse_velocity_bootstrap_band_contains_truth_with_noise():
    t, v = voight_series()
    v = v * np.exp(np.random.default_rng(1).normal(0, 0.08, len(v)))
    f = FC.inverse_velocity(t, v, t_now=90)
    assert f.lo <= 100.0 <= f.hi


def test_no_forecast_for_decelerating_slope():
    t = np.arange(60.0)
    v = 5.0 * np.exp(-t / 20)
    assert FC.inverse_velocity(t, v, t_now=40).tf is None


def test_voight_alpha_close_to_two():
    t, v = voight_series()
    assert FC.voight_alpha(t[60:90], v[60:90]) == pytest.approx(2.0, abs=0.1)


def test_velocity_of_linear_ramp():
    assert np.nanmax(np.abs(FC.velocity(np.arange(20) * 2.5, 3)[2:] - 2.5)) < 1e-9


# ------------------------------------------------------------- InSAR geometry
@pytest.mark.parametrize("track", [I.ASC, I.DSC])
def test_los_is_unit_and_points_up(track):
    assert np.linalg.norm(track.los) == pytest.approx(1.0)
    assert track.los[2] == pytest.approx(np.cos(np.radians(track.incidence_deg)))


def test_ascending_looks_east_descending_looks_west():
    # ground->satellite vector: ascending satellite sits to the west, descending to the east
    assert I.ASC.los[0] < 0 < I.DSC.los[0]


def test_flat_ground_is_neither_shadow_nor_layover():
    n = np.zeros((4, 4, 3)); n[..., 2] = 1
    li, shadow, layover = I.visibility(n, I.ASC)
    assert not shadow.any() and not layover.any()
    assert li.mean() == pytest.approx(I.ASC.incidence_deg, abs=1e-6)


def test_decomposition_inverts_projection():
    east, up = 12.0, -30.0
    shape = (1, 2, 2)
    def stack(tr):
        val = tr.los[0] * east + tr.los[2] * up
        s = I.Stack(tr, np.array([0]), None, np.full(shape, val), None, None, None, None)
        return s
    e, u = I.decompose(stack(I.ASC), stack(I.DSC))
    assert np.allclose(e, east) and np.allclose(u, up)


def test_atmosphere_correction_removes_elevation_delay():
    rng = np.random.default_rng(0)
    z = rng.uniform(1300, 2700, (40, 40))
    raw = np.stack([np.zeros_like(z), 0.008 * (z - z.mean()) + 2.0])
    out = I.correct(raw, z, np.zeros_like(z, bool))
    assert np.nanstd(out[1]) < 0.2


# ------------------------------------------------------------- mechanics
def test_fos_falls_with_pore_pressure_and_slope():
    assert G.fos(100, 36, 40, 0.3) < G.fos(100, 36, 40, 0.1)
    assert G.fos(100, 36, 50, 0.1) < G.fos(100, 36, 40, 0.1)


def test_fill_depressions_fills_a_bowl():
    x, y = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 21))
    z = x ** 2 + y ** 2
    f = G.fill_depressions(z)
    assert f.min() == pytest.approx(z[0].min()) and (f >= z - 1e-12).all()


def test_groundwater_rises_after_melt():
    d = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=120),
                      "precip_mm": [10.0] * 60 + [0.0] * 60,
                      "t_mean": [-5.0] * 60 + [8.0] * 60})
    h = G.groundwater(d)
    assert h.swe_mm.iloc[59] == pytest.approx(600.0)
    assert h.head_mm.iloc[100] > h.head_mm.iloc[59]
