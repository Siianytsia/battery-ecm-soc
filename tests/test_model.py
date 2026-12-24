import numpy as np
import pytest

from src.ecm import PARAM_FILE, simulate_ecm
from src.ekf import run_ekf
from src.fit_hppc import rc_voltage
from src.load import DATA_DIR, discharged_ah
from src.ocv import build_ocv

has_data = PARAM_FILE.exists() and any(DATA_DIR.rglob("*C20DisCh_25degC*.mat"))
needs_data = pytest.mark.skipif(not has_data, reason="dataset not downloaded")


def test_one_amp_for_one_hour_is_one_ah():
    t = np.arange(0, 3601, 10.0)
    assert discharged_ah(t, np.ones(len(t)))[-1] == pytest.approx(1.0)


def test_rc_pair_reaches_63_percent_after_one_tau():
    t = np.arange(0, 200.1, 0.1)
    v = rc_voltage(t, np.full(len(t), 2.0), r=0.01, tau=20.0, v_start=0.0)
    assert v[200] == pytest.approx(0.02 * (1 - np.exp(-1)), rel=1e-6)
    assert v[-1] == pytest.approx(0.02, rel=1e-3)


@needs_data
def test_no_current_gives_ocv():
    soc_grid, ocv_grid, *_ = build_ocv()
    t = np.arange(0, 100, 1.0)
    soc, v = simulate_ecm(t, np.zeros(len(t)), soc_start=0.5)
    assert np.allclose(soc, 0.5)
    assert np.allclose(v, np.interp(0.5, soc_grid, ocv_grid))


@needs_data
def test_discharge_lowers_soc_and_voltage():
    t = np.arange(0, 600, 1.0)
    soc, v = simulate_ecm(t, np.full(len(t), 3.0), soc_start=0.8)
    assert soc[-1] < soc[0]
    assert v[-1] < v[0]


@needs_data
def test_ekf_recovers_from_wrong_start_on_model_data():
    t = np.arange(0, 1800, 1.0)
    i = 3.0 + 3.0 * np.sin(t / 30)
    soc, v = simulate_ecm(t, i, soc_start=0.8)
    est, _ = run_ekf(t, i, v, soc_start=0.5)
    assert abs(est[-1] - soc[-1]) < 0.02
