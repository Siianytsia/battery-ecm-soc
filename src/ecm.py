from pathlib import Path

import numpy as np
import pandas as pd

from src.load import discharged_ah
from src.ocv import build_ocv

PARAM_FILE = Path(__file__).resolve().parents[1] / "params_25degC.csv"


def load_params():
    """R0 per SoC level; one median RC set, because single levels are noisy."""
    par = pd.read_csv(PARAM_FILE)
    for col in ["r1", "tau1", "r2", "tau2"]:
        par[col] = par[col].median()
    return par


def simulate_ecm(t, i, soc_start=1.0):
    """2-RC model: current in, SoC and terminal voltage out."""
    soc_grid, ocv_grid, _, _, capacity, _ = build_ocv()
    par = load_params()

    soc = soc_start - discharged_ah(t, i) / capacity
    ocv = np.interp(soc, soc_grid, ocv_grid)
    # parameters at the current SoC (held constant outside the fitted range)
    r0, r1, tau1, r2, tau2 = [np.interp(soc, par["soc"], par[c])
                              for c in ["r0", "r1", "tau1", "r2", "tau2"]]

    dt = np.diff(t, prepend=t[0])
    a1, a2 = np.exp(-dt / tau1), np.exp(-dt / tau2)
    v1, v2 = np.zeros(len(t)), np.zeros(len(t))
    for k in range(1, len(t)):
        v1[k] = a1[k] * v1[k - 1] + r1[k] * (1 - a1[k]) * i[k]
        v2[k] = a2[k] * v2[k - 1] + r2[k] * (1 - a2[k]) * i[k]
    return soc, ocv - r0 * i - v1 - v2
