import numpy as np

from src.ecm import load_params
from src.ocv import build_ocv


def run_ekf(t, i, v_meas, soc_start, soc_start_std=0.3,
            sigma_v=0.2, sigma_soc=1e-4, sigma_rc=1e-3):
    """Estimate SoC from current and voltage. State x = [SoC, v1, v2]."""
    soc_grid, ocv_grid, _, _, capacity, _ = build_ocv()
    slope_grid = np.gradient(ocv_grid, soc_grid)
    par = load_params()
    par_soc = par["soc"].to_numpy()
    table = par[["r0", "r1", "tau1", "r2", "tau2"]].to_numpy().T

    x = np.array([soc_start, 0.0, 0.0])
    P = np.diag([soc_start_std ** 2, 0.05 ** 2, 0.05 ** 2])
    Q = np.diag([sigma_soc ** 2, sigma_rc ** 2, sigma_rc ** 2])
    # much larger than sensor noise: the model error lasts for many samples
    R = sigma_v ** 2

    soc = np.empty(len(t))
    soc_std = np.empty(len(t))
    for k in range(len(t)):
        dt = t[k] - t[k - 1] if k > 0 else 0.0
        r0, r1, tau1, r2, tau2 = [np.interp(x[0], par_soc, row) for row in table]

        # predict: count charge, update the RC voltages
        a1, a2 = np.exp(-dt / tau1), np.exp(-dt / tau2)
        A = np.diag([1.0, a1, a2])
        B = np.array([-dt / (3600 * capacity), r1 * (1 - a1), r2 * (1 - a2)])
        x = A @ x + B * i[k]
        P = A @ P @ A.T + Q * dt

        # correct: compare predicted and measured voltage
        v_pred = np.interp(x[0], soc_grid, ocv_grid) - r0 * i[k] - x[1] - x[2]
        C = np.array([np.interp(x[0], soc_grid, slope_grid), -1.0, -1.0])
        K = P @ C / (C @ P @ C + R)
        x = x + K * (v_meas[k] - v_pred)
        P = P - np.outer(K, C @ P)

        soc[k] = x[0]
        soc_std[k] = np.sqrt(P[0, 0])
    return soc, soc_std
