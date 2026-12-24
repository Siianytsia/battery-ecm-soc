from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.load import load_test
from src.ocv import build_ocv

ROOT = Path(__file__).resolve().parents[1]
I_STEP = 0.9  # current between SoC levels [A]


def rc_voltage(t, i, r, tau, v_start):
    v = np.empty(len(t))
    v[0] = v_start
    a = np.exp(-np.diff(t) / tau)
    for k in range(len(a)):
        v[k + 1] = a[k] * v[k] + r * (1 - a[k]) * i[k + 1]
    return v


def simulate(p, t, i, dsoc, slope, t_step):
    r0, r1, tau1, r2, tau2, v_rest = p
    # the 0.9 A step before the rest has already charged both RC pairs
    v1 = rc_voltage(t, i, r1, tau1, r1 * I_STEP * (1 - np.exp(-t_step / tau1)))
    v2 = rc_voltage(t, i, r2, tau2, r2 * I_STEP * (1 - np.exp(-t_step / tau2)))
    return v_rest + slope * dsoc - r0 * i - v1 - v2


def find_windows(df):
    """Rows for: long rest -> 1C pulse -> short rest, at each SoC level."""
    state = np.sign(df["i"].where(df["i"].abs() > 0.05, 0)).to_numpy()
    edges = np.flatnonzero(np.diff(state)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(df)]
    t, i = df["t"].to_numpy(), df["i"].to_numpy()

    windows = []
    for n in range(2, len(starts) - 1):
        is_1c = abs(np.median(i[starts[n]:ends[n]]) - 3.0) < 0.1
        rest = t[ends[n - 1] - 1] - t[starts[n - 1]]
        if is_1c and state[starts[n]] == 1 and rest > 3000:
            t_step = t[starts[n - 1]] - t[starts[n - 2] - 1]
            windows.append((starts[n - 1], starts[n], ends[n + 1], t_step))
    return windows


def fit_all():
    soc_grid, ocv, _, _, capacity, _ = build_ocv()
    slope_grid = np.gradient(ocv, soc_grid)
    df = load_test("HPPC")
    # use the tester's Ah counter: the log misses the start of each 0.9 A step
    soc = 1 + df["ah_raw"].to_numpy() / capacity

    rows, fits = [], []
    guess = [0.007, 0.005, 5, 0.02, 300]
    low = [1e-4, 1e-4, 0.5, 1e-4, 30, 2.0]
    high = [0.1, 0.1, 30, 0.3, 3000, 4.5]
    for start, pulse, end, t_step in find_windows(df):
        w = df.iloc[start:end]
        t = w["t"].to_numpy() - w["t"].iloc[0]
        i, v = w["i"].to_numpy(), w["v"].to_numpy()
        z = soc[pulse]
        args = (t, i, soc[start:end] - z, np.interp(z, soc_grid, slope_grid), t_step)

        res = least_squares(lambda p: 1000 * (simulate(p, *args) - v),
                            guess + [df["v"].iloc[pulse - 1]], bounds=(low, high),
                            x_scale=[0.005, 0.005, 5, 0.02, 300, 0.01])
        r0, r1, tau1, r2, tau2, _ = res.x
        rmse = np.sqrt(np.mean(res.fun ** 2))
        rows.append([z, r0, r1, tau1 / r1, r2, tau2 / r2, tau1, tau2, rmse])
        fits.append((z, t - (df["t"].iloc[pulse] - w["t"].iloc[0]), v, simulate(res.x, *args)))

    cols = ["soc", "r0", "r1", "c1", "r2", "c2", "tau1", "tau2", "rmse_mv"]
    return pd.DataFrame(rows, columns=cols).sort_values("soc"), fits


if __name__ == "__main__":
    params, fits = fit_all()
    params.to_csv(ROOT / "params_25degC.csv", index=False)

    show = params.copy()
    show[["r0", "r1", "r2"]] *= 1000  # mOhm for reading
    print(show[["soc", "r0", "r1", "tau1", "r2", "tau2", "rmse_mv"]].round(2).to_string(index=False))

    z, t, v, v_fit = min(fits, key=lambda f: abs(f[0] - 0.5))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax in (ax1, ax2):
        ax.plot(t, v, ".", ms=3, label="measured")
        ax.plot(t, v_fit, label="2-RC fit")
        ax.set(xlabel="Time since pulse start [s]")
        ax.legend()
    ax1.set(ylabel="Voltage [V]", title=f"Rest before the pulse, SoC = {z:.2f}")
    ax2.set(xlim=(-3, 30), title="Zoom on the 1C pulse")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "hppc_fit.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ["r0", "r1", "r2"]:
        line, = axes[0].plot(params["soc"], params[name] * 1000, "o-", label=name.upper())
        if name != "r0":
            axes[0].axhline(params[name].median() * 1000, color=line.get_color(), ls="--", lw=1)
    for name in ["tau1", "tau2"]:
        line, = axes[1].semilogy(params["soc"], params[name], "o-", label=name)
        axes[1].axhline(params[name].median(), color=line.get_color(), ls="--", lw=1)
    axes[1].plot([], [], "k--", lw=1, label="median, used in the model")
    axes[0].set(xlabel="SoC [-]", ylabel="Resistance [mOhm]", title="Resistances at 25 °C")
    axes[1].set(xlabel="SoC [-]", ylabel="Time constant [s]", title="Time constants at 25 °C")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "params_vs_soc.png", dpi=150)
    plt.show()
