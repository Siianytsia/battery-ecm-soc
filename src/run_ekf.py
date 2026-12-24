import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ekf import run_ekf
from src.load import discharged_ah, load_test
from src.ocv import build_ocv

ROOT = Path(__file__).resolve().parents[1]
CAPACITY = build_ocv()[4]

# name, true SoC when the filter starts, error of the first guess, current sensor bias [A]
TESTS = [
    ("correct start", 1.00, 0.0, 0.0),
    ("+50 mA sensor bias", 1.00, 0.0, 0.05),
    ("-50 mA sensor bias", 1.00, 0.0, -0.05),
    ("+200 mA sensor bias", 1.00, 0.0, 0.2),
    ("start 50 % too low", 0.88, -0.5, 0.0),
    ("start 30 % too low", 0.60, -0.3, 0.0),
]


def run_test(cycle, soc_true_start, guess_error, bias):
    df = load_test(cycle)
    t, i, v = df["t"].to_numpy(), df["i"].to_numpy(), df["v"].to_numpy()
    # reference: charge counting with the lab current from a full cell
    soc_ref = 1 - discharged_ah(t, i) / CAPACITY

    k0 = np.argmax(soc_ref <= soc_true_start)
    t, i, v, soc_ref = t[k0:] - t[k0], i[k0:] + bias, v[k0:], soc_ref[k0:]
    guess = soc_ref[0] + guess_error
    soc_ekf, _ = run_ekf(t, i, v, guess, soc_start_std=0.3 if guess_error else 0.05)
    soc_count = guess - discharged_ah(t, i) / CAPACITY
    return t / 60, soc_ref, soc_ekf, soc_count


def settle_time(minutes, error, limit=0.05):
    """Time after which the error stays below the limit."""
    outside = np.flatnonzero(np.abs(error) > limit)
    if len(outside) == 0:
        return 0.0
    return minutes[outside[-1] + 1] if outside[-1] + 1 < len(error) else np.nan


if __name__ == "__main__":
    cycles = sys.argv[1:] or ["UDDS", "US06"]
    rows = []
    for cycle in cycles:
        for name, soc0, guess_error, bias in TESTS:
            m, ref, ekf, count = run_test(cycle, soc0, guess_error, bias)
            err, err_count = ekf - ref, count - ref
            rows.append([cycle, name, 100 * np.sqrt(np.mean(err ** 2)), 100 * err[-1],
                         100 * np.sqrt(np.mean(err_count ** 2)), 100 * err_count[-1],
                         settle_time(m, err)])

            if name == "start 50 % too low" or bias == 0.2:
                fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
                ax1.plot(m, ref, "k", label="reference")
                ax1.plot(m, ekf, label="EKF")
                ax1.plot(m, count, "--", label="charge counting")
                ax1.set(ylabel="SoC [-]", title=f"{cycle}, {name}")
                ax1.legend()
                ax2.plot(m, 100 * err, label="EKF")
                ax2.plot(m, 100 * err_count, "--", label="charge counting")
                ax2.axhline(0, color="k", lw=0.5)
                ax2.set(xlabel="Time since filter start [min]", ylabel="SoC error [%]")
                ax2.legend()
                fig.tight_layout()
                tag = "bias" if bias else "wrong_start"
                fig.savefig(ROOT / "figures" / f"ekf_{cycle.lower()}_{tag}.png", dpi=150)

    cols = ["cycle", "test", "ekf_rmse", "ekf_end", "count_rmse", "count_end", "ekf_settle_min"]
    res = pd.DataFrame(rows, columns=cols)
    res.round(3).to_csv(ROOT / f"ekf_results_{'_'.join(cycles).lower()}.csv", index=False)
    print("SoC errors in %, settle time = minutes until the EKF error stays below 5 %")
    print(res.round(2).to_string(index=False))
    plt.show()
