import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.ecm import simulate_ecm
from src.load import load_test

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def rmse(x):
    return np.sqrt(np.mean(x ** 2))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["UDDS", "US06"]:
        df = load_test(name)
        t, i, v = df["t"].to_numpy(), df["i"].to_numpy(), df["v"].to_numpy()
        soc, v_model = simulate_ecm(t, i)
        error = (v_model - v) * 1000

        # fitted parameters only cover SoC above 0.11
        fitted = soc > 0.11
        print(f"{name}: RMSE {rmse(error):.1f} mV, mean error {error.mean():+.1f} mV, "
              f"max |error| {np.abs(error).max():.0f} mV, end SoC {soc[-1]:.2f}")
        print(f"      SoC > 0.11 only: RMSE {rmse(error[fitted]):.1f} mV, "
              f"max |error| {np.abs(error[fitted]).max():.0f} mV")

        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        ax1.plot(t / 60, v, lw=0.8, label="measured")
        ax1.plot(t / 60, v_model, lw=0.8, label="2-RC model")
        ax1.set(ylabel="Voltage [V]", title=f"{name} at 25 °C")
        ax1.legend()
        ax2.plot(t / 60, error, lw=0.8, label="model - measured")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.set(xlabel="Time [min]", ylabel="Error [mV]")
        ax2.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"validation_{name.lower()}.png", dpi=150)
    plt.show()
