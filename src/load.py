"""Load 25 degC test files of the Samsung 30T dataset into tidy DataFrames."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.io import loadmat

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_test(name, temp="25degC"):
    """Return one test as a DataFrame, e.g. load_test("C20DisCh").

    Columns: t [s], v [V], i [A, discharge positive], ah_raw [Ah], temp [degC].
    The raw files use discharge NEGATIVE, so the current is flipped here, once.
    """
    matches = sorted(DATA_DIR.rglob(f"*_{name}_{temp}_*.mat"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected 1 file for {name}, found {len(matches)}")
    meas = loadmat(matches[0], squeeze_me=True, struct_as_record=False)["meas"]
    return pd.DataFrame({
        "t": meas.Time.astype(float),
        "v": meas.Voltage.astype(float),
        "i": -meas.Current.astype(float),
        "ah_raw": meas.Ah.astype(float),
        "temp": meas.Battery_Temp_degC.astype(float),
    })


def discharged_ah(t, i):
    """Charge removed since the first sample [Ah], using the real time steps."""
    return cumulative_trapezoid(i, t, initial=0.0) / 3600.0


if __name__ == "__main__":
    for name in ["C20DisCh", "Cap_1C", "HPPC", "UDDS", "US06"]:
        df = load_test(name)
        dt = np.diff(df["t"])
        q = discharged_ah(df["t"], df["i"])
        q_raw = -(df["ah_raw"] - df["ah_raw"].iloc[0])
        print(f"{name:9s} dt min/median/max = {dt.min():.3g}/{np.median(dt):.3g}/{dt.max():.3g} s | "
              f"max removed: mine {q.max():.4f}, tester {q_raw.max():.4f} Ah | "
              f"end: mine {q[-1]:.4f}, tester {q_raw.iloc[-1]:.4f} Ah")
