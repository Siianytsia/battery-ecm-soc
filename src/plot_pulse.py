from pathlib import Path

import matplotlib.pyplot as plt

from src.load import load_test

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
T_START = 57678.2  # 1C discharge pulse at about 50 % SoC


if __name__ == "__main__":
    df = load_test("HPPC")
    pulse = df[(df["t"] > T_START - 5) & (df["t"] < T_START + 30)]
    t = pulse["t"] - T_START

    on = pulse[pulse["i"] > 1]
    before = pulse[pulse["t"] < on["t"].iloc[0]].iloc[-1]
    first = on.iloc[0]
    last = on.iloc[-1]
    r0 = (before["v"] - first["v"]) / first["i"]

    print(f"before pulse:  {before['v']:.4f} V")
    print(f"first sample:  {first['v']:.4f} V at {first['i']:.2f} A")
    print(f"end of pulse:  {last['v']:.4f} V")
    print(f"R0 = {r0 * 1000:.1f} mOhm")

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    ax1.plot(t, pulse["v"], ".-", ms=3, label="measured voltage")
    ax1.set(ylabel="Voltage [V]", title="1C pulse at 50 % SoC, 25 °C")
    ax1.legend()
    ax2.plot(t, pulse["i"], label="current (discharge positive)")
    ax2.set(xlabel="Time since pulse start [s]", ylabel="Current [A]")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hppc_pulse.png", dpi=150)
    plt.show()
