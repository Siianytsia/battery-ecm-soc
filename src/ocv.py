from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.load import discharged_ah, load_test

FIG_DIR = Path(__file__).resolve().parents[1] / "figures"


def build_ocv(n_points=201):
    df = load_test("C20DisCh")
    dis = df[df["i"] > 0.1]
    chg = df[df["i"] < -0.1]

    q_dis = discharged_ah(dis["t"], dis["i"])
    q_chg = -discharged_ah(chg["t"], chg["i"])
    soc_dis = 1 - q_dis / q_dis[-1]
    soc_chg = q_chg / q_chg[-1]

    soc = np.linspace(0, 1, n_points)
    # np.interp needs increasing x, so flip the discharge branch
    v_dis = np.interp(soc, soc_dis[::-1], dis["v"].to_numpy()[::-1])
    v_chg = np.interp(soc, soc_chg, chg["v"])
    ocv = (v_dis + v_chg) / 2
    return soc, ocv, v_dis, v_chg, q_dis[-1], q_chg[-1]


if __name__ == "__main__":
    soc, ocv, v_dis, v_chg, cap_dis, cap_chg = build_ocv()
    slope = np.gradient(ocv, soc)

    print(f"discharged: {cap_dis:.3f} Ah, charged: {cap_chg:.3f} Ah")
    print(f"OCV at 50 % SoC: {np.interp(0.5, soc, ocv):.3f} V")
    print(f"charge/discharge gap at 50 % SoC: {np.interp(0.5, soc, v_chg - v_dis) * 1000:.0f} mV")
    print(f"OCV always rising: {np.all(np.diff(ocv) > 0)}")

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 7))
    ax1.plot(soc, v_chg, "--", lw=1, label="C/20 charge")
    ax1.plot(soc, v_dis, "--", lw=1, label="C/20 discharge")
    ax1.plot(soc, ocv, "k", label="average (pseudo-OCV)")
    ax1.set(ylabel="Voltage [V]", title="OCV vs SoC at 25 °C")
    ax1.legend()
    ax2.plot(soc, slope, label="dOCV/dSoC")
    ax2.set(xlabel="SoC [-]", ylabel="Slope [V per unit SoC]", ylim=(0, 5), title="OCV slope")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ocv_soc.png", dpi=150)
    plt.show()