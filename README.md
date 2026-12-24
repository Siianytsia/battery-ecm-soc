# Li-ion cell equivalent-circuit model and EKF state-of-charge estimator

A 2-RC equivalent-circuit model of a Samsung INR21700 30T cell, fitted to public lab pulse tests, and an extended Kalman filter (EKF) that estimates state of charge (SoC) from current and voltage. On two unseen mixed drive cycles at 25 °C, the model predicts terminal voltage with 18–25 mV RMSE. Started mid-drive with a 50 % SoC error, the EKF gets within 5 % of the reference in under 1.5 minutes.

![EKF recovering from a 50 % wrong start](figures/ekf_mixed2_wrong_start.png)

## Results

Mixed1 and Mixed2 were used only for this final test. UDDS and US06 were not used to fit the parameters, but I used them to choose the model structure and tune the filter, so they are development results.

| Metric | Mixed1 (unseen) | Mixed2 (unseen) | UDDS (dev) | US06 (dev) |
|---|---|---|---|---|
| Voltage RMSE | 25.1 mV | 17.9 mV | 19.2 mV | 28.9 mV |
| Max voltage error | 569 mV | 384 mV | 326 mV | 263 mV |
| EKF SoC RMSE, correct start | 1.0 % | 0.9 % | 1.4 % | 1.2 % |
| Time to stay within 5 %, start 50 % too low | 1.3 min | 0.8 min | 1.8 min | 0.6 min |
| Final SoC error after that start | −1.9 % | −0.8 % | −2.5 % | +2.5 % |

SoC errors are in percentage points of SoC. The filter starts mid-drive, at 88 % SoC, in the two wrong-start rows.

Effect of a constant current-sensor bias (SoC RMSE, EKF vs charge counting):

| Bias | Mixed1 | Mixed2 |
|---|---|---|
| +50 mA | 1.6 % vs 0.9 % | 1.5 % vs 1.0 % |
| −50 mA | 0.4 % vs 0.9 % | 0.5 % vs 1.0 % |
| +200 mA | 3.1 % vs 3.4 % | 2.9 % vs 3.9 % |

For a small bias over a one-hour drive, the EKF is not clearly better than charge counting. Its main benefit is recovering from a wrong initial SoC, which charge counting cannot do.

## Method

![2-RC equivalent circuit](figures/circuit.svg)

1. **Data:** Samsung INR21700 30T, 25 °C, McMaster University. Discharge current is positive in the code.
2. **OCV–SoC:** average of the C/20 discharge and charge curves, each scaled by its own capacity (3.03 Ah discharged).
3. **Model:** 2-RC equivalent circuit (above), `v = OCV(SoC) − R0·i − v1 − v2`. The RC voltages are updated with the exact solution for constant current over each time step.
4. **Parameter identification:** least-squares fit to a 1 h rest, a 10 s 1C pulse and a 20 s rest at 11 SoC levels. R0 depends on SoC. R1, τ1, R2 and τ2 use the median over SoC, because the values at single levels were noisy.
5. **Validation:** simulated from a full cell on drive cycles, using only the measured current.
6. **State estimation:** EKF with state [SoC, v1, v2]. The measurement noise is set to 0.2 V, far above sensor noise, because the model error persists over many samples.

![OCV curve](figures/ocv_soc.png)

![Pulse fit at 50 % SoC](figures/hppc_fit.png)

![Fitted parameters](figures/params_vs_soc.png)

![Measured and simulated voltage, Mixed1](figures/validation_mixed1.png)

## Limitations

- One cell, lab conditions, one temperature. The cell warms to 31–33 °C in the harder cycles, but the parameters stay at their 25 °C values.
- The largest voltage errors on UDDS, Mixed1 and Mixed2 occur near empty. Parameters are fitted only between 11 % and 95 % SoC and held constant outside that range.
- The mixed cycles combine the standard drive cycles, so they are unseen data but not a new kind of driving.
- The pseudo-OCV averages out hysteresis. After a discharge, the rested cell sits up to about 30 mV below it.
- Fitted on 1C pulses, so the model overestimates the resistance at high current.
- The reference SoC is charge counting with the lab current and the same capacity as the EKF, so it is not fully independent.
- When the filter started 30 % too low at 60 % SoC, it took 18 minutes on Mixed1 and 50 minutes on UDDS to stay within 5 %.

## Repository

| File | Purpose |
|---|---|
| `src/load.py` | Load a test file and count charge |
| `src/ocv.py` | OCV–SoC curve and slope |
| `src/plot_pulse.py` | R0 by hand from one pulse |
| `src/fit_hppc.py` | Fit R0 and the RC pairs at each SoC level |
| `src/ecm.py` | 2-RC model |
| `src/validate.py` | Model vs measured voltage |
| `src/ekf.py`, `src/run_ekf.py` | EKF and its tests against charge counting |
| `src/inspect_mat.py` | Print the contents of the raw files |
| `tests/` | Unit tests; three of the five need the dataset and are skipped without it |

## How to run

```bash
conda create -n battery-ecm python=3.12
conda activate battery-ecm
pip install -r requirements.txt
# download the 25 °C files listed below into data/
python -m src.ocv
python -m src.plot_pulse
python -m src.fit_hppc
python -m src.validate UDDS US06 Mixed1 Mixed2
python -m src.run_ekf UDDS US06
python -m src.run_ekf Mixed1 Mixed2
python -m pytest
```

Files needed: `HPPC`, `C20DisCh`, `UDDS`, `US06`, `Mixed1` and `Mixed2`, all at 25 °C.

## Data

Kollmeyer, P., Skells, M. (2023). *Samsung INR21700 30T 3Ah Li-ion Battery Data*. Mendeley Data, V2. [doi:10.17632/9xyvy2njj3.2](https://doi.org/10.17632/9xyvy2njj3.2). Licence: CC BY 4.0. The raw data is not included in this repository.

## Next steps

- Temperature-dependent parameters
- Pack-level model with cell-to-cell variation
