# DS3: Black–Scholes-only PINN

DS3 builds on DS2 (`ds/DS2/` on the team laptop) and keeps only the physics-only PINN
(no market-data term, no other pricing engine). It compares GARCH, LSTM, IV ATM and IV surface
inputs against analytical Black–Scholes (RMSE, MAE, MAPE) and adds Greeks, held-out PDE residual,
inference time and a seed study.

| Path | What |
|---|---|
| `paper/DS3_Report.tex`, `paper/DS3_Report.pdf` | The report (`pdflatex DS3_Report` twice, from `paper/`) |
| `paper/figures/` | Figures, rebuilt by `python ds3/make_figures.py` |
| `greeks_latency.py` | Greeks, PDE residual and timing on a run's saved network and test sample |
| `train_bs_pinn.py`, `eval_seeds.py` | Seed study: retrain the network, score it on the controlled panel |
| `laptop_run_main/` | Rows copied from `runs/main` (4 Oct 2026) used in the report tables |
| `laptop_ds3_results/` | Outputs of `greeks_latency.py` and `eval_seeds.py` run on the laptop GPU (28 Nov 2026) |
| `results/` | Seed-study outputs from the cloud retraining (3 seeds) |
