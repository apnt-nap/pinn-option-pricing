r"""DS3: seed variability of the Black-Scholes-only PINN on a controlled panel.

Licensed option quotes cannot leave the team laptop, so this check rebuilds a test panel from
the *real* daily volatility inputs of the 4 October run (``fig6_vol_forecasts_vs_realised.csv``:
GARCH, LSTM and lagged ATM IV, 2020-2023) and a fixed contract grid that matches the study
sample: forward moneyness $K/F \in [0.80, 1.20]$, 7-180 days to expiry, calls and puts,
$S = 4000$. Each independently trained PINN prices the panel and is scored against analytical
Black-Scholes with RMSE, MAE and MAPE (prices of at least 0.50).

    python ds3/eval_seeds.py --models ds3/runs/pinn_p_seed*.pt --out ds3/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pinnvol.pinn.model import BlackScholesPINN
from pinnvol.pricing.black_scholes import bs_price

INPUTS = {"garch": "sigma_garch", "lstm": "sigma_lstm", "iv_atm": "sigma_iv_atm"}


def build_panel(vol_csv: Path, n_per_day: int = 200, seed: int = 7) -> pd.DataFrame:
    """One row per (day, contract); contracts drawn on the study grid, identical for every input."""
    vol = pd.read_csv(vol_csv, parse_dates=["date"]).dropna(subset=list(INPUTS.values()))
    rng = np.random.default_rng(seed)
    n = len(vol) * n_per_day
    day = np.repeat(np.arange(len(vol)), n_per_day)
    S = np.full(n, 4000.0)
    tau = rng.integers(7, 181, n) / 365.0
    r = rng.uniform(0.0, 0.05, n)           # 2020-2023 Treasury range
    q = rng.uniform(0.012, 0.020, n)        # SPX implied dividend yield range
    fm = rng.uniform(0.80, 1.20, n)         # K / F
    F = S * np.exp((r - q) * tau)
    K = np.round(fm * F / 5.0) * 5.0        # SPX strikes on a 5-point grid
    df = pd.DataFrame({"date": vol["date"].to_numpy()[day], "S": S, "K": K, "tau": tau, "r": r, "q": q,
                       "is_call": rng.random(n) < 0.5, "fwd_moneyness": K / F})
    for t, c in INPUTS.items():
        df[f"sigma_{t}"] = vol[c].to_numpy()[day]
    return df


def score(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    e = pred - true
    big = true >= 0.5
    return {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
            "mape": float(100 * np.mean(np.abs(e[big]) / true[big])), "max_abs": float(np.max(np.abs(e))),
            "bias": float(np.mean(e))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, nargs="+", required=True)
    ap.add_argument("--vol", type=Path, default=Path("reports/paper_figures/fig6_vol_forecasts_vs_realised.csv"))
    ap.add_argument("--out", type=Path, default=Path("ds3/results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = build_panel(a.vol)
    rows, mrows = [], []
    for path in sorted(a.models):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = BlackScholesPINN.from_checkpoint(ck)
        vpath = path.parent / path.name.replace("pinn_p_", "validation_").replace(".pt", ".json")
        val = json.loads(vpath.read_text()) if vpath.exists() else {}
        for t in INPUTS:
            tau, r, q, s = m.clip_inputs(panel["tau"].to_numpy(), panel["r"].to_numpy(), panel["q"].to_numpy(),
                                         panel[f"sigma_{t}"].to_numpy())
            args = (panel["S"].to_numpy(), panel["K"].to_numpy(), tau, r, q, s, panel["is_call"].to_numpy())
            v_bs, v_pinn = bs_price(*args), m.price(*args)
            rows.append({"model": path.stem, "treatment": t, "n": len(panel), **score(v_pinn, v_bs)})
            for lo, hi in ((0.80, 0.90), (0.90, 0.97), (0.97, 1.03), (1.03, 1.10), (1.10, 1.20)):
                k = (panel["fwd_moneyness"] >= lo) & (panel["fwd_moneyness"] < hi)
                mrows.append({"model": path.stem, "treatment": t, "bucket": f"{lo:.2f}-{hi:.2f}",
                              **score(v_pinn[k.to_numpy()], v_bs[k.to_numpy()])})
        rows[-1]["train_seconds"] = val.get("train_seconds")
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "seed_vs_bs.csv", index=False)
    pd.DataFrame(mrows).to_csv(a.out / "seed_vs_bs_moneyness.csv", index=False)
    summ = res.groupby("treatment")[["rmse", "mae", "mape"]].agg(["mean", "std", "min", "max"])
    summ.to_csv(a.out / "seed_vs_bs_summary.csv")
    print(f"panel: {len(panel):,} contract-days, {panel['date'].nunique()} days")
    print(res.to_string(index=False))
    print(summ.to_string())


if __name__ == "__main__":
    main()
