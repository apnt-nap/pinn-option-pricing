r"""DS3: Greeks, held-out PDE residual and inference cost of the Black-Scholes-only PINN.

Uses the saved physics-only network (``pinn_mode_p.pt``) and the saved test sample
(``predictions.pkl``) of a finished run; nothing is retrained. For a fixed random subsample of
test options and each volatility input (GARCH, LSTM, IV ATM, IV surface) it computes

* Greeks of $V = K\,u_\theta(x, \tau)$, $x = \ln(S/K)$, by automatic differentiation:

$$
\Delta = \frac{K}{S}u_x,\quad \Gamma = \frac{K}{S^2}(u_{xx} - u_x),\quad
\mathcal V = K\,u_\sigma,\quad \Theta = \frac{\partial V}{\partial t} = -K\,u_\tau ,
$$

  and compares them with the closed-form Black-Scholes-Merton Greeks (RMSE, MAE, MAPE);
* the PDE residual $f_\theta = u_\tau - \tfrac12\sigma^2u_{xx} - (r-q-\tfrac12\sigma^2)u_x + ru$
  at the test options themselves (held out: never collocation points);
* wall-clock inference time per option for the closed form and for the PINN (CPU and GPU).

    python ds3/greeks_latency.py --run runs/main --out ds3_results --n 200000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from pinnvol.pinn.model import BlackScholesPINN
from pinnvol.pricing.black_scholes import bs_price

TREATMENTS = ("garch", "lstm", "iv_atm", "iv_surface")
COLS = ["S", "K", "tau", "r", "q", "is_call"]


def bs_greeks(S: np.ndarray, K: np.ndarray, tau: np.ndarray, r: np.ndarray, q: np.ndarray,
              sigma: np.ndarray, is_call: np.ndarray) -> dict[str, np.ndarray]:
    """Closed-form Black-Scholes-Merton delta, gamma, vega and theta ($\\partial V/\\partial t$)."""
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / sq
    d2 = d1 - sq
    pdf = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)
    eq, er = np.exp(-q * tau), np.exp(-r * tau)
    delta = np.where(is_call, eq * ndtr(d1), eq * (ndtr(d1) - 1.0))
    gamma = eq * pdf / (S * sq)
    vega = S * eq * pdf * np.sqrt(tau)
    decay = -S * eq * pdf * sigma / (2 * np.sqrt(tau))
    theta = np.where(is_call, decay - r * K * er * ndtr(d2) + q * S * eq * ndtr(d1),
                     decay + r * K * er * ndtr(-d2) - q * S * eq * ndtr(-d1))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def pinn_greeks(model: BlackScholesPINN, S: np.ndarray, K: np.ndarray, tau: np.ndarray, r: np.ndarray,
                q: np.ndarray, sigma: np.ndarray, is_call: np.ndarray, batch: int = 65536) -> dict[str, np.ndarray]:
    """PINN price, Greeks and PDE residual by automatic differentiation, in batches."""
    dev, dt = model.lo.device, model.lo.dtype
    out = {k: np.empty(len(S)) for k in ("price", "delta", "gamma", "vega", "theta", "residual", "residual_scaled")}
    model.eval()
    for b in range(0, len(S), batch):
        sl = slice(b, b + batch)
        t = lambda a: torch.as_tensor(np.asarray(a[sl], dtype=np.float64), dtype=dt, device=dev)  # noqa: E731
        x = t(np.log(S / K)).requires_grad_(True)
        ta = t(tau).requires_grad_(True)
        sg = t(sigma).requires_grad_(True)
        rr, qq = t(r), t(q)
        ic = torch.as_tensor(is_call[sl].copy(), device=dev)
        u = model.u(x, ta, rr, qq, sg, ic)
        u_x, u_tau, u_sig = torch.autograd.grad(u.sum(), (x, ta, sg), create_graph=True)
        u_xx = torch.autograd.grad(u_x.sum(), x)[0]
        f = u_tau - 0.5 * sg**2 * u_xx - (rr - qq - 0.5 * sg**2) * u_x + rr * u
        y = x + (rr - qq) * ta
        f_scaled = f * torch.exp(rr * ta) / (1.0 + torch.exp(y))  # training-loss scaling
        k, s = K[sl], S[sl]
        g = lambda z: z.detach().double().cpu().numpy()  # noqa: E731
        out["price"][sl] = k * g(u)
        out["delta"][sl] = k / s * g(u_x)
        out["gamma"][sl] = k / s**2 * (g(u_xx) - g(u_x))
        out["vega"][sl] = k * g(u_sig)
        out["theta"][sl] = -k * g(u_tau)
        out["residual"][sl] = g(f)
        out["residual_scaled"][sl] = g(f_scaled)
    return out


def err_metrics(pred: np.ndarray, true: np.ndarray, floor: float) -> dict[str, float]:
    e = pred - true
    big = np.abs(true) >= floor
    return {"rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
            "mape": float(100 * np.mean(np.abs(e[big]) / np.abs(true[big]))), "mape_n": int(big.sum()),
            "bias": float(np.mean(e)), "mean_abs_true": float(np.mean(np.abs(true)))}


def time_it(fn, reps: int = 5) -> float:  # type: ignore[no-untyped-def]
    fn()  # warm-up
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=Path("runs/main"))
    ap.add_argument("--model", type=Path, default=None, help="default: <run>/pinn_mode_p.pt")
    ap.add_argument("--predictions", type=Path, default=None, help="default: <run>/predictions.pkl")
    ap.add_argument("--out", type=Path, default=Path("ds3_results"))
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.model or a.run / "pinn_mode_p.pt", map_location="cpu", weights_only=False)
    model = BlackScholesPINN.from_checkpoint(ckpt, dev)

    pred = pd.read_pickle(a.predictions or a.run / "predictions.pkl")
    keep = COLS + [f"sigma_{t}" for t in TREATMENTS] + [c for c in ("quote_date", "mid") if c in pred.columns]
    pred = pred[keep]
    rng = np.random.default_rng(a.seed)
    sub = pred.iloc[np.sort(rng.choice(len(pred), size=min(a.n, len(pred)), replace=False))].reset_index(drop=True)
    del pred
    print(f"subsample: {len(sub):,} test options on {dev}", flush=True)

    S, K = sub["S"].to_numpy(float), sub["K"].to_numpy(float)
    is_call = sub["is_call"].to_numpy(bool)
    rows, res_rows, stat_rows = [], [], []
    floors = {"delta": 0.01, "gamma": 1e-5, "vega": 1.0, "theta": 1.0}
    for t in TREATMENTS:
        tau, r, q, s = model.clip_inputs(sub["tau"].to_numpy(float), sub["r"].to_numpy(float),
                                         sub["q"].to_numpy(float), sub[f"sigma_{t}"].to_numpy(float))
        ok = np.isfinite(s)
        P = pinn_greeks(model, S[ok], K[ok], tau[ok], r[ok], q[ok], s[ok], is_call[ok])
        B = bs_greeks(S[ok], K[ok], tau[ok], r[ok], q[ok], s[ok], is_call[ok])
        B["price"] = bs_price(S[ok], K[ok], tau[ok], r[ok], q[ok], s[ok], is_call[ok])
        floors["price"] = 0.5
        for g in ("price", "delta", "gamma", "vega", "theta"):
            rows.append({"treatment": t, "greek": g, "n": int(ok.sum()), **err_metrics(P[g], B[g], floors[g])})
        f, fs = P["residual"], P["residual_scaled"]
        res_rows.append({"treatment": t, "n": int(ok.sum()), "mse_residual": float(np.mean(f**2)),
                         "mean_abs_residual": float(np.mean(np.abs(f))), "p99_abs_residual": float(np.quantile(np.abs(f), 0.99)),
                         "mse_residual_scaled": float(np.mean(fs**2)),
                         "mse_residual_points_K": float(np.mean((K[ok] * f) ** 2))})
        stat_rows.append({"treatment": t, "sigma_mean": float(np.mean(s[ok])), "sigma_p05": float(np.quantile(s[ok], 0.05)),
                          "sigma_p95": float(np.quantile(s[ok], 0.95))})
        print(f"[{t}] done", flush=True)
    pd.DataFrame(rows).to_csv(a.out / "greeks_vs_bs.csv", index=False)
    pd.DataFrame(res_rows).to_csv(a.out / "pde_residual_test.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(a.out / "sigma_summary_subsample.csv", index=False)

    # Inference cost: price N options once (prices only, no Greeks), median of 5 runs.
    n_t = min(len(sub), 200000)
    tau, r, q, s = model.clip_inputs(sub["tau"].to_numpy(float)[:n_t], sub["r"].to_numpy(float)[:n_t],
                                     sub["q"].to_numpy(float)[:n_t], sub["sigma_garch"].to_numpy(float)[:n_t])
    args = (S[:n_t], K[:n_t], tau, r, q, np.nan_to_num(s, nan=0.2), is_call[:n_t])
    timing = {"n_options": n_t, "device": str(dev),
              "bs_numpy_cpu_s": time_it(lambda: bs_price(*args))}
    cpu_model = BlackScholesPINN.from_checkpoint(ckpt, "cpu")
    timing["pinn_cpu_s"] = time_it(lambda: cpu_model.price(*args))
    if dev.type == "cuda":
        def gpu() -> None:
            model.price(*args)
            torch.cuda.synchronize()
        timing["pinn_gpu_s"] = time_it(gpu)
    for k in [k for k in timing if k.endswith("_s")]:
        timing[k.replace("_s", "_us_per_option")] = 1e6 * timing[k] / n_t
    (a.out / "inference_timing.json").write_text(json.dumps(timing, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(res_rows).to_string(index=False))
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
