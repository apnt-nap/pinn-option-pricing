r"""Prototype: single-option PINN pricer with a choice of volatility method.

The user enters a European SPX option and picks how $\sigma$ is obtained:

* ``garch``  -- GARCH(1,1) fitted by QML on daily log returns up to ``--asof`` (a CSV with
  columns ``date, S``), aggregated over the option's remaining trading days;
* ``iv``     -- implied volatility inverted from a quoted option price (``--iv-price``);
  pass yesterday's at-the-money quote for the lagged IV ATM input;
* ``value``  -- any volatility given directly, e.g. an LSTM forecast (``--sigma lstm=0.1599``).

For each method it prints the Black-Scholes-only PINN price, the analytical Black-Scholes
price, their difference, the PINN Greeks (automatic differentiation) and the time taken.

    python ds3/prototype/pinn_pricer.py --model runs/main/pinn_mode_p.pt \
        --S 4246.91 --K 4240 --dte 66 --r 0.0003 --q 0.0115 --type C \
        --garch-returns ../data-clean/spx_underlying_daily.csv --asof 2021-06-14 \
        --iv-price atm=95.46 --sigma lstm=0.1599 --market 98.10
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr

from pinnvol.pinn.model import BlackScholesPINN
from pinnvol.pricing.black_scholes import bs_price
from pinnvol.pricing.implied_vol import implied_vol
from pinnvol.vol.garch import _filter, fit_garch
from pinnvol.vol.horizon import trading_horizon


@dataclass
class Contract:
    S: float
    K: float
    dte: int
    r: float
    q: float
    is_call: bool

    @property
    def tau(self) -> float:
        return self.dte / 365.0


@dataclass
class Quote:
    method: str
    sigma: float
    pinn: float
    bs: float
    pinn_minus_bs: float
    delta: float
    gamma: float
    vega: float
    theta: float
    bs_delta: float
    bs_vega: float
    pinn_ms: float


def garch_sigma(returns_csv: Path, asof: str, dte: int) -> tuple[float, dict]:
    """Annualised GARCH(1,1) volatility over the option's life, from returns up to ``asof``.

    $\\sigma^2_{t,T} = \\frac{252}{H}\\sum_{k=1}^{H}\\big[\\bar v + \\phi^{k-1}(h_{t+1} - \\bar v)\\big]$,
    with $\\phi = \\alpha + \\beta$ and $\\bar v = \\omega / (1 - \\phi)$.
    """
    px = pd.read_csv(returns_csv, parse_dates=["date"]).sort_values("date")
    px = px[px["date"] <= pd.Timestamp(asof)]
    r = np.log(px["S"].to_numpy(float))
    r = np.diff(r)
    p = fit_garch(r)
    eps = r - p.mu
    h_next = _filter(eps, p.omega, p.alpha, p.gamma, p.beta, eps.var())[-1]
    H = int(trading_horizon(dte))
    phi, vbar = p.persistence, p.long_run_var
    k = np.arange(H)
    var = 252.0 * np.mean(vbar + phi**k * (h_next - vbar))
    return float(np.sqrt(var)), {**asdict(p), "n_returns": len(r), "horizon_days": H}


class PINNPricer:
    """Wraps a trained physics-only PINN checkpoint."""

    def __init__(self, ckpt: Path, device: str = "cpu") -> None:
        self.model = BlackScholesPINN.from_checkpoint(torch.load(ckpt, map_location=device, weights_only=False), device)
        self.model.eval()

    def quote(self, c: Contract, sigma: float, method: str) -> Quote:
        m = self.model
        tau, r, q, s = (float(v[0]) for v in m.clip_inputs(np.array([c.tau]), np.array([c.r]), np.array([c.q]),
                                                            np.array([sigma])))
        t0 = time.perf_counter()
        T = lambda v: torch.tensor([v], dtype=m.lo.dtype, requires_grad=True)  # noqa: E731
        x, ta, sg = T(np.log(c.S / c.K)), T(tau), T(s)
        u = m.u(x, ta, torch.tensor([r]), torch.tensor([q]), sg, torch.tensor([c.is_call]))
        u_x, u_tau, u_sig = torch.autograd.grad(u.sum(), (x, ta, sg), create_graph=True)
        u_xx = torch.autograd.grad(u_x.sum(), x)[0]
        ms = 1e3 * (time.perf_counter() - t0)
        K, S = c.K, c.S
        pinn = K * u.item()
        bs = float(bs_price(S, K, tau, r, q, s, c.is_call))
        d1 = (np.log(S / K) + (r - q + 0.5 * s * s) * tau) / (s * np.sqrt(tau))
        bs_delta = np.exp(-q * tau) * (ndtr(d1) - (0.0 if c.is_call else 1.0))
        bs_vega = S * np.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) * np.sqrt(tau)
        return Quote(method, s, pinn, bs, pinn - bs, K / S * u_x.item(), K / S**2 * (u_xx.item() - u_x.item()),
                     K * u_sig.item(), -K * u_tau.item(), float(bs_delta), float(bs_vega), ms)


def _pairs(items: list[str] | None) -> dict[str, float]:
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--S", type=float, required=True)
    ap.add_argument("--K", type=float, required=True)
    ap.add_argument("--dte", type=int, required=True)
    ap.add_argument("--r", type=float, required=True)
    ap.add_argument("--q", type=float, default=0.0)
    ap.add_argument("--type", choices=["C", "P"], default="C")
    ap.add_argument("--garch-returns", type=Path)
    ap.add_argument("--asof")
    ap.add_argument("--iv-price", nargs="*", help="name=price: implied vol from a quoted price of this contract")
    ap.add_argument("--sigma", nargs="*", help="name=value: volatility given directly (e.g. LSTM forecast)")
    ap.add_argument("--market", type=float, help="market mid, to show the error against the market")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()

    c = Contract(a.S, a.K, a.dte, a.r, a.q, a.type == "C")
    pricer = PINNPricer(a.model)
    sigmas: dict[str, float] = {}
    info: dict = {}
    if a.garch_returns:
        sigmas["garch"], info["garch"] = garch_sigma(a.garch_returns, a.asof, a.dte)
    for name, price in _pairs(a.iv_price).items():
        sigmas[f"iv_{name}"] = float(implied_vol(price, c.S, c.K, c.tau, c.r, c.q, c.is_call))
    sigmas.update(_pairs(a.sigma))

    quotes = [pricer.quote(c, s, m) for m, s in sigmas.items()]
    print(f"Contract: {'call' if c.is_call else 'put'} S={c.S:.2f} K={c.K:.2f} {c.dte} days r={c.r:.4f} q={c.q:.4f}")
    hdr = f"{'method':<12}{'sigma':>8}{'PINN':>10}{'BS':>10}{'PINN-BS':>9}{'delta':>8}{'gamma':>10}{'vega':>9}{'theta':>9}{'ms':>7}"
    if a.market is not None:
        hdr += f"{'PINN-mkt':>10}"
    print(hdr)
    for qt in quotes:
        line = (f"{qt.method:<12}{100 * qt.sigma:7.2f}%{qt.pinn:10.2f}{qt.bs:10.2f}{qt.pinn_minus_bs:+9.2f}"
                f"{qt.delta:8.4f}{qt.gamma:10.6f}{qt.vega:9.1f}{qt.theta:9.1f}{qt.pinn_ms:7.2f}")
        if a.market is not None:
            line += f"{qt.pinn - a.market:+10.2f}"
        print(line)
    if "garch" in info:
        g = info["garch"]
        print(f"GARCH(1,1) on {g['n_returns']} returns to {a.asof}: omega={g['omega']:.3e} alpha={g['alpha']:.4f} "
              f"beta={g['beta']:.4f}, horizon {g['horizon_days']} trading days")
    if a.json:
        a.json.write_text(json.dumps({"contract": asdict(c), "quotes": [asdict(q) for q in quotes], "info": info},
                                     indent=2, default=float))


if __name__ == "__main__":
    main()
