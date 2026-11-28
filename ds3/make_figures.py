"""DS3 figures, built only from saved result tables (no data or model needed).

    python ds3/make_figures.py      # writes ds3/paper/figures/*.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper" / "figures"
LAP, LDS3, CLOUD = ROOT / "laptop_run_main", ROOT / "laptop_ds3_results", ROOT / "results"
ORDER = ["garch", "lstm", "iv_atm", "iv_surface"]
LABEL = {"garch": "GARCH(1,1)", "lstm": "LSTM", "iv_atm": "IV ATM (lag 1 day)", "iv_surface": "IV surface (lag 1 day)"}
COLOR = {"garch": "#257de0", "lstm": "#f47230", "iv_atm": "#00b894", "iv_surface": "#f2a600"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42})


def fig_decomposition() -> None:
    """Error against the market vs error against analytical BS, per input (two panels, own scales)."""
    mk = pd.read_csv(LAP / "metrics_market.csv")
    vb = pd.read_csv(LAP / "metrics_vs_bs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, df, title, fmt in ((axes[0], mk[mk.engine == "pinn_p"], "(a) PINN vs market mid", "{:.1f}"),
                               (axes[1], vb, "(b) PINN vs analytical Black–Scholes", "{:.2f}")):
        d = df.set_index("treatment").loc[ORDER]
        y = np.arange(len(ORDER))[::-1]
        ax.barh(y, d["rmse"], height=0.55, color=[COLOR[t] for t in ORDER], edgecolor="white", linewidth=2)
        for yi, v in zip(y, d["rmse"]):
            ax.text(v, yi, " " + fmt.format(v), va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(y, [LABEL[t] for t in ORDER])
        ax.set_xlabel("RMSE (index points)")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, d["rmse"].max() * 1.25)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    fig.savefig(OUT / "fig1_error_decomposition.pdf")
    plt.close(fig)


def fig_moneyness() -> None:
    st = pd.read_csv(LAP / "stratified_bs_pinnp.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, dim, title in ((axes[0], "moneyness", "(a) by forward moneyness $K/F$"),
                           (axes[1], "maturity", "(b) by days to expiry")):
        d = st[st.dimension == dim]
        buckets = list(dict.fromkeys(d["bucket"]))
        x = np.arange(len(buckets))
        for t in ORDER:
            s = d[d.treatment == t].set_index("bucket").loc[buckets]
            ax.plot(x, s["pinn_rmse"], marker="o", ms=4, lw=2, color=COLOR[t], label=LABEL[t])
        ax.set_xticks(x, buckets, rotation=0, fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    axes[0].set_ylabel("PINN RMSE vs market (points)")
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_rmse_by_bucket.pdf")
    plt.close(fig)


def fig_greeks() -> None:
    g = pd.read_csv(LDS3 / "greeks_vs_bs.csv")
    greeks = ["price", "delta", "gamma", "vega", "theta"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.19
    x = np.arange(len(greeks))
    for i, t in enumerate(ORDER):
        d = g[g.treatment == t].set_index("greek").loc[greeks]
        ax.bar(x + (i - 1.5) * w, d["mape"], width=w, color=COLOR[t], edgecolor="white", linewidth=1.5, label=LABEL[t])
    ax.set_xticks(x, ["Price", "Delta", "Gamma", "Vega", "Theta"])
    ax.set_ylabel("MAPE vs closed form (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    fig.savefig(OUT / "fig3_greeks_mape.pdf")
    plt.close(fig)


def fig_training() -> None:
    hs = sorted(CLOUD.glob("history_seed*.json")) or sorted((ROOT / "runs").glob("history_seed*.json"))
    if not hs:
        return
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    shades = ["#1757ac", "#519ced", "#9dc8f7"]
    for h, c in zip(hs, shades):
        d = json.loads(h.read_text())
        ax.plot(d["step"], d["pde"], lw=1.6, color=c, label=f"PDE residual, {h.stem.replace('history_', '')}")
    ax.set_yscale("log")
    ax.set_xlabel("Training step (Adam to 10,000, then L-BFGS)")
    ax.set_ylabel(r"$\mathcal{L}_{PDE}$")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_training_pde_loss.pdf")
    plt.close(fig)


def fig_vol_vs_price() -> None:
    """Forecast accuracy (QLIKE, 21-day horizon) against pricing RMSE: two panels, no dual axis."""
    vf = pd.read_csv(LAP / "vol_forecast_test.csv")
    vf = vf[(vf.horizon == 21) & (vf.split == "test")].set_index("model")
    mk = pd.read_csv(LAP / "metrics_market.csv")
    mk = mk[mk.engine == "pinn_p"].set_index("treatment")
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for t in ["garch", "lstm", "iv_atm"]:
        ax.scatter(vf.loc[t, "qlike"], mk.loc[t, "rmse"], s=60, color=COLOR[t], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABEL[t].replace(" (lag 1 day)", ""), (vf.loc[t, "qlike"], mk.loc[t, "rmse"]),
                    xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("QLIKE, 21-day forecast, 2020–2023")
    ax.set_ylabel("PINN RMSE vs market (points)")
    ax.set_xlim(0.55, 1.05)
    ax.set_ylim(20, 40)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_forecast_vs_pricing.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_decomposition, fig_moneyness, fig_greeks, fig_training, fig_vol_vs_price):
        f()
        print("ok", f.__name__)
