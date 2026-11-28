"""Diagrams of the DS3 report: framework, data flow, software architecture, PINN design, pricer screen.

    python ds3/make_diagrams.py     # writes ds3/paper/figures/{framework,dataflow,architecture,pinn_design}.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper" / "figures"
INK, MUTED, LINE, FILL, ACCENT, ACCENT_FILL = "#1b1f24", "#5b6470", "#aab2bd", "#f4f6f8", "#1f5fa8", "#e6eef8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, body="", fill=FILL, edge=LINE, title_size=9.5, body_size=8, lw=1.0):  # type: ignore[no-untyped-def]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.08", fc=fill, ec=edge, lw=lw))
    if body:
        ax.text(x + 0.12, y + h - 0.14, title, weight="bold", size=title_size, va="top")
        ax.text(x + 0.12, y + h - 0.44, body, size=body_size, va="top", color=MUTED, linespacing=1.35)
    elif title:
        ax.text(x + w / 2, y + h / 2, title, weight="bold", size=title_size, va="center", ha="center")


def arrow(ax, x0, y0, x1, y1):  # type: ignore[no-untyped-def]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))


def canvas(w, h):  # type: ignore[no-untyped-def]
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def framework() -> None:
    fig, ax = canvas(7.4, 8.4)

    def stage(y, n, label, title):  # type: ignore[no-untyped-def]
        ax.text(0.15, y, f"STAGE {n}", size=7.5, color=ACCENT, weight="bold")
        ax.text(1.0, y, label, size=7.5, color=MUTED)
        ax.text(0.15, y - 0.28, title, size=12, weight="bold")
        ax.plot([0.15, 7.25], [y - 0.42, y - 0.42], color=LINE, lw=0.8)

    stage(8.15, 1, "DATA", "Data collection and preprocessing")
    for i, (t, b) in enumerate([("Option quotes", "OptionsDX SPX end-of-day\n2012-2023, monthly expiries"),
                                ("Index returns", "SPX daily closes\nlog returns"),
                                ("Rates and dividends", "FRED Treasury curve;\nq implied from put-call parity"),
                                ("Split", "Train 2012-18, validation\n2019, test 2020-23")]):
        box(ax, 0.15 + i * 1.79, 6.75, 1.7, 0.9, t, b, title_size=8.5, body_size=7)
    stage(6.45, 2, "THE EXPERIMENTAL VARIABLE", "Volatility input: four candidates, all walk-forward")
    for i, (t, b) in enumerate([("A  GARCH(1,1)", "monthly refit,\nmaturity-matched"),
                                ("B  LSTM", "QLIKE loss, 5 seeds,\nquarterly refit"),
                                ("C1  IV ATM", "previous day,\nper maturity"),
                                ("C2  IV surface", "previous day,\nsmile per strike")]):
        box(ax, 0.15 + i * 1.79, 5.12, 1.7, 0.85, t, b, fill=ACCENT_FILL, edge=ACCENT, title_size=8.5, body_size=7)
    ax.text(0.15, 4.88, "Each forecast is scored against realised variance (MSE, QLIKE, Mincer-Zarnowitz) before it is used.",
            size=7.2, color=MUTED)
    stage(4.55, 3, "THE CORE MODEL", "Black-Scholes-only PINN (held fixed)")
    box(ax, 0.15, 2.85, 2.25, 1.15, "Inputs", "S, K, tau, r, q and sigma,\nseen as forward moneyness\nand sigma * sqrt(tau)",
        title_size=8.5, body_size=7)
    box(ax, 2.6, 2.85, 2.2, 1.15, "Network", "fully connected,\n5 layers x 64 tanh,\none network for all inputs",
        title_size=8.5, body_size=7)
    box(ax, 5.0, 2.85, 2.25, 1.15, "Output", "price V = K u(x, tau);\nputs by put-call parity;\nGreeks by autodiff",
        title_size=8.5, body_size=7)
    arrow(ax, 2.4, 3.42, 2.6, 3.42)
    arrow(ax, 4.8, 3.42, 5.0, 3.42)
    ax.text(0.15, 2.6, "Loss = PDE residual + terminal payoff + far-field boundary.   No market price enters the loss.",
            size=8.2, weight="bold")
    stage(2.25, 4, "REFERENCE", "Exact solution of the same PDE")
    box(ax, 0.15, 1.15, 7.1, 0.62, "Analytical Black-Scholes-Merton", "closed form on identical inputs: separates solver error from volatility error",
        title_size=8.5, body_size=7)
    stage(0.95, 5, "EVALUATION", "Comparative analysis")
    ax.text(0.15, 0.4, "RMSE, MAE, MAPE against analytical Black-Scholes and against the market mid; Greeks, PDE residual, inference time;\n"
            "by moneyness, maturity and regime; Diebold-Mariano tests with Holm correction.",
            size=7.4, color=MUTED, va="top", linespacing=1.4)
    fig.savefig(OUT / "framework.pdf")
    plt.close(fig)


def dataflow() -> None:
    fig, ax = canvas(7.4, 4.6)
    stages = [("prepare", "panel.pkl", "option panel with\nr, q, F, market IV"),
              ("vol", "panel_vol.pkl", "four sigma columns\nper option"),
              ("train-pinn", "pinn_mode_p.pt", "one physics-only\nnetwork"),
              ("price", "predictions.pkl", "PINN and BS\nper input"),
              ("evaluate", "report.md + CSV", "metrics, tests,\nGreeks, timing")]
    ax.text(0.15, 4.35, "Inputs", size=8, color=MUTED, weight="bold")
    box(ax, 0.15, 3.55, 2.2, 0.62, "data-clean/", "cleaned OptionsDX files", title_size=8.5, body_size=7)
    box(ax, 2.6, 3.55, 2.2, 0.62, "data-external/fred/", "Treasury yields", title_size=8.5, body_size=7)
    box(ax, 5.05, 3.55, 2.2, 0.62, "configs/*.yaml", "all settings of a run", title_size=8.5, body_size=7)
    ax.text(0.15, 3.2, "Command-line stages  (python -m pinnvol <stage> -c config.yaml)", size=8, color=MUTED, weight="bold")
    w = 1.3
    for i, (cmd, out, desc) in enumerate(stages):
        x = 0.15 + i * 1.45
        box(ax, x, 2.3, w, 0.62, cmd, fill=ACCENT_FILL, edge=ACCENT)
        arrow(ax, x + w / 2, 2.3, x + w / 2, 1.95)
        box(ax, x, 0.95, w, 1.0, out, desc, title_size=7.6, body_size=6.8)
        if i < 4:
            arrow(ax, x + w, 2.61, x + 1.45, 2.61)
    ax.text(0.15, 0.62, "Outputs of a run (runs/<name>/)", size=8, color=MUTED, weight="bold")
    ax.text(0.15, 0.3, "Each stage reads the previous stage's file, so any stage can be re-run alone; finished pricing blocks are resumed;\n"
            "ds3/greeks_latency.py and ds3/eval_seeds.py read the saved network and test sample.",
            size=7.2, color=MUTED, va="top", linespacing=1.4)
    fig.savefig(OUT / "dataflow.pdf")
    plt.close(fig)


def architecture() -> None:
    fig, ax = canvas(7.4, 5.3)
    ax.text(0.15, 5.05, "Presentation", size=8, color=MUTED, weight="bold")
    box(ax, 0.15, 4.25, 2.3, 0.65, "cli.py", "python -m pinnvol <stage>", title_size=8.5, body_size=7)
    box(ax, 2.6, 4.25, 2.3, 0.65, "pipeline/report.py", "report.md, CSV tables", title_size=8.5, body_size=7)
    box(ax, 5.05, 4.25, 2.2, 0.65, "ds3/*.py", "Greeks, residual, timing, seeds", fill=ACCENT_FILL, edge=ACCENT,
        title_size=8.5, body_size=7)
    ax.text(0.15, 4.0, "Orchestration", size=8, color=MUTED, weight="bold")
    for i, (t, b) in enumerate([("prepare", "load, filter, r, q, F"), ("volatility", "build sigma columns"),
                                ("pricing", "train-pinn, price"), ("evaluate", "metrics, tests")]):
        box(ax, 0.15 + i * 1.79, 3.2, 1.7, 0.65, f"pipeline/{t}", b, title_size=8, body_size=7)
    ax.text(0.15, 2.95, "Domain modules", size=8, color=MUTED, weight="bold")
    mods = [("data/", "loader, rates,\nforwards, synthetic"), ("vol/", "garch, lstm,\nimplied, horizon"),
            ("pinn/", "model, loss,\nsampling, trainer"), ("pricing/", "black_scholes,\nimplied_vol"),
            ("evaluation/", "metrics, stats,\nstratify")]
    for i, (t, b) in enumerate(mods):
        box(ax, 0.15 + i * 1.43, 1.75, 1.36, 1.0, t, b, fill=ACCENT_FILL if t == "pinn/" else FILL,
            edge=ACCENT if t == "pinn/" else LINE, title_size=8.5, body_size=7)
    ax.text(0.15, 1.5, "Infrastructure", size=8, color=MUTED, weight="bold")
    box(ax, 0.15, 0.7, 2.3, 0.65, "config.py", "YAML merged over defaults", title_size=8.5, body_size=7)
    box(ax, 2.6, 0.7, 2.3, 0.65, "PyTorch / NumPy / SciPy", "autodiff, linear algebra", title_size=8.5, body_size=7)
    box(ax, 5.05, 0.7, 2.2, 0.65, "runs/<name>/", "pickles, .pt, CSV", title_size=8.5, body_size=7)
    ax.text(0.15, 0.4, "Each layer calls only the layers below it. Domain modules do not read files; the pipeline does.",
            size=7.2, color=MUTED)
    fig.savefig(OUT / "architecture.pdf")
    plt.close(fig)


def pinn_design() -> None:
    fig, ax = canvas(7.4, 3.6)
    ins = ["x = ln(S/K)", "tau = T - t", "r", "q", "sigma"]
    for i, t in enumerate(ins):
        box(ax, 0.15, 2.95 - i * 0.55, 1.1, 0.42, t, title_size=7.5)
        arrow(ax, 1.25, 3.16 - i * 0.55, 1.55, 2.05)
    box(ax, 1.55, 1.15, 1.35, 1.8, "Features", "y = x + (r-q) tau\nv = sigma sqrt(tau)\ny / x_max\n2v / v_max - 1\ntanh(y / 2v)",
        fill=ACCENT_FILL, edge=ACCENT, title_size=8.5, body_size=7)
    arrow(ax, 2.9, 2.05, 3.15, 2.05)
    for j in range(5):
        box(ax, 3.15 + j * 0.42, 1.25, 0.34, 1.6, "", fill=FILL)
        ax.text(3.32 + j * 0.42, 2.05, "64", size=7, ha="center", va="center", rotation=90, color=MUTED)
    ax.text(4.1, 1.05, "5 hidden layers, tanh", size=7.2, ha="center", color=MUTED)
    arrow(ax, 5.25, 2.05, 5.5, 2.05)
    box(ax, 5.5, 1.55, 1.75, 1.0, "Output scaling", "u = e^(-r tau)(1 + e^y) N(z)\nV = K u", title_size=8.5, body_size=7)
    ax.text(0.15, 0.62, "Loss (training only):  1 x PDE residual (autodiff in x, tau)  +  10 x terminal payoff  +  1 x far-field boundary",
            size=7.6, weight="bold")
    ax.text(0.15, 0.32, "Prediction: calls from the network; puts by put-call parity; Greeks = derivatives of u by automatic differentiation.",
            size=7.2, color=MUTED)
    fig.savefig(OUT / "pinn_design.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    framework()
    dataflow()
    architecture()
    pinn_design()
    print("diagrams written to", OUT)
