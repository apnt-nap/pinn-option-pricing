r"""Stage 5: result tables.

Writes to the run folder:

* ``metrics_market.csv``: every engine x volatility input against the market mid
  (RMSE, MAE, MAPE, $R^2$, bias, in-spread rate, IVRMSE);
* ``metrics_vs_bs.csv``: every engine against analytical Black-Scholes with the same inputs
  (solver error: PINN, Crank-Nicolson, and the data-driven models);
* ``metrics_stratified.csv``: the same metrics by maturity, moneyness ($K/F$), option type
  and market regime;
* ``metrics_mode_h_seeds.csv``: Mode H metrics per seed (seed dispersion);
* ``dm_tests.csv``: pairwise Diebold-Mariano tests between volatility inputs per engine, with
  Holm-adjusted p-values (``p_holm``) within each engine;
* ``dm_tests_stratified.csv``: the same tests within each regime and maturity bucket
  (engines in ``evaluation.dm_strata_engines``), Holm-adjusted within each bucket;
* ``mcs.csv``: Model Confidence Set (Hansen, Lunde and Nason, 2011) of the volatility inputs per
  engine, on all test days and within each regime;
* ``report.md``: the headline tables in Markdown.

Inputs listed in ``evaluation.reference_bounds`` (by default the contract's own same-day implied
volatility, which reproduces the target price) are reported in a separate table and excluded
from every test and ranking.
"""
from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..evaluation.metrics import market_extras, pricing_metrics, vega_weighted_rmse
from ..evaluation.stats import diebold_mariano_daily, holm, model_confidence_set
from ..evaluation.stratify import add_buckets
from ..pricing.black_scholes import bs_vega
from ..pricing.implied_vol import implied_vol

_COL = re.compile(r"^V_(?P<engine>bs|pinn_p|cn|ffnn|pinn_h[0-9.e-]+)_(?P<treatment>.+?)(?P<seed>_s\d+)?$")


def _engine_columns(df: pd.DataFrame) -> list[tuple[str, str, str | None, str]]:
    out = []
    for c in df.columns:
        m = _COL.match(c)
        if m:
            out.append((m["engine"], m["treatment"], m["seed"][2:] if m["seed"] else None, c))
    return out


def _predictions_path(cfg: Config) -> Path:
    """``<output_dir>/predictions.pkl``, or the base run's when only evaluation is re-run."""
    own = cfg.output_dir / "predictions.pkl"
    base = cfg.raw.get("price", {}).get("base_run")
    if own.exists() or not base:
        return own
    return Path(base) / "predictions.pkl"


def evaluate(cfg: Config, pred: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Compute and save all result tables from ``predictions.pkl``."""
    out = cfg.output_dir
    if pred is None:
        pred = pd.read_pickle(_predictions_path(cfg))
    ev = cfg.evaluation
    refs = set(ev.get("reference_bounds", []))
    pred = add_buckets(pred, list(ev.maturity_buckets), list(ev.moneyness_buckets), dict(ev.regimes), ev.calm_atm_iv)
    cols = _engine_columns(pred)
    mid, bid, ask = pred["mid"].to_numpy(), pred["bid"].to_numpy(), pred["ask"].to_numpy()
    args = {c: pred[c].to_numpy() for c in ("S", "K", "tau", "r", "q", "is_call")}
    vega = bs_vega(args["S"], args["K"], args["tau"], args["r"], args["q"], pred["iv_mkt"].to_numpy())

    market, vs_bs, seeds = [], [], []
    for engine, t, seed, c in cols:
        V = pred[c].to_numpy()
        ok = np.isfinite(V)
        if not ok.any():
            continue
        row = {"engine": engine, "treatment": t}
        if seed is not None:
            seeds.append({**row, "seed": int(seed), **pricing_metrics(V[ok], mid[ok], ev.mape_min_price)})
            continue
        iv_hat = implied_vol(V[ok], *(a[ok] for a in args.values()))
        market.append({**row, "reference_bound": t in refs, **pricing_metrics(V[ok], mid[ok], ev.mape_min_price),
                       **market_extras(V[ok], bid[ok], ask[ok], iv_hat, pred["iv_mkt"].to_numpy()[ok]),
                       "vw_rmse": vega_weighted_rmse(V[ok], mid[ok], vega[ok])})
        if engine != "bs":
            ref = pred[f"V_bs_{t}"].to_numpy()
            vs_bs.append({**row, **pricing_metrics(V[ok], ref[ok], ev.mape_min_price)})

    tested = [x for x in cols if x[1] not in refs]
    daily = _daily_losses(pred, tested, ev.dm_loss)
    mcs_cfg = dict(ev.get("mcs", {"alpha": 0.10, "block": 10, "reps": 2000}))
    tables = {
        "metrics_market": pd.DataFrame(market),
        "metrics_vs_bs": pd.DataFrame(vs_bs),
        "metrics_mode_h_seeds": pd.DataFrame(seeds),
        "metrics_stratified": _stratified(pred, cols, ev.mape_min_price),
        "dm_tests": _dm_tests(daily, ev.dm_loss),
        "dm_tests_stratified": _dm_tests_stratified(pred, tested, ev.dm_loss, list(ev.get("dm_strata_engines", []))),
        "mcs": _mcs(pred, daily, tested, ev.dm_loss, mcs_cfg),
    }
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "report.md").write_text(_markdown(cfg, pred, tables, refs))
    print((out / "report.md").read_text())
    return tables


def _stratified(pred: pd.DataFrame, cols: list, mape_min: float) -> pd.DataFrame:
    rows = []
    mid = pred["mid"].to_numpy()
    for dim in ("maturity_bucket", "moneyness_bucket", "option_type", "regime"):
        groups = pred.groupby(dim, observed=True).indices
        for engine, t, seed, c in cols:
            if seed is not None or engine == "cn":
                continue
            V = pred[c].to_numpy()
            for g, idx in groups.items():
                ok = idx[np.isfinite(V[idx])]
                if len(ok):
                    rows.append({"dimension": dim, "bucket": str(g), "engine": engine, "treatment": t,
                                 **pricing_metrics(V[ok], mid[ok], mape_min)})
    return pd.DataFrame(rows)


def _daily_losses(pred: pd.DataFrame, cols: list, loss: str, mask: np.ndarray | None = None) -> dict:
    """Daily mean loss per (engine, treatment) column, on rows where the engine's inputs are all finite.

    Returns ``{engine: DataFrame(day x treatment)}``; Mode H seeds and Crank-Nicolson are left out.
    """
    mid = pred["mid"].to_numpy()
    L = (lambda e: e**2) if loss == "squared" else np.abs
    by_engine: dict[str, dict[str, str]] = {}
    for engine, t, seed, c in cols:
        if seed is None and engine != "cn":
            by_engine.setdefault(engine, {})[t] = c
    out = {}
    for engine, tc in by_engine.items():
        V = np.column_stack([pred[c].to_numpy() for c in tc.values()])
        ok = np.isfinite(V).all(axis=1)
        if mask is not None:
            ok &= mask
        if not ok.any():
            continue
        df = pd.DataFrame(L(V[ok] - mid[ok, None]), columns=list(tc))
        df["day"] = pred["quote_date"].to_numpy()[ok]
        out[engine] = df.groupby("day").mean().sort_index()
    return out


def _dm_pairs(daily: pd.DataFrame, engine: str, loss: str) -> list[dict]:
    rows = []
    for a, b in itertools.combinations(sorted(daily.columns), 2):
        res = diebold_mariano_daily((daily[a] - daily[b]).to_numpy())
        rows.append({"engine": engine, "treatment_a": a, "treatment_b": b, "loss": loss, **res})
    return rows


def _dm_tests(daily: dict, loss: str) -> pd.DataFrame:
    """Pairwise DM tests per engine; ``p_holm`` adjusts within each engine's family of pairs."""
    frames = []
    for engine, d in daily.items():
        f = pd.DataFrame(_dm_pairs(d, engine, loss))
        f["p_holm"] = holm(f["p_value"].to_numpy())
        frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _dm_tests_stratified(pred: pd.DataFrame, cols: list, loss: str, engines: list[str]) -> pd.DataFrame:
    """DM tests within each regime and maturity bucket, Holm-adjusted within each bucket."""
    cols = [x for x in cols if x[0] in engines]
    frames = []
    for dim in ("regime", "maturity_bucket"):
        for bucket, idx in pred.groupby(dim, observed=True).indices.items():
            mask = np.zeros(len(pred), dtype=bool)
            mask[idx] = True
            for engine, d in _daily_losses(pred, cols, loss, mask).items():
                f = pd.DataFrame(_dm_pairs(d, engine, loss))
                f.insert(0, "bucket", str(bucket))
                f.insert(0, "dimension", dim)
                f["p_holm"] = holm(f["p_value"].to_numpy())
                frames.append(f)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _mcs(pred: pd.DataFrame, daily: dict, cols: list, loss: str, mcs_cfg: dict) -> pd.DataFrame:
    """Model Confidence Set of the volatility inputs per engine, overall and per regime."""
    frames = []
    scopes = [("all", daily)]
    for regime, idx in pred.groupby("regime", observed=True).indices.items():
        mask = np.zeros(len(pred), dtype=bool)
        mask[idx] = True
        scopes.append((str(regime), _daily_losses(pred, cols, loss, mask)))
    for scope, by_engine in scopes:
        for engine, d in by_engine.items():
            if d.shape[1] < 2 or len(d) < 20:
                continue
            res = model_confidence_set(d, alpha=float(mcs_cfg["alpha"]), block=int(mcs_cfg["block"]),
                                       reps=int(mcs_cfg["reps"]))
            res.insert(0, "scope", scope)
            res.insert(0, "engine", engine)
            res["days"] = len(d)
            frames.append(res)
    return pd.concat(frames, ignore_index=True).rename(columns={"model": "treatment"}) if frames else pd.DataFrame()


def _fmt(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_(none)_\n"
    d = df[cols].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: f"{v:.4g}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)) + "\n"


def _markdown(cfg: Config, pred: pd.DataFrame, t: dict[str, pd.DataFrame], refs: set[str]) -> str:
    m = t["metrics_market"]
    head = ["engine", "treatment", "n", "rmse", "ivrmse", "vw_rmse", "mae", "bias", "in_spread", "r2"]
    main = m[~m["reference_bound"]] if not m.empty else m
    ref = m[m["reference_bound"]] if not m.empty else m
    s = [f"# Results: {cfg.output_dir}\n",
         f"Test sample: {len(pred):,} options, {pred['quote_date'].nunique()} quote dates "
         f"({pred['quote_date'].min().date()} to {pred['quote_date'].max().date()}); "
         "every volatility input is evaluated on the same contracts.\n",
         "## Pricing error against the market mid\n",
         "RMSE, MAE and bias in index points; IVRMSE (implied volatility of the model price vs the market, "
         "invertible prices only) and VW-RMSE (vega-weighted, all prices) in volatility points.\n",
         _fmt(main.sort_values(["engine", "rmse"]) if not main.empty else main, head)]
    if not ref.empty:
        s += ["\n## Reference bounds (not forecasts; excluded from tests and rankings)\n",
              f"{', '.join(sorted(refs))}: the contract's own same-day implied volatility reproduces the target "
              "price by construction, so it measures solver error only.\n",
              _fmt(ref.sort_values("engine"), head)]
    st = t["metrics_stratified"]
    mat = st[(st["dimension"] == "maturity_bucket") & (st["engine"] == "pinn_p") & ~st["treatment"].isin(refs)]
    if not mat.empty:
        piv = mat.pivot_table(index="treatment", columns="bucket", values="rmse", observed=True)
        piv = piv[sorted(piv.columns, key=lambda c: int(str(c).split("-")[0]))].reset_index()
        s += ["\n## RMSE by days to expiry (physics-only PINN, index points)\n", _fmt(piv, list(piv.columns))]
    s += ["\n## Solver error against analytical Black-Scholes (same inputs)\n",
          _fmt(t["metrics_vs_bs"], ["engine", "treatment", "n", "rmse", "mae", "mape"])]
    mcs = t["mcs"]
    if not mcs.empty:
        a = mcs[mcs["scope"] == "all"]
        s += ["\n## Model confidence set (all test days)\n",
              f"Daily mean {cfg.evaluation.dm_loss} pricing error; T_max statistic, block bootstrap. "
              f"in_mcs: MCS p-value >= {cfg.evaluation.mcs['alpha']}. Per-regime sets are in mcs.csv.\n",
              _fmt(a, ["engine", "treatment", "mean_loss", "mcs_pvalue", "in_mcs", "elimination_order"])]
    s += ["\n## Diebold-Mariano tests (negative: treatment_a has lower loss; p_holm within engine)\n",
          _fmt(t["dm_tests"], ["engine", "treatment_a", "treatment_b", "dm", "p_value", "p_holm", "days"]),
          "\nDM tests within each regime and maturity bucket: dm_tests_stratified.csv.\n"]
    return "\n".join(s)
