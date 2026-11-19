r"""Stages 3-4: train the physics-only PINN, then price the test sample.

For every volatility input $\sigma^{(m)}$ the same contracts are priced by

* ``bs``: analytical Black-Scholes-Merton with the same $(S, K, \tau, r, q, \sigma^{(m)})$;
* ``pinn_p``: the Mode P PINN (one network shared by all inputs);
* ``cn``: Crank-Nicolson on a fixed random subsample;
* ``pinn_h{lambda}``: Mode H hybrid PINNs, walk-forward: for each test block (quarter)
  the Mode P network is fine-tuned on quotes from the preceding ``window_months`` with
  that input, once per seed; the prediction is the seed average;
* ``ffnn``: a data-only network trained on the same windows (no PDE).

$(\tau, r, q, \sigma)$ are clipped to the PINN training domain for **all** engines so that
solver error $V_{PINN} - V_{BS}$ compares identical inputs; the share of clipped inputs
is reported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import Config
from ..pinn.model import BlackScholesPINN
from ..pinn.trainer import finetune_mode_h, resolve_device, train_ffnn, train_mode_p
from ..pricing.black_scholes import bs_price
from ..pricing.crank_nicolson import cn_price


def train_pinn(cfg: Config) -> BlackScholesPINN:
    """Train Mode P and save ``pinn_mode_p.pt`` and ``pinn_mode_p.json`` (validation + history)."""
    device = resolve_device(cfg.device)
    model, hist, val = train_mode_p(cfg.raw["pinn"], seed=cfg.seed, device=device)
    torch.save(model.checkpoint(), cfg.output_dir / "pinn_mode_p.pt")
    (cfg.output_dir / "pinn_mode_p.json").write_text(json.dumps({"validation": val, "history": vars(hist)}, indent=1))
    return model


ENGINES = ("bs", "pinn_p", "cn", "pinn_h", "ffnn")
KEY = ["quote_date", "expire_date", "is_call", "K"]


def load_pinn(cfg: Config) -> tuple[BlackScholesPINN, dict]:
    device = resolve_device(cfg.device)
    ckpt = torch.load(cfg.find("pinn_mode_p.pt"), map_location=device, weights_only=False)
    info = json.loads(cfg.find("pinn_mode_p.json").read_text())
    return BlackScholesPINN.from_checkpoint(ckpt, device), info


def test_sample(cfg: Config, panel: pd.DataFrame, treatments: list[str] | None = None) -> pd.DataFrame:
    """Test-period options with every treatment available (a common, paired sample)."""
    test = panel[(panel["quote_date"] > pd.Timestamp(cfg.period.valid_end)) &
                 (panel["quote_date"] <= pd.Timestamp(cfg.period.test_end))]
    cols = [f"sigma_{t}" for t in (treatments or cfg.treatments)]
    missing = [c for c in cols if c not in test]
    if missing:
        raise KeyError(f"Treatments without a volatility column: {missing}")
    test = test[np.isfinite(test[cols].to_numpy()).all(axis=1)]
    cap = cfg.sample.max_options_per_day
    if cap:
        test = test.sample(frac=1.0, random_state=cfg.seed).groupby("quote_date").head(int(cap))
        test = test.sort_values(["quote_date", "expire_date", "is_call", "K"])
    return test.reset_index(drop=True)


def _aligned_sample(panel: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """The base run's test rows, in its order, with the current panel's columns.

    New treatments may be missing on a few rows; those rows keep NaN prices instead of
    changing the sample, so every engine and treatment stays on the same contracts.
    """
    merged = base[KEY].merge(panel, on=KEY, how="left", validate="one_to_one", indicator=True)
    lost = int((merged["_merge"] != "both").sum())
    if lost:
        raise ValueError(f"{lost} base-run test options are not in the current panel")
    return merged.drop(columns="_merge")


def _inputs(model: BlackScholesPINN, df: pd.DataFrame, sigma_col: str) -> dict[str, np.ndarray]:
    tau, r, q, s = model.clip_inputs(df["tau"].to_numpy(), df["r"].to_numpy(), df["q"].to_numpy(),
                                     df[sigma_col].to_numpy())
    return {"S": df["S"].to_numpy(), "K": df["K"].to_numpy(), "tau": tau, "r": r, "q": q, "sigma": s,
            "is_call": df["is_call"].to_numpy()}


def _data_dict(model: BlackScholesPINN, df: pd.DataFrame, sigma_col: str) -> dict[str, np.ndarray]:
    a = _inputs(model, df, sigma_col)
    return {"x": np.log(a["S"] / a["K"]), "tau": a["tau"], "r": a["r"], "q": a["q"], "sigma": a["sigma"],
            "is_call": a["is_call"], "u_mkt": df["mid"].to_numpy() / a["K"]}


def price_test(cfg: Config, panel: pd.DataFrame | None = None, model: BlackScholesPINN | None = None) -> pd.DataFrame:
    """Price the test sample with every engine and treatment; saves ``predictions.pkl``.

    With ``price.base_run`` set, only ``price.only_engines`` x ``price.only_treatments`` are
    computed, on the base run's exact test sample, and merged into a copy of its predictions.
    """
    out = cfg.output_dir
    pc = cfg.raw.get("price", {})
    engines = set(pc.get("only_engines") or ENGINES)
    unknown = engines - set(ENGINES)
    if unknown:
        raise ValueError(f"Unknown engines in price.only_engines: {sorted(unknown)}")
    treatments = list(pc.get("only_treatments") or cfg.treatments)
    base_dir = cfg.base_run
    if panel is None:
        panel = pd.read_pickle(cfg.find("panel_vol.pkl"))
    if model is None:
        model, _ = load_pinn(cfg)
    device = resolve_device(cfg.device)
    base = None
    if base_dir is not None:
        base = pd.read_pickle(base_dir / "predictions.pkl")
        test = _aligned_sample(panel, base)
        print(f"[price] re-pricing {sorted(engines)} x {treatments} on the {len(test):,}-option sample of {base_dir}")
    else:
        test = test_sample(cfg, panel, treatments)
    print(f"[price] test sample: {len(test):,} options on {test['quote_date'].nunique()} days")
    new_cols: list[str] = [f"sigma_{t}" for t in treatments]

    clip_rows = []
    for t in treatments:
        a = _inputs(model, test, f"sigma_{t}")
        if "bs" in engines:
            test[f"V_bs_{t}"] = bs_price(a["S"], a["K"], a["tau"], a["r"], a["q"], a["sigma"], a["is_call"])
            new_cols.append(f"V_bs_{t}")
        if "pinn_p" in engines:
            test[f"V_pinn_p_{t}"] = model.price(**a)
            new_cols.append(f"V_pinn_p_{t}")
        raw = test[f"sigma_{t}"].to_numpy()
        ok = np.isfinite(raw)
        clip_rows.append({"treatment": t, "sigma_clipped_share": float(np.mean(raw[ok] != a["sigma"][ok])),
                          "sigma_mean": float(np.mean(raw[ok])), "sigma_median": float(np.median(raw[ok]))})
    _write_treatment_inputs(out / "treatment_inputs.csv", pd.DataFrame(clip_rows), base_dir)

    cn = cfg.benchmarks.crank_nicolson
    if cn.enabled and "cn" in engines:
        new_cols += _crank_nicolson(cfg, test, model, treatments)

    mh = cfg.pinn.mode_h
    ff = cfg.benchmarks.ffnn
    if (mh.enabled and "pinn_h" in engines) or (ff.enabled and "ffnn" in engines):
        new_cols += _walk_forward_data_models(cfg, panel, test, model, device, treatments,
                                              "pinn_h" in engines, "ffnn" in engines)

    if base is not None:
        merged = base.copy()
        for c in new_cols:
            merged[c] = test[c].to_numpy()
        test = merged
    test.to_pickle(out / "predictions.pkl")
    return test


def _write_treatment_inputs(path: Path, rows: pd.DataFrame, base_dir: Path | None) -> None:
    """Treatment input summary; with a base run, its rows for untouched treatments are kept."""
    if base_dir is not None and (base_dir / "treatment_inputs.csv").exists():
        old = pd.read_csv(base_dir / "treatment_inputs.csv")
        rows = pd.concat([old[~old["treatment"].isin(rows["treatment"])], rows], ignore_index=True)
    rows.to_csv(path, index=False)


def _checkpoint(path: Path, signature: dict, compute) -> dict[str, np.ndarray]:  # type: ignore[no-untyped-def]
    """Load ``path`` if it was written with the same ``signature``, else compute and save it."""
    if path.exists():
        saved = pd.read_pickle(path)
        if saved.get("signature") == signature:
            print(f"[price] resumed {path.name}")
            return saved["columns"]
        print(f"[price] {path.name} was written with other settings; recomputing")
    cols = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.to_pickle({"signature": signature, "columns": cols}, tmp)
    tmp.replace(path)
    return cols


_CONTRACT = ["S", "K", "tau", "r", "q", "is_call"]


def _fingerprint(df: pd.DataFrame, cols: list[str]) -> str:
    """Hash of the values in ``cols``, so a checkpoint is not reused after its inputs change."""
    return hashlib.sha1(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes()).hexdigest()


def _resume(cfg: Config) -> bool:
    return bool(cfg.raw.get("price", {}).get("resume", True))


def _crank_nicolson(cfg: Config, test: pd.DataFrame, model: BlackScholesPINN, treatments: list[str]) -> list[str]:
    cn = cfg.benchmarks.crank_nicolson
    rng = np.random.default_rng(cfg.seed)
    idx = np.sort(rng.choice(len(test), size=min(cn.n_sample, len(test)), replace=False))
    print(f"[price] Crank-Nicolson on {len(idx)} options x {len(treatments)} inputs")
    sub = test.iloc[idx]

    def compute() -> dict[str, np.ndarray]:
        cols = {}
        for t in treatments:
            a = _inputs(model, sub, f"sigma_{t}")
            cols[f"V_cn_{t}"] = cn_price(a["S"], a["K"], a["tau"], a["r"], a["q"], a["sigma"], a["is_call"],
                                         cn.nx, cn.nt)
        return cols

    sig = {"n_test": len(test), "seed": cfg.seed, "n_sample": int(cn.n_sample), "nx": int(cn.nx), "nt": int(cn.nt),
           "treatments": treatments, "inputs": _fingerprint(sub, _CONTRACT + [f"sigma_{t}" for t in treatments])}
    cols = _checkpoint(cfg.output_dir / "price_blocks" / "crank_nicolson.pkl", sig, compute) if _resume(cfg) \
        else compute()
    for name, v in cols.items():
        col = np.full(len(test), np.nan)
        col[idx] = v
        test[name] = col
    return list(cols)


def _walk_forward_data_models(cfg: Config, panel: pd.DataFrame, test: pd.DataFrame, model: BlackScholesPINN,
                              device: torch.device, treatments: list[str], do_h: bool = True,
                              do_ff: bool = True) -> list[str]:
    """Mode H PINNs and the FFNN control, refit per test block on a trailing window.

    Each finished block is saved under ``<output_dir>/price_blocks/`` with a signature of
    the settings, so an interrupted run resumes from the last finished block.
    """
    mh, ff = cfg.pinn.mode_h, cfg.benchmarks.ffnn
    do_h, do_ff = do_h and bool(mh.enabled), do_ff and bool(ff.enabled)
    info = json.loads(cfg.find("pinn_mode_p.json").read_text())
    weights = info["validation"]["final_weights"]
    data_treatments = list(mh.get("treatments", ["garch", "lstm", "iv_atm", "iv_surface"]))
    data_treatments = [t for t in data_treatments if t in treatments]
    lambdas = list(mh.lambdas) if do_h else []
    blocks = test["quote_date"].dt.to_period(mh.block)
    names: list[str] = []
    for t in data_treatments:
        names += [f"V_pinn_h{lam}_{t}_s{s}" for lam in lambdas for s in mh.seeds]
        if do_ff:
            names.append(f"V_ffnn_{t}")
    for n in names:
        test[n] = np.nan
    sig_base = {"n_test": len(test), "seed": cfg.seed, "treatments": data_treatments, "lambdas": lambdas,
                "seeds": list(mh.seeds), "mode_h": {k: mh[k] for k in ("steps", "lr", "n_data", "n_collocation",
                                                                      "window_months", "block")},
                "ffnn": dict(ff) if do_ff else None, "pinn": info["validation"].get("mae_u")}
    for b in blocks.unique():
        rows = np.flatnonzero((blocks == b).to_numpy())
        b0 = b.start_time
        w0 = b0 - pd.DateOffset(months=int(mh.window_months))
        win = panel[(panel["quote_date"] >= w0) & (panel["quote_date"] < b0)]
        blk = test.iloc[rows]
        sigma_cols = [f"sigma_{t}" for t in data_treatments]

        def compute() -> dict[str, np.ndarray]:
            cols: dict[str, np.ndarray] = {}
            for t in data_treatments:
                col = f"sigma_{t}"
                wt = win[np.isfinite(win[col].to_numpy())]
                if len(wt) < 100:
                    print(f"[price] block {b}: only {len(wt)} training quotes for {t}, skipped")
                    continue
                wt = wt.sample(min(len(wt), int(mh.n_data)), random_state=cfg.seed)
                data = _data_dict(model, wt, col)
                a = _inputs(model, blk, col)
                for lam in lambdas:
                    for s in mh.seeds:
                        m = finetune_mode_h(model, data, float(lam), weights, cfg.raw["pinn"], int(s), device)
                        cols[f"V_pinn_h{lam}_{t}_s{s}"] = m.price(**a)
                if do_ff:
                    wf = win[np.isfinite(win[col].to_numpy())]
                    wf = wf.sample(min(len(wf), int(ff.n_data)), random_state=cfg.seed)
                    f = train_ffnn(_data_dict(model, wf, col), model.domain, cfg.pinn.hidden, cfg.pinn.layers,
                                   int(ff.steps), float(ff.lr), cfg.seed, device)
                    cols[f"V_ffnn_{t}"] = f.price(**a)
            return cols

        sig = {**sig_base, "block": str(b), "rows": len(rows),
               "inputs": _fingerprint(blk, _CONTRACT + sigma_cols),
               "window": _fingerprint(win, _CONTRACT + ["mid"] + sigma_cols)}
        cols = _checkpoint(cfg.output_dir / "price_blocks" / f"{b}.pkl", sig, compute) if _resume(cfg) else compute()
        for name, v in cols.items():
            test.iloc[rows, test.columns.get_loc(name)] = v
        print(f"[price] block {b}: {len(rows)} test options, window {w0.date()}..{b0.date()} ({len(win)} quotes)")
    for t in data_treatments:
        for lam in lambdas:
            cols = [f"V_pinn_h{lam}_{t}_s{s}" for s in mh.seeds]
            test[f"V_pinn_h{lam}_{t}"] = test[cols].mean(axis=1)
            names.append(f"V_pinn_h{lam}_{t}")
    return names
