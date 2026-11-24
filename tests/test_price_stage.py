"""Price stage: partial re-pricing on a base run (E3), block checkpoints (E1), log stamps."""
from __future__ import annotations

import io
import json
import re

import numpy as np
import pandas as pd
import pytest

from pinnvol.cli import TimestampedStream
from pinnvol.config import load_config
from pinnvol.pinn.model import BlackScholesPINN
from pinnvol.pipeline import pricing
from pinnvol.pricing.black_scholes import bs_price


def _panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-07-01", "2020-06-30")
    rows = []
    for d in days:
        expiry = d + pd.Timedelta(days=45)
        S = 3000.0 + rng.normal(0, 20)
        for K in (2700.0, 2850.0, 3000.0, 3150.0, 3300.0):
            for call in (True, False):
                rows.append((d, expiry, call, K, S))
    p = pd.DataFrame(rows, columns=["quote_date", "expire_date", "is_call", "K", "S"])
    p["tau"], p["r"], p["q"] = 45 / 365, 0.02, 0.015
    p["sigma_a"] = 0.18 + 0.02 * rng.random(len(p))
    p["sigma_b"] = 0.22 + 0.02 * rng.random(len(p))
    p["mid"] = bs_price(p.S, p.K, p.tau, p.r, p.q, np.full(len(p), 0.2), p.is_call.to_numpy())
    return p


def _cfg(out, **price):  # type: ignore[no-untyped-def]
    cfg = load_config(None, {
        "device": "cpu", "paths": {"output_dir": str(out)}, "treatments": ["a", "b"],
        "period": {"valid_end": "2019-12-31", "test_end": "2020-06-30"},
        "pinn": {"hidden": 8, "layers": 2,
                 "mode_h": {"treatments": ["a", "b"], "seeds": [0], "steps": 3, "n_data": 200,
                            "n_collocation": 64, "window_months": 3}},
        "benchmarks": {"crank_nicolson": {"n_sample": 12, "nx": 40, "nt": 20},
                       "ffnn": {"steps": 3, "n_data": 200}},
        "price": price,
    })
    (cfg.output_dir / "pinn_mode_p.json").write_text(json.dumps(
        {"validation": {"final_weights": {"pde": 1.0, "terminal": 10.0, "boundary": 1.0}, "mae_u": 0.0}}))
    return cfg


@pytest.fixture()
def model() -> BlackScholesPINN:
    cfg = load_config(None)
    return BlackScholesPINN(cfg.raw["pinn"]["domain"], hidden=8, layers=2, features="canonical").double()


def test_partial_reprice_matches_full_run(tmp_path, model):  # type: ignore[no-untyped-def]
    panel = _panel()
    full = pricing.price_test(_cfg(tmp_path / "full"), panel, model)
    part = pricing.price_test(_cfg(tmp_path / "part", base_run=str(tmp_path / "full"),
                                   only_engines=["bs", "pinn_p", "cn"], only_treatments=["b"]), panel, model)
    assert list(part.columns) == list(full.columns)
    pd.testing.assert_frame_equal(part, full)
    saved = pd.read_pickle(tmp_path / "part" / "predictions.pkl")
    pd.testing.assert_frame_equal(saved, full)


def test_partial_reprice_recomputes_only_requested_columns(tmp_path, model):  # type: ignore[no-untyped-def]
    panel = _panel()
    full = pricing.price_test(_cfg(tmp_path / "full"), panel, model)
    moved = panel.assign(sigma_b=panel.sigma_b + 0.05)
    part = pricing.price_test(_cfg(tmp_path / "part", base_run=str(tmp_path / "full"),
                                   only_engines=["bs"], only_treatments=["b"]), moved, model)
    assert (part["V_bs_b"] > full["V_bs_b"]).all()  # higher volatility, higher price
    np.testing.assert_array_equal(part["V_bs_a"], full["V_bs_a"])
    np.testing.assert_array_equal(part["V_pinn_p_b"], full["V_pinn_p_b"])  # engine not requested


def test_partial_reprice_rejects_unknown_engine(tmp_path, model):  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="Unknown engines"):
        pricing.price_test(_cfg(tmp_path / "x", only_engines=["heston"]), _panel(), model)


def test_finished_blocks_are_resumed(tmp_path, model, monkeypatch):  # type: ignore[no-untyped-def]
    panel = _panel()
    first = pricing.price_test(_cfg(tmp_path / "run"), panel, model)
    assert (tmp_path / "run" / "price_blocks" / "2020Q1.pkl").exists()

    def fail(*a, **k):  # type: ignore[no-untyped-def]
        raise AssertionError("retrained a finished block")

    monkeypatch.setattr(pricing, "finetune_mode_h", fail)
    monkeypatch.setattr(pricing, "train_ffnn", fail)
    monkeypatch.setattr(pricing, "cn_price", fail)
    again = pricing.price_test(_cfg(tmp_path / "run"), panel, model)
    pd.testing.assert_frame_equal(again, first)

    cfg = _cfg(tmp_path / "run")
    cfg.raw["pinn"]["mode_h"]["steps"] = 4  # other settings: the checkpoint must not be reused
    with pytest.raises(AssertionError, match="retrained"):
        pricing.price_test(cfg, panel, model)


def test_checkpoints_are_not_reused_after_the_inputs_change(tmp_path, model, monkeypatch):  # type: ignore[no-untyped-def]
    panel = _panel()
    pricing.price_test(_cfg(tmp_path / "run"), panel, model)
    moved = panel.assign(sigma_b=panel.sigma_b + 0.05)  # same settings, other volatility input

    def fail(*a, **k):  # type: ignore[no-untyped-def]
        raise AssertionError("recomputed")

    monkeypatch.setattr(pricing, "cn_price", fail)
    with pytest.raises(AssertionError, match="recomputed"):
        pricing.price_test(_cfg(tmp_path / "run"), moved, model)


def test_timestamped_stream_prefixes_each_line() -> None:
    buf = io.StringIO()
    s = TimestampedStream(buf, t0=0.0)
    s.write("first line\nsecond ")
    s.write("part\n")
    lines = buf.getvalue().splitlines()
    assert len(lines) == 2
    assert all(re.match(r"^\[\d\d:\d\d:\d\d \+\d+:\d\d:\d\d\] ", ln) for ln in lines)
    assert lines[1].endswith("second part")
