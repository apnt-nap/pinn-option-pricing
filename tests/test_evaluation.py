import numpy as np
import pandas as pd
import pytest

from pinnvol.evaluation import diebold_mariano, pricing_metrics, vol_forecast_metrics


def test_pricing_metrics():
    m = pricing_metrics([1.0, 2.0, 0.2], [1.5, 2.0, 0.1], mape_min_price=0.5)
    assert abs(m["mae"] - 0.2) < 1e-12
    assert abs(m["rmse"] - np.sqrt((0.25 + 0.01) / 3)) < 1e-12
    assert abs(m["mape"] - 100 * (0.5 / 1.5) / 2) < 1e-12  # the 0.1 quote is excluded


def test_dm_detects_better_forecast():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.bdate_range("2020-01-01", periods=300), 20)
    e = rng.normal(size=len(dates))
    res = diebold_mariano((0.8 * e) ** 2, e**2 + 0.05, dates)
    assert res["dm"] < -3 and res["p_value"] < 0.01
    same = diebold_mariano(e**2, rng.permutation(e) ** 2, dates)
    assert abs(same["dm"]) < 3


def test_qlike_minimised_at_truth():
    rng = np.random.default_rng(1)
    true_var = rng.uniform(0.01, 0.09, 5000)
    rv2 = true_var * rng.chisquare(5, 5000) / 5
    good = vol_forecast_metrics(true_var, rv2)["qlike"]
    bad = vol_forecast_metrics(true_var * 1.3, rv2)["qlike"]
    assert good < bad


def test_holm_matches_hand_computation():
    from pinnvol.evaluation.stats import holm

    adj = holm(np.array([0.01, 0.04, 0.03, np.nan, 0.005]))
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    np.testing.assert_allclose(adj[[4, 0, 2, 1]], [0.02, 0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_mcs_keeps_the_best_model_and_drops_clearly_worse_ones():
    import pandas as pd

    from pinnvol.evaluation.stats import model_confidence_set

    rng = np.random.default_rng(1)
    T = 600
    common = rng.normal(0, 1, T)  # losses share a daily shock, as pricing errors do
    losses = pd.DataFrame({
        "best": 1.0 + 0.3 * common + rng.normal(0, 0.3, T),
        "twin": 1.0 + 0.3 * common + rng.normal(0, 0.3, T),  # same expected loss as best
        "worse": 1.6 + 0.3 * common + rng.normal(0, 0.3, T),
        "worst": 2.5 + 0.3 * common + rng.normal(0, 0.3, T),
    })
    res = model_confidence_set(losses, alpha=0.10, reps=500).set_index("model")
    assert res.loc["best", "in_mcs"] and res.loc["twin", "in_mcs"]
    assert not res.loc["worse", "in_mcs"] and not res.loc["worst", "in_mcs"]
    assert res.loc["worst", "elimination_order"] == 1



def test_vega_weighted_rmse_is_not_dominated_by_near_zero_vega():
    from pinnvol.evaluation.metrics import vega_weighted_rmse

    ref, vega = np.full(100, 50.0), np.full(100, 400.0)
    pred = ref + 4.0  # 1 volatility point on every option
    assert vega_weighted_rmse(pred, ref, vega) == pytest.approx(1.0)
    pred2, ref2, vega2 = np.append(pred, 0.05), np.append(ref, 0.0), np.append(vega, 1e-6)  # one deep wing quote
    assert vega_weighted_rmse(pred2, ref2, vega2) == pytest.approx(1.0, rel=1e-6)
