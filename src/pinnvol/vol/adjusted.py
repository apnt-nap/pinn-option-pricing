r"""Smile- and risk-premium-adjusted volatility inputs (proposal v3, items A1 and A2).

The raw comparison of time-series forecasts with implied volatility mixes three effects:
forecasting skill, the smile (only the implied surface has one) and the volatility risk
premium (only implied volatility contains it). These treatments give the forecasts the
other two ingredients, using information available before the quote date only.

**Smile (A1).** From the previous day's fitted surface, the shape factor of option $i$ is
$s_i = IV^{t^-}_{surface}(k_i, \tau_i) / IV^{t^-}_{ATM}(\tau_i)$ and

$$\sigma^{smile}_{m,i} = \hat\sigma_{m,i}\, s_i .$$

For $m$ = lagged ATM IV this reproduces the lagged surface exactly (a built-in check).

**Risk premium (A2).** With $\bar v^{IV}_d$ the ATM implied variance at horizon $H$ on day
$d$ and $\bar v^{m}_d$ model $m$'s variance forecast for the same horizon made at the close of
$d$, the level multiplier for an option quoted on day $t$ uses days $d < t$ only:

$$
k_{m,t} = \sqrt{\frac{\frac1W\sum_{d\in\mathcal W_t} \bar v^{IV}_d}{\frac1W\sum_{d\in\mathcal W_t} \bar v^{m}_d}},
\qquad \sigma^{vrp}_{m,i} = k_{m,t}\,\hat\sigma_{m,i},\qquad
\sigma^{vrp\_smile}_{m,i} = k_{m,t}\,\hat\sigma_{m,i}\, s_i ,
$$

where $\mathcal W_t$ is the last $W$ (252) trading days before $t$ on which both $\bar v^{IV}_d$
and $\bar v^{m}_d$ exist, so the two averages always cover the same days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .garch import garch_horizon_var
from .implied import atm_vol_at


def daily_variance_levels(garch: pd.DataFrame | None, lstm_var: pd.DataFrame | None, har: pd.DataFrame | None,
                          ts: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Annualised variance at ``horizon`` trading days per date: each model and ATM implied vol."""
    cols: dict[str, pd.Series] = {}
    if garch is not None:
        H = np.full(len(garch), horizon)
        cols["garch"] = pd.Series(garch_horizon_var(garch["h_next"].to_numpy(), garch["vbar"].to_numpy(),
                                                    garch["phi"].to_numpy(), H), index=garch.index)
    for name, tab in (("lstm", lstm_var), ("har", har)):
        if tab is not None:
            cols[name] = tab[horizon] if horizon in tab.columns else tab[str(horizon)]
    iv = {d: atm_vol_at(g.sort_values("tau"), np.array([horizon / 252]))[0] for d, g in ts.groupby("quote_date")}
    cols["iv_atm"] = pd.Series(iv, dtype=np.float64) ** 2
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    return out


def vrp_multipliers(levels: pd.DataFrame, models: list[str], window: int = 252,
                    min_periods: int = 126) -> pd.DataFrame:
    """$k_{m,t}$ per date for each model, from the ``window`` trading days strictly before ``t``."""
    out = pd.DataFrame(index=levels.index)
    for m in models:
        pair = levels[["iv_atm", m]].dropna()  # numerator and denominator over the same days
        mean = pair.rolling(window, min_periods=min_periods).mean()
        k = np.sqrt(mean["iv_atm"] / mean[m])
        # day t uses days up to t-1 only; a day without its own level still gets the latest k
        out[m] = k.reindex(levels.index).ffill().shift(1)
    return out


def add_adjusted_treatments(panel: pd.DataFrame, k: pd.DataFrame | None, smile: list[str],
                            vrp: list[str]) -> pd.DataFrame:
    """Add ``sigma_<m>_smile``, ``sigma_<m>_vrp`` and ``sigma_<m>_vrp_smile`` columns."""
    s = (panel["sigma_iv_surface"] / panel["sigma_iv_atm"]).to_numpy()
    for m in smile:
        panel[f"sigma_{m}_smile"] = panel[f"sigma_{m}"].to_numpy() * s
    if vrp:
        if k is None:
            raise ValueError("risk-premium treatments need the multiplier table k")
        dates = pd.DatetimeIndex(panel["quote_date"])
        for m in vrp:
            km = k[m].reindex(dates).to_numpy()
            panel[f"sigma_{m}_vrp"] = panel[f"sigma_{m}"].to_numpy() * km
            panel[f"sigma_{m}_vrp_smile"] = panel[f"sigma_{m}"].to_numpy() * km * s
    return panel
