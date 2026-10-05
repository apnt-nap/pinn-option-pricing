r"""Diebold-Mariano test on daily-aggregated pricing losses (Section 14).

Contracts quoted on the same day are strongly correlated, so the loss differential is
averaged within each day before testing. For treatments $A$, $B$ and the $N_t$ contracts
on day $t$:

$$
d_t = \frac{1}{N_t}\sum_{i\in t}\left[L(e_{A,i}) - L(e_{B,i})\right],\qquad
DM = \frac{\bar d}{\sqrt{\widehat{LRV}(d_t)/T}} \;\overset{a}{\sim}\; \mathcal N(0,1),
$$

with the Newey-West (Bartlett kernel) long-run variance. A negative statistic means $A$
has the lower loss. The Harvey-Leybourne-Newbold small-sample correction is applied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def newey_west_lrv(d: np.ndarray, lags: int) -> float:
    """Newey-West long-run variance of a series with Bartlett weights."""
    d = d - d.mean()
    T = len(d)
    lrv = d @ d / T
    for k in range(1, min(lags, T - 1) + 1):
        w = 1 - k / (lags + 1)
        lrv += 2 * w * (d[k:] @ d[:-k]) / T
    return float(lrv)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, dates: np.ndarray,
                    lags: int | None = None) -> dict[str, float]:
    """DM test of equal expected loss on daily-averaged differentials.

    Args:
        loss_a, loss_b: per-contract losses of the two treatments (same contracts).
        dates: quote date of each contract.
        lags: Newey-West lags; default $\\lfloor 4(T/100)^{2/9} \\rfloor$.
    """
    df = pd.DataFrame({"d": np.asarray(loss_a) - np.asarray(loss_b), "t": dates}).dropna()
    d = df.groupby("t")["d"].mean().sort_index().to_numpy()
    return diebold_mariano_daily(d, lags)


def diebold_mariano_daily(d: np.ndarray, lags: int | None = None) -> dict[str, float]:
    """DM test on an already daily-averaged loss differential series ``d`` (time order)."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 10:
        return {"dm": np.nan, "p_value": np.nan, "mean_diff": float(d.mean()) if T else np.nan, "days": T}
    h = lags if lags is not None else int(np.floor(4 * (T / 100) ** (2 / 9)))
    lrv = newey_west_lrv(d, h)
    dm = d.mean() / np.sqrt(lrv / T) if lrv > 0 else np.nan
    # Harvey, Leybourne and Newbold (1997) correction, compared with Student t(T-1).
    corr = np.sqrt((T + 1 - 2 * (h + 1) + (h + 1) * h / T) / T) if h + 1 < T else 1.0
    dm_hln = dm * corr
    p = 2 * stats.t.sf(abs(dm_hln), df=T - 1)
    return {"dm": float(dm_hln), "p_value": float(p), "mean_diff": float(d.mean()), "days": T, "lags": h}


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (Holm, 1979); NaNs are left out of the family."""
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    m = len(ok)
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def block_bootstrap_indices(n: int, reps: int, block: int, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap time indices, shape ``(reps, n)`` (Kunsch, 1989)."""
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]


def model_confidence_set(losses: pd.DataFrame, alpha: float = 0.10, block: int = 10, reps: int = 2000,
                         seed: int = 0) -> pd.DataFrame:
    r"""Model Confidence Set of Hansen, Lunde and Nason (2011), $T_{max}$ statistic.

    ``losses`` has one row per day and one column per model (e.g. the daily mean squared
    pricing error). At each step, with $\bar d_{i\cdot} = \bar L_i - \frac1m\sum_k \bar L_k$ and
    its block-bootstrap standard error, the model with the largest $t_{i\cdot}$ is eliminated
    and the test of equal predictive ability gives $p = \Pr^*(T^*_{max} \ge T_{max})$. Each
    model's MCS p-value is the largest elimination p-value up to its own elimination (the
    last survivor gets 1). The $(1-\alpha)$ MCS is the set of models with MCS p-value $\ge \alpha$.

    Returns one row per model: ``mcs_pvalue``, ``in_mcs``, ``elimination_order`` (1 = first
    eliminated; the survivor gets the largest number) and ``mean_loss``.
    """
    L = losses.dropna(axis=0, how="any")
    names = list(L.columns)
    X = L.to_numpy(dtype=np.float64)
    T = len(X)
    idx = block_bootstrap_indices(T, reps, block, seed)
    mean = X.mean(0)
    boot = X[idx].mean(1)  # (reps, m) bootstrap means of each model's loss
    alive = list(range(len(names)))
    pvals: dict[int, float] = {}
    order: dict[int, int] = {}
    running, step = 0.0, 0
    while len(alive) > 1:
        a = np.array(alive)
        d = mean[a] - mean[a].mean()
        d_star = boot[:, a] - boot[:, a].mean(1, keepdims=True)
        se = np.sqrt(np.mean((d_star - d) ** 2, axis=0))
        se = np.where(se > 0, se, np.inf)
        t = d / se
        t_max = t.max()
        t_star = ((d_star - d) / se).max(1)
        p = float(np.mean(t_star >= t_max))
        running = max(running, p)
        worst = int(a[np.argmax(t)])
        step += 1
        pvals[worst], order[worst] = running, step
        alive.remove(worst)
    pvals[alive[0]], order[alive[0]] = 1.0, step + 1
    out = pd.DataFrame({"model": names, "mean_loss": mean, "mcs_pvalue": [pvals[i] for i in range(len(names))],
                        "elimination_order": [order[i] for i in range(len(names))]})
    out["in_mcs"] = out["mcs_pvalue"] >= alpha
    return out.sort_values("elimination_order", ascending=False).reset_index(drop=True)
