# Changelog

Changes to the `pinnvol` code, newest first. Each entry names the commit it was made on top of,
so it can be matched to `git log`.

## 2026-10-13 — review fixes 2, 6 and 8

Base: commit `68ab371` plus the uncommitted A1/A2 work (`adjust` stage, `vol/adjusted.py`,
`configs/A1A2.yaml`). Not yet committed. Package version is still 0.1.0.

The numbering follows the code review of 13 October 2026. None of these changes alters a number
in `paper/main.tex`, which is built from `runs/main`.

### Fixed

**2. Pricing checkpoints were reused after the volatility inputs changed**
(`src/pinnvol/pipeline/pricing.py`)

- Before: the resume signature of `price_blocks/crank_nicolson.pkl` and of the quarterly
  Mode H / FFNN blocks held only settings (sample size, seed, grid, treatment names). Re-running
  `adjust` or `vol` with other settings and then `price` printed `resumed` and kept prices
  computed from the old sigmas.
- Now: each signature also holds a hash of the actual inputs (new helper `_fingerprint`).
  Crank-Nicolson hashes the contract columns and every sigma column of its subsample. Each
  Mode H / FFNN block hashes the same for its test rows, and the contract columns, `mid` and
  sigma columns of its training window.
- Side effect: checkpoints written before this change have no hash, so they are recomputed once
  on the next `price` run (`runs/A1A2/price_blocks`, `runs/E3_check/price_blocks`).

**6. Risk-premium multipliers averaged over mismatched days** (`src/pinnvol/vol/adjusted.py`)

- Before: in `vrp_multipliers` the numerator (ATM implied variance) was averaged over every
  window day and the denominator (model variance) only over the days the model had a value. A
  quote date without its own ATM IV got no multiplier at all, although the formula only needs
  earlier days.
- Now: both averages use the same days, the last `window` days on which both levels exist. A
  day without its own level takes the latest multiplier from the days before it. The module
  docstring states this.
- Effect on `runs/A1A2`: the only gap is the first day of the level table (2018-12-31, no model
  forecast). Multipliers change by at most 0.008 in 2019 and by at most 0.004 on the first four
  test dates (2 to 7 January 2020); from 8 January 2020 they are identical.

**8. Vega-weighted RMSE could be dominated by near-zero-vega options**
(`src/pinnvol/evaluation/metrics.py`)

- Before: `vega_weighted_rmse` summed `e² / vega`, which grows without bound as vega goes to
  zero, the opposite of what its docstring claimed.
- Now: the price error is converted with `max(vega, vega_floor)`, and the weight stays `vega`.
  New argument `vega_floor`, default 1.0 price unit per unit of volatility (one volatility point
  moves the price by less than 0.01). Above the floor the formula is unchanged.
- Effect on `runs/main`: 0.01% of the test options have vega below 1 (minimum 0.024), so
  `vw_rmse` moves by at most 0.012 volatility points (IV ATM, Black-Scholes: 4.608 to 4.596) and
  the ranking is unchanged. The bug was latent on this sample.

### Tests added

- `tests/test_price_stage.py::test_checkpoints_are_not_reused_after_the_inputs_change`
- `tests/test_vol.py::test_vrp_multiplier_averages_both_series_over_the_same_days`
- `tests/test_evaluation.py::test_vega_weighted_rmse_is_not_dominated_by_near_zero_vega`

Full suite: 32 passed (`uv run --with pytest python -m pytest`).

### To bring saved runs in line

`runs/A1A2` was produced before these fixes. To refresh it:

```bash
python -m pinnvol adjust   -c configs/A1A2.yaml
python -m pinnvol price    -c configs/A1A2.yaml
python -m pinnvol evaluate -c configs/A1A2.yaml
```

Review finding 1 is still open: `adjust` fails on a second run because `runs/A1A2/vol` already
exists without the base run's forecast files. Until it is fixed, move or delete `runs/A1A2/vol`
before re-running `adjust`.

### Still open from the review

1 (`adjust` cannot run twice), 3 (`KeyError` in the DM tests with a single treatment),
4 (Crank-Nicolson on NaN sigma), 5 (`min_periods` above a short `window`),
7 ("same contracts" sentence with NaN rows), 9 (bare `KeyError` on an unsupported horizon or
missing model), 10 (`git_dirty` ignores untracked files).
