# Project concept vs the project today

**Old document:** `ds/GS2-ProjectConcept.pdf` — "Senior Project GS2-2026, Project Concept", August 2026,
7 pages (cover, abstract, introduction 1.1–1.4, a five-stage framework diagram, a conclusion box).
**Compared with:** `code/paper/main.tex` (commit 46dca18), `code/docs/proposal_update_v3.md` and
`code/IMPROVEMENT_PROPOSAL.md`.
**Written:** 10 October 2026. Nothing else was changed.

**About the file itself.** The PDF in `ds/` has the same text, word for word, as the
`GS2-ProjectConcept.pdf` already in the project folder. Only the PDF export differs (a different
renderer version), so there is no new or revised concept here: it is the same August concept.

**Verdict.** The project still answers the concept's question, with the same title, market, model and
benchmarks. Nothing in the concept was abandoned. The changes are: the design became much more
specific, the comparison grew from three volatility inputs to seven, and **three things the concept's
framework promised are not in the paper yet** (PDE residual, inference speed, R² in the tables).

Rating used below: **Improvement**, **Neutral**, or **Tell advisor** (a promise not yet met, or a
design decision that changes what a result means).

---

## 1. Title, authors, date

| | Concept (August 2026) | Now | Rating |
|---|---|---|---|
| Title | Effect of the Volatility Forecasting Method (GARCH, LSTM, and Implied Volatility) on the Pricing Accuracy of a Physics-Informed Neural Network for European Options | Identical | Neutral |
| Authors | Chanapa Muangmoon, Kullatida Sukreeta, Atipath Napatthanatorn, Korakorn Hawira | Same four, same order | Neutral |
| Advisor | "Dr. Gun Srijuntongsir" | "Dr. Gun Srijuntongsiri" | **Tell advisor**: the two spellings differ by the final "i". The concept's looks cut off; confirm which is right. |
| Document type | 7-page concept | 22-page paper with results | — |

## 2. Research question and objectives

| | Concept | Now | Rating |
|---|---|---|---|
| Main question | How does the choice of volatility forecasting method (GARCH, LSTM or implied volatility) affect the pricing accuracy of a PINN for European options? | Identical wording | Neutral |
| Second question | Stated only inside the problem statement: is the physics loss more robust to a bad volatility estimate, or does it pass the error on? | Now an explicit second question, and answered: it passes the error on | Improvement |
| Expected outcome | "A clear ranking of the three volatility inputs, and the market conditions under which each performs best" | Ranking delivered, with one caveat: **GARCH vs LSTM is not statistically different** overall, so the ranking is clear only for implied volatility against the other two | **Tell advisor**: the ranking is less clean than the concept expected |
| "Conditions under which each wins" | Promised | Partly in the paper (moneyness, maturity, regime tables). The sharper result — LSTM better in calm markets, GARCH better in the COVID crash, both significant — exists in the Phase 1 outputs but is **not in the paper** | **Tell advisor** / worth adding |

## 3. Hypotheses

| | Concept | Now | Rating |
|---|---|---|---|
| Hypotheses | None stated | Six (H1–H6), with a status table. H1 supported; H2 supported for moneyness; H3 half supported; H4 not supported; H5 partly supported; H6 not yet tested | Improvement |
| Extra hypothesis | — | H7 and sub-question SQ8 exist in `proposal_update_v3.md` (smile and risk-premium adjustments) but are not run and are no longer named in the paper | Neutral, pending items A1/A2 |

## 4. Data

| | Concept | Now | Rating |
|---|---|---|---|
| Underlying | S&P 500 index, one liquid underlying | Same (SPX) | Neutral |
| Option type | European calls and puts | Same, narrowed to **standard monthly, AM-settled** options, 7–180 days to expiry, strikes within ±20% of the forward | Neutral; a scope narrowing to state |
| Source | Not named | OptionsDX end-of-day files | Neutral (v3 notes it was chosen over costlier vendors) |
| Period | Not stated | 2012–2023; training 2012–2018, validation 2019, test 2020–2023 | Improvement |
| Split | "Train/test split" | Train / validation / test, all forecasts walk-forward with no look-ahead | Improvement |
| Risk-free rate | US Treasury rate | FRED Treasury yields at 1, 3, 6, 12 months, interpolated | Neutral |
| Dividend yield | Listed as a data input | **Not from data**: implied from put–call parity for each date and expiry | Neutral; mention as a method choice |
| Implied volatility | Inverted from quotes | Recomputed from mid prices; the vendor's values are not used | Improvement |
| Data problem found | — | The vendor dates monthly expiries on Thursday until August 2016; fixing it recovered 16% of the panel. Two small leftovers are documented (956 stray options; April 2014 missing) | Improvement, and a contribution |

## 5. Volatility methods

| | Concept | Now | Rating |
|---|---|---|---|
| Number of inputs | Three: GARCH(1,1), LSTM, implied volatility | Seven compared, plus one oracle bound | Improvement |
| GARCH | GARCH(1,1) on log returns | Same, refitted monthly on an expanding window, with a maturity-matched forecast | Neutral |
| LSTM | Trained on returns and realised volatility | Same idea: 1 layer, 32 units, 60-day window, QLIKE loss, 5 seeds, quarterly refits | Neutral |
| Implied volatility | One input, "inverted from option quotes" | **Split in two and lagged one day**: an at-the-money term structure, and a full smile surface. Same-day versions are kept only as reference bounds | **Tell advisor**: this changes what "implied volatility" means in the comparison. The lag avoids using the price being predicted; the surface input carries strike information the other inputs cannot |
| Baselines | None | HAR-RV and 21-day historical volatility added | Improvement |
| Forecast validation | Scored against realised volatility (MSE, QLIKE) before use | Done, plus the Mincer–Zarnowitz regression | Improvement |
| Outcome | Expected a ranking of three | Implied volatility wins clearly; **the LSTM is the weakest** of the three and was the best in the validation year | **Tell advisor**: a negative result for the LSTM, tied to this configuration |

## 6. PINN design

| | Concept (framework diagram) | Now | Rating |
|---|---|---|---|
| Inputs | S, t, K, T, r, σ | Dividend yield q added. The network actually sees two transformed inputs (forward log-moneyness and σ√τ); the PDE is still enforced in the original variables | Improvement (the raw inputs stalled at about 16 points of error) |
| Network | Fully connected | Same: 5 hidden layers × 64 tanh units | Neutral |
| Loss | PDE + terminal + boundary + data, as one weighted sum | Same four terms, **but used in two modes**: a physics-only network (no data term), which gives the headline results, and a hybrid that adds the data term with one weight, λ = 0.1 | **Tell advisor**: the concept's diagram shows one PINN that also fits market prices. The main results now come from a PINN that never sees market prices |
| Loss weights | Unspecified | Fixed at (1, 10, 1); adaptive weighting was built and switched off; residual down-weighted near expiry | Neutral |
| Boundary conditions | "Enforces the domain boundaries" | Dirichlet far-field conditions; puts priced through put–call parity | Neutral |
| Training | Unspecified | One network trained once over a range of σ, r, q and shared by every volatility input (10,000 Adam steps, then L-BFGS; Sobol collocation points). One seed | Neutral; matches "the same PINN for each forecast" |
| Governing equation | Black–Scholes, constant per-contract volatility; Heston, American and exotic options left out | Same | Neutral |

## 7. Benchmarks and metrics

| | Concept | Now | Rating |
|---|---|---|---|
| Analytical Black–Scholes | Yes | Yes, on every option | Neutral |
| Crank–Nicolson | Yes | Yes, but on a **random 2,000-option subsample** only | Neutral; state the subsample |
| Plain feed-forward network | Yes | Yes, for the four main inputs only | Neutral |
| RMSE, MAE, MAPE | Yes | Yes | Neutral |
| **R²** | Yes | Computed (in `runs/main/metrics_market.csv`) and listed in the method section, but **no table in the paper shows it** | **Tell advisor** / easy to add |
| **PDE consistency** (mean squared residual of the Black–Scholes operator) | Yes | **Not reported.** The paper shows the PINN's error against the exact formula instead (0.31–0.37 points). The training log holds a final weighted residual loss of 1.6×10⁻⁶ | **Tell advisor**: replaced by a different, arguably stronger check; add one sentence or the residual figure |
| Added metrics | — | Bias, share of prices inside the bid–ask spread, implied-volatility RMSE, bootstrap confidence intervals | Improvement |

## 8. Evaluation design

| | Concept | Now | Rating |
|---|---|---|---|
| Stratification | By moneyness (ITM / ATM / OTM) and time to maturity | Five forward-moneyness buckets and four maturity buckets; **market regimes added** (calm, COVID crash, 2022 bear market). Not labelled ITM/ATM/OTM, and the call/put split is computed but not shown | Improvement; relabel if the advisor expects ITM/ATM/OTM |
| Significance | Diebold–Mariano on paired pricing errors | Done, on daily averages, with Newey–West variance, a small-sample correction and Holm adjustment over 21 pairs. Engine-vs-engine tests added on 10 October | Improvement |
| **Computational cost** (training time and inference latency) | Yes | **Half delivered.** Stage runtimes are reported (PINN training 384 s). **Inference latency is not measured**, and no speed comparison with Black–Scholes or Crank–Nicolson exists | **Tell advisor**: a promised item not delivered |
| Greeks | Not promised as a result; cited as a PINN advantage | Same: mentioned, not evaluated, listed under limitations | Neutral |

## 9. Scope: added and dropped

**Added since the concept**
- Hypotheses H1–H6 and a status table.
- Four more volatility inputs and an oracle bound.
- Hybrid PINN as a separate mode, with five seeds.
- Market-regime analysis.
- Bootstrap confidence intervals and multiple-testing control.
- The vendor expiry-dating fix.
- A written paper with figures, and a reproducible five-stage pipeline with tests.

**Promised in the concept, not yet in the paper**
1. PDE residual as a reported consistency measure.
2. Inference latency (and so the "speed" argument for PINNs).
3. R² in the results tables.
4. "The conditions under which each input performs best", in full: the calm-market and crash results for GARCH vs LSTM are computed but not written up.

**Dropped:** nothing. Heston, American and exotic options were already out of scope in the concept.

**Claims that changed tone**
- The concept expected the PINN to offer "speed and theoretical consistency". The paper's finding is
  that, in a Black–Scholes setting, the PINN adds nothing to pricing accuracy over the closed form:
  it reproduces it to 0.3 points and passes the volatility error straight through.
- The concept said existing studies assume "a single constant historical volatility". The paper now
  cites three such studies; those citations still need checking.

## 10. Timeline and deliverables

The concept contains **no timeline, milestones or deliverable list**. Its only statement is the
"end-to-end deliverable": a documented, reproducible codebase and a comparative evaluation. Both
exist. The follow-up plan (items A1–W1, six phases) lives in `code/IMPROVEMENT_PROPOSAL.md`; Phase 1
is done, and A1, A2, A3, A4, C2, D1 and W1 are still proposed.

---

## What to mention to the advisor

1. **Implied volatility is now two inputs, both lagged one day** (at-the-money and full surface).
   The surface is the clear winner partly because it carries strike information the forecasts
   cannot.
2. **The headline PINN never sees market prices.** The concept's diagram had one PINN with a data
   term; the data term now lives only in a separate hybrid run at one weight (λ = 0.1), where it
   changes errors by at most 3.3%.
3. **The main answer is "the solver does not matter, the input does".** The PINN matches
   Black–Scholes to 0.3 points, so it neither helps nor hurts.
4. **GARCH and LSTM are not significantly different overall**, and the LSTM did worst in the test
   period. The expected three-way ranking is really "implied volatility, then the rest".
5. **Three promised evaluation items are missing or partial:** the PDE residual, inference latency,
   and R² in the tables.
6. **Data choices made since the concept:** OptionsDX 2012–2023, standard monthly options only,
   dividend yield implied from put–call parity, and the Thursday expiry-dating fix.
7. **Seven inputs instead of three**, with HAR and historical volatility as baselines.
8. **The advisor's surname** is spelled differently in the concept and in the paper.
