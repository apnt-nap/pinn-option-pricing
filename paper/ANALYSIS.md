# Review of `paper/main.tex`

**Paper:** *Effect of the Volatility Forecasting Method (GARCH, LSTM, and Implied Volatility) on the
Pricing Accuracy of a Physics-Informed Neural Network for European Options*
**Reviewed:** 7 October 2026, against `runs/main` (commit 7dcead9) and `reports/paper_figures/`.
**Scope:** `main.tex` (859 lines), `references.bib` (43 entries), `figures/` (10 PDFs).
No source file was changed. Line numbers are those of `main.tex`.

**Sources used for the number checks:** `metrics_market.csv`, `metrics_vs_bs.csv`, `metrics_stratified.csv`,
`metrics_mode_h_seeds.csv`, `dm_tests.csv` (Holm adjustment recomputed here), `vol_forecast_metrics.csv`,
`treatment_inputs.csv` and `prepare_log.csv` in `runs/main`, plus `table_main_results.csv`,
`fig7_dm_test_matrix.csv` and `reports/panel_by_year.csv`.

---

## 0. Verdict in brief

The paper is in good shape. It is well organised, the main argument is clear, and almost every number
I checked matches the run outputs exactly, about 120 values in all. The headline result is fully
supported by the data: the volatility input, not the solver, drives pricing error. The main
problems are not wrong numbers but:

- **(a) Overstated hypotheses.** Two hypotheses are marked "Supported" on weaker evidence than the
  wording implies (H5, partly H2).
- **(b) Engine comparisons without a test.** Several "indistinguishable" or "better" claims between
  engines rest only on overlapping confidence intervals.
- **(c) Unequal IVRMSE samples.** The PINN's IVRMSE is computed on a smaller subsample than
  Black–Scholes.
- **(d) A data-dating claim the panel contradicts.** `panel_by_year.csv` does not fully agree with
  the Thursday-expiry dating story in Section 3.2.
- **(e) Missing pieces.** Several sections are absent, and there are a few LaTeX and notation defects.

| Severity | Count |
|---|---|
| Critical | 4 |
| Important | 12 |
| Minor | 17 |

---

## 1. Structure and flow

The order is standard and works well: Introduction → Related work → Data → Method → Setup →
Results → Discussion → Limitations → Conclusion, followed by the availability statement and two
appendices.

**What works**
- The research question (l.106–110) is stated once and answered directly in the Discussion
  ("The solver is not the bottleneck", l.701–708). That link is the paper's strongest structural feature.
- The Results build logically:
  1. The solver is accurate.
  2. The input dominates.
  3. Where the input matters (moneyness, maturity, regime).
  4. Why (forecast accuracy compared with pricing accuracy).
  5. Significance.
  6. Hybrid and data-only controls.
  7. A hypothesis scorecard.
- The Limitations section is honest and specific.

**Suggested changes**
1. **Hypotheses are introduced too late and too briefly.** Section 4.6 (l.399–406) lists H1–H6 with
   only "following the revised research proposal". Either move them to the end of the Introduction
   with one sentence of motivation each, or add a short paragraph tying each one to a
   sub-question. H7 and "SQ8" appear only in the Conclusion (l.776) and are never defined. Either
   define them in 4.6 or drop the labels.
2. **The data-dating issue is listed as a contribution (l.124–126)** yet sits inside Data. That
   is fine, but it should be reconciled with the panel counts first (see §3.4).
3. **Results 6.5 (forecast accuracy) would read better before 6.3–6.4.** It explains *why* the
   biases arise, and the moneyness and regime sections refer back to it (Figure 6 is cited in
   6.4 before its own subsection).
4. **The Discussion repeats Results numbers** (for example "about 20 index points", l.735). That
   is acceptable, but "Physics versus data" (l.727–730) needs a test result behind it (see §2).
5. **Appendix B (hyperparameters)** has no `\label` and is never referenced in the text. Add a
   pointer from Section 5.

---

## 2. Are the claims backed by the results?

### Abstract (l.49–73)

| Claim | Evidence | Verdict |
|---|---|---|
| 1,993,333 options on 992 days, 2020–2023 | `metrics_market.csv` n; `dm_tests.csv` days = 992; `panel_by_year` 2020–23 sums to 1,993,333 | ✅ |
| PINN vs analytical BS RMSE 0.31–0.37 for every input | `metrics_vs_bs.csv` pinn_p: 0.310 (IV surface) to 0.370 (HV 21d) | ✅ |
| Market RMSE 7.29 / 23.37 / 33.44 / 36.21 | `metrics_market.csv` pinn_p | ✅ |
| Both IV inputs beat GARCH, HAR, LSTM at p < 10⁻⁹ | Holm over 21 pairs: weakest of these is IV ATM vs LSTM, 9.4×10⁻¹⁰ | ✅ but marginal: with 28 pairs (oracle included) it becomes 1.1×10⁻⁹. Say "p < 10⁻⁸" for safety |
| GARCH vs LSTM not significant after correction | raw p = 0.029, Holm p = 0.147 | ✅ |
| Forecast inputs underprice by about 20 points | biases −19.6 / −21.1 / −19.1 (GARCH, LSTM, HAR); HV −13.2 | ✅ for GARCH, HAR and LSTM; HV is a forecast-based input too, so say "GARCH, HAR and LSTM" |
| Strongest in the OTM put wing and at long maturities | stratified: K/F 0.80–0.97 and 120–180 d are the largest buckets | ✅ |
| LSTM best forecaster in 2019, worst in test | QLIKE 0.231 (best) → 0.932 (worst) | ✅ |
| LSTM pricing error doubles GARCH in the 2020 crash | 74.7 / 37.7 = 1.98 | ✅ |
| Hybrid reduces errors "by at most 3%" | GARCH −3.3%, LSTM −3.2%, IV ATM −1.7%, IV surface +0.5% | ⚠️ "at most 3%" is slightly wrong. Use "by about 3% or less" or "by at most 3.3%" |
| "The physics-informed loss propagates rather than absorbs volatility error" | PINN ≈ BS for every input (differences ≤ 0.1 points) | ✅ |

### Hypotheses (Table `tab:hyp`, l.679–696)

| H | Paper status | My assessment |
|---|---|---|
| **H1** input affects error | Supported | ✅ Strongly supported (7.3 → 42.6; 16 of 21 Holm-significant pairs). |
| **H2** relative performance differs by moneyness and maturity | Supported | ✅ for moneyness: the IV ATM vs GARCH ranking actually reverses for K/F > 1.03 (22.5 vs 19.3; 25.8 vs 12.8). ⚠️ for maturity: the *ranking* is the same in every maturity bucket and only the *gap* changes. Say so explicitly. |
| **H3** IV ATM beats GARCH and LSTM, most at short maturity | First part supported; maturity part rejected | ✅ Correct. IV ATM advantage over GARCH: 10.8 − 8.9 = **1.9** points at 7–30 d against 48.2 − 31.9 = **16.3** at 120–180 d. Note that the same holds in relative terms (18% vs 34%), so the rejection is not just a vega-scaling artefact. Worth one sentence. |
| **H4** LSTM helps in changing regimes | Not supported | ✅ Correct (crash 74.7 vs GARCH 37.7). |
| **H5** forecast ranking differs from pricing ranking | Supported (indicative) | ❌ **Not supported as worded.** Ranking by test QLIKE is IV ATM < GARCH < HAR < HV < LSTM; by pricing RMSE it is IV ATM < GARCH < HAR < LSTM < HV. The orders are identical except for the last two places. What the evidence does show is that the **size** of the gap differs (QLIKE +6% vs RMSE +43%) and that biases are systematically negative. Either restate H5 (as "the pricing gap is much larger than the forecast gap") or mark it "Partly supported: magnitudes differ, ranking does not". Also, the IV surface is missing from the forecast table, so the ranking comparison excludes the best input. |
| **H6** gap shrinks as λ grows | Not yet tested | ✅ Honest. One λ value cannot test a trend. |

### Other claims in the body

- **"Black–Scholes, PINN and hybrid are statistically indistinguishable — their confidence intervals overlap" (l.463–465).**
  ⚠️ Overlapping marginal CIs are not a test. These are paired predictions on identical options,
  so a paired DM test between engines (BS vs PINN-P, PINN-P vs PINN-H, PINN vs FFNN) is the right
  tool. With about 2 million paired options, a 1.1-point hybrid gain may well be significant. Run
  the tests or reword to "differ by less than 0.1 points (PINN vs BS) and 1.1 points (hybrid)".
- **"The solver contributes about 1–5% of the error" (l.464).** ⚠️ This divides solver RMSE by total
  RMSE (0.31/33.4 to 0.31/7.29). Errors add roughly in quadrature, and the actual change in market
  RMSE from BS to PINN is ≤ 0.06 points (< 0.5%). Rephrase as "solver error is 0.3 points against
  total errors of 7–43 points".
- **"For every engine the ranking is the same" (l.459–461).** ✅ True for point estimates, including
  CN and FFNN. But for the FFNN, IV surface vs IV ATM is not significant (DM p = 0.33, 20.2 vs 21.6).
  Add "(not significant for the FFNN)".
- **FFNN "slightly better" than the PINN (l.663–665).** ✅ The numbers are right (29.3 vs 33.4, 32.0 vs
  36.2, 21.6 vs 23.4). The paper says "with wide confidence intervals", but it should say plainly
  that the difference is **not tested**. The CIs overlap heavily (GARCH: FFNN [24.1, 35.9] vs PINN
  [31.5, 35.4]). The fairer comparison is FFNN against the **hybrid** PINN, since only those two
  see market data. A confound is also unacknowledged: the FFNN uses 50,000 quotes and 3,000 steps,
  while the hybrid uses 20,000 quotes and 1,500 steps.
- **"FFNN isolates what the physics adds" (l.372).** ⚠️ Overclaimed for the reason above. Its
  training budget and data differ from the hybrid's.
- **Contribution 3: "the PINN neither amplifies nor absorbs volatility error" (l.122–123).** ✅ Supported.
- **Introduction: PINNs are "evaluated instantly" and yield Greeks by AD (l.91–92).** ⚠️ Neither is
  measured. Either soften ("can be") or cite, and point to the Limitations.
- **"HV fails … after the crash (RMSE 127.6, bias +82.8)" (l.563–564).** ⚠️ Those numbers are for the
  `covid_crash` regime (19 Feb – 30 Apr 2020), i.e. *within* the defined crash window, in its
  later part. Say "late in the crash window" or report a separate post-crash window.
- **Discussion, "GARCH forecasts realised variance almost as well as IV ATM" (l.715–716).** ✅ QLIKE
  0.657 vs 0.621, RMSE (vol) 0.111 vs 0.110. Fine.
- **Conclusion: "the LSTM loses because it adapted too slowly" (l.768–769).** ✅ Consistent with the
  crash bias −58.0 and MZ slope 1.20. Note that the LSTM's MZ R² is only 0.023 in the test period
  (GARCH 0.181), which is stronger evidence and could be reported.

---

## 3. Number-by-number consistency

✅ = matches the run output after rounding. Every item below was checked against the files named.

### 3.1 Main table (`tab:main`, l.467–490) against `table_main_results.csv` and `metrics_market.csv`
All 22 RMSE cells and all 22 CIs match exactly, including IV surface 7.28/7.29/7.33/20.22, IV ATM
23.42/23.37/22.97/21.57, GARCH 33.50/33.44/32.35/29.34 and LSTM 36.27/36.21/35.07/32.03 ✅.
GARCH PINN CI [31.53, 35.42] and LSTM [33.25, 39.76] ✅.
Oracle row: BS 0.19, PINN 0.37, CN 0.008 ✅.

### 3.2 Extra measures (`tab:main-extra`, l.500–517)
RMSE, MAE, bias, MAPE and in-spread values all match `metrics_market.csv` (pinn_p) ✅.
**Issue (important):** the IVRMSE column is computed only on options whose PINN price is
invertible. That covers 90.6% (GARCH), 90.7% (LSTM), 91.8% (IV ATM), 98.8% (IV surface) and 87.1%
(HV) of options, against 99.7–99.98% for analytical BS (`iv_invertible`). As a result the PINN's
IVRMSE (GARCH 7.82) is *lower* than BS's (9.09) for the same input. That is a sample artefact, not
a PINN advantage. Either report IVRMSE on the common invertible subset or add the invertible share
and a footnote.

### 3.3 Text numbers
| Location | Value(s) | Source | Status |
|---|---|---|---|
| l.442–443 | Mode P MAE 1.06e-4, RMSE 1.35e-4, max 4.06e-4 of strike | `pinn_mode_p.json` (not opened in detail) | not cross-checked |
| l.444–447 | PINN vs BS 0.31–0.37; CN 0.006–0.008; hybrid 0.89–2.69; FFNN 19–52 | `metrics_vs_bs.csv` | ✅ |
| l.461–462 | −78% GARCH → IV surface | (33.44 − 7.29)/33.44 = 78.2% | ✅ |
| l.521–523 | biases −19.6/−21.1/−19.1/−7.3/+0.6; mean σ 17.4/16.8/19.8/23.3% | `metrics_market`, `treatment_inputs` | ✅ |
| l.534–538 | K/F 0.80–0.90: GARCH 37.3, LSTM 38.7, IV surface 5.3, bias ≈ −30; IV ATM 11.9 ATM; +18.7 to +20.6 for K/F > 1.03 | `metrics_stratified` | ✅ |
| l.540–541 | GARCH 10.8 → 48.2; IV surface 5.1–7.9 | `metrics_stratified` | ✅ |
| l.355–356, 751–752 | clipping ≤ 0.9% HV, ≤ 0.03% main inputs | `treatment_inputs.csv` (0.88%, max 0.029%) | ✅ |
| Table `tab:regime` | all 16 RMSE (bias) cells and option counts | `metrics_stratified` regime rows | ✅ |
| l.560 | calm forecasts 22.2–22.9 | GARCH 22.9, LSTM 22.2, HAR 22.8 | ✅ |
| l.565 | 2022: GARCH, HAR, LSTM underprice by 26–28 | −25.8, −28.2, −26.4 | ✅ (rounded) |
| Table `tab:vol` | all 30 cells | `vol_forecast_metrics.csv` h = 21 | ✅ |
| l.597 | GARCH pricing RMSE 43% higher than IV ATM | 33.44/23.37 = 1.431 | ✅ |
| l.642–646 | DM −10.5, −27.7; GARCH–HAR Holm 0.011; GARCH–LSTM DM −2.18, raw 0.029, Holm 0.15; HV p < 0.005 | `dm_tests.csv`, Holm recomputed over 21 pairs (matches `fig7_dm_test_matrix.csv`) | ✅ Signs are flipped relative to the CSV (row = IV input); consistent with the Figure 7 convention |
| l.658–660 | hybrid 33.44 → 32.35, 36.21 → 35.07, 23.37 → 22.97; seeds GARCH 32.13–32.67; IV-surface outlier 7.87 vs 7.29–7.31 | `metrics_mode_h_seeds.csv` | ✅ |
| Table `tab:hyp` H3 | 1.9 at 7–30 d, 16.3 at 120–180 d | stratified | ✅ |
| Table `tab:sample` | options 971,523 / 319,468 / 1,993,333; days 1,753 / 247 / 992 | `panel_by_year.csv`, `prepare_log.csv` (total 3,284,324) | ✅ for counts; other rows (spread, medians, r/q) not cross-checked because they need `panel.pkl` |
| Table `tab:cleaning` | removals sum with kept to 30,149,694; kept 48.78% | arithmetic | ✅ |
| App. A l.830–833 | 4,474,256 → 3,284,324 by step | `prepare_log.csv` | ✅ (3,284,338 → 3,284,324 for 14 IV failures ✅) |
| l.392 | Newey–West lags = 6 | ⌊4(992/100)^{2/9}⌋ = 6 | ✅ |
| l.410 | PyTorch 2.14.1 | `requirements-lock.txt` | ✅ |
| l.414 | "test suite of 20 checks" | 29 `def test_` functions under `tests/` | ⚠️ Recount; maybe 20 files or groups |

### 3.4 Data-dating claim (critical to reconcile)
Section 3.2 (l.190–199) and Contribution 4 (l.124–126) say the vendor dated **every** monthly
expiry on Thursday until August 2016, so a third-Friday filter "discards every monthly before
September 2016". But:
- the same paragraph says the first run's panel **started on 22 June 2015**; and
- `reports/panel_by_year.csv` ("before" column, i.e. third-Friday-only) shows **14,473 options in
  2015 and 77,833 in 2016** surviving the old filter.

So some 2015–16 monthlies were already Friday-dated. In addition, the correction adds options in
**2021 (19,416)** and **2022 (35,131)**, but only April 2019 and April 2022 are named as Good-Friday
months. The 2021 difference is unexplained. Fix the wording to match the data (for example "until
mid-2015, and intermittently until August 2016"), and give the per-year differences in a footnote or
the appendix.

### 3.5 Captions
All 10 figure captions are consistent with `CAPTIONS.md` and the CSVs. The Figure 7 caption
(l.651–652) should also say that the oracle input is excluded, as `CAPTIONS.md` does. Figure 1's
caption should state which engines appear: the FFNN is in the table, but is it in the figure?

---

## 4. Gaps and missing sections

| # | Gap | Where it should go | Severity |
|---|---|---|---|
| G1 | **Greek / hedging accuracy.** Promised as a PINN benefit (l.91–92) but never measured. At minimum, report delta, gamma and vega error against BS on the test set; ideally a delta-hedging P&L by input. | New 6.x or limitation | Important |
| G2 | **Speed vs BS and Crank–Nicolson.** The Introduction motivates PINNs by speed (l.86, 91); runtime is given per stage but not per-option inference time vs closed form and CN. | 6.1 / Table `tab:runtime` | Important |
| G3 | **Smile-adjusted and risk-premium-adjusted inputs (A1, A2; H7/SQ8).** They are the natural test of the paper's own explanation (risk premium + skew) and are currently only future work. Without them, "IV wins because of the VRP and the skew" is an interpretation, not a result. | Results or clearly marked future work | Critical (for the causal claim in Discussion and Conclusion) |
| G4 | **λ sweep (A4) for H6.** H6 cannot be evaluated with one λ. | Results 6.7 | Important |
| G5 | **Robustness:** weekly SPXW options, GJR-GARCH (implemented, l.748–749), alternative windows or splits, other block lengths for the bootstrap. | New "Robustness" subsection or appendix | Important |
| G6 | **PINN ablation:** canonical inputs vs raw inputs, terminal weight 10 vs 1, residual weight ρ, kink sampling, L-BFGS on or off, Mode P seeds. Several design choices are justified with one-line anecdotes (l.319–320, 342–343). | Appendix | Important |
| G7 | **Data-licence / ethics / AI-assistance statement.** The availability section notes the OptionsDX licence, but there is no ethics or conflict-of-interest line. Many venues now also require disclosure of AI-assisted code or writing; the repository branch name suggests one applies. | Back matter | Important |
| G8 | **OptionsDX Thursday-expiry quirk.** Present (Section 3.2), but it needs reconciling with the panel counts (§3.4) and a short appendix table of per-year effects. | 3.2 + App. A | Critical (consistency) |
| G9 | **No PINN option-pricing literature cited.** The Gap paragraph (l.100–104, 167–169) claims that "PINN pricing studies fix σ" without citing a single PINN-for-options paper. This is the paper's central novelty claim. | Related work | Critical |
| G10 | **Model confidence set** (mentioned, l.753–755). | Results or limitation | Minor |
| G11 | **Author contributions and Acknowledgements** are placeholders (l.790–796). | Back matter | Important (must be done before submission) |
| G12 | **Reproducibility:** the repository link points to a working branch (l.787–788). Use a tagged release or archive DOI (e.g. Zenodo) and the commit hash 7dcead9. | Availability | Minor |

---

## 5. References

**Counts:** 43 entries; 40 cited; **0 cited-but-missing** keys (natbib will not produce "?").

**Listed but never cited (3):** `hull2018options`, `windcliff2004analysis` and `cboe2019vix`. Either cite
them or remove them. Windcliff et al. would fit naturally next to the Dirichlet far-field
condition (l.262–264) or Crank–Nicolson (l.366). The VIX white paper could support the "30-day ATM
IV" calm-regime definition.

**Entry-by-entry check.** I checked every entry against my own knowledge of these standard
references, not against publisher databases (no web lookup was made). Treat this as a screen and
confirm each DOI on Crossref before submission.

| Key | Assessment |
|---|---|
| black1973pricing, merton1973theory, heston1993closed, raissi2019physics, karniadakis2021physics, han2018solving, sirignano2018dgm, hutchinson1994nonparametric, wang2021understanding, engle1982autoregressive, bollerslev1986generalized, glosten1993relation, hochreiter1997long, kim2018forecasting, corsi2009simple, andersen1998answering, christensen1998relation, poon2003forecasting, carr2009variance, bollerslev2009expected, bakshi1997empirical, dumas1998implied, patton2011volatility, diebold1995comparing, harvey1997testing, newey1987simple, holm1979simple, hansen2011model, kunsch1989jackknife, rannacher1984finite, liu1989limited, glorot2010understanding, kingma2015adam | Authors, year, venue, volume, issue and pages agree with my recollection. No red flags. |
| ruf2020neural | Venue and year look right (J. Computational Finance 24(1), 2020); **medium confidence on pages 1–46**. Verify. |
| windcliff2004analysis | J. Computational Finance 8(1), 2004, 65–92: **medium confidence**. Uncited anyway. |
| sobol1967distribution | Venue right; **medium confidence on pages 86–112**. The `Sobol'` apostrophe may sort or print oddly; consider `{Sobol'}`. |
| mincer1969evaluation | Book and pages look right; the editor field (Mincer) is plausible. Verify. |
| crank1947practical | Content right, but in 1947 the journal was *Proceedings of the Cambridge Philosophical Society*. The "Mathematical" prefix dates from 1975. Cosmetic. |
| paszke2019pytorch | Correct venue (NeurIPS 32). Add pages 8024–8035 and list all authors or use `and others` consistently. |
| hull2018options | Correct (10th ed., Pearson, 2018). Uncited. |
| cboe2019vix | Vague (no URL). Uncited. |
| optionsdx, fred | Data citations; fine. Consider adding series IDs to the text for FRED (already in the title). |

**General:** no entry has a DOI. Add DOIs to all journal articles. The header comment in the `.bib`
file (l.1–3) admits the entries were written from memory; remove it before submission.

**Advisor surname:** `main.tex` l.39 uses **"Srijuntongsiri"**, and that is the only spelling
anywhere in the project. To my knowledge it is the correct spelling of Dr. Gun Srijuntongsiri's
surname at SIIT; "Srijuntongsir" (without the final *i*) looks like the truncated form mentioned in
`paper/README.md`. **Confirm with the advisor** and keep "Srijuntongsiri" unless told otherwise.

---

## 6. Writing clarity and LaTeX issues

### LaTeX defects
1. **Broken reference to the availability section (l.416 → l.783).** `\label{sec:availability}` sits
   after a starred `\section*`, which does not step the counter. `\ref{sec:availability}` therefore
   prints the number of the last counted section (8, the Conclusion). Fix: write "the Data and code
   availability statement" in words, or use `\hyperref[sec:availability]{…}`.
2. **Appendix B table has no `\caption` label**, and Appendix B is never referenced.
3. **All floats use `[t]`.** With 10 figures and 6 tables in Section 6, several floats will drift
   pages away from their text; check `main.pdf` and consider `[tbp]` or `\FloatBarrier`
   (`placeins`).
4. **`\usepackage[utf8]{inputenc}`** is redundant with modern LaTeX; harmless.
5. **A long line inside the Mode H paragraph (l.361)** suggests a late edit; check that the
   sentence still reads well.
6. **Table `tab:main` caption.** It says the FFNN and hybrid were "run for the four main inputs
   only". Explain the "–" cells in a table note instead of the caption.

### Notation consistency
1. **The symbol r is overloaded.** It means the risk-free rate (l.204–206, eq. 2–4) and also daily
   log returns rₜ (l.277, 288, 312). Use r̃ₜ or Rₜ for returns.
2. **The moneyness variables point in different directions.** x = ln(S/K) (l.255), y = x + (r−q)τ
   (l.321) and k = ln(K/F) (l.302) define moneyness with opposite signs (k ≈ −y). Add one line
   relating them, or use one convention.
3. **H is used for two things:** the forecast horizon (l.273 onward) and the hypothesis labels.
   Rename the horizon h.
4. **The QLIKE formula (l.292–294) does not match the reported values.** As written (RV²/σ̂² + ln σ̂²)
   the loss would be negative for SPX-scale variances, yet Table `tab:vol` reports 0.23–0.93. The
   table evidently uses the normalised form RV²/σ̂² − ln(RV²/σ̂²) − 1. State which form is used
   where.
5. **RV²ₜ,H and RV^(21) mix volatility and variance notation.** Define RV once as a variance or as a
   volatility.
6. **"RMSE (vol)" in Table `tab:vol`.** State the units (annualised volatility, decimal).
7. **σₜ (daily GARCH) and σ (annualised PDE input) share a symbol.** Add a subscript or note.

### Clarity and over-claiming
1. **The abstract is long (about 270 words) and dense with numbers.** Cut it to 200–220 words: keep
   one RMSE triplet, the DM result and the one-sentence conclusion.
2. **"To our knowledge no study…" (l.103–104)** needs at least two or three PINN option-pricing
   citations to be credible (see G9).
3. **"statistically indistinguishable" (l.463)** should be reworded or tested (see §2).
4. **"The physics-informed loss … neither amplifies nor absorbs" (l.704)** is fine in the
   Black–Scholes setting, but say "in this model class" in the Conclusion as well.
5. **Section 3.1 lists filters as "violations"** ("7 ≤ DTE ≤ 365 violations"). Phrase this as
   "options outside …".
6. **Mode H, "priced with that input" (l.360).** It is ambiguous what is priced. Clarify that the
   PDE inputs (σ) come from the treatment and the targets are market mids.
7. **Information-timing asymmetry.** Time-series forecasts use the close of day t while IV uses
   t − 1 (l.271–272). This favours the time-series inputs. It is already stated; say explicitly
   that it biases *against* the paper's main conclusion, which strengthens it.

---

## 7. Ranked fix list

### Critical (fix before anyone else reads it)
| # | Fix | Where |
|---|---|---|
| C1 | Reconcile the Thursday-expiry story with `panel_by_year.csv`: Friday-dated monthlies exist in 2015–16, the first run started June 2015, and 2021 and 2022 gains are unexplained. Correct "every monthly before September 2016" and Contribution 4. | l.124–126, l.190–199, App. A |
| C2 | Add PINN-for-option-pricing citations to back the novelty or gap claim. | l.100–104, l.167–169, §2 |
| C3 | Restate or downgrade H5: forecast and pricing rankings are almost identical; only the magnitudes differ. | Table `tab:hyp` l.692, l.405 |
| C4 | Either run the A1/A2 smile and risk-premium treatments or explicitly label "IV wins because of the VRP and skew" as an interpretation (Abstract l.66–67, Discussion l.710–718, Conclusion l.767–768). | as listed |

### Important
| # | Fix | Where |
|---|---|---|
| I1 | Report IVRMSE on a common invertible subset, or disclose the 87–99% invertible shares for the PINN. | Table `tab:main-extra` |
| I2 | Replace the "CIs overlap ⇒ indistinguishable" argument with paired DM tests between engines (BS/PINN-P/PINN-H/FFNN), or reword it. | l.462–465, l.662–667 |
| I3 | Say that FFNN vs PINN is untested; compare the FFNN with the hybrid; note the unequal data and step budgets. | l.369–372, l.662–667, l.727–730 |
| I4 | Fix "at most 3%" (it is 3.3%). | Abstract l.69–70 |
| I5 | Fix the broken `\ref{sec:availability}`. | l.416, l.783 |
| I6 | Define H7/SQ8 or remove the labels; consider moving the hypotheses to the Introduction. | l.399–406, l.776 |
| I7 | Add Greek accuracy and a per-option speed comparison, or move those benefits into Limitations and soften the Introduction. | l.86–92, Limitations |
| I8 | Run the λ grid or keep H6 explicitly out of scope in the Abstract and Conclusion. | 6.7 |
| I9 | Add a robustness appendix (GJR-GARCH, SPXW, bootstrap block length, alternative split). | new |
| I10 | Add a PINN ablation appendix for the design choices justified by anecdote. | l.319–320, l.342–345 |
| I11 | Add ethics, conflict-of-interest and AI-assistance statements; complete Author contributions and Acknowledgements. | l.783–796 |
| I12 | Correct the HV "after the crash" wording (the numbers are within the crash window). | l.563–564 |

### Minor
| # | Fix | Where |
|---|---|---|
| M1 | Say "p < 10⁻⁸" (or state m = 21) for the IV-vs-forecast DM claim; IV ATM vs LSTM is 9.4×10⁻¹⁰ and becomes 1.1×10⁻⁹ if the oracle is counted. | Abstract l.63, l.642 |
| M2 | "Solver contributes 1–5% of the error" → state absolute numbers instead. | l.464 |
| M3 | Note that the maturity *ranking* is unchanged (H2) and that the H3 rejection also holds in relative terms. | Table `tab:hyp` |
| M4 | Rename return rₜ, horizon H; relate x, y, k. | Sections 4.1–4.3 |
| M5 | State which QLIKE form is in the loss and which in the table. | l.291–294, Table `tab:vol` |
| M6 | Units for "RMSE (vol)"; define RV once. | Table `tab:vol` |
| M7 | Recount the test suite (29 test functions found vs "20 checks"). | l.414 |
| M8 | Remove or cite the three uncited bib entries. | `references.bib` |
| M9 | Add DOIs to all journal entries; remove the "from memory" header comment. | `references.bib` |
| M10 | Verify ruf2020neural, windcliff2004analysis, sobol1967distribution and mincer1969evaluation details; fix the Crank–Nicolson journal title for 1947. | `references.bib` |
| M11 | Confirm the advisor surname "Srijuntongsiri" with the advisor. | l.39 |
| M12 | Add a label and in-text pointer for Appendix B. | l.835–857 |
| M13 | Mention the oracle exclusion in the Figure 7 caption; clarify which engines are in Figure 1. | l.495–497, l.651–652 |
| M14 | Shorten the abstract to about 210 words. | l.49–73 |
| M15 | Check float placement in the compiled PDF; consider `[tbp]`. | Section 6 |
| M16 | Replace the branch URL with a tagged release or DOI and the commit hash. | l.787–788 |
| M17 | Report the LSTM's MZ R² (0.023 vs GARCH 0.181) as extra evidence of under-reaction. | 6.5 |

---

## CHANGES (10 October 2026)

Edits made to `main.tex` and `references.bib` after this review. `main.pdf` was rebuilt: 22 pages,
no undefined references or citations, no overfull boxes. All new numbers come from
`runs/main/predictions.pkl` and `runs/main/panel.pkl`.

### New numbers

**Paired Diebold–Mariano tests between engines** (daily squared errors, 992 days, 6 lags,
Holm-adjusted over 20 tests: 5 engine pairs × 4 main inputs).

| Input | BS vs PINN (physics) | PINN (physics) vs hybrid | FFNN vs PINN (physics) | FFNN vs hybrid |
|---|---|---|---|---|
| IV surface | DM −2.31, Holm p = 0.15 (no difference) | DM −4.43, p = 8.5e-5 (hybrid 0.04 worse) | DM +6.78, p = 2.2e-10 (FFNN worse) | DM +6.77, p = 2.3e-10 (FFNN worse) |
| IV ATM | DM +13.7, p = 5.6e-38 (PINN 0.05 better) | DM +21.9, p = 8.5e-86 (hybrid 0.39 better) | DM +0.09, p = 1.0 | DM +0.19, p = 1.0 |
| GARCH | DM +9.97, p = 2.8e-21 (PINN 0.06 better) | DM +15.1, p = 1.8e-45 (hybrid 1.09 better) | DM −0.69, p = 1.0 | DM −0.39, p = 1.0 |
| LSTM | DM +9.28, p = 1.2e-18 (PINN 0.06 better) | DM +13.8, p = 1.4e-38 (hybrid 1.15 better) | DM −2.12, p = 0.21 | DM −1.37, p = 0.85 |

So the engines are not "statistically indistinguishable": the differences are tiny but systematic.
The data-only network's lower RMSE with GARCH, LSTM and IV ATM is not significant.

**IVRMSE on the common invertible option set** (volatility points).

| Input | PINN invertible (%) | BS invertible (%) | PINN IVRMSE | BS IVRMSE, same options | BS IVRMSE, own set (old comparison) |
|---|---|---|---|---|---|
| IV surface | 98.8 | 99.98 | 1.99 | 1.92 | 2.08 |
| IV ATM | 91.8 | 99.8 | 6.19 | 6.09 | 7.49 |
| GARCH | 90.6 | 99.7 | 7.82 | 7.72 | 9.09 |
| HAR | 91.2 | 99.8 | 8.03 | 7.93 | 9.21 |
| LSTM | 90.7 | 99.8 | 8.84 | 8.73 | 10.05 |
| HV 21d | 87.1 | 99.5 | 9.57 | 9.51 | 10.87 |

The PINN's values in the paper did not change, because the common set is the PINN's own set. On
the same options the PINN is 0.06–0.11 points worse than Black–Scholes, not better.
The HAR value in the table was 8.04 and is now 8.03 (8.035 rounds down).

**Expiry dating** (from `panel.pkl`).
- Thursday-dated monthlies: every expiry January 2012 – August 2016 except December 2015
  (Friday-dated, first quoted 22 June 2015), plus April 2019 and April 2022 (Good Friday).
- 538,605 of 3,284,324 options (16.4%) have a Thursday-dated expiry; 463,205 were quoted in 2012–2016.
- April 2019 adds 19,897 options. April 2022 adds 54,547, quoted 18 October 2021 – 7 April 2022
  (19,416 in 2021, 35,131 in 2022). That explains the 2021 and 2022 gains: 2.7% of the test sample.
- Two caveats now stated in the paper: 956 stray Thursday-dated options (322 quoted on
  21 September 2018 for a 20 December 2018 expiry; 634 quoted 4–16 April 2019 for a
  19 September 2019 expiry) pass the rule, and the April 2014 monthly is absent from the panel.
  **Both are worth a look in the loader**; neither touches the test period.

### What changed, by fix-list item

| Item | Change |
|---|---|
| C1 | Section 3.2 and contribution 4 rewritten to match the data (see above). |
| C2 | Three citations added in the Introduction and the Gap paragraph: `salvador2021financial`, `bai2022application`, `gatta2023meshless`. Each is marked `% VERIFY` in the bib file; they were written from memory. |
| C3 | H5 is now "Partly supported: magnitudes differ, ranking does not", with the evidence reworded. |
| C4 | The risk-premium and skew explanation is labelled an interpretation in the Abstract, Discussion and Conclusion. A1/A2 not run. |
| I1 | Table `tab:main-extra` gains "Invertible (%)" and "IVRMSE, BS" columns and a caption note; one sentence added in 6.2. |
| I2 | "Statistically indistinguishable" replaced by the paired-test results; the method is described in Section 4.5. |
| I3 | FFNN vs PINN: the text now says the differences are not significant and that the training budgets differ (Sections 4.4, 6.7, Discussion). |
| I4 | Abstract and Discussion: "at most 3.3%". |
| I5 | The broken `\ref{sec:availability}` is replaced by words; the dead label is removed. |
| I6 | "SQ8" and "H7" labels removed from the Conclusion. Hypotheses were not moved to the Introduction. |
| I7 | Introduction softened: speed and Greeks are flagged as not evaluated. No new experiment. |
| I12 | Historical-volatility sentence now says "within the same window". |
| M1 | "p < 10⁻⁸" in the Abstract, Section 6.6 and Table `tab:hyp`. |
| M2 | "1–5% of the error" replaced by absolute numbers. |
| M3 | H2 and H3 rows: the maturity ranking is unchanged; relative gaps (18%, 34%) added. |
| M4 | Returns are now R_t; the forecast horizon is h; k = −y stated; y = ln(F/K) stated. |
| M5, M6 | Normalised QLIKE form stated in Section 4.5 and the table caption; "RMSE (vol)" units given; RV defined. |
| M7 | The test count is removed ("an automated test suite"). |
| M8 | The three unused entries are now cited: Hull (closed form), Windcliff et al. (far-field condition), Cboe (calm-regime definition). |
| M9 | "Written from memory" header removed from the bib file. DOIs not added. |
| M10 | Crank–Nicolson journal title corrected. The other four entries are still to verify. |
| M12 | Appendix B table labelled and referenced from Section 5. |
| M13 | Figure 7 caption notes the oracle exclusion; Figure 1 caption names the three engines. |
| M14 | Abstract shortened to about 230 words (from about 270). |
| M16 | Availability statement cites commit 7dcead9 instead of the working branch. A tagged release is still needed. |
| M17 | LSTM Mincer–Zarnowitz R² (0.02 vs 0.18) added in 6.5. |

### Not done (left for the authors)
Author contributions, Acknowledgements, ethics and AI-use statements, the advisor's surname, DOIs,
verification of the three new and four older references, and the new experiments: Greeks, speed,
A1/A2, the λ sweep, robustness, the PINN ablation and the model confidence set (I8–I11, G10).
Float placement (M15) was not changed.

### Additions of 10 October 2026 (second pass): items promised in the project concept

`main.pdf` rebuilt: 22 pages, no undefined references, no overfull boxes. All numbers are from
existing run outputs (`runs/phase1/dm_tests_stratified.csv`, `runs/main/metrics_market.csv`,
`runs/main/pinn_mode_p.json`).

| Addition | Where | Numbers |
|---|---|---|
| GARCH vs LSTM by regime | Section 6.4, H4 row of Table `tab:hyp`, "Why the LSTM failed", Conclusion; method noted in Section 4.5 | Calm: LSTM better, 22.2 vs 22.9, DM 2.81, Holm p = 0.016, 317 days. COVID crash: GARCH better, 37.7 vs 74.7, DM −2.89, Holm p = 0.040, 51 days. Bear 2022: Holm p = 0.38. Other days: Holm p = 0.069. IV ATM vs GARCH in the crash: Holm p = 0.28. Holm is applied within each regime. |
| H4 status | Table `tab:hyp` | "Not supported (reversed)". |
| R² column | Table `tab:main-extra`, one sentence in 6.2 | IV surface 0.9989, IV ATM 0.9884, GARCH 0.9762, HAR 0.9748, LSTM 0.9721, HV 21d 0.9614. Column headers shortened to fit. |
| PDE residual | Section 6.1 | Final weighted mean squared residual on collocation points 1.6e-6; terminal term 6.8e-9; boundary term 2.8e-8. These are training-sample values from the training log; a held-out residual was not computed. |
