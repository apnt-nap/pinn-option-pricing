# Review of `code_guide.pdf`

**Document:** "Code Guide: the `pinnvol` package — Structure, equations, and how each volatility
input reaches the PINN", dated 11 October 2026, 18 pages (`docs/code-guide/code_guide.pdf`, source
`code_guide.tex`).
**Checked against:** the working tree of `code/` on 11 October 2026 (last commit `ce2288e`, plus the
uncommitted changes in `src/` and `tests/`).
**Nothing was changed:** the guide, the code and git are untouched. This file is the only addition.

## Verdict

**What is in the guide is accurate.** I checked the equations, defaults, function names, file
names and column names against the source, and found no wrong formula and no wrong number. That
covers:

- the PDE, the network form, the four loss terms and their weights;
- the GARCH constraints and horizon formula, the HAR regressors and floor, the LSTM set-up;
- the smile weights, the adjustment multipliers, the Crank–Nicolson scheme, the bisection settings;
- the Diebold–Mariano test with its correction;
- every config default quoted.

`python -m pinnvol --help` lists exactly the stages the guide names.

The problems are of three kinds:

1. **One real trap.** The guide documents code that is not committed.
2. **It explains what the code is but not how to use it.** There are no install steps, no data
   layout, no run order, no runtimes and no troubleshooting.
3. **Gaps and symbol clashes** that will confuse a reader coming from the paper.

| Severity | Count |
|---|---|
| Critical | 1 |
| Important | 9 |
| Minor | 12 |

Page numbers are those printed at the foot of the PDF.

---

## Critical

### C1. The guide describes a stage and a module that are not in the repository (pp. 1, 3, 7, 12, 17, 18)
The `adjust` stage, `vol/adjusted.py`, `configs/A1A2.yaml` and the "smile and risk-premium
multipliers" tests exist only as uncommitted changes on this laptop. The guide says so once, in
the opening paragraph, but the guide itself **is** committed (`f3a8312`, `ce2288e`). Anyone who
clones the repository gets a guide whose commands fail:

- At the last commit, `python -m pinnvol adjust …` stops with "invalid choice" (the committed
  `cli.py` has no `adjust`).
- `configs/A1A2.yaml` and `src/pinnvol/vol/adjusted.py` are untracked.
- Seven other files have uncommitted edits: `cli.py`, `config.py`, `pipeline/__init__.py`,
  `pipeline/pricing.py`, `pipeline/report.py`, `pipeline/volatility.py`, `tests/test_vol.py`.

**Fix:** commit the A1/A2 code, then update the guide's "working tree on top of commit 54631ae"
sentence to name that commit. Until then, mark every `adjust` / `adjusted.py` / `A1A2.yaml`
mention as "not yet committed".

---

## Important

### I1. No "how to run it" section (whole document)
The guide never tells the reader how to get from a fresh clone to a result. Missing:

- **Install:** create the environment, `pip install -e ".[dev]"`, and that
  `requirements-lock.txt` pins the versions of the reported run. On this laptop the environment
  is `~/.venvs/pinnvol`.
- **Where to run from:** the `code/` folder, with `data-clean/` one level up
  (`configs/default.yaml` sets `data_dir: ../data-clean`; the built-in default is `data-clean`).
- **Run order:** `fetch-rates` once, then `prepare`, `vol`, `train-pinn`, `price`, `evaluate`,
  or `all`.
- **Try it without the data:** `synth` then `all` with `configs/synthetic.yaml`.
- **Tests:** `pytest`.

**Fix:** add a one-page "Quick start" before Section 1. The text can be taken from `README.md`.

### I2. Three commands and two flags are not in the stage table (p. 3)
The table lists `prepare`, `vol`, `adjust`, `train-pinn`, `price`, `evaluate`. The command line
also has **`synth`**, **`fetch-rates`** and **`all`**, and the flags `--threads` and
`--no-timestamps`. Two facts are worth stating:

- `all` runs `prepare`, `vol`, `train-pinn`, `price`, `evaluate` and does **not** run `adjust`.
- The picture on p. 3 has no `adjust` box, although the table under it does.

**Fix:** add the three rows and the flags; add `adjust` to the picture (between `vol` and `price`,
drawn as optional).

### I3. Bootstrap confidence intervals and the figure scripts are missing (pp. 16–17)
The paper's headline table reports 95% moving-block bootstrap intervals. The guide's Evaluation
section does not mention them, and a reader will look for them in `evaluate` and not find them.
They are computed in **`reports/paper_figures.py`** (block 10, 2,000 replications), which the
guide mentions only as "figure and report builders". Also absent: `block_bootstrap_indices` in
`evaluation/stats.py`, and the other scripts in `reports/`.

**Fix:** add a short "Figures and confidence intervals" subsection: what
`python reports/paper_figures.py --run runs/<name>` reads and writes, and where the intervals
come from.

### I4. Runtime, hardware and long-run handling are missing (pp. 3, 17)
Nothing says how long a run takes or what it needs. From the logs of the reported run: `prepare`
56 s, `vol` 161 s, `train-pinn` 384 s, `price` 4 h 53 min, `evaluate` 242 s, on an RTX 3050 Ti
(4 GB) with 7 GB of RAM. `predictions.pkl` is 1.3 GB and the two panel files about 0.5 GB each.
Resume is mentioned in one sentence (p. 17), but not how to use partial re-pricing
(`only_engines`, `only_treatments`), which cuts a re-run from about 5 hours to about 90 seconds.

**Fix:** add a runtime table and a short "Long runs" paragraph (run in the background, read the
time-stamped log, restart to resume).

### I5. The data are never described (pp. 5, 9)
The guide starts from "cleaned monthly option files" without saying what they are. Missing:

- the vendor (OptionsDX) and that the data are licensed and never committed;
- the folder layout (`data-clean/options/spx_clean_YYYYMM.csv.gz`, `spx_underlying_daily.csv`);
- how to run the cleaner (`python3 code/scripts/clean_spx.py`, from the folder holding `dataset/`);
- the FRED series names (DGS1MO, DGS3MO, DGS6MO, DGS1) and that `fetch-rates` needs no API key;
- the sample size at each step (4,474,256 → 3,284,324 options; test sample 1,993,333).

**Fix:** add a "Data" subsection to Section 4.

### I6. The expiry-date fix is one sentence (p. 9)
This is the least obvious piece of the data code and the one most likely to be broken by a later
edit. The guide says only that the flag is "re-derived". It should give the rule and its caveats:

- A Thursday expiry is the monthly when the next day is the third Friday **and** that Friday is
  Good Friday or is not quoted on the same date.
- For the vendor-dated rows, one day is added to days-to-expiry.
- Do **not** filter on the raw `is_third_friday` column of the cleaned files.
- Known leftovers: 956 stray Thursday-dated options from 2018–2019 pass the rule, and the April
  2014 expiry is absent from the panel. Neither is in the test period.

### I7. Output table is incomplete (p. 17)
Files a run writes that the table omits: **`config_used.yaml`** (the exact settings),
**`run_info.json`** (git commit, package versions, GPU; mentioned on p. 3 only),
**`vol_forecast_metrics.csv`** (mentioned on pp. 7 and 16 only), **`price_blocks/`** (resume
checkpoints) and `implied_forwards.csv.gz`. `config_used.yaml` and `run_info.json` are what make
a run reproducible, so they belong in the table.

### I8. Reproducibility is not explained
Seeds appear only as parameters. The guide should say in one place: `seed: 0` in the config
drives the PINN, the Crank–Nicolson subsample and the Mode H data sample; the LSTM uses five
seeds and averages variances; Mode H uses five seeds and averages prices; partial re-pricing
reproduces `runs/main` bit for bit (checked by `configs/E3_check.yaml`).

### I9. "Defaults" in the function tables are sometimes the config value, not the function default (pp. 6–7)
Section 3 says defaults are "those in the function signature or in `DEFAULTS`". For four
functions the two differ, and someone calling the function directly gets different behaviour from
what the table shows:

| Function | Guide shows | Function's own default | Where the guide's value comes from |
|---|---|---|---|
| `sample_interior` | `kink_fraction`=0.2 | 0.25 | config `mode_p.kink_fraction` |
| `sample_interior` | `center_fraction`=0.3 | 0.0 | hard-coded in `trainer._points`; **not a config key** |
| `pde_loss` | `v0`=0.05 | `None` (no weighting) | config `mode_p.residual_v0` |
| `boundary_loss` | lists both kinds, no default | `"linear"` | config sets `"dirichlet"` |
| `train_mode_p` (network input) | `features`=`"canonical"` | falls back to `"similarity"` if the key is missing | config |

**Fix:** mark each value as "(config)" or "(signature)", and note that the 30% centre share cannot
be changed from YAML.

---

## Minor

| # | Page | Issue | Suggested fix |
|---|---|---|---|
| M1 | 4–16 | Symbols are reused. **H**: forecast horizon and "Mode H". **λ**: interpolation weight (p. 11), annealing weights (p. 14) and the Mode H data weight (p. 14). **h**: GARCH step, grid spacing and Newey–West lags. **k**: log-moneyness and the risk-premium multiplier k_{m,t}. **z**: GARCH innovation, network features and a training point. **f**: LSTM features, forget gate and PDE residual. | Rename the multiplier (e.g. κ), the interpolation weight (e.g. w), the grid spacing (Δx) and the LSTM features (φ). |
| M2 | 4, 10 | Notation no longer matches the paper: the paper now writes returns as R_t and the horizon as h; the guide uses r_t (same letter as the rate r) and H. | Either follow the paper, or add a line mapping guide symbols to paper symbols. H matches the code column, so a mapping line is the lighter fix. |
| M3 | 14 | Mode H: the terminal and boundary point counts are not given. The code uses a quarter and an eighth of the collocation count (1,024 and 512). | Add them. |
| M4 | 14–15 | The data-only network's training data are not stated: 50,000 quotes from the previous 12 months, refitted each test quarter, 3,000 steps with cosine decay, batch 4,096. Mode H's "20,000 quotes" is stated; the comparison needs both. | Add one sentence. |
| M5 | 15 | The Crank–Nicolson subsample is "2,000 options" with no word on how it is drawn (random, seeded, the same options for every input). | Add. |
| M6 | 16 | Regimes: the fourth bucket, "other", is not named; nor is the fact that Diebold–Mariano tests are repeated within each regime and maturity bucket for the `bs` and `pinn_p` engines only. | Add both. |
| M7 | 4–8 | Useful functions missing from the tables: `flag_am_monthlies`, `test_sample`, `load_pinn`, `download_fred`, `make_synthetic_dataset`, `evaluate_vol_forecasts`, `diebold_mariano_daily`, `block_bootstrap_indices`, `bs_call_u_torch`. | Add at least the first three and `make_synthetic_dataset`. |
| M8 | 5 | `load_options` is shown with `family` "monthly or all" and no default. The function default is `"all"`; the config uses `"monthly"`. | State both. |
| M9 | 12 | The input summary omits `sigma_hv63`: it is computed and stored in the panel but is not a default treatment. `sigma_gjr` is listed without saying it appears only when `gjr` is added to `treatments`. | Add a note. |
| M10 | 18 | No test count and no command. The working tree has 29 test functions in 6 files (27 at the last commit before the adjustment tests). | Add "run `pytest`" and the count. |
| M11 | 10–16 | Works are cited by name only (Wang, Teng and Perdikaris 2021; Hansen–Lunde–Nason; Harvey–Leybourne–Newbold; Rannacher). There is no reference list. | Add a short list or point to `paper/references.bib`. |
| M12 | — | No results, no known limitations and no build note. A reader cannot tell what "good" output looks like (for example PINN within 0.31–0.37 points of Black–Scholes) or that the PINN can return slightly negative prices for near-worthless options. The guide also does not say how to rebuild itself, the paper or the DS2 report. | Add a half-page "What to expect" with a pointer to `paper/main.pdf`, and one line each on rebuilding (`pdflatex code_guide`; `paper/README.md`). |

---

## Things I could not check, or that only you can answer

1. **Is the A1/A2 code meant to be committed now?** That decides how C1 is fixed. The run in
   `runs/A1A2` finished on 10 October, so the code is in a usable state.
2. **Who is the guide for?** If it is for the committee, the current content (equations and
   design) is right and I1, I4 and I5 can be short. If it is for teammates who will run the code,
   I1–I5 matter most.
3. **Troubleshooting notes.** I found none in the guide, and I do not have a record of the errors
   your team has actually hit (for example on WSL), so I cannot write that section for you. If you
   list them, they are worth half a page.
4. I did not re-run any pipeline stage. Checks were: reading the source, `python -m pinnvol
   --help`, and the logs and outputs of the existing runs.

---

## Follow-up, 11 October 2026: what was fixed in the guide

The guide is for teammates who will run the code, so it was revised with that in mind
(`code_guide.tex`, rebuilt `code_guide.pdf`, now 24 pages).

| Finding | Status |
|---|---|
| C1 uncommitted code | **Still open.** The A1/A2 code was not committed. The guide now says so on page 1, in the stage table, the config table, the tests section and the troubleshooting list. |
| I1 how to run | Fixed: new Section 1 "Quick start" (install with uv, synthetic trial, full run with times, background runs, tests). |
| I2 stage table | Fixed: `synth`, `fetch-rates`, `all` and the flags added; `adjust` added to the picture; "all does not run adjust" stated. |
| I3 confidence intervals | Fixed: new subsection "Confidence intervals and figures". |
| I4 runtime, hardware | Fixed: times and hardware in the Quick start; file sizes in the outputs section; partial re-pricing explained. |
| I5 data | Fixed: new subsection "The data and where they live". |
| I6 expiry rule | Fixed: new subsection with the rule and the two known leftovers. |
| I7 output table | Fixed: five entries added. |
| I8 reproducibility | Fixed: new subsection. |
| I9 config vs function defaults | Fixed in the function tables. |
| M1, M2 symbols | Fixed: returns are R_t; multiplier κ, interpolation weight η, grid spacing Δx, lags ℓ, LSTM features X and hidden state m, GARCH innovation ξ. The horizon stays H to match the code column, with a line mapping it to the paper's h. |
| M3–M6, M8–M10 | Fixed. |
| M7 missing functions | Six added (`flag_am_monthlies`, `download_fred`, `make_synthetic_dataset`, `load_pinn`, `test_sample`, `block_bootstrap_indices`). |
| M11 references | Pointer to `paper/references.bib` added; no reference list. |
| M12 expectations, rebuild | Fixed: "What a healthy run looks like" and the rebuild commands. |
| Troubleshooting | Added, from the problems reported so far, with an invitation to add more. |

Test suite on the working tree: 29 passed.
