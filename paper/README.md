# Research paper (LaTeX)

`main.tex` is the full paper; `references.bib` holds the bibliography; `figures/` holds the
vector figures (copied from `reports/paper_figures/`). `main.pdf` is the compiled version.

## Build

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or upload this folder to Overleaf (it uses only standard packages: amsmath, graphicx, booktabs,
natbib, hyperref, tabularx). Every number comes from `runs/main` (commit 7dcead9, run of
4 October 2026). After a new run, regenerate the figures with
`python reports/paper_figures.py --run runs/<folder>`, copy the PDFs into `figures/`, and update
the numbers in the text and tables.

## Before submission

- **Check every reference.** The entries in `references.bib` were written from memory of the
  standard citations; confirm volume, pages and DOI for each.
- **Check names and affiliation** on the title page (the advisor's surname is taken from the
  concept paper, where it was cut off).
- **Fill in** Author contributions and Acknowledgements.
- **Choose a target format.** The paper uses a plain `article` layout; switch to the journal or
  conference class if needed (e.g. `elsarticle`, IEEE).

## Sections not yet covered by the work

These are common in option-pricing papers and are missing because the experiments have not been
run yet:

1. **Greeks and hedging.** PINNs give delta, gamma and vega by automatic differentiation, and the
   introduction cites this as an advantage, but no Greek accuracy or delta-hedging P&L is
   evaluated.
2. **Computational cost.** Speed is a key claimed benefit of PINNs, but inference and training
   times against Black–Scholes and Crank–Nicolson are not measured.
3. **Smile- and risk-premium-adjusted treatments** (improvement items A1, A2; SQ8 and H7), which
   would separate forecasting skill from the smile and the variance risk premium.
4. **The hybrid-PINN λ grid** (item A4), needed to test H6.
5. **Robustness checks**: weekly SPXW options (item C2), GJR-GARCH, other training windows.
6. **Model confidence set** (item B1) beyond the Holm-adjusted Diebold–Mariano tests.
7. **PINN ablation**: canonical versus raw inputs, residual weighting, terminal weight. The design
   choices are currently justified by single observations rather than a systematic table.
8. **Ethics / data licence statement**, if the venue requires one.
