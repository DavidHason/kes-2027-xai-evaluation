# Multi-Dimensional Quantitative XAI Evaluation (Anonymous Replication Package)

Anonymous code and experimental results accompanying the double-blind KES-2027 submission:
*"Accuracy Is Not Explanation Quality: Multi-Dimensional Quantitative Evaluation of SHAP and Partial Dependence on Glass-Box and Black-Box Regressors"*.

## Contents

| File | Description |
| :--- | :--- |
| `run_kes2027_experiments.py` | Full 3-dataset experimental pipeline (10 full refits `s = 42..51` on California Housing, Diamonds Pricing, and 2024 Wisconsin HMDA; exact interventional TreeSHAP & closed-form GA2M EBM SHAP; PermSHAP noise audit; `hist` vs. `exact` midpoint split-threshold tie control; equal-budget 75-fit EBM CV; PDP/ICE/conditional/joint off-manifold diagnostics; dual spatial-proxy and regulated demographic fairness audits). |
| `generate_kes2027_figures.py` | Reproduces all four 300-DPI manuscript figures (`fig1_pipeline.png` through `fig4_stability_sensitivity.png`) directly from `results_kes2027.json` into `./figures/`. |
| `results_kes2027.json` | Complete per-refit JSON outputs, paired 95% *t*-confidence intervals (`df = 9`), noise/tie/timing tables, and fairness audit outputs backing every table and figure in the manuscript. |
| `requirements.txt` | Exact Python 3.12 package versions used to run the experiments. |

## Quick Verification (Regenerate All Figures)

```bash
pip install -r requirements.txt
python3 generate_kes2027_figures.py
```

Generated figures are written to `./figures/`.

## Public Datasets

All three benchmarks are publicly available:
1. **California Housing** (`N = 20,640`, `p = 8`): Pace & Barry (1997) / `sklearn.datasets.fetch_california_housing`, placed at `./california_housing.csv`.
2. **Diamonds Pricing** (`N = 53,940` raw -> `53,920` clean -> `20,000` fixed seed-42 sample, `p = 9`): OpenML 42225 / `ggplot2::diamonds`, placed at `./data_downloads/diamonds.csv`.
3. **2024 Wisconsin HMDA Public LAR** (`137,362` originated loans -> `63,507` clean residential first-lien loans -> `20,000` fixed seed-42 sample, `p = 13`): CFPB/FFIEC HMDA Data Browser (`actions_taken=1`, `states=WI`, year `2024`), placed at `./data_downloads/actions_taken_1_state_WI.csv`.
