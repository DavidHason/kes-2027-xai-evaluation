#!/usr/bin/env python3
"""
Unified Reproducible Experimental Pipeline for KES-2027 (3-Dataset Study):
  1. California Housing (N = 20,640, p = 8; target MedHouseVal in US$100k)
     - Reuses verified 10-refit exact-SHAP & noise/timing results from results.json
     - Adds 10-refit equal-budget EBM (75 fits), split-threshold midpoint control,
       and 10-refit spatial-proxy disparity audit (with & without coordinates).
  2. Diamonds Pricing (OpenML 42225 / ggplot2; N = 53,920 cleaned -> 20,000 fixed
     deterministic sample, p = 9; target price in US$1k)
     - Non-spatial geometric collinearity (carat, x, y, z; r up to 0.978)
     - 10 full refits (s = 42..51): XGB-exact (midpoint), EBM-orig, EBM-eq (75 fits)
     - Split-threshold tie control (XGB-hist vs XGB-exact on s=42)
     - Permutation-SHAP estimator noise audit (max_evals = 37, 145) & clean timings
     - Multi-radius noise audit (1%, 5% SD)
     - Univariate, joint {carat, x}, full geometric {carat, x, y, z}, 20-bin conditional
       PDP Upsilon_S + exact EBM interaction & off-manifold cell audit.
  3. HMDA Mortgage Pricing — 2024 Wisconsin CFPB/FFIEC Public LAR
     (N = 137,362 raw -> N = 63,507 standard 1st-lien residential cohort ->
     20,000 fixed deterministic sample, p = 13 strictly pre-pricing underwriting &
     census-tract predictors; target total_loan_costs in US$1k; zero component or
     rate-lock leakage)
     - Algebraic financial collinearity (loan_amount, property_value, LTV; r = 0.843)
     - 10 full refits (s = 42..51): XGB-exact (midpoint), EBM-orig, EBM-eq (75 fits)
     - Split-threshold tie control (XGB-hist vs XGB-exact on s=42)
     - Permutation-SHAP estimator noise audit (max_evals = 53, 209) & clean timings
     - Multi-radius noise audit (1%, 5% SD)
     - Univariate, joint {loan_amount, property_value}, 3-way {loan_amount, property_value, LTV},
       joint {loan_amount, loan_type}, 20-bin conditional PDP Upsilon_S + exact EBM decomposition
     - Real federally regulated demographic fairness audit across all 10 refits
       (Black vs White, Hispanic vs Non-Hispanic, Female vs Male) + census-tract ablation.

All stages checkpoint cleanly to /tmp/kes2027_exp_ckpt.joblib and write final
results to ./results_kes2027.json.
"""

import argparse
import json
import os
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from joblib import Parallel, delayed
from scipy.stats import spearmanr, t as student_t
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, ParameterSampler, train_test_split

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_CA = BASE_DIR / "california_housing.csv"
DATA_DIAMONDS = BASE_DIR / "data_downloads" / "diamonds.csv"
DATA_HMDA = BASE_DIR / "data_downloads" / "actions_taken_1_state_WI.csv"
ORIG_RESULTS_CA = BASE_DIR / "results.json"
OUT_JSON = BASE_DIR / "results_kes2027.json"
CKPT_PATH = Path("/tmp/kes2027_exp_ckpt.joblib")

REFIT_SEEDS = list(range(42, 52))  # s = 42..51
N_BG_SHAP = 100
N_BG_PDP = 200
N_EVAL = 200
N_PERTURB = 20
NOISE_FRAC = 0.01
N_RANDOM_FLIP = 20
PDP_GRID_POINTS = 30
PDP_PERCENTILES = (0.05, 0.95)
SPARSITY_THRESHOLDS = [0.70, 0.80, 0.90, 0.95]

# Baseline tuned hyperparameters from California Housing primary split
XGB_BASE_PARAMS = dict(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.10,
    subsample=1.0,
    colsample_bytree=0.8,
    objective="reg:squarederror",
)

EBM_ORIG_PARAMS = dict(
    learning_rate=0.05,
    max_leaves=5,
    min_samples_leaf=2,
    max_rounds=150,
    interactions=10,
)

# Equal-budget EBM wider search space (15 random configs x 5 folds = 75 fits)
EBM_EQ_SEARCH_SPACE = {
    "learning_rate": [0.01, 0.03, 0.05, 0.10],
    "max_leaves": [3, 5, 7],
    "min_samples_leaf": [2, 5, 10, 20],
    "max_rounds": [150, 300, 500, 1000],
    "interactions": [10, 15],
}

# Verified California equal-budget EBM parameters from the 75-fit search
CA_EBM_EQ_PARAMS = dict(
    learning_rate=0.10,
    max_leaves=7,
    min_samples_leaf=2,
    max_rounds=500,
    interactions=15,
)


# ---------------------------------------------------------------------------
# Core exact math & evaluation helpers
# ---------------------------------------------------------------------------
def make_xgb_predict_fn(model: xgb.XGBRegressor):
    booster = model.get_booster()

    def predict_fn(X_in):
        arr = np.asarray(X_in, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(booster.inplace_predict(arr), dtype=np.float64)

    return predict_fn


def make_ebm_predict_fn(model: ExplainableBoostingRegressor):
    def predict_fn(X_in):
        arr = np.asarray(X_in, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.asarray(model.predict(arr), dtype=np.float64)

    return predict_fn


def _ebm_bin_indices(ebm: ExplainableBoostingRegressor, col_vals: np.ndarray, feat_idx: int, is_pair: bool):
    bins_list = ebm.bins_[feat_idx]
    b = bins_list[1] if (is_pair and len(bins_list) > 1) else bins_list[0]
    if isinstance(b, dict):
        # Categorical dictionary mapping (not expected for float inputs, safe fallback)
        return np.array([b.get(v, len(b) + 1) for v in col_vals], dtype=np.int64)
    return np.digitize(col_vals, b, right=False) + 1


def ebm_exact_shap(ebm: ExplainableBoostingRegressor, X_eval_np: np.ndarray, X_bg_np: np.ndarray) -> np.ndarray:
    """Closed-form exact interventional Shapley values for GA2M / EBM."""
    n_ev, p = X_eval_np.shape
    phi = np.zeros((n_ev, p), dtype=np.float64)
    terms_ev = ebm.eval_terms(X_eval_np)
    terms_bg = ebm.eval_terms(X_bg_np)

    for t_idx, feat_idxs in enumerate(ebm.term_features_):
        if len(feat_idxs) == 1:
            j = feat_idxs[0]
            phi[:, j] += terms_ev[:, t_idx] - np.mean(terms_bg[:, t_idx])
        elif len(feat_idxs) == 2:
            j, k = feat_idxs
            bj_ev = _ebm_bin_indices(ebm, X_eval_np[:, j], j, is_pair=True)
            bk_ev = _ebm_bin_indices(ebm, X_eval_np[:, k], k, is_pair=True)
            bj_bg = _ebm_bin_indices(ebm, X_bg_np[:, j], j, is_pair=True)
            bk_bg = _ebm_bin_indices(ebm, X_bg_np[:, k], k, is_pair=True)
            scores = ebm.term_scores_[t_idx]
            f_xj_xk = scores[bj_ev, bk_ev]
            f_zj_zk = np.mean(scores[bj_bg, bk_bg])
            f_xj_zk = np.mean(scores[bj_ev[:, None], bk_bg[None, :]], axis=1)
            f_zj_xk = np.mean(scores[bj_bg[None, :], bk_ev[:, None]], axis=1)
            phi[:, j] += 0.5 * (f_xj_xk + f_xj_zk - f_zj_xk - f_zj_zk)
            phi[:, k] += 0.5 * (f_xj_xk + f_zj_xk - f_xj_zk - f_zj_zk)
    return phi


def ebm_exact_pdp_values(ebm: ExplainableBoostingRegressor, X_eval_np: np.ndarray, X_bg_np: np.ndarray, subset: tuple) -> np.ndarray:
    """Exact closed-form interventional PDP for EBM over arbitrary feature subset S."""
    n_ev = X_eval_np.shape[0]
    S = set(subset)
    out = np.full(n_ev, float(ebm.intercept_), dtype=np.float64)
    terms_ev = ebm.eval_terms(X_eval_np)
    terms_bg = ebm.eval_terms(X_bg_np)

    for t_idx, fidxs in enumerate(ebm.term_features_):
        fset = set(fidxs)
        if fset.issubset(S):
            out += terms_ev[:, t_idx]
        elif fset.isdisjoint(S):
            out += float(np.mean(terms_bg[:, t_idx]))
        else:
            fa, fb = fidxs
            sc = ebm.term_scores_[t_idx]
            if fa in S:
                ba_ev = _ebm_bin_indices(ebm, X_eval_np[:, fa], fa, is_pair=True)
                bb_bg = _ebm_bin_indices(ebm, X_bg_np[:, fb], fb, is_pair=True)
                out += np.mean(sc[ba_ev[:, None], bb_bg[None, :]], axis=1)
            else:
                ba_bg = _ebm_bin_indices(ebm, X_bg_np[:, fa], fa, is_pair=True)
                bb_ev = _ebm_bin_indices(ebm, X_eval_np[:, fb], fb, is_pair=True)
                out += np.mean(sc[ba_bg[None, :], bb_ev[:, None]], axis=1)
    return out


def compute_perm_shap(predict_fn, X_bg_np, X_eval_np, seed, max_evals):
    explainer = shap.Explainer(predict_fn, X_bg_np, algorithm="permutation", seed=seed)
    return np.asarray(explainer(X_eval_np, max_evals=max_evals, silent=True).values, dtype=np.float64)


def compute_pdp_curves(predict_fn, X_bg_np, grids, ebm_model=None):
    p = X_bg_np.shape[1]
    n_grid = len(grids[0])
    curves = np.zeros((p, n_grid), dtype=np.float64)
    if ebm_model is not None:
        # Fast exact closed-form grid evaluation
        dummy = np.zeros((n_grid, p), dtype=np.float64)
        for j in range(p):
            dummy[:, j] = grids[j]
            curves[j] = ebm_exact_pdp_values(ebm_model, dummy, X_bg_np, (j,))
            dummy[:, j] = 0.0
        return curves
    for j in range(p):
        B = np.repeat(X_bg_np[None, :, :], n_grid, axis=0)
        B[:, :, j] = grids[j][:, None]
        preds = predict_fn(B.reshape(-1, p)).reshape(n_grid, -1)
        curves[j] = preds.mean(axis=1)
    return curves


def compute_pdp_upsilon_generic(predict_fn, X_test_np, X_bg_np, feature_names, joint_specs, cond_cols, ebm_model=None):
    """
    Compute univariate Upsilon_j for all features, joint Upsilon_S for each spec
    in joint_specs = [(name, (col1, col2, ...)), ...], and 20-quantile-bin conditional
    reconstructions for cond_cols.
    """
    n_test, p = X_test_np.shape
    f_hat = predict_fn(X_test_np)
    esd_null = float(np.mean((f_hat - np.mean(f_hat)) ** 2))
    batch = 256

    def eval_subset(idxs):
        if ebm_model is not None:
            pd_vals = ebm_exact_pdp_values(ebm_model, X_test_np, X_bg_np, idxs)
        else:
            pd_vals = np.empty(n_test, dtype=np.float64)
            for s0 in range(0, n_test, batch):
                s1 = min(s0 + batch, n_test)
                B = np.repeat(X_bg_np[None, :, :], s1 - s0, axis=0)
                for idx in idxs:
                    B[:, :, idx] = X_test_np[s0:s1, idx][:, None]
                pd_vals[s0:s1] = predict_fn(B.reshape(-1, p)).reshape(s1 - s0, -1).mean(axis=1)
        return float(1.0 - np.mean((f_hat - pd_vals) ** 2) / esd_null)

    univariate = {col: eval_subset((j,)) for j, col in enumerate(feature_names)}
    joints = {}
    for jname, jcols in joint_specs:
        idxs = tuple(feature_names.index(c) for c in jcols)
        joints[jname] = eval_subset(idxs)

    cond = {}
    for col in cond_cols:
        idx = feature_names.index(col)
        bins = pd.qcut(X_test_np[:, idx], q=20, labels=False, duplicates="drop")
        recon = np.empty(n_test, dtype=np.float64)
        for b in np.unique(bins):
            mask = bins == b
            recon[mask] = np.mean(f_hat[mask])
        cond[col] = float(1.0 - np.mean((f_hat - recon) ** 2) / esd_null)

    return {"univariate": univariate, "joints": joints, "conditional_20bin": cond}


def compute_shap_flipping(predict_fn, X_eval_np, shap_vals, ref_vec, rng):
    n_eval, p = X_eval_np.shape
    base_preds = predict_fn(X_eval_np)
    x_grid = np.linspace(0.0, 1.0, p + 1)

    def eval_order(order_mat):
        curve = [0.0]
        for k in range(1, p + 1):
            arr = X_eval_np.copy()
            for i in range(n_eval):
                idx = order_mat[i, :k]
                arr[i, idx] = ref_vec[idx]
            curve.append(float(np.mean(np.abs(predict_fn(arr) - base_preds))))
        return curve, float(np.trapezoid(curve, x_grid))

    mif_curve, mif_auc = eval_order(np.argsort(-np.abs(shap_vals), axis=1))
    lif_curve, lif_auc = eval_order(np.argsort(np.abs(shap_vals), axis=1))
    rc_list, ra_list = [], []
    for _ in range(N_RANDOM_FLIP):
        ro = np.array([rng.permutation(p) for _ in range(n_eval)])
        rc, ra = eval_order(ro)
        rc_list.append(rc)
        ra_list.append(ra)
    return {
        "mif_curve": mif_curve,
        "lif_curve": lif_curve,
        "random_curve": np.mean(rc_list, axis=0).tolist(),
        "mif_auc": mif_auc,
        "lif_auc": lif_auc,
        "random_auc": float(np.mean(ra_list)),
        "srg_delta": float(mif_auc - lif_auc),
    }


def compute_shap_metrics(orig_shap, pert_shap_list, orig_preds, pert_preds_list):
    M = len(pert_shap_list)
    n_eval, _ = orig_shap.shape
    orig_abs = np.abs(orig_shap)
    orig_top1 = np.argmax(orig_abs, axis=1)

    all_rhos = np.zeros((M, n_eval), dtype=np.float64)
    all_ret = np.zeros((M, n_eval), dtype=np.float64)
    all_l2 = np.zeros((M, n_eval), dtype=np.float64)
    all_pred_diff = np.zeros((M, n_eval), dtype=np.float64)

    for m in range(M):
        ps = pert_shap_list[m]
        pa = np.abs(ps)
        all_l2[m] = np.linalg.norm(ps - orig_shap, axis=1)
        all_ret[m] = (np.argmax(pa, axis=1) == orig_top1).astype(np.float64)
        if pert_preds_list is not None:
            all_pred_diff[m] = np.abs(pert_preds_list[m] - orig_preds)
        for i in range(n_eval):
            rho, _ = spearmanr(orig_abs[i], pa[i])
            all_rhos[m, i] = 0.0 if np.isnan(rho) else float(rho)

    obs_max_sens = np.max(all_l2, axis=0)
    obs_mean_rho = np.mean(all_rhos, axis=0)
    obs_max_pred = np.max(all_pred_diff, axis=0) if pert_preds_list is not None else np.zeros(n_eval)

    return {
        "mean_max_sensitivity": float(np.mean(obs_max_sens)),
        "sd_max_sensitivity": float(np.std(obs_max_sens, ddof=1)),
        "median_max_sensitivity": float(np.median(obs_max_sens)),
        "mean_spearman": float(np.mean(all_rhos)),
        "sd_spearman_obs": float(np.std(obs_mean_rho, ddof=1)),
        "top1_retention_pct": float(100.0 * np.mean(all_ret)),
        "mean_max_pred_change": float(np.mean(obs_max_pred)),
    }


def compute_sparsity(shap_vals, pdp_curves):
    abs_shap = np.abs(shap_vals)
    row_sums = np.sum(abs_shap, axis=1, keepdims=True)
    norm_shap = np.divide(abs_shap, row_sums, out=np.zeros_like(abs_shap), where=row_sums > 0)
    cum_shap = np.cumsum(np.sort(norm_shap, axis=1)[:, ::-1], axis=1)
    shap_sp = {}
    for tau in SPARSITY_THRESHOLDS:
        ks = np.argmax(cum_shap >= tau - 1e-12, axis=1) + 1
        shap_sp[f"t{int(round(tau * 100))}"] = float(np.mean(ks))

    pdp_imp = np.std(pdp_curves, axis=1, ddof=1)
    pdp_norm = pdp_imp / np.sum(pdp_imp) if np.sum(pdp_imp) > 0 else np.zeros_like(pdp_imp)
    cum_pdp = np.cumsum(np.sort(pdp_norm)[::-1])
    pdp_sp = {f"t{int(round(tau * 100))}": int(np.argmax(cum_pdp >= tau - 1e-12) + 1) for tau in SPARSITY_THRESHOLDS}
    return shap_sp, pdp_sp


def compute_pdp_stability(predict_fn, base_curves, pdp_bg_perts, pdp_grids, ebm_model=None):
    base_imp = np.std(base_curves, axis=1, ddof=1)
    base_top1 = int(np.argmax(base_imp))
    rhos, top1s, imp_diffs, devs = [], [], [], []
    for bg_p in pdp_bg_perts:
        c_p = compute_pdp_curves(predict_fn, bg_p, pdp_grids, ebm_model=ebm_model)
        imp_p = np.std(c_p, axis=1, ddof=1)
        rho, _ = spearmanr(base_imp, imp_p)
        rhos.append(0.0 if np.isnan(rho) else float(rho))
        top1s.append(1.0 if int(np.argmax(imp_p)) == base_top1 else 0.0)
        imp_diffs.append(float(np.mean(np.abs(imp_p - base_imp))))
        devs.append(float(np.mean(np.abs(c_p - base_curves))))
    return {
        "mean_spearman": float(np.mean(rhos)),
        "top1_retention_pct": float(100.0 * np.mean(top1s)),
        "mean_abs_imp_diff": float(np.mean(imp_diffs)),
        "mean_curve_deviation": float(np.mean(devs)),
    }


def paired_summary(xgb_vals, ebm_vals):
    xv = np.asarray(xgb_vals, dtype=np.float64)
    ev = np.asarray(ebm_vals, dtype=np.float64)
    diff = ev - xv
    n = len(diff)
    dm = float(np.mean(diff))
    dsd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    t_crit = float(student_t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    half = t_crit * dsd / np.sqrt(n) if n > 1 else 0.0
    return {
        "xgb_mean": float(np.mean(xv)),
        "xgb_sd": float(np.std(xv, ddof=1)) if n > 1 else 0.0,
        "ebm_mean": float(np.mean(ev)),
        "ebm_sd": float(np.std(ev, ddof=1)) if n > 1 else 0.0,
        "diff_ebm_minus_xgb": dm,
        "ci95_low": float(dm - half),
        "ci95_high": float(dm + half),
        "ebm_lower_count": int(np.sum(ev < xv)),
        "n_refits": int(n),
    }


def single_summary(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def eval_ebm_full_refit(ebm_m, X_tr_np, X_te_np, y_te, X_bg_shap_np, X_bg_pdp_np, X_ev_np, X_pert_all,
                        train_med, train_mean, pdp_grids, pdp_bg_perts, feature_names, joint_specs, cond_cols, seed):
    ebm_fn = make_ebm_predict_fn(ebm_m)
    pred_te = ebm_fn(X_te_np)
    perf = {
        "rmse": float(root_mean_squared_error(y_te, pred_te)),
        "mae": float(mean_absolute_error(y_te, pred_te)),
        "r2": float(r2_score(y_te, pred_te)),
    }
    phi = ebm_exact_shap(ebm_m, X_ev_np, X_bg_shap_np)
    pphi = ebm_exact_shap(ebm_m, X_pert_all, X_bg_shap_np).reshape(N_PERTURB, N_EVAL, -1)
    orig_p = ebm_fn(X_ev_np)
    pert_p = ebm_fn(X_pert_all).reshape(N_PERTURB, N_EVAL)
    stab_sens = compute_shap_metrics(
        phi, [pphi[m] for m in range(N_PERTURB)], orig_p, [pert_p[m] for m in range(N_PERTURB)]
    )
    flip_rng = np.random.default_rng(seed + 3000)
    flip = {
        "median": compute_shap_flipping(ebm_fn, X_ev_np, phi, train_med, flip_rng),
        "mean": compute_shap_flipping(ebm_fn, X_ev_np, phi, train_mean, flip_rng),
    }
    curves = compute_pdp_curves(ebm_fn, X_bg_pdp_np, pdp_grids, ebm_model=ebm_m)
    pdp_stab = compute_pdp_stability(ebm_fn, curves, pdp_bg_perts, pdp_grids, ebm_model=ebm_m)
    shap_sp, pdp_sp = compute_sparsity(phi, curves)
    upsilon = compute_pdp_upsilon_generic(ebm_fn, X_te_np, X_bg_pdp_np, feature_names, joint_specs, cond_cols, ebm_model=ebm_m)
    return {
        "perf": perf,
        "shap": {
            "stab_sens": stab_sens,
            "flipping": flip,
            "sparsity": shap_sp,
            "mean_abs_shap": {c: float(v) for c, v in zip(feature_names, np.mean(np.abs(phi), axis=0))},
            "top1_counts": {c: float(100.0 * np.mean(np.argmax(np.abs(phi), axis=1) == j)) for j, c in enumerate(feature_names)},
        },
        "pdp": {
            "stability": pdp_stab,
            "sparsity": pdp_sp,
            "upsilon": upsilon,
        },
        "pred_te": pred_te,
        "phi": phi,
    }


def eval_xgb_full_refit(xgb_m, X_tr_df, X_te_df, X_te_np, y_te, bg_shap_idx, X_bg_pdp_np, ev_idx, X_ev_np,
                        X_pert_all, train_med, train_mean, pdp_grids, pdp_bg_perts, feature_names, joint_specs, cond_cols, seed):
    xgb_fn = make_xgb_predict_fn(xgb_m)
    pred_te = xgb_fn(X_te_np)
    perf = {
        "rmse": float(root_mean_squared_error(y_te, pred_te)),
        "mae": float(mean_absolute_error(y_te, pred_te)),
        "r2": float(r2_score(y_te, pred_te)),
    }
    X_bg_shap_df = X_tr_df.iloc[bg_shap_idx]
    X_ev_df = X_te_df.iloc[ev_idx]
    X_pert_df = pd.DataFrame(X_pert_all, columns=feature_names)

    tree_exp = shap.TreeExplainer(xgb_m, data=X_bg_shap_df, feature_perturbation="interventional")
    phi = np.asarray(tree_exp.shap_values(X_ev_df), dtype=np.float64)
    pphi = np.asarray(tree_exp.shap_values(X_pert_df), dtype=np.float64).reshape(N_PERTURB, N_EVAL, -1)

    orig_p = xgb_fn(X_ev_np)
    pert_p = xgb_fn(X_pert_all).reshape(N_PERTURB, N_EVAL)
    stab_sens = compute_shap_metrics(
        phi, [pphi[m] for m in range(N_PERTURB)], orig_p, [pert_p[m] for m in range(N_PERTURB)]
    )
    flip_rng = np.random.default_rng(seed + 3000)
    flip = {
        "median": compute_shap_flipping(xgb_fn, X_ev_np, phi, train_med, flip_rng),
        "mean": compute_shap_flipping(xgb_fn, X_ev_np, phi, train_mean, flip_rng),
    }
    curves = compute_pdp_curves(xgb_fn, X_bg_pdp_np, pdp_grids)
    pdp_stab = compute_pdp_stability(xgb_fn, curves, pdp_bg_perts, pdp_grids)
    shap_sp, pdp_sp = compute_sparsity(phi, curves)
    upsilon = compute_pdp_upsilon_generic(xgb_fn, X_te_np, X_bg_pdp_np, feature_names, joint_specs, cond_cols)
    return {
        "perf": perf,
        "shap": {
            "stab_sens": stab_sens,
            "flipping": flip,
            "sparsity": shap_sp,
            "mean_abs_shap": {c: float(v) for c, v in zip(feature_names, np.mean(np.abs(phi), axis=0))},
            "top1_counts": {c: float(100.0 * np.mean(np.argmax(np.abs(phi), axis=1) == j)) for j, c in enumerate(feature_names)},
        },
        "pdp": {
            "stability": pdp_stab,
            "sparsity": pdp_sp,
            "upsilon": upsilon,
        },
        "pred_te": pred_te,
        "phi": phi,
    }


def strip_arrays(res_dict):
    return {k: v for k, v in res_dict.items() if k not in ("pred_te", "phi")}


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------
def load_california():
    df = pd.read_csv(DATA_CA)
    feats = [c for c in df.columns if c != "MedHouseVal"]
    return df, feats, "MedHouseVal"


def load_diamonds():
    df_raw = pd.read_csv(DATA_DIAMONDS)
    df_clean = df_raw[(df_raw["x"] > 0) & (df_raw["y"] > 0) & (df_raw["z"] > 0)].copy()
    cut_map = {"Fair": 1.0, "Good": 2.0, "Very Good": 3.0, "Premium": 4.0, "Ideal": 5.0}
    color_map = {"J": 1.0, "I": 2.0, "H": 3.0, "G": 4.0, "F": 5.0, "E": 6.0, "D": 7.0}
    clarity_map = {"I1": 1.0, "SI2": 2.0, "SI1": 3.0, "VS2": 4.0, "VS1": 5.0, "VVS2": 6.0, "VVS1": 7.0, "IF": 8.0}
    df_clean["cut"] = df_clean["cut"].map(cut_map).astype(float)
    df_clean["color"] = df_clean["color"].map(color_map).astype(float)
    df_clean["clarity"] = df_clean["clarity"].map(clarity_map).astype(float)
    df_clean["price_k"] = df_clean["price"].astype(float) / 1000.0
    feats = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]
    df_samp = df_clean.sample(n=20000, random_state=42).reset_index(drop=True)
    meta = {
        "n_raw": int(len(df_raw)),
        "n_clean": int(len(df_clean)),
        "n_sample": int(len(df_samp)),
        "n_predictors": len(feats),
        "r_carat_x": float(df_samp["carat"].corr(df_samp["x"])),
        "r_x_y": float(df_samp["x"].corr(df_samp["y"])),
        "r_x_z": float(df_samp["x"].corr(df_samp["z"])),
        "r_carat_price": float(df_samp["carat"].corr(df_samp["price_k"])),
        "target_mean_k": float(df_samp["price_k"].mean()),
        "target_sd_k": float(df_samp["price_k"].std()),
        "target_median_k": float(df_samp["price_k"].median()),
    }
    return df_samp, feats, "price_k", meta


def load_hmda():
    df_raw = pd.read_csv(DATA_HMDA, low_memory=False)
    m = (
        (df_raw["lien_status"] == 1)
        & (df_raw["open-end_line_of_credit"] == 2)
        & (df_raw["reverse_mortgage"] == 2)
        & (df_raw["business_or_commercial_purpose"] == 2)
        & (df_raw["total_units"].astype(str).isin(["1", "2", "3", "4"]))
    )
    sub = df_raw[m].copy()
    dti_map = {"<20%": 15.0, "20%-<30%": 25.0, "30%-<36%": 33.0, "50%-60%": 55.0, ">60%": 65.0}

    def parse_dti(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if s in dti_map:
            return dti_map[s]
        try:
            return float(s)
        except Exception:
            return np.nan

    sub["dti"] = sub["debt_to_income_ratio"].map(parse_dti)
    num_cols = [
        "total_loan_costs", "loan_amount", "property_value", "loan_to_value_ratio",
        "income", "loan_term", "loan_type", "loan_purpose", "occupancy_type",
        "tract_minority_population_percent", "ffiec_msa_md_median_family_income",
        "tract_to_msa_income_percentage", "tract_median_age_of_housing_units",
    ]
    for c in num_cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce")

    feats = [
        "loan_amount", "property_value", "loan_to_value_ratio", "income", "dti",
        "loan_term", "loan_type", "loan_purpose", "occupancy_type",
        "tract_minority_population_percent", "ffiec_msa_md_median_family_income",
        "tract_to_msa_income_percentage", "tract_median_age_of_housing_units",
    ]
    clean = sub.dropna(subset=["total_loan_costs"] + feats).copy()
    clean = clean[
        (clean["total_loan_costs"] > 0) & (clean["total_loan_costs"] <= 25000)
        & (clean["loan_amount"] > 0) & (clean["loan_amount"] <= 2000000)
        & (clean["property_value"] > 0) & (clean["property_value"] <= 3000000)
        & (clean["loan_to_value_ratio"] > 0) & (clean["loan_to_value_ratio"] <= 150)
        & (clean["income"] > 0) & (clean["income"] <= 2000)
        & (clean["loan_term"] > 0) & (clean["loan_term"] <= 480)
    ].copy()
    clean["loan_amount"] = clean["loan_amount"] / 1000.0
    clean["property_value"] = clean["property_value"] / 1000.0
    clean["target_k"] = clean["total_loan_costs"] / 1000.0

    df_samp = clean.sample(n=20000, random_state=42).reset_index(drop=True)
    meta = {
        "n_raw": int(len(df_raw)),
        "n_clean": int(len(clean)),
        "n_sample": int(len(df_samp)),
        "n_predictors": len(feats),
        "r_loan_prop": float(df_samp["loan_amount"].corr(df_samp["property_value"])),
        "r_loan_ltv": float(df_samp["loan_amount"].corr(df_samp["loan_to_value_ratio"])),
        "r_loan_target": float(df_samp["loan_amount"].corr(df_samp["target_k"])),
        "target_mean_k": float(df_samp["target_k"].mean()),
        "target_sd_k": float(df_samp["target_k"].std()),
        "target_median_k": float(df_samp["target_k"].median()),
        "demo_counts_sample": {
            "race_White": int((df_samp["derived_race"] == "White").sum()),
            "race_Black": int((df_samp["derived_race"] == "Black or African American").sum()),
            "race_Asian": int((df_samp["derived_race"] == "Asian").sum()),
            "eth_Hispanic": int((df_samp["derived_ethnicity"] == "Hispanic or Latino").sum()),
            "eth_NonHispanic": int((df_samp["derived_ethnicity"] == "Not Hispanic or Latino").sum()),
            "sex_Female": int((df_samp["derived_sex"] == "Female").sum()),
            "sex_Male": int((df_samp["derived_sex"] == "Male").sum()),
        },
    }
    return df_samp, feats, "target_k", meta


# ---------------------------------------------------------------------------
# Stage 1: California Housing controls (equal-budget EBM, midpoint XGB, spatial proxy)
# ---------------------------------------------------------------------------
def run_california_stage(ckpt, max_new=None):
    print("=== Stage: California Housing Controls & Spatial-Proxy Audit ===", flush=True)
    with open(ORIG_RESULTS_CA, "r", encoding="utf-8") as f:
        ca_orig = json.load(f)

    df, feats, target = load_california()
    X_all, y_all = df[feats], df[target].to_numpy(dtype=np.float64)
    joint_specs = [("joint_LatLon", ("Latitude", "Longitude"))]
    cond_cols = ["Latitude", "Longitude"]

    # 1. Split-threshold midpoint control on s=42 (checkpointed immediately)
    if "ca_tie_ctrl" not in ckpt:
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.20, random_state=42)
        X_tr_np, X_te_np = X_tr.to_numpy(dtype=np.float64), X_te.to_numpy(dtype=np.float64)
        sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)
        rng = np.random.default_rng(42)
        bg_i = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
        _ = rng.choice(len(X_tr_np), N_BG_PDP, replace=False)
        ev_i = rng.choice(len(X_te_np), N_EVAL, replace=False)
        nrng = np.random.default_rng(1042)
        noise = nrng.normal(0.0, NOISE_FRAC * sd, size=(N_PERTURB, N_EVAL, len(feats)))
        X_ev_np = X_te_np[ev_i]
        X_pert_all = (X_ev_np[None, :, :] + noise).reshape(-1, len(feats))

        tie_ctrl = {}
        for tm in ["hist", "exact"]:
            m = xgb.XGBRegressor(**XGB_BASE_PARAMS, tree_method=tm, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
            p_te = m.predict(X_te)
            p_plus = m.predict(X_te_np + 1e-3)
            p_minus = m.predict(X_te_np - 1e-3)
            te_exp = shap.TreeExplainer(m, data=X_tr.iloc[bg_i], feature_perturbation="interventional")
            phi = np.asarray(te_exp.shap_values(X_te.iloc[ev_i]), dtype=np.float64)
            pphi = np.asarray(te_exp.shap_values(pd.DataFrame(X_pert_all, columns=feats)), dtype=np.float64).reshape(N_PERTURB, N_EVAL, -1)
            ms = compute_shap_metrics(phi, [pphi[k] for k in range(N_PERTURB)], m.predict(X_ev_np), [m.predict(X_pert_all).reshape(N_PERTURB, N_EVAL)[k] for k in range(N_PERTURB)])
            tie_ctrl[f"XGB_{tm}"] = {
                "r2": float(r2_score(y_te, p_te)),
                "rmse": float(root_mean_squared_error(y_te, p_te)),
                "nudge1e3_changed_pct": float(100.0 * np.mean((np.abs(p_plus - p_te) > 1e-9) | (np.abs(p_minus - p_te) > 1e-9))),
                **ms,
            }
        ckpt["ca_tie_ctrl"] = tie_ctrl
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  CA tie control saved: hist SENS={tie_ctrl['XGB_hist']['mean_max_sensitivity']:.4f}, exact SENS={tie_ctrl['XGB_exact']['mean_max_sensitivity']:.4f}", flush=True)
    else:
        tie_ctrl = ckpt["ca_tie_ctrl"]
        print("  CA tie control loaded from checkpoint.", flush=True)

    # 2. Equal-budget EBM & Spatial-proxy audit across 10 refits (checkpointed per refit!)
    ext_refits = ca_orig["extended_analysis"]["per_refit"]
    eq_per_refit = ckpt.setdefault("ca_eq_per_refit", {})
    proxy_per_refit = ckpt.setdefault("ca_proxy_per_refit", {})
    lat_i, lon_i = feats.index("Latitude"), feats.index("Longitude")
    nocoord = [c for c in feats if c not in ("Latitude", "Longitude")]
    done_now = 0

    for s in REFIT_SEEDS:
        skey = str(s)
        if skey in eq_per_refit and skey in proxy_per_refit:
            continue
        if max_new is not None and done_now >= max_new:
            break
        t0 = time.perf_counter()
        X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.20, random_state=s)
        X_tr_np, X_te_np = X_tr.to_numpy(dtype=np.float64), X_te.to_numpy(dtype=np.float64)
        train_sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)
        train_med = X_tr.median().to_numpy(dtype=np.float64)
        train_mean = X_tr.mean().to_numpy(dtype=np.float64)

        rng = np.random.default_rng(s)
        bg_shap_i = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
        bg_pdp_i = rng.choice(len(X_tr_np), N_BG_PDP, replace=False)
        ev_i = rng.choice(len(X_te_np), N_EVAL, replace=False)
        X_bg_shap_np = X_tr_np[bg_shap_i]
        X_bg_pdp_np = X_tr_np[bg_pdp_i]
        X_ev_np = X_te_np[ev_i]

        nrng = np.random.default_rng(s + 1000)
        noise = nrng.normal(0.0, NOISE_FRAC * train_sd, size=(N_PERTURB, N_EVAL, len(feats)))
        X_pert_all = (X_ev_np[None, :, :] + noise).reshape(-1, len(feats))

        pdp_grids = [
            np.linspace(np.percentile(X_tr_np[:, j], 5), np.percentile(X_tr_np[:, j], 95), PDP_GRID_POINTS)
            for j in range(len(feats))
        ]
        pdp_nrng = np.random.default_rng(s + 2000)
        pdp_bg_perts = [X_bg_pdp_np + pdp_nrng.normal(0.0, NOISE_FRAC * train_sd, size=X_bg_pdp_np.shape) for _ in range(N_PERTURB)]

        ebm_eq = ExplainableBoostingRegressor(**CA_EBM_EQ_PARAMS, random_state=s, n_jobs=-1).fit(X_tr, y_tr)
        eq_res = eval_ebm_full_refit(
            ebm_eq, X_tr_np, X_te_np, y_te, X_bg_shap_np, X_bg_pdp_np, X_ev_np, X_pert_all,
            train_med, train_mean, pdp_grids, pdp_bg_perts, feats, joint_specs, cond_cols, s
        )
        eq_per_refit[skey] = strip_arrays(eq_res)

        xgb_m = xgb.XGBRegressor(**XGB_BASE_PARAMS, random_state=s, n_jobs=-1).fit(X_tr, y_tr)
        ebm_o = ExplainableBoostingRegressor(**EBM_ORIG_PARAMS, random_state=s, n_jobs=-1).fit(X_tr, y_tr)
        xgb_nc = xgb.XGBRegressor(**XGB_BASE_PARAMS, random_state=s, n_jobs=-1).fit(X_tr[nocoord], y_tr)
        ebm_nc = ExplainableBoostingRegressor(**EBM_ORIG_PARAMS, random_state=s, n_jobs=-1).fit(X_tr[nocoord], y_tr)

        med_y = float(np.median(y_tr))
        med_lat = float(np.median(X_tr_np[:, lat_i]))
        med_lon = float(np.median(X_tr_np[:, lon_i]))
        north = X_te_np[:, lat_i] >= med_lat
        south = ~north
        west = X_te_np[:, lon_i] <= med_lon
        east = ~west

        def group_stats(preds, y_true, g1, g2):
            r1 = float(np.mean(preds[g1] >= med_y))
            r2 = float(np.mean(preds[g2] >= med_y))
            ratio = min(r1, r2) / max(r1, r2) if max(r1, r2) > 0 else np.nan
            mae1 = float(mean_absolute_error(y_true[g1], preds[g1]))
            mae2 = float(mean_absolute_error(y_true[g2], preds[g2]))
            mae_ratio = min(mae1, mae2) / max(mae1, mae2) if max(mae1, mae2) > 0 else np.nan
            res1 = float(np.mean(preds[g1] - y_true[g1]))
            res2 = float(np.mean(preds[g2] - y_true[g2]))
            return {"r1": r1, "r2": r2, "fav_ratio": ratio, "mae_ratio": mae_ratio, "res_g1": res1, "res_g2": res2, "res_gap": res1 - res2}

        p_xgb, p_ebm = xgb_m.predict(X_te), ebm_o.predict(X_te)
        p_xnc, p_enc = xgb_nc.predict(X_te[nocoord]), ebm_nc.predict(X_te[nocoord])

        te_exp = shap.TreeExplainer(xgb_m, data=X_tr.iloc[bg_shap_i], feature_perturbation="interventional")
        phi_x = np.asarray(te_exp.shap_values(X_te.iloc[ev_i]), dtype=np.float64)
        phi_e = ebm_exact_shap(ebm_o, X_ev_np, X_bg_shap_np)
        coord_share_x = float(100.0 * np.mean((np.abs(phi_x[:, lat_i]) + np.abs(phi_x[:, lon_i])) / np.sum(np.abs(phi_x), axis=1)))
        coord_share_e = float(100.0 * np.mean((np.abs(phi_e[:, lat_i]) + np.abs(phi_e[:, lon_i])) / np.sum(np.abs(phi_e), axis=1)))

        proxy_per_refit[skey] = {
            "coord_shap_share_pct": {"XGBoost": coord_share_x, "EBM": coord_share_e},
            "obs_NS": group_stats(y_te, y_te, north, south),
            "obs_WE": group_stats(y_te, y_te, west, east),
            "xgb_NS": group_stats(p_xgb, y_te, north, south),
            "ebm_NS": group_stats(p_ebm, y_te, north, south),
            "xgb_WE": group_stats(p_xgb, y_te, west, east),
            "ebm_WE": group_stats(p_ebm, y_te, west, east),
            "xgb_nocoord_r2": float(r2_score(y_te, p_xnc)),
            "ebm_nocoord_r2": float(r2_score(y_te, p_enc)),
            "xgb_nocoord_NS": group_stats(p_xnc, y_te, north, south),
            "ebm_nocoord_NS": group_stats(p_enc, y_te, north, south),
        }
        joblib.dump(ckpt, CKPT_PATH)
        done_now += 1
        print(f"  CA refit s={s} done in {time.perf_counter()-t0:.1f}s: EBM-eq R2={eq_res['perf']['r2']:.4f}, SENS={eq_res['shap']['stab_sens']['mean_max_sensitivity']:.4f}, rho={eq_res['shap']['stab_sens']['mean_spearman']:.4f}", flush=True)

    print(f"  California completed refits: {len(eq_per_refit)}/{len(REFIT_SEEDS)}", flush=True)
    if len(eq_per_refit) == len(REFIT_SEEDS):
        seeds_s = [str(s) for s in REFIT_SEEDS]
        eq_summary = {
            "test_r2": paired_summary([ext_refits[s]["performance"]["XGBoost"]["r2"] for s in seeds_s], [eq_per_refit[s]["perf"]["r2"] for s in seeds_s]),
            "test_rmse": paired_summary([ext_refits[s]["performance"]["XGBoost"]["rmse"] for s in seeds_s], [eq_per_refit[s]["perf"]["rmse"] for s in seeds_s]),
            "shap_max_sensitivity": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["mean_max_sensitivity"] for s in seeds_s], [eq_per_refit[s]["shap"]["stab_sens"]["mean_max_sensitivity"] for s in seeds_s]),
            "shap_spearman_rho": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["mean_spearman"] for s in seeds_s], [eq_per_refit[s]["shap"]["stab_sens"]["mean_spearman"] for s in seeds_s]),
            "shap_top1_retention_pct": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["top1_retention_pct"] for s in seeds_s], [eq_per_refit[s]["shap"]["stab_sens"]["top1_retention_pct"] for s in seeds_s]),
            "shap_srg_median": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["flipping"]["median"]["srg_delta"] for s in seeds_s], [eq_per_refit[s]["shap"]["flipping"]["median"]["srg_delta"] for s in seeds_s]),
            "shap_srg_mean": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["flipping"]["mean"]["srg_delta"] for s in seeds_s], [eq_per_refit[s]["shap"]["flipping"]["mean"]["srg_delta"] for s in seeds_s]),
            "shap_sparsity_k90": paired_summary([ext_refits[s]["exact_shap"]["XGBoost"]["sparsity"]["t90"] for s in seeds_s], [eq_per_refit[s]["shap"]["sparsity"]["t90"] for s in seeds_s]),
            "pdp_curve_deviation": paired_summary([ext_refits[s]["pdp"]["XGBoost"]["mean_curve_deviation"] for s in seeds_s], [eq_per_refit[s]["pdp"]["stability"]["mean_curve_deviation"] for s in seeds_s]),
        }
        proxy_summary = {
            "coord_shap_share_pct": paired_summary(
                [proxy_per_refit[s]["coord_shap_share_pct"]["XGBoost"] for s in seeds_s],
                [proxy_per_refit[s]["coord_shap_share_pct"]["EBM"] for s in seeds_s],
            ),
            "obs_NS_fav_ratio": single_summary([proxy_per_refit[s]["obs_NS"]["fav_ratio"] for s in seeds_s]),
            "obs_WE_fav_ratio": single_summary([proxy_per_refit[s]["obs_WE"]["fav_ratio"] for s in seeds_s]),
            "xgb_NS_fav_ratio": single_summary([proxy_per_refit[s]["xgb_NS"]["fav_ratio"] for s in seeds_s]),
            "ebm_NS_fav_ratio": single_summary([proxy_per_refit[s]["ebm_NS"]["fav_ratio"] for s in seeds_s]),
            "xgb_WE_fav_ratio": single_summary([proxy_per_refit[s]["xgb_WE"]["fav_ratio"] for s in seeds_s]),
            "ebm_WE_fav_ratio": single_summary([proxy_per_refit[s]["ebm_WE"]["fav_ratio"] for s in seeds_s]),
            "xgb_NS_mae_ratio": single_summary([proxy_per_refit[s]["xgb_NS"]["mae_ratio"] for s in seeds_s]),
            "ebm_NS_mae_ratio": single_summary([proxy_per_refit[s]["ebm_NS"]["mae_ratio"] for s in seeds_s]),
            "xgb_NS_res_gap": single_summary([proxy_per_refit[s]["xgb_NS"]["res_gap"] for s in seeds_s]),
            "ebm_NS_res_gap": single_summary([proxy_per_refit[s]["ebm_NS"]["res_gap"] for s in seeds_s]),
            "xgb_nocoord_r2": single_summary([proxy_per_refit[s]["xgb_nocoord_r2"] for s in seeds_s]),
            "ebm_nocoord_r2": single_summary([proxy_per_refit[s]["ebm_nocoord_r2"] for s in seeds_s]),
            "xgb_nocoord_NS_fav_ratio": single_summary([proxy_per_refit[s]["xgb_nocoord_NS"]["fav_ratio"] for s in seeds_s]),
            "ebm_nocoord_NS_fav_ratio": single_summary([proxy_per_refit[s]["ebm_nocoord_NS"]["fav_ratio"] for s in seeds_s]),
            "xgb_nocoord_NS_res_north": single_summary([proxy_per_refit[s]["xgb_nocoord_NS"]["res_g1"] for s in seeds_s]),
            "ebm_nocoord_NS_res_north": single_summary([proxy_per_refit[s]["ebm_nocoord_NS"]["res_g1"] for s in seeds_s]),
        }
        ckpt["california"] = {
            "orig_summary": ca_orig["extended_analysis"]["refits_summary"],
            "orig_s42_noise_and_timing": ca_orig["extended_analysis"]["s42_noise_and_timing"],
            "orig_s42_extra": ca_orig["extended_analysis"]["s42_extra"],
            "orig_per_refit_flipping": {
                s: {m: ext_refits[s]["exact_shap"][m]["flipping"] for m in ("XGBoost", "EBM")}
                for s in seeds_s
            },
            "tie_control_s42": tie_ctrl,
            "ebm_eq_params": CA_EBM_EQ_PARAMS,
            "ebm_eq_summary": eq_summary,
            "ebm_eq_per_refit": eq_per_refit,
            "spatial_proxy_summary": proxy_summary,
            "spatial_proxy_per_refit": proxy_per_refit,
        }
        joblib.dump(ckpt, CKPT_PATH)
        print("  Finalised and saved complete California stage!", flush=True)


# ---------------------------------------------------------------------------
# Per-Config Checkpointed 75-Fit Equal-Budget EBM Search (15 configs x 5 folds)
# ---------------------------------------------------------------------------
def _fit_one_cv_fold(params, X_tr_np, y_tr, tr_i, va_i):
    m = ExplainableBoostingRegressor(**params, random_state=42, n_jobs=1)
    m.fit(X_tr_np[tr_i], y_tr[tr_i])
    preds = m.predict(X_tr_np[va_i])
    return float(root_mean_squared_error(y_tr[va_i], preds))


def run_dataset_ebm_cv(ds_name, df, feats, target, ckpt, max_new=None):
    print(f"=== Stage: {ds_name} Equal-Budget 75-Fit EBM CV (Checkpointed per Config) ===", flush=True)
    X_all, y_all = df[feats], df[target].to_numpy(dtype=np.float64)
    X_tr, _, y_tr, _ = train_test_split(X_all, y_all, test_size=0.20, random_state=42)
    X_tr_np = X_tr.to_numpy(dtype=np.float64)

    configs = list(ParameterSampler(EBM_EQ_SEARCH_SPACE, n_iter=15, random_state=42))
    kf = list(KFold(n_splits=5, shuffle=False).split(X_tr_np))
    cv_store = ckpt.setdefault(f"{ds_name}_cv_configs", {})
    done_now = 0

    for idx, cfg in enumerate(configs):
        key = str(idx)
        if key in cv_store:
            continue
        if max_new is not None and done_now >= max_new:
            break
        t0 = time.perf_counter()
        fold_rmses = Parallel(n_jobs=2)(
            delayed(_fit_one_cv_fold)(cfg, X_tr_np, y_tr, tr_i, va_i) for tr_i, va_i in kf
        )
        mean_rmse = float(np.mean(fold_rmses))
        cv_store[key] = {"params": cfg, "fold_rmses": fold_rmses, "mean_rmse": mean_rmse}
        joblib.dump(ckpt, CKPT_PATH)
        done_now += 1
        print(f"  [{ds_name} CV {idx+1}/15 in {time.perf_counter()-t0:.1f}s] RMSE={mean_rmse:.4f} | {cfg}", flush=True)

    print(f"  {ds_name} CV progress: {len(cv_store)}/15 configs", flush=True)
    if len(cv_store) == 15:
        best_entry = min(cv_store.values(), key=lambda d: d["mean_rmse"])
        ckpt[f"{ds_name}_ebm_eq_best"] = {
            "ebm_eq_params": best_entry["params"],
            "ebm_eq_cv_rmse": best_entry["mean_rmse"],
        }
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  {ds_name} BEST EBM-eq (75 fits): CV_RMSE={best_entry['mean_rmse']:.4f}, params={best_entry['params']}", flush=True)


# ---------------------------------------------------------------------------
# Generic s=42 Controls (Checkpointed per Block: Tie/Radius, Noise, Timings, Off-Manifold)
# ---------------------------------------------------------------------------
def run_dataset_s42_controls(ds_name, df, feats, target, meta, perm_evals_pair, pair_cols, ckpt):
    best_key = f"{ds_name}_ebm_eq_best"
    if best_key not in ckpt:
        raise RuntimeError(f"Complete {ds_name}_cv (15/15 configs) first!")
    ebm_eq_params = ckpt[best_key]["ebm_eq_params"]
    ebm_eq_cv_rmse = ckpt[best_key]["ebm_eq_cv_rmse"]

    audit = ckpt.setdefault(f"{ds_name}_s42_audit", {})
    audit["meta"] = meta
    audit["ebm_eq_params"] = ebm_eq_params
    audit["ebm_eq_cv_rmse"] = ebm_eq_cv_rmse

    print(f"=== Stage: {ds_name} s=42 Controls (Checkpointed per Block) ===", flush=True)
    X_all, y_all = df[feats], df[target].to_numpy(dtype=np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.20, random_state=42)
    X_tr_np, X_te_np = X_tr.to_numpy(dtype=np.float64), X_te.to_numpy(dtype=np.float64)
    sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)

    rng = np.random.default_rng(42)
    bg_shap_i = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
    bg_pdp_i = rng.choice(len(X_tr_np), N_BG_PDP, replace=False)
    ev_i = rng.choice(len(X_te_np), N_EVAL, replace=False)
    X_bg_shap_df, X_bg_shap_np = X_tr.iloc[bg_shap_i], X_tr_np[bg_shap_i]
    X_bg_pdp_np = X_tr_np[bg_pdp_i]
    X_ev_df, X_ev_np = X_te.iloc[ev_i], X_te_np[ev_i]

    xgb_exact = xgb.XGBRegressor(**XGB_BASE_PARAMS, tree_method="exact", random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    ebm_orig = ExplainableBoostingRegressor(**EBM_ORIG_PARAMS, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pe_small = perm_evals_pair[0]

    # Exact closed-form verification
    if "ebm_closed_form_max_diff" not in audit:
        phi_ebm_cf = ebm_exact_shap(ebm_orig, X_ev_np[:20], X_bg_shap_np)
        phi_ebm_perm = compute_perm_shap(make_ebm_predict_fn(ebm_orig), X_bg_shap_np, X_ev_np[:20], seed=42, max_evals=pe_small)
        max_cf_diff = float(np.max(np.abs(phi_ebm_cf - phi_ebm_perm)))
        pdp_cf = ebm_exact_pdp_values(ebm_orig, X_ev_np[:20], X_bg_pdp_np, (0,))
        B = np.repeat(X_bg_pdp_np[None, :, :], 20, axis=0)
        B[:, :, 0] = X_ev_np[:20, 0][:, None]
        pdp_bf = ebm_orig.predict(B.reshape(-1, len(feats))).reshape(20, -1).mean(axis=1)
        max_pdp_diff = float(np.max(np.abs(pdp_cf - pdp_bf)))
        assert max_cf_diff < 1e-11 and max_pdp_diff < 1e-11
        audit["ebm_closed_form_max_diff"] = max_cf_diff
        audit["ebm_pdp_closed_form_max_diff"] = max_pdp_diff
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  {ds_name} exact closed-form verified: SHAP diff={max_cf_diff:.2e}, PDP diff={max_pdp_diff:.2e}", flush=True)

    # Block 1: Split-threshold tie control (hist vs exact) & multi-radius (1%, 5% SD)
    if "tie_and_radius" not in audit:
        t0 = time.perf_counter()
        xgb_hist = xgb.XGBRegressor(**XGB_BASE_PARAMS, tree_method="hist", random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        ebm_eq = ExplainableBoostingRegressor(**ebm_eq_params, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        tie_and_radius = {}
        for radius in [0.01, 0.05]:
            nrng = np.random.default_rng(1042)
            noise = nrng.normal(0.0, radius * sd, size=(N_PERTURB, N_EVAL, len(feats)))
            X_pert_all = (X_ev_np[None, :, :] + noise).reshape(-1, len(feats))
            X_pert_df = pd.DataFrame(X_pert_all, columns=feats)
            r_res = {}
            models_to_check = (
                [("XGB_hist", xgb_hist, False), ("XGB_exact", xgb_exact, False), ("EBM_orig", ebm_orig, True), ("EBM_eq", ebm_eq, True)]
                if radius == 0.01
                else [("XGB_exact", xgb_exact, False), ("EBM_orig", ebm_orig, True), ("EBM_eq", ebm_eq, True)]
            )
            for nm, mod, is_e in models_to_check:
                p_te = mod.predict(X_te)
                if is_e:
                    phi = ebm_exact_shap(mod, X_ev_np, X_bg_shap_np)
                    pphi = ebm_exact_shap(mod, X_pert_all, X_bg_shap_np).reshape(N_PERTURB, N_EVAL, -1)
                else:
                    te = shap.TreeExplainer(mod, data=X_bg_shap_df, feature_perturbation="interventional")
                    phi = np.asarray(te.shap_values(X_ev_df), dtype=np.float64)
                    pphi = np.asarray(te.shap_values(X_pert_df), dtype=np.float64).reshape(N_PERTURB, N_EVAL, -1)
                op = mod.predict(X_ev_np)
                pp = mod.predict(X_pert_all).reshape(N_PERTURB, N_EVAL)
                ms = compute_shap_metrics(phi, [pphi[m] for m in range(N_PERTURB)], op, [pp[m] for m in range(N_PERTURB)])
                p_plus = mod.predict(X_te_np + 1e-3)
                p_minus = mod.predict(X_te_np - 1e-3)
                r_res[nm] = {
                    "r2": float(r2_score(y_te, p_te)),
                    "rmse": float(root_mean_squared_error(y_te, p_te)),
                    "nudge1e3_changed_pct": float(100.0 * np.mean((np.abs(p_plus - p_te) > 1e-9) | (np.abs(p_minus - p_te) > 1e-9))),
                    **ms,
                }
            tie_and_radius[f"noise_{int(radius*100)}pct"] = r_res
            print(f"  {ds_name} radius {int(radius*100)}% ({time.perf_counter()-t0:.1f}s): " + " | ".join(f"{k}: SENS={v['mean_max_sensitivity']:.4f}, rho={v['mean_spearman']:.4f}" for k, v in r_res.items()), flush=True)
        audit["tie_and_radius"] = tie_and_radius
        joblib.dump(ckpt, CKPT_PATH)

    # Block 2: Permutation-SHAP noise audit
    if "noise_audit" not in audit:
        t0 = time.perf_counter()
        xgb_fn = make_xgb_predict_fn(xgb_exact)
        ebm_fn = make_ebm_predict_fn(ebm_orig)
        te_exact = shap.TreeExplainer(xgb_exact, data=X_bg_shap_df, feature_perturbation="interventional")
        phi_xgb_exact = np.asarray(te_exact.shap_values(X_ev_df), dtype=np.float64)
        phi_ebm_exact = ebm_exact_shap(ebm_orig, X_ev_np, X_bg_shap_np)
        noise_audit = {}
        for idx_me, me in enumerate(perm_evals_pair):
            n_draws = N_PERTURB if idx_me == 0 else 10
            xgb_draws = [compute_perm_shap(xgb_fn, X_bg_shap_np, X_ev_np, seed=500 + k, max_evals=me) for k in range(n_draws)]
            xm = compute_shap_metrics(xgb_draws[0], xgb_draws, None, None)
            mae_vs_exact = float(np.mean(np.abs(xgb_draws[0] - phi_xgb_exact)))
            ebm_draws = [compute_perm_shap(ebm_fn, X_bg_shap_np, X_ev_np, seed=500 + k, max_evals=me) for k in range(3)]
            em = compute_shap_metrics(ebm_draws[0], ebm_draws, None, None)
            noise_audit[f"max_evals_{me}"] = {
                "xgb_noise_max_sensitivity": xm["mean_max_sensitivity"],
                "xgb_noise_spearman": xm["mean_spearman"],
                "xgb_noise_top1_pct": xm["top1_retention_pct"],
                "xgb_mae_vs_exact": mae_vs_exact,
                "ebm_noise_max_sensitivity": em["mean_max_sensitivity"],
                "ebm_noise_spearman": em["mean_spearman"],
                "ebm_noise_top1_pct": em["top1_retention_pct"],
                "ebm_mae_vs_exact": float(np.mean(np.abs(ebm_draws[0] - phi_ebm_exact))),
            }
            print(f"  {ds_name} PermSHAP({me}) noise ({time.perf_counter()-t0:.1f}s): XGB SENS={xm['mean_max_sensitivity']:.4f}, rho={xm['mean_spearman']:.4f}, MAE={mae_vs_exact:.4f} | EBM SENS={em['mean_max_sensitivity']:.2e}", flush=True)
        audit["noise_audit"] = noise_audit
        joblib.dump(ckpt, CKPT_PATH)

    # Block 3: Clean median runtime scaling (n = 50, 100, 200)
    if "timings" not in audit:
        xgb_fn = make_xgb_predict_fn(xgb_exact)
        ebm_fn = make_ebm_predict_fn(ebm_orig)
        te_exact = shap.TreeExplainer(xgb_exact, data=X_bg_shap_df, feature_perturbation="interventional")
        tree_path = shap.TreeExplainer(xgb_exact, feature_perturbation="tree_path_dependent")
        pdp_grids = [
            np.linspace(np.percentile(X_tr_np[:, j], 5), np.percentile(X_tr_np[:, j], 95), PDP_GRID_POINTS)
            for j in range(len(feats))
        ]
        timings = {k: {} for k in [
            "XGB_TreeSHAP_interventional", "XGB_TreeSHAP_path", f"XGB_PermSHAP_{pe_small}",
            "EBM_ExactCF", f"EBM_PermSHAP_{pe_small}", "XGB_PDP", "EBM_PDP"
        ]}

        def med_time(fn, reps=5):
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts))

        for n in [50, 100, 200]:
            sub_df = X_te.iloc[ev_i[:n]]
            sub_np = X_te_np[ev_i[:n]]
            bg_n = X_tr_np[bg_pdp_i[:n]]
            timings["XGB_TreeSHAP_interventional"][str(n)] = med_time(lambda: te_exact.shap_values(sub_df))
            timings["XGB_TreeSHAP_path"][str(n)] = med_time(lambda: tree_path.shap_values(sub_df))
            timings[f"XGB_PermSHAP_{pe_small}"][str(n)] = med_time(lambda: compute_perm_shap(xgb_fn, X_bg_shap_np, sub_np, 42, pe_small), reps=3)
            timings["EBM_ExactCF"][str(n)] = med_time(lambda: ebm_exact_shap(ebm_orig, sub_np, X_bg_shap_np))
            timings[f"EBM_PermSHAP_{pe_small}"][str(n)] = med_time(lambda: compute_perm_shap(ebm_fn, X_bg_shap_np, sub_np, 42, pe_small), reps=3)
            timings["XGB_PDP"][str(n)] = med_time(lambda: compute_pdp_curves(xgb_fn, bg_n, pdp_grids))
            timings["EBM_PDP"][str(n)] = med_time(lambda: compute_pdp_curves(ebm_fn, bg_n, pdp_grids, ebm_model=ebm_orig))

        audit["timings"] = timings
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  {ds_name} n=200 timings saved: XGB_Int={timings['XGB_TreeSHAP_interventional']['200']:.3f}s, XGB_Path={timings['XGB_TreeSHAP_path']['200']:.3f}s, EBM_CF={timings['EBM_ExactCF']['200']*1e3:.2f}ms", flush=True)

    # Block 4: Off-manifold 20x20 grid audit + EBM interaction inventory
    if "off_manifold_20x20" not in audit:
        c1, c2 = pair_cols
        i1, i2 = feats.index(c1), feats.index(c2)
        e1 = np.linspace(np.percentile(X_tr_np[:, i1], 1), np.percentile(X_tr_np[:, i1], 99), 21)
        e2 = np.linspace(np.percentile(X_tr_np[:, i2], 1), np.percentile(X_tr_np[:, i2], 99), 21)
        H_tr, _, _ = np.histogram2d(X_tr_np[:, i1], X_tr_np[:, i2], bins=[e1, e2])
        b1_te = np.clip(np.digitize(X_te_np[:, i1], e1) - 1, 0, 19)
        b2_te = np.clip(np.digitize(X_te_np[:, i2], e2) - 1, 0, 19)
        b2_bg = np.clip(np.digitize(X_bg_pdp_np[:, i2], e2) - 1, 0, 19)
        test_empty_pct = float(100.0 * np.mean(H_tr[b1_te, b2_te] == 0))
        pdp_empty_pct = float(100.0 * np.mean(H_tr[b1_te[:, None], b2_bg[None, :]] == 0))
        t_ev = ebm_orig.eval_terms(X_te_np)
        ebm_interactions = [
            {"pair": [feats[idx] for idx in tf], "test_sd": float(np.std(t_ev[:, ti]))}
            for ti, tf in enumerate(ebm_orig.term_features_) if len(tf) == 2
        ]
        audit["off_manifold_20x20"] = {
            "pair": [c1, c2],
            "pdp_marginal_empty_cell_pct": pdp_empty_pct,
            "test_observed_empty_cell_pct": test_empty_pct,
        }
        audit["ebm_orig_interactions"] = ebm_interactions
        joblib.dump(ckpt, CKPT_PATH)
        print(f"  {ds_name} off-manifold audit saved: PDP empty cells={pdp_empty_pct:.1f}% vs test {test_empty_pct:.1f}%", flush=True)


# ---------------------------------------------------------------------------
# Generic 10-Refit Runner (Checkpointed per refit)
# ---------------------------------------------------------------------------
def compute_hmda_fairness_refit(samp, te_idx, y_tr, y_te, X_tr, X_te, feats, pred_xgb, pred_ebm, phi_xgb, phi_ebm, seed):
    med_y = float(np.median(y_tr))
    te_df = samp.iloc[te_idx]
    groups = {
        "Black_vs_White": (
            (te_df["derived_race"] == "Black or African American").to_numpy(),
            (te_df["derived_race"] == "White").to_numpy(),
        ),
        "Hisp_vs_NonHisp": (
            (te_df["derived_ethnicity"] == "Hispanic or Latino").to_numpy(),
            (te_df["derived_ethnicity"] == "Not Hispanic or Latino").to_numpy(),
        ),
        "Female_vs_Male": (
            (te_df["derived_sex"] == "Female").to_numpy(),
            (te_df["derived_sex"] == "Male").to_numpy(),
        ),
    }

    def gstats(preds, m1, m2):
        r1 = float(np.mean(preds[m1] <= med_y))
        r2 = float(np.mean(preds[m2] <= med_y))
        ratio = r1 / r2 if r2 > 0 else np.nan
        mae1 = float(mean_absolute_error(y_te[m1], preds[m1]))
        mae2 = float(mean_absolute_error(y_te[m2], preds[m2]))
        res1 = float(np.mean(preds[m1] - y_te[m1]))
        res2 = float(np.mean(preds[m2] - y_te[m2]))
        return {
            "n1": int(m1.sum()), "n2": int(m2.sum()),
            "r1": r1, "r2": r2, "fav_ratio": ratio,
            "mean_pred_gap": float(np.mean(preds[m1]) - np.mean(preds[m2])),
            "mae_ratio": mae1 / mae2 if mae2 > 0 else np.nan,
            "res_g1": res1, "res_g2": res2, "res_gap": res1 - res2,
        }

    # Tract-proxy ablation (drop the 4 census-tract features)
    tract_cols = [c for c in feats if c.startswith("tract_") or c.startswith("ffiec_")]
    tract_idxs = [feats.index(c) for c in tract_cols]
    notract = [c for c in feats if c not in tract_cols]
    mx_nt = xgb.XGBRegressor(**XGB_BASE_PARAMS, tree_method="exact", random_state=seed, n_jobs=-1).fit(X_tr[notract], y_tr)
    me_nt = ExplainableBoostingRegressor(**EBM_ORIG_PARAMS, random_state=seed, n_jobs=-1).fit(X_tr[notract], y_tr)
    p_xnt, p_ent = mx_nt.predict(X_te[notract]), me_nt.predict(X_te[notract])

    tract_share_x = float(100.0 * np.mean(np.sum(np.abs(phi_xgb[:, tract_idxs]), axis=1) / np.sum(np.abs(phi_xgb), axis=1)))
    tract_share_e = float(100.0 * np.mean(np.sum(np.abs(phi_ebm[:, tract_idxs]), axis=1) / np.sum(np.abs(phi_ebm), axis=1)))

    out = {
        "train_median_k": med_y,
        "tract_shap_share_pct": {"XGBoost": tract_share_x, "EBM": tract_share_e},
        "notract_r2": {"XGBoost": float(r2_score(y_te, p_xnt)), "EBM": float(r2_score(y_te, p_ent))},
        "groups": {},
    }
    for gname, (m1, m2) in groups.items():
        out["groups"][gname] = {
            "observed": gstats(y_te, m1, m2),
            "XGBoost": gstats(pred_xgb, m1, m2),
            "EBM": gstats(pred_ebm, m1, m2),
            "XGBoost_notract": gstats(p_xnt, m1, m2),
            "EBM_notract": gstats(p_ent, m1, m2),
        }
    return out


def run_dataset_refits(ds_name, df, feats, target, joint_specs, cond_cols, ckpt, max_new=None, is_hmda=False):
    best_key = f"{ds_name}_ebm_eq_best"
    if best_key not in ckpt:
        raise RuntimeError(f"Run {ds_name}_cv (15/15) first!")
    ebm_eq_params = ckpt[best_key]["ebm_eq_params"]

    refits_key = f"{ds_name}_refits"
    if refits_key not in ckpt:
        ckpt[refits_key] = {}

    X_all, y_all = df[feats], df[target].to_numpy(dtype=np.float64)
    all_idx = np.arange(len(df))
    done_now = 0

    for s in REFIT_SEEDS:
        skey = str(s)
        if skey in ckpt[refits_key]:
            continue
        if max_new is not None and done_now >= max_new:
            break
        t0 = time.perf_counter()
        tr_idx, te_idx = train_test_split(all_idx, test_size=0.20, random_state=s)
        X_tr, X_te = X_all.iloc[tr_idx], X_all.iloc[te_idx]
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        X_tr_np, X_te_np = X_tr.to_numpy(dtype=np.float64), X_te.to_numpy(dtype=np.float64)
        train_sd = X_tr.std(ddof=1).to_numpy(dtype=np.float64)
        train_med = X_tr.median().to_numpy(dtype=np.float64)
        train_mean = X_tr.mean().to_numpy(dtype=np.float64)

        rng = np.random.default_rng(s)
        bg_shap_i = rng.choice(len(X_tr_np), N_BG_SHAP, replace=False)
        bg_pdp_i = rng.choice(len(X_tr_np), N_BG_PDP, replace=False)
        ev_i = rng.choice(len(X_te_np), N_EVAL, replace=False)
        X_bg_shap_np = X_tr_np[bg_shap_i]
        X_bg_pdp_np = X_tr_np[bg_pdp_i]
        X_ev_np = X_te_np[ev_i]

        nrng = np.random.default_rng(s + 1000)
        noise = nrng.normal(0.0, NOISE_FRAC * train_sd, size=(N_PERTURB, N_EVAL, len(feats)))
        X_pert_all = (X_ev_np[None, :, :] + noise).reshape(-1, len(feats))

        pdp_grids = [
            np.linspace(np.percentile(X_tr_np[:, j], 5), np.percentile(X_tr_np[:, j], 95), PDP_GRID_POINTS)
            for j in range(len(feats))
        ]
        pdp_nrng = np.random.default_rng(s + 2000)
        pdp_bg_perts = [X_bg_pdp_np + pdp_nrng.normal(0.0, NOISE_FRAC * train_sd, size=X_bg_pdp_np.shape) for _ in range(N_PERTURB)]

        xgb_m = xgb.XGBRegressor(**XGB_BASE_PARAMS, tree_method="exact", random_state=s, n_jobs=-1).fit(X_tr, y_tr)
        ebm_o = ExplainableBoostingRegressor(**EBM_ORIG_PARAMS, random_state=s, n_jobs=-1).fit(X_tr, y_tr)
        ebm_eq = ExplainableBoostingRegressor(**ebm_eq_params, random_state=s, n_jobs=-1).fit(X_tr, y_tr)

        res_x = eval_xgb_full_refit(
            xgb_m, X_tr, X_te, X_te_np, y_te, bg_shap_i, X_bg_pdp_np, ev_i, X_ev_np, X_pert_all,
            train_med, train_mean, pdp_grids, pdp_bg_perts, feats, joint_specs, cond_cols, s
        )
        res_eo = eval_ebm_full_refit(
            ebm_o, X_tr_np, X_te_np, y_te, X_bg_shap_np, X_bg_pdp_np, X_ev_np, X_pert_all,
            train_med, train_mean, pdp_grids, pdp_bg_perts, feats, joint_specs, cond_cols, s
        )
        res_eeq = eval_ebm_full_refit(
            ebm_eq, X_tr_np, X_te_np, y_te, X_bg_shap_np, X_bg_pdp_np, X_ev_np, X_pert_all,
            train_med, train_mean, pdp_grids, pdp_bg_perts, feats, joint_specs, cond_cols, s
        )

        rec = {
            "XGB_exact": strip_arrays(res_x),
            "EBM_orig": strip_arrays(res_eo),
            "EBM_eq": strip_arrays(res_eeq),
        }
        if is_hmda:
            rec["fairness"] = compute_hmda_fairness_refit(
                df, te_idx, y_tr, y_te, X_tr, X_te, feats,
                res_x["pred_te"], res_eo["pred_te"], res_x["phi"], res_eo["phi"], s
            )

        ckpt[refits_key][skey] = rec
        joblib.dump(ckpt, CKPT_PATH)
        done_now += 1
        print(
            f"  [{ds_name} s={s} in {time.perf_counter()-t0:.1f}s] "
            f"R2: XGB={res_x['perf']['r2']:.4f}, EBM={res_eo['perf']['r2']:.4f}, EBM-eq={res_eeq['perf']['r2']:.4f} | "
            f"SENS: XGB={res_x['shap']['stab_sens']['mean_max_sensitivity']:.4f}, EBM={res_eo['shap']['stab_sens']['mean_max_sensitivity']:.4f}, EBM-eq={res_eeq['shap']['stab_sens']['mean_max_sensitivity']:.4f}",
            flush=True,
        )

    print(f"  {ds_name} completed refits: {len(ckpt[refits_key])}/{len(REFIT_SEEDS)}", flush=True)


def summarise_dataset_refits(refits_dict, feats, joint_names, cond_cols, is_hmda=False):
    seeds_s = [str(s) for s in REFIT_SEEDS]

    def build_pair_summary(ebm_key):
        out = {
            "test_r2": paired_summary([refits_dict[s]["XGB_exact"]["perf"]["r2"] for s in seeds_s], [refits_dict[s][ebm_key]["perf"]["r2"] for s in seeds_s]),
            "test_rmse": paired_summary([refits_dict[s]["XGB_exact"]["perf"]["rmse"] for s in seeds_s], [refits_dict[s][ebm_key]["perf"]["rmse"] for s in seeds_s]),
            "test_mae": paired_summary([refits_dict[s]["XGB_exact"]["perf"]["mae"] for s in seeds_s], [refits_dict[s][ebm_key]["perf"]["mae"] for s in seeds_s]),
            "shap_max_sensitivity": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["stab_sens"]["mean_max_sensitivity"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["stab_sens"]["mean_max_sensitivity"] for s in seeds_s]),
            "shap_spearman_rho": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["stab_sens"]["mean_spearman"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["stab_sens"]["mean_spearman"] for s in seeds_s]),
            "shap_top1_retention_pct": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["stab_sens"]["top1_retention_pct"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["stab_sens"]["top1_retention_pct"] for s in seeds_s]),
            "shap_max_pred_change": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["stab_sens"]["mean_max_pred_change"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["stab_sens"]["mean_max_pred_change"] for s in seeds_s]),
            "shap_srg_median": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["flipping"]["median"]["srg_delta"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["flipping"]["median"]["srg_delta"] for s in seeds_s]),
            "shap_srg_mean": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["flipping"]["mean"]["srg_delta"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["flipping"]["mean"]["srg_delta"] for s in seeds_s]),
            "shap_sparsity_k90": paired_summary([refits_dict[s]["XGB_exact"]["shap"]["sparsity"]["t90"] for s in seeds_s], [refits_dict[s][ebm_key]["shap"]["sparsity"]["t90"] for s in seeds_s]),
            "pdp_curve_deviation": paired_summary([refits_dict[s]["XGB_exact"]["pdp"]["stability"]["mean_curve_deviation"] for s in seeds_s], [refits_dict[s][ebm_key]["pdp"]["stability"]["mean_curve_deviation"] for s in seeds_s]),
            "pdp_spearman_rho": paired_summary([refits_dict[s]["XGB_exact"]["pdp"]["stability"]["mean_spearman"] for s in seeds_s], [refits_dict[s][ebm_key]["pdp"]["stability"]["mean_spearman"] for s in seeds_s]),
            "pdp_upsilon_univariate": {
                c: paired_summary([refits_dict[s]["XGB_exact"]["pdp"]["upsilon"]["univariate"][c] for s in seeds_s], [refits_dict[s][ebm_key]["pdp"]["upsilon"]["univariate"][c] for s in seeds_s])
                for c in feats
            },
            "pdp_upsilon_joints": {
                jn: paired_summary([refits_dict[s]["XGB_exact"]["pdp"]["upsilon"]["joints"][jn] for s in seeds_s], [refits_dict[s][ebm_key]["pdp"]["upsilon"]["joints"][jn] for s in seeds_s])
                for jn in joint_names
            },
            "pdp_upsilon_cond": {
                cc: paired_summary([refits_dict[s]["XGB_exact"]["pdp"]["upsilon"]["conditional_20bin"][cc] for s in seeds_s], [refits_dict[s][ebm_key]["pdp"]["upsilon"]["conditional_20bin"][cc] for s in seeds_s])
                for cc in cond_cols
            },
        }
        return out

    summary = {
        "ebm_orig_vs_xgb": build_pair_summary("EBM_orig"),
        "ebm_eq_vs_xgb": build_pair_summary("EBM_eq"),
        "top1_feature_share_pct": {
            m: {c: float(np.mean([refits_dict[s][m]["shap"]["top1_counts"][c] for s in seeds_s])) for c in feats}
            for m in ("XGB_exact", "EBM_orig", "EBM_eq")
        },
        "mean_flipping_curves": {
            m: {
                rep: {
                    ck: np.mean([refits_dict[s][m]["shap"]["flipping"][rep][ck] for s in seeds_s], axis=0).tolist()
                    for ck in ("mif_curve", "lif_curve", "random_curve")
                }
                for rep in ("median", "mean")
            }
            for m in ("XGB_exact", "EBM_orig", "EBM_eq")
        },
        "sd_flipping_curves": {
            m: {
                rep: {
                    ck: np.std([refits_dict[s][m]["shap"]["flipping"][rep][ck] for s in seeds_s], axis=0, ddof=1).tolist()
                    for ck in ("mif_curve", "lif_curve", "random_curve")
                }
                for rep in ("median", "mean")
            }
            for m in ("XGB_exact", "EBM_orig", "EBM_eq")
        },
    }

    if is_hmda:
        fair_sum = {
            "tract_shap_share_pct": paired_summary(
                [refits_dict[s]["fairness"]["tract_shap_share_pct"]["XGBoost"] for s in seeds_s],
                [refits_dict[s]["fairness"]["tract_shap_share_pct"]["EBM"] for s in seeds_s],
            ),
            "notract_r2": paired_summary(
                [refits_dict[s]["fairness"]["notract_r2"]["XGBoost"] for s in seeds_s],
                [refits_dict[s]["fairness"]["notract_r2"]["EBM"] for s in seeds_s],
            ),
            "groups": {},
        }
        for gname in ("Black_vs_White", "Hisp_vs_NonHisp", "Female_vs_Male"):
            fair_sum["groups"][gname] = {}
            for mkey in ("observed", "XGBoost", "EBM", "XGBoost_notract", "EBM_notract"):
                fair_sum["groups"][gname][mkey] = {
                    metric: single_summary([refits_dict[s]["fairness"]["groups"][gname][mkey][metric] for s in seeds_s])
                    for metric in ("r1", "r2", "fav_ratio", "mean_pred_gap", "mae_ratio", "res_g1", "res_g2", "res_gap")
                }
        summary["fairness_summary"] = fair_sum

    return summary


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="KES-2027 3-Dataset XAI Evaluation Pipeline")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "california",
            "diamonds_cv", "diamonds_s42", "diamonds_refits",
            "hmda_cv", "hmda_s42", "hmda_refits",
            "assemble",
        ],
    )
    parser.add_argument("--max-new", type=int, default=None)
    args = parser.parse_args()

    ckpt = joblib.load(CKPT_PATH) if CKPT_PATH.exists() else {}

    if args.stage == "california":
        run_california_stage(ckpt, max_new=args.max_new)
    elif args.stage == "diamonds_cv":
        df, feats, target, _ = load_diamonds()
        run_dataset_ebm_cv("diamonds", df, feats, target, ckpt, max_new=args.max_new)
    elif args.stage == "diamonds_s42":
        df, feats, target, meta = load_diamonds()
        run_dataset_s42_controls("diamonds", df, feats, target, meta, perm_evals_pair=(37, 145), pair_cols=("carat", "x"), ckpt=ckpt)
    elif args.stage == "diamonds_refits":
        df, feats, target, _ = load_diamonds()
        joint_specs = [("joint_carat_x", ("carat", "x")), ("joint_carat_xyz", ("carat", "x", "y", "z"))]
        cond_cols = ["carat", "x", "y"]
        run_dataset_refits("diamonds", df, feats, target, joint_specs, cond_cols, ckpt, max_new=args.max_new, is_hmda=False)
    elif args.stage == "hmda_cv":
        df, feats, target, _ = load_hmda()
        run_dataset_ebm_cv("hmda", df, feats, target, ckpt, max_new=args.max_new)
    elif args.stage == "hmda_s42":
        df, feats, target, meta = load_hmda()
        run_dataset_s42_controls("hmda", df, feats, target, meta, perm_evals_pair=(53, 209), pair_cols=("loan_amount", "property_value"), ckpt=ckpt)
    elif args.stage == "hmda_refits":
        df, feats, target, _ = load_hmda()
        joint_specs = [
            ("joint_amt_pv", ("loan_amount", "property_value")),
            ("joint_amt_pv_ltv", ("loan_amount", "property_value", "loan_to_value_ratio")),
            ("joint_amt_type", ("loan_amount", "loan_type")),
        ]
        cond_cols = ["loan_amount", "property_value", "loan_type"]
        run_dataset_refits("hmda", df, feats, target, joint_specs, cond_cols, ckpt, max_new=args.max_new, is_hmda=True)
    elif args.stage == "assemble":
        _, d_feats, _, _ = load_diamonds()
        _, h_feats, _, _ = load_hmda()
        d_summary = summarise_dataset_refits(
            ckpt["diamonds_refits"], d_feats,
            joint_names=["joint_carat_x", "joint_carat_xyz"],
            cond_cols=["carat", "x", "y"],
            is_hmda=False,
        )
        h_summary = summarise_dataset_refits(
            ckpt["hmda_refits"], h_feats,
            joint_names=["joint_amt_pv", "joint_amt_pv_ltv", "joint_amt_type"],
            cond_cols=["loan_amount", "property_value", "loan_type"],
            is_hmda=True,
        )
        final = {
            "metadata": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "xgboost": xgb.__version__,
                "shap": shap.__version__,
                "refit_seeds": REFIT_SEEDS,
                "n_bg_shap": N_BG_SHAP,
                "n_bg_pdp": N_BG_PDP,
                "n_eval": N_EVAL,
                "n_perturb": N_PERTURB,
                "noise_frac": NOISE_FRAC,
            },
            "california": ckpt["california"],
            "diamonds": {
                "s42_audit": ckpt["diamonds_s42_audit"],
                "refits_summary": d_summary,
                "per_refit": ckpt["diamonds_refits"],
            },
            "hmda": {
                "s42_audit": ckpt["hmda_s42_audit"],
                "refits_summary": h_summary,
                "per_refit": ckpt["hmda_refits"],
            },
        }
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(final, f, indent=2)
        print(f"Assembled complete 3-dataset results into {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
