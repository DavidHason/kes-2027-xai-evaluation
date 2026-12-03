#!/usr/bin/env python3
"""
Generate four publication-quality 300-dpi PNG figures for the 3-dataset KES-2027
(Elsevier Procedia Computer Science) manuscript directly from results_kes2027.json.
Datasets: California Housing, Diamonds Pricing, HMDA WI 2024 Mortgage Pricing.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "results_kes2027.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colourblind-safe academic palette matching KES-2027 house style
NAVY = "#1B365D"
BLUE = "#265E8A"
BLUE_LIGHT = "#6A9BC3"
TEAL = "#1E7568"
TEAL_LIGHT = "#6BB3A7"
AMBER = "#B86B14"
CRIMSON = "#A63A3A"
SLATE = "#4A5568"
GREY = "#718096"
BG_LIGHT = "#F4F7FA"
BG_BLUE = "#EAF2F9"
BG_TEAL = "#E8F4F1"
BG_AMBER = "#FDF5EB"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#1A202C",
    }
)


def make_fig1_pipeline():
    """Clean single-column-width 3-dataset pipeline diagram (5.6 x 3.25 in)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.25), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.3)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc=BG_LIGHT, ec=NAVY, lw=1.0,
            title_color=NAVY, ts=7.8, bs=6.4):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h * 0.27, body, ha="center", va="center",
                    fontsize=bs, color="#222222", linespacing=1.18)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.2,head_width=2.6",
            color=color, linewidth=1.05, shrinkA=0, shrinkB=0,
        ))

    box(
        0.15, 6.08, 9.7, 1.05,
        "1. Three Tabular Benchmarks (10 Full Refits Each, s = 42..51; 80:20 Splits)",
        "California Housing (N=20,640; p=8; spatial) | Diamonds (N=20,000; p=9; geometric) | HMDA WI 2024 (N=20,000; p=13; financial)",
        fc=BG_LIGHT, ec=NAVY, title_color=NAVY, ts=7.3, bs=5.25,
    )

    arrow(2.55, 6.03, 2.55, 5.56)
    arrow(7.45, 6.03, 7.45, 5.56)

    box(
        0.15, 4.44, 4.65, 1.06,
        "2a. Black-Box: XGBoost",
        "75-fit search: 400 trees, depth 5, lr 0.10\nhistogram vs. exact midpoint thresholds",
        fc=BG_BLUE, ec=BLUE, title_color=BLUE, ts=7.5, bs=6.05,
    )
    box(
        5.20, 4.44, 4.65, 1.06,
        "2b. Glass-Box: EBM (GA2M)",
        "Baseline 15-fit: 150 rounds, 10 pairs\nEqual-budget 75-fit tuned per dataset",
        fc=BG_TEAL, ec=TEAL, title_color=TEAL, ts=7.5, bs=6.05,
    )

    arrow(2.45, 4.38, 2.45, 3.90, BLUE)
    arrow(3.25, 4.38, 6.75, 3.90, BLUE)
    arrow(7.55, 4.38, 7.55, 3.90, TEAL)
    arrow(6.75, 4.38, 3.25, 3.90, TEAL)

    box(
        0.15, 2.66, 4.65, 1.18,
        "3a. Local: Exact & Perm SHAP",
        "Interventional TreeSHAP / closed form\n+ PermSHAP noise audit (bg = 100, n = 200)",
        fc=BG_BLUE, ec=NAVY, title_color=NAVY, ts=7.4, bs=5.95,
    )
    box(
        5.20, 2.66, 4.65, 1.18,
        "3b. Global: PDP + ICE Suite",
        "30-pt univariate, joint correlated sets\n& 20-bin conditional \u03a5 (bg = 200) + ICE",
        fc=BG_TEAL, ec=NAVY, title_color=NAVY, ts=7.4, bs=5.95,
    )

    arrow(2.45, 2.60, 2.45, 2.16)
    arrow(7.55, 2.60, 7.55, 2.16)

    box(
        0.15, 1.14, 9.7, 0.96,
        "4. Five-Dimension Audit (20 Perturbations @ 1% & 5% SD; Paired 95% t-CIs)",
        "Faithfulness (SRG, \u03a5)  |  Stability (\u03c1, |\u0394I|)  |  Sensitivity (SENSmax, |\u0394PD|)  |  Sparsity (k90)  |  Runtime",
        fc="#FAFAFC", ec=NAVY, lw=1.0, title_color=NAVY, ts=7.3, bs=5.85,
    )

    arrow(5.0, 1.08, 5.0, 0.74, AMBER)

    box(
        0.15, 0.06, 9.7, 0.64,
        "5. Controls (Threshold Ties, Equal-Budget Tuning) + Proxy & Demographic Fairness + BIS Governance",
        fc=BG_AMBER, ec=AMBER, title_color=AMBER, ts=6.15,
    )

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    plt.savefig(FIG_DIR / "fig1_pipeline.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig1_pipeline.png")


def make_fig2_shap_faithfulness(res):
    """3-panel cross-dataset exact-SHAP feature-flipping curves (10-refit mean +/- 1 SD)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.35), dpi=300)

    # Panel (a): California Housing (median replacement)
    ca_flip = res["california"]["orig_per_refit_flipping"]
    ca_summ = res["california"]["orig_summary"]
    seeds_s = [str(s) for s in res["metadata"]["refit_seeds"]]

    datasets_info = [
        (
            axes[0],
            "(a) California Housing ($p=8$)",
            "USD 100k",
            8,
            {
                "XGB": np.array([ca_flip[s]["XGBoost"]["median"]["mif_curve"] for s in seeds_s]),
                "XGB_lif": np.array([ca_flip[s]["XGBoost"]["median"]["lif_curve"] for s in seeds_s]),
                "XGB_rnd": np.array([ca_flip[s]["XGBoost"]["median"]["random_curve"] for s in seeds_s]),
                "EBM": np.array([ca_flip[s]["EBM"]["median"]["mif_curve"] for s in seeds_s]),
                "EBM_lif": np.array([ca_flip[s]["EBM"]["median"]["lif_curve"] for s in seeds_s]),
            },
            ca_summ["shap_srg_median"]["xgb_mean"],
            ca_summ["shap_srg_median"]["ebm_mean"],
            ca_summ["shap_srg_mean"]["xgb_mean"],
            ca_summ["shap_srg_mean"]["ebm_mean"],
        ),
        (
            axes[1],
            "(b) Diamonds Pricing ($p=9$)",
            "USD 1k",
            9,
            {
                "XGB": np.array([res["diamonds"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["mif_curve"] for s in seeds_s]),
                "XGB_lif": np.array([res["diamonds"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["lif_curve"] for s in seeds_s]),
                "XGB_rnd": np.array([res["diamonds"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["random_curve"] for s in seeds_s]),
                "EBM": np.array([res["diamonds"]["per_refit"][s]["EBM_orig"]["shap"]["flipping"]["median"]["mif_curve"] for s in seeds_s]),
                "EBM_lif": np.array([res["diamonds"]["per_refit"][s]["EBM_orig"]["shap"]["flipping"]["median"]["lif_curve"] for s in seeds_s]),
            },
            res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_median"]["xgb_mean"],
            res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_median"]["ebm_mean"],
            res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_mean"]["xgb_mean"],
            res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_mean"]["ebm_mean"],
        ),
        (
            axes[2],
            "(c) HMDA WI 2024 ($p=13$)",
            "USD 1k",
            13,
            {
                "XGB": np.array([res["hmda"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["mif_curve"] for s in seeds_s]),
                "XGB_lif": np.array([res["hmda"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["lif_curve"] for s in seeds_s]),
                "XGB_rnd": np.array([res["hmda"]["per_refit"][s]["XGB_exact"]["shap"]["flipping"]["median"]["random_curve"] for s in seeds_s]),
                "EBM": np.array([res["hmda"]["per_refit"][s]["EBM_orig"]["shap"]["flipping"]["median"]["mif_curve"] for s in seeds_s]),
                "EBM_lif": np.array([res["hmda"]["per_refit"][s]["EBM_orig"]["shap"]["flipping"]["median"]["lif_curve"] for s in seeds_s]),
            },
            res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_median"]["xgb_mean"],
            res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_median"]["ebm_mean"],
            res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_mean"]["xgb_mean"],
            res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_srg_mean"]["ebm_mean"],
        ),
    ]

    for ax, title, unit, p, data, gx_med, ge_med, gx_mean, ge_mean in datasets_info:
        x = np.linspace(0.0, 1.0, p + 1)
        for prefix, col, mk, lbl in [("XGB", BLUE, "o", "XGBoost"), ("EBM", TEAL, "s", "EBM")]:
            mif_m, mif_s = data[prefix].mean(axis=0), data[prefix].std(axis=0, ddof=1)
            lif_m, lif_s = data[f"{prefix}_lif"].mean(axis=0), data[f"{prefix}_lif"].std(axis=0, ddof=1)
            ax.plot(x, mif_m, color=col, lw=1.25, marker=mk, ms=2.4, label=f"{lbl} MIF")
            ax.fill_between(x, mif_m - mif_s, mif_m + mif_s, color=col, alpha=0.14, lw=0)
            ax.plot(x, lif_m, color=col, lw=1.05, ls="--", marker=mk, ms=2.1, mfc="white", label=f"{lbl} LIF")
            ax.fill_between(x, lif_m - lif_s, lif_m + lif_s, color=col, alpha=0.08, lw=0)
        rnd_m = data["XGB_rnd"].mean(axis=0)
        ax.plot(x, rnd_m, color=GREY, lw=0.9, ls=":", label="Random (XGB)")

        ymax = max(data["XGB"].mean(axis=0).max(), data["EBM"].mean(axis=0).max()) * 1.38
        ax.set_ylim(-0.03 * ymax, ymax)
        ax.text(
            0.97, 0.96,
            f"SRG $\\Delta$ (XGB / EBM)\nMed: {gx_med:.2f} / {ge_med:.2f}\nMean: {gx_mean:.2f} / {ge_mean:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.0,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E0", lw=0.55, alpha=0.95),
        )
        ax.set_title(title, fontsize=7.0, fontweight="bold", pad=4)
        ax.set_xlabel("Fraction replaced ($k/p$)", fontsize=6.4)
        ax.set_ylabel(f"Mean $|\\Delta\\hat{{f}}|$ ({unit})", fontsize=6.2)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.tick_params(labelsize=5.8)
        ax.grid(True, ls=":", lw=0.45, color="#CBD5E0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=5, fontsize=6.0,
        frameon=False, bbox_to_anchor=(0.51, 1.01), handlelength=1.7, columnspacing=1.0,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87], w_pad=0.8)
    plt.savefig(FIG_DIR / "fig2_shap_faithfulness.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig2_shap_faithfulness.png")


def make_fig3_pdp_coefficients(res):
    """
    3-panel cross-dataset PDP explainability coefficient Upsilon_S proof:
    (a) California Housing (spatial), (b) Diamonds Pricing (geometric), (c) HMDA WI 2024 (financial/algebraic).
    """
    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.75), dpi=300)

    # Panel (a): California
    ca = res["california"]["orig_summary"]
    ca_uni = ca["pdp_upsilon_all_features"]
    ca_rows = [
        ("Latitude", ca_uni["Latitude"], False),
        ("Longitude", ca_uni["Longitude"], False),
        ("AveRooms", ca_uni["AveRooms"], False),
        ("MedInc", ca_uni["MedInc"], False),
        ("Cond. Lat.", ca["pdp_upsilon_cond_Latitude"], True),
        ("Joint {Lat,Lon}", ca["pdp_upsilon_joint_LatLon"], True),
    ]

    # Panel (b): Diamonds
    di = res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]
    di_rows = [
        ("x (length)", di["pdp_upsilon_univariate"]["x"], False),
        ("clarity", di["pdp_upsilon_univariate"]["clarity"], False),
        ("z (depth)", di["pdp_upsilon_univariate"]["z"], False),
        ("carat", di["pdp_upsilon_univariate"]["carat"], False),
        ("Cond. x", di["pdp_upsilon_cond"]["x"], True),
        ("Joint {c,x}", di["pdp_upsilon_joints"]["joint_carat_x"], True),
        ("Joint {c,x,y,z}", di["pdp_upsilon_joints"]["joint_carat_xyz"], True),
    ]

    # Panel (c): HMDA
    hm = res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]
    hm_rows = [
        ("loan_amount", hm["pdp_upsilon_univariate"]["loan_amount"], False),
        ("property_val", hm["pdp_upsilon_univariate"]["property_value"], False),
        ("LTV ratio", hm["pdp_upsilon_univariate"]["loan_to_value_ratio"], False),
        ("loan_type", hm["pdp_upsilon_univariate"]["loan_type"], False),
        ("Cond. amt", hm["pdp_upsilon_cond"]["loan_amount"], True),
        ("Joint {a,pv}", hm["pdp_upsilon_joints"]["joint_amt_pv"], True),
        ("Joint {a,pv,LTV}", hm["pdp_upsilon_joints"]["joint_amt_pv_ltv"], True),
    ]

    panels = [
        (axes[0], "(a) California (Spatial)", ca_rows),
        (axes[1], "(b) Diamonds (Geometric)", di_rows),
        (axes[2], "(c) HMDA WI (Algebraic)", hm_rows),
    ]

    for ax, title, rows in panels:
        n = len(rows)
        n_uni = sum(1 for _, _, is_j in rows if not is_j)
        ys = np.array([idx if idx < n_uni else idx + 0.38 for idx in range(n)], dtype=float)
        h = 0.36

        xm = np.array([r[1]["xgb_mean"] for r in rows])
        xs = np.array([r[1]["xgb_sd"] for r in rows])
        em = np.array([r[1]["ebm_mean"] for r in rows])
        es = np.array([r[1]["ebm_sd"] for r in rows])

        ax.axvline(0.0, color="#2D3748", lw=0.75, ls="--", zorder=1)
        ax.axhline(n_uni - 0.32, color="#A0AEC0", lw=0.65, ls=":", zorder=1)

        ax.barh(ys + h / 2, xm, height=h, xerr=xs, color=BLUE, edgecolor="white", lw=0.3,
                capsize=1.3, error_kw=dict(lw=0.6, ecolor="#1A202C"), label="XGBoost", zorder=3)
        ax.barh(ys - h / 2, em, height=h, xerr=es, color=TEAL, edgecolor="white", lw=0.3,
                capsize=1.3, error_kw=dict(lw=0.6, ecolor="#1A202C"), label="EBM", zorder=3)

        span = max((xm + xs).max(), (em + es).max(), 0.3) - min((xm - xs).min(), (em - es).min(), -0.15)
        xmin = min((xm - xs).min(), (em - es).min(), -0.12) - 0.34 * span
        xmax = max((xm + xs).max(), (em + es).max(), 0.30) + 0.32 * span
        ax.set_xlim(xmin, xmax)

        for yi, m1, s1, m2, s2, (_, _, is_j) in zip(ys, xm, xs, em, es, rows):
            off1 = (s1 + 0.025 * span) if m1 >= 0 else -(s1 + 0.025 * span)
            ax.text(m1 + off1, yi + h / 2, f"{m1:+.2f}", va="center",
                    ha="left" if m1 >= 0 else "right", fontsize=4.7, color=BLUE,
                    fontweight="bold" if (is_j or m1 < -0.08) else "normal")
            off2 = (s2 + 0.025 * span) if m2 >= 0 else -(s2 + 0.025 * span)
            ax.text(m2 + off2, yi - h / 2, f"{m2:+.2f}", va="center",
                    ha="left" if m2 >= 0 else "right", fontsize=4.7, color=TEAL,
                    fontweight="bold" if (is_j or m2 < -0.08) else "normal")

        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=5.55)
        for lbl, (_, _, is_j) in zip(ax.get_yticklabels(), rows):
            if is_j:
                lbl.set_fontweight("bold")
                lbl.set_color(NAVY)
        ax.set_title(title, fontsize=6.85, fontweight="bold", pad=4)
        ax.set_xlabel("$\\Upsilon_S$ (10-Refit Mean $\\pm$ SD)", fontsize=5.9)
        ax.tick_params(axis="x", labelsize=5.4)
        ax.grid(True, axis="x", ls=":", lw=0.45, color="#CBD5E0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=6.3, frameon=False, bbox_to_anchor=(0.52, 1.01))
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], w_pad=1.05)
    plt.savefig(FIG_DIR / "fig3_pdp_coefficients.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig3_pdp_coefficients.png")


def make_fig4_stability_sensitivity(res):
    """
    2x2 cross-dataset controls, capacity-vs-robustness, fairness, and runtime scaling panel (6.0 x 4.25 in).
    """
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.25), dpi=300)

    # (a) Split-Threshold Tie Inflation (XGB-hist / XGB-exact SENS_max) across all 3 datasets
    ax = axes[0, 0]
    ca_tie = res["california"]["tie_control_s42"]
    di_tie = res["diamonds"]["s42_audit"]["tie_and_radius"]["noise_1pct"]
    hm_tie = res["hmda"]["s42_audit"]["tie_and_radius"]["noise_1pct"]

    ds_labels = ["California\n(p=8)", "Diamonds\n(p=9)", "HMDA WI\n(p=13)"]
    ratios = [
        ca_tie["XGB_hist"]["mean_max_sensitivity"] / ca_tie["XGB_exact"]["mean_max_sensitivity"],
        di_tie["XGB_hist"]["mean_max_sensitivity"] / di_tie["XGB_exact"]["mean_max_sensitivity"],
        hm_tie["XGB_hist"]["mean_max_sensitivity"] / hm_tie["XGB_exact"]["mean_max_sensitivity"],
    ]
    noise_rhos = [
        res["california"]["orig_s42_noise_and_timing"]["noise_audit"]["max_evals_33"]["xgb_noise_spearman"],
        res["diamonds"]["s42_audit"]["noise_audit"]["max_evals_37"]["xgb_noise_spearman"],
        res["hmda"]["s42_audit"]["noise_audit"]["max_evals_53"]["xgb_noise_spearman"],
    ]
    xp = np.arange(3)
    bars = ax.bar(xp, ratios, width=0.52, color=[BLUE_LIGHT, CRIMSON, AMBER], edgecolor="white", zorder=3)
    ax.axhline(1.0, color="#2D3748", lw=0.8, ls="--", zorder=2)
    for i, (r, nr) in enumerate(zip(ratios, noise_rhos)):
        ax.text(i, r + 0.16, f"{r:.2f}x\n(Perm $\\rho$={nr:.2f})", ha="center", va="bottom", fontsize=5.4, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(ds_labels, fontsize=6.0)
    ax.set_ylim(0, max(ratios) * 1.28)
    ax.set_ylabel("Tie Inflation (hist / exact)", fontsize=6.2)
    ax.set_title("(a) Split-Threshold Ties & PermSHAP Noise", fontsize=6.8, fontweight="bold", pad=4)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.grid(True, axis="y", ls=":", lw=0.45, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Capacity vs. Robustness: Relative SENS_max (EBM / XGB-exact) across 10 refits
    ax = axes[0, 1]
    ca_o = res["california"]["orig_summary"]["shap_max_sensitivity"]
    ca_e = res["california"]["ebm_eq_summary"]["shap_max_sensitivity"]
    di_o = res["diamonds"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_max_sensitivity"]
    di_e = res["diamonds"]["refits_summary"]["ebm_eq_vs_xgb"]["shap_max_sensitivity"]
    hm_o = res["hmda"]["refits_summary"]["ebm_orig_vs_xgb"]["shap_max_sensitivity"]
    hm_e = res["hmda"]["refits_summary"]["ebm_eq_vs_xgb"]["shap_max_sensitivity"]

    rel_orig = [ca_o["ebm_mean"] / ca_o["xgb_mean"], di_o["ebm_mean"] / di_o["xgb_mean"], hm_o["ebm_mean"] / hm_o["xgb_mean"]]
    rel_eq = [ca_e["ebm_mean"] / ca_e["xgb_mean"], di_e["ebm_mean"] / di_e["xgb_mean"], hm_e["ebm_mean"] / hm_e["xgb_mean"]]

    w = 0.34
    ax.axhline(1.0, color=BLUE, lw=0.95, ls="--", zorder=2, label="XGBoost baseline (=1.0)")
    ax.bar(xp - w / 2, rel_orig, width=w, color=TEAL, edgecolor="white", zorder=3, label="EBM-orig (15-fit)")
    ax.bar(xp + w / 2, rel_eq, width=w, color=AMBER, edgecolor="white", zorder=3, label="EBM-eq (75-fit)")
    for i, (v1, v2) in enumerate(zip(rel_orig, rel_eq)):
        ax.text(i - w / 2, v1 + 0.03, f"{v1:.2f}x", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=TEAL)
        ax.text(i + w / 2, v2 + 0.03, f"{v2:.2f}x", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=AMBER)
    ax.set_xticks(xp)
    ax.set_xticklabels(ds_labels, fontsize=6.0)
    ax.set_ylim(0, max(max(rel_eq), 1.15) * 1.25)
    ax.set_ylabel("Relative $\\mathrm{SENS}_{\\max}$ (EBM / XGB)", fontsize=6.0)
    ax.set_title("(b) Capacity vs. Robustness (10 Refits)", fontsize=6.8, fontweight="bold", pad=4)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.grid(True, axis="y", ls=":", lw=0.45, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=5.1, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # (c) Dual Fairness Audit: Favourable-Rate Ratios vs 0.80 Four-Fifths Rule (10 Refits)
    ax = axes[1, 0]
    ca_p = res["california"]["spatial_proxy_summary"]
    hm_f = res["hmda"]["refits_summary"]["fairness_summary"]["groups"]

    g_labels = ["CA\nN / S", "CA\nW / E", "HMDA\nBlk / Wht", "HMDA\nHisp / NonH", "HMDA\nFem / Male"]
    obs_r = [
        ca_p["obs_NS_fav_ratio"]["mean"],
        ca_p["obs_WE_fav_ratio"]["mean"],
        hm_f["Black_vs_White"]["observed"]["fav_ratio"]["mean"],
        hm_f["Hisp_vs_NonHisp"]["observed"]["fav_ratio"]["mean"],
        hm_f["Female_vs_Male"]["observed"]["fav_ratio"]["mean"],
    ]
    xgb_r = [
        ca_p["xgb_NS_fav_ratio"]["mean"],
        ca_p["xgb_WE_fav_ratio"]["mean"],
        hm_f["Black_vs_White"]["XGBoost"]["fav_ratio"]["mean"],
        hm_f["Hisp_vs_NonHisp"]["XGBoost"]["fav_ratio"]["mean"],
        hm_f["Female_vs_Male"]["XGBoost"]["fav_ratio"]["mean"],
    ]
    ebm_r = [
        ca_p["ebm_NS_fav_ratio"]["mean"],
        ca_p["ebm_WE_fav_ratio"]["mean"],
        hm_f["Black_vs_White"]["EBM"]["fav_ratio"]["mean"],
        hm_f["Hisp_vs_NonHisp"]["EBM"]["fav_ratio"]["mean"],
        hm_f["Female_vs_Male"]["EBM"]["fav_ratio"]["mean"],
    ]

    xg = np.arange(len(g_labels))
    wg = 0.25
    ax.axhline(0.80, color=CRIMSON, lw=0.95, ls="--", zorder=4, label="0.80 rule")
    ax.bar(xg - wg, obs_r, width=wg, color="#A0AEC0", edgecolor="white", zorder=3, label="Observed")
    ax.bar(xg, xgb_r, width=wg, color=BLUE, edgecolor="white", zorder=3, label="XGBoost")
    ax.bar(xg + wg, ebm_r, width=wg, color=TEAL, edgecolor="white", zorder=3, label="EBM")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_labels, fontsize=5.3)
    ax.set_ylim(0.55, max(max(obs_r), max(xgb_r), max(ebm_r)) * 1.16)
    ax.set_ylabel("Favourable-Rate Ratio", fontsize=6.0)
    ax.set_title("(c) Proxy & Regulated Fairness (10 Refits)", fontsize=6.8, fontweight="bold", pad=4)
    ax.tick_params(axis="y", labelsize=5.8)
    ax.grid(True, axis="y", ls=":", lw=0.45, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, fontsize=4.8, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # (d) Clean Median Runtime Scaling at n = 200 across all 3 datasets (log scale)
    ax = axes[1, 1]
    ca_t = res["california"]["orig_s42_noise_and_timing"]["clean_timings"]
    di_t = res["diamonds"]["s42_audit"]["timings"]
    hm_t = res["hmda"]["s42_audit"]["timings"]

    t_series = [
        ("XGB TreeSHAP (Int)", [ca_t["XGBoost_TreeSHAP_interventional"]["200"], di_t["XGB_TreeSHAP_interventional"]["200"], hm_t["XGB_TreeSHAP_interventional"]["200"]], AMBER, "-.", "^"),
        ("XGB PermSHAP (2-perm)", [ca_t["XGBoost_PermSHAP_33"]["200"], di_t["XGB_PermSHAP_37"]["200"], hm_t["XGB_PermSHAP_53"]["200"]], BLUE, "-", "o"),
        ("XGB PDP (30-pt)", [ca_t["XGBoost_PDP"]["200"], di_t["XGB_PDP"]["200"], hm_t["XGB_PDP"]["200"]], SLATE, ":", "x"),
        ("XGB TreeSHAP (Path)", [ca_t["XGBoost_TreeSHAP_path"]["200"], di_t["XGB_TreeSHAP_path"]["200"], hm_t["XGB_TreeSHAP_path"]["200"]], CRIMSON, "--", "d"),
        ("EBM Exact Closed Form", [ca_t["EBM_ExactSHAP_closed_form"]["200"], di_t["EBM_ExactCF"]["200"], hm_t["EBM_ExactCF"]["200"]], TEAL, "-", "s"),
    ]
    for lbl, ys, col, ls, mk in t_series:
        ax.plot(xp, ys, color=col, ls=ls, marker=mk, lw=1.2, ms=3.5, label=lbl)
    ax.set_yscale("log")
    ax.set_ylim(2.5e-3, 9.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(ds_labels, fontsize=6.0)
    ax.set_ylabel("Median Time at $n=200$ (s, log)", fontsize=5.9)
    ax.set_title("(d) Explanation Runtime Scaling ($n=200$)", fontsize=6.8, fontweight="bold", pad=4)
    ax.tick_params(axis="y", labelsize=5.7)
    ax.grid(True, which="both", ls=":", lw=0.38, color="#CBD5E0")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.25), ncol=2, fontsize=4.35, frameon=True,
              facecolor="white", edgecolor="#CBD5E0", handlelength=1.25, columnspacing=0.65, labelspacing=0.22)

    plt.tight_layout(pad=0.55, h_pad=0.75, w_pad=0.65)
    plt.savefig(FIG_DIR / "fig4_stability_sensitivity.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("Generated fig4_stability_sensitivity.png")


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)
    make_fig1_pipeline()
    make_fig2_shap_faithfulness(res)
    make_fig3_pdp_coefficients(res)
    make_fig4_stability_sensitivity(res)


if __name__ == "__main__":
    main()
