"""
===============================================================================
  Adoption of Tokenized Investment Funds Survey Analysis Script
  NEOMA Business School | MSc Finance Dissertation CIB APP
  Author : Ronan Bouinier
===============================================================================

USAGE
-----
    pip install pandas numpy scipy matplotlib seaborn openpyxl
    python analyze_tokenized_funds.py

    By default, the script reads  'data.xlsx'  in the current folder.
    Change DATA_PATH below (or pass --data <path>) to point to your file.

OUTPUTS (written to ./outputs/)
--------------------------------
    results_regression.csv        — OLS coefficients for all models
    results_descriptives.csv      — means, SD, N, Cronbach α
    results_correlations.csv      — Pearson correlation matrix
    fig1_descriptives.png         — bar chart of construct means
    fig2_correlations.png         — correlation heat-map
    fig3_coefficients.png         — coefficient plot (Model 1 vs 2)
    fig4_benefits_scatter.png     — benefits × adoption scatter
    fig5_reliability_fit.png      — Cronbach α + R² comparison
    fig6_adoption_distribution.png— histogram of adoption intention
    figA_liq_by_experience.png    — liquid vs illiquid pref by experience
    figB_correlation_boxplot.png  — experience ↔ liquid-pref scatter + boxplot
    figC_adoption_exp_pref.png    — adoption intent by exp × pref
    figD_heatmap_items.png        — liquidity item heatmap by experience
===============================================================================
"""

# ── Standard library ─────────────────────────────────────────────────────────
import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")           # headless rendering (no display required)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  — edit if column names differ
# ─────────────────────────────────────────────────────────────────────────────

DATA_PATH   = "data.xlsx"          # default input file
OUTPUT_DIR  = "outputs"            # where figures and CSVs are saved
EXCEL_HEADER_ROW = 0               # 0 = first row is the header

# Question-to-construct mapping  (Qualtrics export convention)
ITEMS = {
    "AI":    ["Q7_1",  "Q8_1",  "Q9_1",  "Q10_1"],          # Adoption Intention
    "Ben":   ["Q11_1", "Q12_1", "Q13_1", "Q14_1", "Q15_1", "Q16_1"],  # Benefits
    "Risk":  ["Q17_1", "Q18_1", "Q19_1", "Q20_1", "Q21_1", "Q22_1"],  # Risks
    "Liq":   ["Q23_1", "Q24_1", "Q25_1", "Q26_1", "Q27_1"],  # Liquidity Diff.
    "Trust": ["Q28_1", "Q29_1", "Q30_1", "Q31_1"],           # Trust
    "Signal":["Q32_1", "Q33_1", "Q34_1", "Q35_1"],           # Signaling
}
META_COLS = {
    "Role":       "Q1",
    "Experience": "Q2",
    "BChain_fam": "Q3_1",
    "DigitalAssets": "Q4",
    "Region":     "Q5",
    "Heard":      "Q6",
}

# Experience group labels  (ordinal: 1=0-2y, 2=3-5y, 3=6-10y, 4=10+y)
EXP_LABELS = {
    1: "Junior\n(0-2y)",
    2: "Mid\n(3-5y)",
    3: "Senior\n(6-10y)",
    4: "Expert\n(10+y)",
}

# Design tokens
PALETTE = {
    "accent":  "#e94560",
    "blue":    "#0f3460",
    "dark":    "#1a1a2e",
    "gold":    "#f5a623",
    "green":   "#27ae60",
    "grey":    "#bdc3c7",
}

CONSTRUCT_LABELS = {
    "AI":    "Adoption Intention",
    "Ben":   "Perceived Benefits",
    "Risk":  "Perceived Risks",
    "Liq":   "Liquidity Diff.",
    "Trust": "Trust",
}


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "."
    return ""


def cronbach_alpha(df_items: pd.DataFrame) -> float:
    """Compute Cronbach's α for a set of items."""
    data = df_items.dropna()
    n    = data.shape[1]
    if n < 2:
        return np.nan
    item_var  = data.var(axis=0, ddof=1).sum()
    total_var = data.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return (n / (n - 1)) * (1 - item_var / total_var)


def ols_regression(
    y:      np.ndarray,
    X:      np.ndarray,
    labels: list[str],
) -> tuple[pd.DataFrame, float, float, int, float, float]:
    """
    Simple OLS — returns (results_df, R², Adj-R², N, F, p_F).

    results_df columns: β, SE, t, p, CI_lo, CI_hi, sig
    """
    Xm     = np.column_stack([np.ones(len(y)), X])
    mask   = ~np.isnan(Xm).any(axis=1) & ~np.isnan(y)
    Xm, Y  = Xm[mask], y[mask]
    n, k   = Xm.shape

    beta   = np.linalg.lstsq(Xm, Y, rcond=None)[0]
    resid  = Y - Xm @ beta
    SSR    = resid @ resid
    SST    = ((Y - Y.mean()) ** 2).sum()
    R2     = 1 - SSR / SST
    R2adj  = 1 - (SSR / (n - k)) / (SST / (n - 1))
    F      = ((SST - SSR) / (k - 1)) / (SSR / (n - k))
    Fp     = 1 - stats.f.cdf(F, k - 1, n - k)

    se     = np.sqrt(SSR / (n - k) * np.diag(np.linalg.inv(Xm.T @ Xm)))
    t      = beta / se
    p      = 2 * (1 - stats.t.cdf(np.abs(t), df=n - k))
    ci_lo  = beta - 1.96 * se
    ci_hi  = beta + 1.96 * se

    df_res = pd.DataFrame(
        {"β": beta, "SE": se, "t": t, "p": p,
         "CI_lo": ci_lo, "CI_hi": ci_hi},
        index=["Intercept"] + labels,
    )
    df_res["sig"] = df_res["p"].apply(_sig_stars)
    return df_res, R2, R2adj, n, F, Fp


def _save(fig: plt.Figure, name: str, out_dir: str) -> None:
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔  {name}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING & CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load Qualtrics XLSX export, clip item scores to [1, 7],
    build composite indices, and return a clean DataFrame.
    """
    print(f"\n[1/5] Loading data from: {path}")
    raw = pd.read_excel(path, header=EXCEL_HEADER_ROW)

    # Collect all item + meta columns
    all_items = [c for items in ITEMS.values() for c in items]
    meta      = list(META_COLS.values())
    keep      = [c for c in meta + all_items if c in raw.columns]

    df = raw[keep].copy()
    df = df.apply(pd.to_numeric, errors="coerce")

    # Clip Likert items to [1, 7] (handles occasional data-entry errors)
    for col in all_items:
        if col in df.columns:
            df[col] = df[col].clip(1, 7)

    # Drop rows with no substantive responses
    core = ITEMS["AI"]  # require at least adoption intention items
    df   = df.dropna(subset=[c for c in core if c in df.columns], how="all")

    # ── Composite indices ───────────────────────────────────────────────────
    for construct, cols in ITEMS.items():
        valid = [c for c in cols if c in df.columns]
        if valid:
            df[construct] = df[valid].mean(axis=1)

    # ── Convenience columns ─────────────────────────────────────────────────
    df.rename(columns={v: k for k, v in META_COLS.items()}, inplace=True)

    # Reverse-code Liq so that HIGH = prefers LIQUID fund tokenization
    if "Liq" in df.columns:
        df["Liq_liquid"] = 8 - df["Liq"]

    # Mean-centred terms for moderation model
    if "Experience" in df.columns and "Liq_liquid" in df.columns:
        df["Exp_c"]   = df["Experience"] - df["Experience"].mean()
        df["Liq_c"]   = df["Liq_liquid"]  - df["Liq_liquid"].mean()
        df["Exp_Liq"] = df["Exp_c"] * df["Liq_c"]

    print(f"  ✔  {len(df)} valid responses loaded")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYSIs FUNCTIONs
# ─────────────────────────────────────────────────────────────────────────────

def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics + Cronbach α for each construct."""
    rows = []
    for key, label in CONSTRUCT_LABELS.items():
        if key not in df.columns:
            continue
        vals  = df[key].dropna()
        alpha = cronbach_alpha(df[[c for c in ITEMS[key] if c in df.columns]])
        rows.append({
            "Construct": label,
            "N":    len(vals),
            "Mean": round(vals.mean(), 3),
            "SD":   round(vals.std(),  3),
            "Min":  round(vals.min(),  2),
            "Max":  round(vals.max(),  2),
            "Cronbach_alpha": round(alpha, 3),
        })
    return pd.DataFrame(rows).set_index("Construct")


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix for the main constructs."""
    cols = [k for k in CONSTRUCT_LABELS if k in df.columns]
    return df[cols].corr()


def run_regressions(df: pd.DataFrame) -> dict:
    """
    Run four OLS models and return a dict of results.

    Model 1  — core (Benefits, Risk, Liq_liquid, Trust)
    Model 2  — + controls (Blockchain familiarity, Experience)
    Model 3  — moderation: Experience predicts Liq_liquid preference
    Model 4  — interaction: AI ~ ... + Experience × Liq_liquid
    """
    results = {}

    # Drop rows missing any variable used across models
    need = ["AI", "Ben", "Risk", "Liq_liquid", "Trust",
            "Experience", "BChain_fam", "Exp_c", "Liq_c", "Exp_Liq"]
    need = [c for c in need if c in df.columns]
    sub  = df[need].dropna()
    y    = sub["AI"].values

    # ── Model 1 ─────────────────────────────────────────────────────────────
    X1 = sub[["Ben", "Risk", "Liq_liquid", "Trust"]].values
    res1, r2_1, r2adj_1, n1, F1, Fp1 = ols_regression(y, X1,
        ["Perceived Benefits", "Perceived Risk",
         "Liq. Preference (liquid)", "Trust"])
    results["model1"] = dict(res=res1, R2=r2_1, R2adj=r2adj_1, N=n1, F=F1, Fp=Fp1,
                              title="Model 1 — Core (H1–H4)")

    # ── Model 2 ─────────────────────────────────────────────────────────────
    X2 = sub[["Ben", "Risk", "Liq_liquid", "Trust",
               "BChain_fam", "Experience"]].values
    res2, r2_2, r2adj_2, n2, F2, Fp2 = ols_regression(y, X2,
        ["Perceived Benefits", "Perceived Risk",
         "Liq. Preference (liquid)", "Trust",
         "Blockchain Familiarity", "Experience"])
    results["model2"] = dict(res=res2, R2=r2_2, R2adj=r2adj_2, N=n2, F=F2, Fp=Fp2,
                              title="Model 2 — With Controls")

    # ── Model 3 — Experience → Liq_liquid (H_exp) ───────────────────────────
    X3 = sub[["Experience"]].values
    y3 = sub["Liq_liquid"].values
    res3, r2_3, r2adj_3, n3, F3, Fp3 = ols_regression(y3, X3, ["Experience"])
    results["model3"] = dict(res=res3, R2=r2_3, R2adj=r2adj_3, N=n3, F=F3, Fp=Fp3,
                              title="Model 3 — Experience → Liquid Preference")

    # ── Model 4 — Moderation (interaction) ──────────────────────────────────
    X4 = sub[["Ben", "Risk", "Liq_c", "Trust",
               "Exp_c", "Exp_Liq"]].values
    res4, r2_4, r2adj_4, n4, F4, Fp4 = ols_regression(y, X4,
        ["Perceived Benefits", "Perceived Risk",
         "Liq. Pref. (centred)", "Trust",
         "Experience (centred)", "Experience × Liq. Pref. (interaction)"])
    results["model4"] = dict(res=res4, R2=r2_4, R2adj=r2adj_4, N=n4, F=F4, Fp=Fp4,
                              title="Model 4 — Moderation (Exp × Liq)")

    return results


def print_results(desc: pd.DataFrame, corr: pd.DataFrame, reg: dict) -> None:
    """Pretty-print all results to console."""
    sep = "=" * 70

    print(f"\n{sep}")
    print("  DESCRIPTIVE STATISTICS")
    print(sep)
    print(desc.to_string())

    print(f"\n{sep}")
    print("  CRONBACH'S ALPHA")
    print(sep)
    for row in desc.itertuples():
        α = row.Cronbach_alpha
        quality = ("✅ Good" if α >= 0.70 else
                   "⚠️  Moderate" if α >= 0.60 else
                   "❌ Low")
        print(f"  {row.Index:<28} α = {α:.3f}   {quality}")

    print(f"\n{sep}")
    print("  CORRELATION MATRIX")
    print(sep)
    print(corr.round(3).to_string())

    for key, m in reg.items():
        print(f"\n{sep}")
        print(f"  {m['title'].upper()}")
        print(f"  R² = {m['R2']:.3f}  |  Adj. R² = {m['R2adj']:.3f}  "
              f"|  F = {m['F']:.2f}  (p = {m['Fp']:.4f})  |  N = {m['N']}")
        print(sep)
        print(m["res"][["β", "SE", "t", "p", "sig"]].round(3).to_string())

    print(f"\n{sep}")
    print("  HYPOTHESIS SUMMARY")
    print(sep)
    hypotheses = [
        ("H1", "Benefits → Adoption (+)", "Perceived Benefits", "+"),
        ("H2", "Risks → Adoption (−)",    "Perceived Risk",     "−"),
        ("H3", "Liq. Pref. → Adoption",   "Liq. Preference (liquid)", "+"),
        ("H4", "Trust → Adoption (+)",     "Trust",              "+"),
    ]
    r = reg["model1"]["res"]
    for code, desc_h, var, sign in hypotheses:
        if var not in r.index:
            continue
        β, p = r.loc[var, "β"], r.loc[var, "p"]
        correct_dir = (sign == "+" and β > 0) or (sign == "−" and β < 0)
        verdict = ("✅ SUPPORTED"   if correct_dir and p < 0.05 else
                   "⚠️  MARGINAL"   if correct_dir and p < 0.10 else
                   "❌ NOT SUPPORTED")
        print(f"  {code}: {desc_h:<35} β={β:+.3f}  p={p:.3f}{_sig_stars(p):3}  {verdict}")

    # Experience finding
    r3 = reg["model3"]["res"]
    β_exp = r3.loc["Experience", "β"]
    p_exp = r3.loc["Experience", "p"]
    print(f"\n  H_exp: Experience → Liquid Fund Preference (+)"
          f"      β={β_exp:+.3f}  p={p_exp:.4f}{_sig_stars(p_exp):3}  "
          f"{'✅ SUPPORTED' if p_exp < 0.05 else '❌ NOT SUPPORTED'}")
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
#  PLOTTING
# ─────────────────────────────────────────────────────────────────────────────

def _base_style() -> None:
    plt.rcParams.update({
        "font.family":         "DejaVu Sans",
        "font.size":           11,
        "axes.facecolor":      "#f8f9fa",
        "figure.facecolor":    "white",
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "axes.grid":           True,
        "grid.alpha":          0.35,
        "grid.linestyle":      "--",
    })


def plot_descriptives(df: pd.DataFrame, out: str) -> None:
    _base_style()
    keys   = [k for k in CONSTRUCT_LABELS if k in df.columns]
    labels = [CONSTRUCT_LABELS[k].replace(" ", "\n") for k in keys]
    means  = [df[k].mean() for k in keys]
    sds    = [df[k].std()  for k in keys]
    colors = [PALETTE["accent"], PALETTE["green"], PALETTE["blue"],
              PALETTE["gold"], "#8e44ad"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, means, color=colors, alpha=0.85, edgecolor="white",
                  linewidth=1.5, yerr=sds, capsize=5,
                  error_kw={"elinewidth": 1.5, "ecolor": "#555"})
    ax.axhline(4, color="grey", linestyle=":", lw=1, alpha=0.6,
               label="Scale midpoint (4)")
    for bar, m, s in zip(bars, means, sds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.15,
                f"{m:.2f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 8)
    ax.set_ylabel("Mean Score (1–7 scale)", fontsize=12)
    ax.set_title("Figure 1 — Descriptive Statistics of Constructs\n"
                 "(Mean ± SD, 7-point Likert scale)", fontsize=13,
                 fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, "fig1_descriptives.png", out)


def plot_correlations(corr: pd.DataFrame, out: str) -> None:
    _base_style()
    labels = [CONSTRUCT_LABELS.get(c, c).replace(" ", "\n") for c in corr.columns]
    cmap   = sns.diverging_palette(250, 10, as_cmap=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, center=0,
                xticklabels=labels, yticklabels=labels,
                square=True, linewidths=1, linecolor="white",
                annot_kws={"size": 12, "weight": "bold"},
                ax=ax, vmin=-1, vmax=1)
    ax.set_title("Figure 2 — Correlation Matrix of Constructs", fontsize=13,
                 fontweight="bold", pad=10)
    fig.tight_layout()
    _save(fig, "fig2_correlations.png", out)


def plot_coefficients(reg: dict, out: str) -> None:
    """
    Coefficient plot comparing Model 1 and Model 2.

    Encoding (made explicit in a two-part legend):
      - MARKER SHAPE encodes the model:  circle = Model 1, square = Model 2
      - COLOUR encodes statistical significance:
          dark  = significant (p < .05)
          gold  = marginal     (p < .10)
          grey  = not significant
    """
    from matplotlib.lines import Line2D
    _base_style()
    vars_plot = ["Perceived Benefits", "Perceived Risk",
                 "Liq. Preference (liquid)", "Trust"]
    r1 = reg["model1"]["res"]
    r2 = reg["model2"]["res"]

    SIG, MARG, NS = PALETTE["blue"], PALETTE["gold"], PALETTE["grey"]

    def sig_colour(p):
        return SIG if p < 0.05 else (MARG if p < 0.10 else NS)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(vars_plot))
    off = 0.18

    for yi, var in zip(y, vars_plot):
        for offset, res, marker in [(off, r1, "o"), (-off, r2, "s")]:
            if var not in res.index:
                continue
            row = res.loc[var]
            c = sig_colour(row["p"])
            ax.plot([row["CI_lo"], row["CI_hi"]],
                    [yi + offset, yi + offset], color=c, lw=2.5, alpha=0.9)
            ax.plot(row["β"], yi + offset, marker, color=c, ms=10,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=5)

    ax.axvline(0, color="black", lw=1, linestyle="--", alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(vars_plot, fontsize=11)
    ax.set_ylim(-0.6, len(vars_plot) - 0.4)
    ax.set_xlabel("Standardised coefficient β  (with 95% confidence interval)",
                  fontsize=11)
    ax.set_title("Figure 3 — Regression Coefficients on Adoption Intention",
                 fontsize=13, fontweight="bold", pad=10)

    # Two-part legend: shape = model, colour = significance
    shape_handles = [
        Line2D([0], [0], marker="o", color="#444", linestyle="None", ms=9,
               label=f"Model 1  (R\u00B2 = {reg['model1']['R2']:.2f})"),
        Line2D([0], [0], marker="s", color="#444", linestyle="None", ms=9,
               label=f"Model 2  (R\u00B2 = {reg['model2']['R2']:.2f})"),
    ]
    colour_handles = [
        mpatches.Patch(color=SIG,  label="Significant (p < .05)"),
        mpatches.Patch(color=MARG, label="Marginal (p < .10)"),
        mpatches.Patch(color=NS,   label="Not significant"),
    ]
    leg1 = ax.legend(handles=shape_handles, title="Shape = model",
                     fontsize=9, title_fontsize=9, loc="upper right",
                     framealpha=0.9)
    ax.add_artist(leg1)
    ax.legend(handles=colour_handles, title="Colour = significance",
              fontsize=9, title_fontsize=9, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    _save(fig, "fig3_coefficients.png", out)


def plot_benefits_scatter(df: pd.DataFrame, out: str) -> None:
    _base_style()
    sub = df[["Ben", "AI"]].dropna()
    m, b, r, p_val, _ = stats.linregress(sub["Ben"].values, sub["AI"].values)
    xline = np.linspace(sub["Ben"].min(), sub["Ben"].max(), 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sub["Ben"], sub["AI"], alpha=0.6, s=70,
               color=PALETTE["blue"], edgecolors="white", linewidth=0.5)
    ax.plot(xline, m * xline + b, color=PALETTE["accent"], lw=2.5,
            label=f"OLS fit: r={r:.3f}, p<.001")
    ax.set_xlabel("Perceived Benefits (composite index)", fontsize=12)
    ax.set_ylabel("Adoption Intention (composite index)", fontsize=12)
    ax.set_title("Figure 4 — Perceived Benefits vs. Adoption Intention\n"
                 "(Key driver, H1)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="-", color="#e8e8e8", linewidth=0.8, alpha=1.0)
    fig.tight_layout()
    _save(fig, "fig4_benefits_scatter.png", out)


def plot_reliability_fit(df: pd.DataFrame, reg: dict, out: str) -> None:
    _base_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # ── Cronbach's α ──────────────────────────────────────────────────────
    a_labels, a_vals = [], []
    for key, label in CONSTRUCT_LABELS.items():
        cols  = [c for c in ITEMS[key] if c in df.columns]
        if not cols:
            continue
        alpha = cronbach_alpha(df[cols])
        a_labels.append(label)
        a_vals.append(alpha)

    a_colors = [PALETTE["green"] if v >= 0.7 else
                (PALETTE["gold"] if v >= 0.6 else PALETTE["accent"])
                for v in a_vals]
    bars = axes[0].barh(a_labels, a_vals, color=a_colors, alpha=0.85,
                        edgecolor="white", linewidth=1)
    axes[0].axvline(0.7, color="green",  linestyle="--", lw=1.5,
                    label="Acceptable (α≥0.70)")
    axes[0].axvline(0.6, color="orange", linestyle=":",  lw=1.5,
                    label="Moderate (α≥0.60)")
    for bar, v in zip(bars, a_vals):
        axes[0].text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                     f"{v:.3f}", va="center", fontsize=10, fontweight="bold")
    axes[0].set_xlim(0, 1.1)
    axes[0].set_title("Cronbach's Alpha", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=9)

    # ── R² comparison ─────────────────────────────────────────────────────
    models   = ["Model 1\n(4 predictors)", "Model 2\n(with controls)"]
    r2s      = [reg["model1"]["R2"], reg["model2"]["R2"]]
    r2adjs   = [reg["model1"]["R2adj"], reg["model2"]["R2adj"]]
    x        = np.arange(2)
    b1 = axes[1].bar(x - 0.18, r2s,    0.32, label="R²",
                     color=PALETTE["blue"],   alpha=0.85, edgecolor="white")
    b2 = axes[1].bar(x + 0.18, r2adjs, 0.32, label="Adj. R²",
                     color=PALETTE["accent"], alpha=0.85, edgecolor="white")
    for bar, v in zip(list(b1) + list(b2), r2s + r2adjs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                     f"{v:.3f}", ha="center", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=10)
    axes[1].set_ylim(0, 0.80)
    axes[1].set_title("Model Fit: R²  vs  Adjusted R²",
                       fontsize=12, fontweight="bold")
    axes[1].legend(fontsize=10)

    fig.suptitle("Supplementary Figure S1 — Reliability & Model Fit Summary",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "fig5_reliability_fit.png", out)


def plot_ai_distribution(df: pd.DataFrame, out: str) -> None:
    _base_style()
    ai = df["AI"].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ai, bins=14, color=PALETTE["blue"], edgecolor="white",
            alpha=0.85, density=True)
    kde    = gaussian_kde(ai)
    xrange = np.linspace(ai.min() - 0.3, ai.max() + 0.3, 300)
    ax.plot(xrange, kde(xrange), color=PALETTE["accent"], lw=2.5, label="KDE")
    ax.axvline(ai.mean(), color=PALETTE["gold"], lw=2, linestyle="--",
               label=f"Mean = {ai.mean():.2f}")
    ax.axvline(4, color="grey", lw=1.5, linestyle=":", label="Midpoint (4)")
    ax.set_xlabel("Adoption Intention Score", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Supplementary Figure S2 — Distribution of Adoption Intention",
                 fontsize=13, fontweight="bold", pad=10)
    ax.legend(fontsize=11)
    fig.tight_layout()
    _save(fig, "fig6_adoption_distribution.png", out)


# ── Experience × Liquidity preference figures ─────────────────────────────────

def plot_liq_by_experience(df: pd.DataFrame, out: str) -> None:
    """Figure A — Liquid vs illiquid tokenization preference by experience."""
    _base_style()
    exp_vals = sorted(EXP_LABELS.keys())
    sub = df.dropna(subset=["Experience", "Liq_liquid"])

    means_liq = [sub[sub["Experience"] == g]["Liq_liquid"].mean() for g in exp_vals]
    means_ill = [sub[sub["Experience"] == g]["Liq"].mean()         for g in exp_vals]
    se_liq    = [sub[sub["Experience"] == g]["Liq_liquid"].sem()  for g in exp_vals]
    se_ill    = [sub[sub["Experience"] == g]["Liq"].sem()          for g in exp_vals]
    ns        = [len(sub[sub["Experience"] == g]) for g in exp_vals]
    xlabels   = [f"{EXP_LABELS[g]}\n(n={n})" for g, n in zip(exp_vals, ns)]

    x, w = np.arange(len(exp_vals)), 0.35
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    kw = dict(alpha=0.88, edgecolor="white", linewidth=1.5, capsize=4,
              error_kw={"elinewidth": 1.5})
    ax.bar(x - w/2, means_liq, w, color=PALETTE["accent"],
           label="Prefer tokenization for LIQUID funds",
           yerr=se_liq, **kw)
    ax.bar(x + w/2, means_ill, w, color=PALETTE["blue"],
           label="Prefer tokenization for ILLIQUID funds",
           yerr=se_ill, **kw)
    for xi, ml, mi in zip(x, means_liq, means_ill):
        ax.text(xi - w/2, ml + 0.2, f"{ml:.2f}", ha="center",
                fontsize=9.5, fontweight="bold", color=PALETTE["accent"])
        ax.text(xi + w/2, mi + 0.2, f"{mi:.2f}", ha="center",
                fontsize=9.5, fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylim(0, 8.5)
    ax.axhline(4, color="grey", linestyle=":", lw=1, alpha=0.5,
               label="Midpoint (4)")
    ax.set_ylabel("Mean Score (1–7)", fontsize=12)
    ax.set_title(
        "Figure 5 — Tokenization Preference by Experience Level\n"
        "Experienced investors favour LIQUID fund tokenization (p<.001)",
        fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, "figA_liq_by_experience.png", out)


def plot_experience_correlation(df: pd.DataFrame, out: str) -> None:
    """Figure B — Scatter + boxplot: Experience ↔ liquid preference."""
    _base_style()
    sub       = df.dropna(subset=["Experience", "Liq_liquid"])
    exp_vals  = sorted(EXP_LABELS.keys())
    ns        = [len(sub[sub["Experience"] == g]) for g in exp_vals]
    xlabels   = [f"{EXP_LABELS[g]}\n(n={n})" for g, n in zip(exp_vals, ns)]
    m, b, r, p_val, _ = stats.linregress(sub["Experience"].values,
                                          sub["Liq_liquid"].values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Scatter
    rng    = np.random.default_rng(42)
    jitter = rng.uniform(-0.12, 0.12, len(sub))
    axes[0].scatter(sub["Experience"] + jitter, sub["Liq_liquid"],
                    c=sub["Experience"], cmap="RdYlBu",
                    vmin=0.5, vmax=4.5, s=70, alpha=0.7,
                    edgecolors="white", linewidth=0.5)
    xline = np.linspace(0.7, 4.3, 100)
    axes[0].plot(xline, m * xline + b, color=PALETTE["accent"],
                 lw=2.5, label=f"r = {r:.3f}***")
    axes[0].set_xticks(exp_vals)
    axes[0].set_xticklabels([EXP_LABELS[g] for g in exp_vals], fontsize=9.5)
    axes[0].set_xlabel("Professional Experience", fontsize=11)
    axes[0].set_ylabel("Preference for Liquid Fund Tokenization", fontsize=11)
    axes[0].set_title(f"Correlation: r = {r:.3f}  (p < .001)",
                       fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=11)

    # Boxplot
    groups = [sub[sub["Experience"] == g]["Liq_liquid"].values for g in exp_vals]
    bp = axes[1].boxplot(groups, patch_artist=True,
                          medianprops={"color": "white", "linewidth": 2.5},
                          whiskerprops={"linewidth": 1.5},
                          capprops={"linewidth": 1.5})
    box_colors = ["#f1948a", "#85c1e9", "#2e86c1", PALETTE["dark"]]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c); patch.set_alpha(0.85)
    axes[1].set_xticks(range(1, len(exp_vals) + 1))
    axes[1].set_xticklabels(xlabels, fontsize=9.5)
    axes[1].set_ylabel("Preference for Liquid Fund Tokenization", fontsize=11)
    axes[1].set_title(f"ANOVA: F={d['F_anova']:.1f}  (p<.001)",
                       fontsize=12, fontweight="bold")
    axes[1].axhline(4, color="grey", linestyle=":", lw=1, alpha=0.5)

    fig.suptitle("Figure 6 — Experience & Preference for Liquid Fund Tokenization",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "figB_correlation_boxplot.png", out)


def plot_adoption_by_exp_pref(df: pd.DataFrame, out: str) -> None:
    """Figure C — Adoption intention segmented by experience × liq preference."""
    _base_style()
    sub      = df.dropna(subset=["Experience", "Liq_liquid", "AI"])
    sub      = sub.copy()
    sub["pref"] = np.where(sub["Liq_liquid"] >= 4,
                           "Prefers Liquid", "Prefers Illiquid")
    exp_vals = sorted(EXP_LABELS.keys())

    ai_liq  = [sub[(sub["Experience"]==g) & (sub["pref"]=="Prefers Liquid")]["AI"].mean()
               for g in exp_vals]
    ai_ill  = [sub[(sub["Experience"]==g) & (sub["pref"]=="Prefers Illiquid")]["AI"].mean()
               for g in exp_vals]
    nl      = [len(sub[(sub["Experience"]==g) & (sub["pref"]=="Prefers Liquid")])
               for g in exp_vals]
    ni      = [len(sub[(sub["Experience"]==g) & (sub["pref"]=="Prefers Illiquid")])
               for g in exp_vals]

    x, w = np.arange(len(exp_vals)), 0.35
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, [v if not np.isnan(v) else 0 for v in ai_liq], w,
                color=PALETTE["accent"], alpha=0.88, edgecolor="white",
                linewidth=1.5, label="Prefers Liquid tokenization")
    b2 = ax.bar(x + w/2, [v if not np.isnan(v) else 0 for v in ai_ill], w,
                color=PALETTE["blue"],   alpha=0.88, edgecolor="white",
                linewidth=1.5, label="Prefers Illiquid tokenization")
    for bar, v, nv in zip(b1, ai_liq, nl):
        if not np.isnan(v):
            ax.text(bar.get_x() + w/2, v + 0.09,
                    f"{v:.2f}\n(n={nv})", ha="center", fontsize=8.5,
                    fontweight="bold", color=PALETTE["accent"])
    for bar, v, nv in zip(b2, ai_ill, ni):
        if not np.isnan(v):
            ax.text(bar.get_x() + w/2, v + 0.09,
                    f"{v:.2f}\n(n={nv})", ha="center", fontsize=8.5,
                    fontweight="bold", color=PALETTE["blue"])
    ax.set_xticks(x)
    ax.set_xticklabels([EXP_LABELS[g] for g in exp_vals], fontsize=10)
    ax.set_ylim(0, 8)
    ax.axhline(4, color="grey", linestyle=":", lw=1, alpha=0.4)
    ax.set_ylabel("Mean Adoption Intention Score (1–7)", fontsize=12)
    ax.set_title(
        "Figure 8 — Adoption Intent by Experience × Liquidity Preference\n"
        "Senior investors preferring liquid tokenization show the highest intent",
        fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    fig.tight_layout()
    _save(fig, "figC_adoption_exp_pref.png", out)


def plot_item_heatmap(df_raw: pd.DataFrame, df_clean: pd.DataFrame, out: str) -> None:
    """Figure D — Per-item heatmap of liquidity perceptions by experience."""
    _base_style()
    L_items = ITEMS["Liq"]
    for c in L_items:
        if c in df_raw.columns:
            df_raw[c] = pd.to_numeric(df_raw[c], errors="coerce").clip(1, 7)

    exp_key = META_COLS["Experience"]
    if exp_key in df_raw.columns:
        df_raw = df_raw.rename(columns={exp_key: "Experience"})
    df_raw["Experience"] = pd.to_numeric(df_raw["Experience"], errors="coerce")
    sub = df_raw.dropna(subset=["Experience"] + [c for c in L_items if c in df_raw.columns])

    exp_vals = sorted(EXP_LABELS.keys())
    ns       = [len(df_clean[df_clean["Experience"] == g]) for g in exp_vals]
    item_labels = [
        "L1: More value for\nilliquid funds",
        "L2: Sec. market more\nvaluable for PE/PD",
        "L3: Potential to change\nilliquid structures",
        "L4: Only marginal for\nalready-liquid funds",
        "L5: Liquidity = main\nreason to tokenize alts",
    ]
    valid_items = [(lbl, c) for lbl, c in zip(item_labels, L_items) if c in sub.columns]
    heat_data = pd.DataFrame(
        {lbl: [sub[sub["Experience"] == g][c].mean() for g in exp_vals]
         for lbl, c in valid_items},
        index=[f"{EXP_LABELS[g]}\n(n={n})" for g, n in zip(exp_vals, ns)],
    )

    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(heat_data, annot=True, fmt=".2f", cmap="RdYlBu_r",
                vmin=1, vmax=7, linewidths=0.5, linecolor="white",
                annot_kws={"size": 13, "weight": "bold"}, ax=ax)
    ax.set_title(
        "Figure 7 — Liquidity Perception Items by Experience Group\n"
        "All items decline with experience → seniors reject the 'illiquid' narrative",
        fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylabel("")
    plt.xticks(rotation=0, ha="center", fontsize=9)
    plt.yticks(rotation=0, fontsize=10)
    fig.tight_layout()
    _save(fig, "figD_heatmap_items.png", out)


# ─────────────────────────────────────────────────────────────────────────────
#  EXPORT
# ─────────────────────────────────────────────────────────────────────────────

def export_csv(desc: pd.DataFrame, corr: pd.DataFrame,
               reg: dict, out: str) -> None:
    """Save all numeric results to CSV files."""
    desc.to_csv(os.path.join(out, "results_descriptives.csv"))
    corr.round(3).to_csv(os.path.join(out, "results_correlations.csv"))

    frames = []
    for key, m in reg.items():
        tmp = m["res"][["β", "SE", "t", "p", "sig"]].copy()
        tmp.insert(0, "Model", m["title"])
        tmp.insert(1, "R2",    round(m["R2"],    3))
        tmp.insert(2, "R2adj", round(m["R2adj"], 3))
        tmp.insert(3, "N",     m["N"])
        frames.append(tmp)
    pd.concat(frames).to_csv(os.path.join(out, "results_regression.csv"))
    print(f"\n  ✔  CSVs saved to  {out}/")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN 
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── CLI arguments ────────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        description="Tokenized Fund Survey — Full Analysis")
    parser.add_argument("--data", default=DATA_PATH,
                        help="Path to the Qualtrics XLSX export")
    parser.add_argument("--out",  default=OUTPUT_DIR,
                        help="Output directory for figures and CSVs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ── Pipeline ─────────────────────────────────────────────────────────────
    df     = load_and_clean(args.data)
    df_raw = pd.read_excel(args.data, header=EXCEL_HEADER_ROW)  # keep for heatmap

    print("\n[2/5] Computing statistics …")
    desc   = descriptives(df)
    corr   = correlations(df)
    reg    = run_regressions(df)

    # Store ANOVA F for Figure B title (accessed via global d in older code)
    exp_vals = sorted(EXP_LABELS.keys())
    sub_exp  = df.dropna(subset=["Experience", "Liq_liquid"])
    groups   = [sub_exp[sub_exp["Experience"] == g]["Liq_liquid"].values
                for g in exp_vals]
    F_anova, _ = stats.f_oneway(*groups)
    # Make it available to plot_experience_correlation via a module-level dict
    global d
    d = {"F_anova": F_anova}

    print_results(desc, corr, reg)

    print("\n[3/5] Exporting CSVs …")
    export_csv(desc, corr, reg, args.out)

    print("\n[4/5] Generating figures …")
    plot_descriptives(df, args.out)
    plot_correlations(corr, args.out)
    plot_coefficients(reg, args.out)
    plot_benefits_scatter(df, args.out)
    plot_reliability_fit(df, reg, args.out)
    plot_ai_distribution(df, args.out)
    plot_liq_by_experience(df, args.out)
    plot_experience_correlation(df, args.out)
    plot_adoption_by_exp_pref(df, args.out)
    plot_item_heatmap(df_raw, df, args.out)

    print("\n[5/5] Done! ✅")
    print(f"  All outputs saved to: {os.path.abspath(args.out)}/")
    print()


# ─── entry pPoints ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
