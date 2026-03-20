"""
trial/01_data_analysis.py — Exploratory Data Analysis
======================================================

Goals:
  1. Understand feature distributions by family
  2. Identify features most correlated with PE efficiency (cross-family)
  3. Identify features least correlated with family membership
     (family-agnostic features are more useful for LOFO generalisation)
  4. Understand the missing-value pattern
  5. Understand what distinguishes high-efficiency from low-efficiency active RTs

Run from the repo root:
    python trial/01_data_analysis.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, f_oneway
import warnings
warnings.filterwarnings("ignore")

from utils import load_data, DATA_DIR

# ─────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────
X, y_active, y_eff, families, rt_names, feature_names = load_data()

print(f"Dataset: {len(rt_names)} RTs | {y_active.sum()} active | {X.shape[1]} features")
print(f"Families: {sorted(set(families))}\n")

# ─────────────────────────────────────────────
# 1. Missing values
# ─────────────────────────────────────────────
print("=" * 60)
print("MISSING VALUES PER FEATURE (>0%)")
print("=" * 60)
missing_pct = np.isnan(X).mean(axis=0) * 100
missing_df = pd.DataFrame({
    "feature": feature_names,
    "missing_pct": missing_pct
}).sort_values("missing_pct", ascending=False)
print(missing_df[missing_df.missing_pct > 0].to_string(index=False))

# ─────────────────────────────────────────────
# 2. Spearman correlation with PE efficiency
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE CORRELATION WITH PE EFFICIENCY (Spearman, all 57 RTs)")
print("=" * 60)

corr_rows = []
for i, feat in enumerate(feature_names):
    col = X[:, i]
    valid = ~np.isnan(col)
    if valid.sum() < 10:
        corr_rows.append((feat, np.nan, np.nan))
        continue
    rho, pval = spearmanr(col[valid], y_eff[valid])
    corr_rows.append((feat, rho, pval))

corr_df = pd.DataFrame(corr_rows, columns=["feature", "rho_eff", "pval_eff"])
corr_df = corr_df.dropna().sort_values("rho_eff", key=abs, ascending=False)
print(corr_df.head(20).to_string(index=False))

# ─────────────────────────────────────────────
# 3. Family discriminability (ANOVA F-statistic)
#    Higher F → feature encodes family membership
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FAMILY DISCRIMINABILITY (ANOVA F-stat — higher = more family-correlated)")
print("=" * 60)

fam_rows = []
unique_fams = sorted(set(families))
for i, feat in enumerate(feature_names):
    col = X[:, i]
    groups = [col[families == f][~np.isnan(col[families == f])] for f in unique_fams]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        fam_rows.append((feat, np.nan))
        continue
    try:
        f_stat, _ = f_oneway(*groups)
        fam_rows.append((feat, f_stat))
    except Exception:
        fam_rows.append((feat, np.nan))

fam_df = pd.DataFrame(fam_rows, columns=["feature", "f_stat"])
fam_df = fam_df.dropna().sort_values("f_stat", ascending=False)
print(fam_df.head(20).to_string(index=False))

# ─────────────────────────────────────────────
# 4. Best "family-agnostic" efficiency predictors
#    High |rho_eff| AND low f_stat
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FAMILY-AGNOSTIC EFFICIENCY PREDICTORS")
print("(high |corr with efficiency| AND low family F-stat)")
print("=" * 60)

merged = corr_df.merge(fam_df, on="feature")
merged["abs_rho"] = merged["rho_eff"].abs()
# Normalise to [0,1] for a combined score
merged["rho_norm"] = merged["abs_rho"] / merged["abs_rho"].max()
f_max = merged["f_stat"].max()
merged["f_norm"] = 1 - (merged["f_stat"] / f_max)  # lower F = more agnostic
merged["agnostic_score"] = merged["rho_norm"] * merged["f_norm"]
merged = merged.sort_values("agnostic_score", ascending=False)
print(merged[["feature", "rho_eff", "f_stat", "agnostic_score"]].head(20).to_string(index=False))

# ─────────────────────────────────────────────
# 5. Active RT efficiency distribution
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ACTIVE RT PE EFFICIENCY DISTRIBUTION")
print("=" * 60)
active_mask = y_active == 1
active_df = pd.DataFrame({
    "rt_name": rt_names[active_mask],
    "family":  families[active_mask],
    "eff_pct": y_eff[active_mask],
}).sort_values("eff_pct", ascending=False)
print(active_df.to_string(index=False))

# ─────────────────────────────────────────────
# 6. Feature value comparison: high-eff vs low-eff active RTs
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("HIGH vs LOW EFFICIENCY ACTIVE RTs — top distinguishing features")
print("=" * 60)

hi_mask = y_eff > 10   # high efficiency (>10%)
lo_mask = (y_active == 1) & (y_eff <= 10)  # low efficiency active

print(f"High efficiency (>10%): {hi_mask.sum()} RTs")
print(f"Low efficiency (≤10%):  {lo_mask.sum()} RTs\n")

diff_rows = []
for i, feat in enumerate(feature_names):
    col = X[:, i]
    hi_vals = col[hi_mask][~np.isnan(col[hi_mask])]
    lo_vals = col[lo_mask][~np.isnan(col[lo_mask])]
    if len(hi_vals) < 3 or len(lo_vals) < 3:
        continue
    diff = hi_vals.mean() - lo_vals.mean()
    std_pool = np.std(np.concatenate([hi_vals, lo_vals]))
    if std_pool < 1e-8:
        continue
    effect_size = diff / std_pool  # Cohen's d-like
    diff_rows.append((feat, hi_vals.mean(), lo_vals.mean(), effect_size))

diff_df = pd.DataFrame(diff_rows, columns=["feature", "hi_mean", "lo_mean", "effect_size"])
diff_df = diff_df.sort_values("effect_size", key=abs, ascending=False)
print(diff_df.head(20).to_string(index=False))

# ─────────────────────────────────────────────
# 7. Save feature ranking to CSV
# ─────────────────────────────────────────────
out = merged[["feature", "rho_eff", "f_stat", "agnostic_score"]].copy()
out.to_csv("results/feature_analysis.csv", index=False)
print("\nSaved feature analysis to results/feature_analysis.csv")
print("\nDone.")
